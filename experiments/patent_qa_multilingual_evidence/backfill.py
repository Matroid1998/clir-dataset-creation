"""Fill empty evidence languages using only the abstracts linked to the verified QA."""

import argparse
import fcntl
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
EXPORTS = ROOT / "data/hf_export"
BASE = EXPORTS / "patents-qa-4000"
WORK = EXPORTS / "patents-qa-multilingual-evidence/work"
PARENT = "054e76f2aaaebb20328381e79c90afe9dd237903"
LANGUAGES = {"en", "de", "es", "fr", "ja", "ru", "zh"}


def rows(config, columns, filters=None):
    for f in sorted((BASE / "release/data" / config).glob("*.parquet")):
        table = pq.read_table(f, columns=columns, filters=filters)
        yield from table.to_pylist()


def inventory():
    receipt = json.loads((BASE / "work/verified.json").read_text())
    if receipt["revision"] != PARENT:
        raise ValueError("Unexpected parent release")
    linked = defaultdict(set)
    for row in rows("source_qrels", ["query_id", "corpus_id", "score"]):
        if row["score"] == 1:
            linked[row["query_id"]].add(row["corpus_id"])
    ids = sorted(set().union(*linked.values()))
    docs = {
        r["_id"]: r
        for r in rows(
            "corpus",
            ["_id", "abstract_languages", "abstract", "title", "ipc_codes", "source_unit_ids"],
            [("_id", "in", ids)],
        )
    }
    plans = []
    columns = [
        "_id",
        "question",
        "answer",
        "corpus_id",
        "evidence",
        "evidence_language",
        "evidence_all_languages",
    ]
    for qa in rows("qas", columns):
        qid, src_id, src_lang = qa["_id"], qa["corpus_id"], qa["evidence_language"]
        if src_id not in linked[qid]:
            raise ValueError(f"Source missing from qrels for {qid}")
        pubs = [docs[k] for k in sorted(linked[qid], key=lambda k: (k != src_id, k))]
        have = {lang for lang, spans in qa["evidence_all_languages"].items() if spans}
        available = set().union(*(set(p["abstract_languages"]) for p in pubs)) & LANGUAGES
        src = docs[src_id]
        for lang in sorted(available - have):
            choices = []
            for doc in pubs:
                abstract = doc["abstract"][lang]
                if not abstract or not abstract.strip():
                    continue
                if not doc["source_unit_ids"][lang]:
                    raise ValueError(f"Missing edition identifier for {doc['_id']} in {lang}")
                choices.append(
                    {
                        "question": qa["question"],
                        "answer": qa["answer"],
                        "source_language": src_lang,
                        "source_abstract": src["abstract"][src_lang],
                        "source_quote": qa["evidence"],
                        "source_title": src["title"][src_lang],
                        "source_ipc": src["ipc_codes"] or [],
                        "source_id": src_id,
                        "target_language": lang,
                        "target_abstract": abstract,
                        "target_title": doc["title"][lang],
                        "target_ipc": doc["ipc_codes"] or [],
                        "target_id": doc["_id"],
                    }
                )
            if not choices or qa["evidence"] not in src["abstract"][src_lang]:
                raise ValueError(f"Missing stored abstract or source support: {qid}, {lang}")
            plans.append((qid, lang, choices))
    return plans


def align(plan):
    import verify

    qid, lang, choices = plan
    attempts = []
    for task in choices:
        result = verify.verify(task)
        status = result["status"]
        if status not in {
            "matched",
            "unsupported",
            "excluded_subject",
            "language_mismatch",
            "invalid_response",
        }:
            raise ValueError(f"Unexpected alignment status: {status}")
        if status == "matched":
            quote = result["quote"]
            if (
                not quote.strip()
                or quote not in task["target_abstract"]
                or not result["request_hash"]
            ):
                raise ValueError(f"Evidence or receipt mismatch: {qid} / {lang}")
        attempts.append({**result, "corpus_id": task["target_id"]})
        if status in {"matched", "excluded_subject"}:
            break
    record = {**attempts[-1], "question_id": qid, "language": lang, "attempts": attempts}
    if record["status"] != "matched":
        record["quote"] = ""
    return record


def export(db):
    path = WORK / "results.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for (result,) in db.execute("SELECT result FROM slots ORDER BY qid,language"):
            f.write(result + "\n")
    tmp.replace(path)


def run(args):
    plans = inventory()
    print(
        json.dumps(
            {
                "questions": len({p[0] for p in plans}),
                "missing": len(plans),
                "languages": dict(Counter(p[1] for p in plans)),
            }
        ),
        flush=True,
    )
    if args.describe:
        return
    WORK.mkdir(parents=True, exist_ok=True)
    with (
        (WORK / "backfill.lock").open("a") as lock,
        sqlite3.connect(WORK / "backfill.sqlite") as db,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "CREATE TABLE IF NOT EXISTS slots(qid TEXT, language TEXT, status TEXT, result TEXT, PRIMARY KEY(qid,language))"
        )
        done = set(db.execute("SELECT qid,language FROM slots"))
        pending = (p for p in plans if p[:2] not in done)
        if args.limit:
            from itertools import islice

            pending = islice(pending, args.limit)
        # Keep the queue bounded so an account error stops new submissions immediately.
        from concurrent.futures import FIRST_COMPLETED, wait

        error = None
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = set()
            while True:
                while len(jobs) < args.workers and error is None:
                    plan = next(pending, None)
                    if plan is None:
                        break
                    jobs.add(pool.submit(align, plan))
                if not jobs:
                    break
                finished, jobs = wait(jobs, return_when=FIRST_COMPLETED)
                for f in finished:
                    try:
                        row = f.result()
                    except Exception as exc:  # noqa: BLE001 - persist the remaining in-flight outcomes
                        error = exc
                        continue
                    db.execute(
                        "INSERT INTO slots VALUES(?,?,?,?)",
                        (
                            row["question_id"],
                            row["language"],
                            row["status"],
                            json.dumps(row, ensure_ascii=False, sort_keys=True),
                        ),
                    )
                    db.commit()
                    done.add((row["question_id"], row["language"]))
                    if len(done) % 100 == 0:
                        print(f"Checked {len(done)} of {len(plans)} missing languages", flush=True)
        export(db)
        print(
            json.dumps(dict(db.execute("SELECT status,count(*) FROM slots GROUP BY status"))),
            flush=True,
        )
        if error is not None:
            raise error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--describe", action="store_true")
    run(parser.parse_args())
