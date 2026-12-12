"""Recheck unresolved language slots using literal segments of the published abstract."""

import argparse
import fcntl
import json
import sqlite3
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice

if __package__:
    from . import backfill, verify
else:
    import backfill
    import verify

ELIGIBLE = {"invalid_response", "unsupported"}


def eligible(row):
    return (
        not row.get("segment_review_complete")
        and row["status"] not in {"matched", "excluded_subject"}
        and not any(a["status"] == "excluded_subject" for a in row["attempts"])
        and any(a["status"] in ELIGIBLE for a in row["attempts"])
    )


def review_slot(choices, row):
    if not eligible(row):
        raise ValueError("Slot is ineligible for second review")
    by_id = {c["target_id"]: c for c in choices}
    attempts = row["attempts"].copy()
    current = attempts[-1]
    for prior in row["attempts"]:
        if prior["status"] not in ELIGIBLE:
            continue
        task = by_id[prior["corpus_id"]]
        result = verify.review(task, prior)
        if result["status"] == "matched" and (
            not result["quote"].strip()
            or result["quote"] not in task["target_abstract"]
            or not result["request_hash"]
        ):
            raise ValueError("Selected segment failed its local literal check")
        current = dict(result, corpus_id=task["target_id"])
        attempts.append(current)
        if result["status"] in {"matched", "excluded_subject"}:
            break
    return dict(row, **current, attempts=attempts, segment_review_complete=True)


def run(workers, limit):
    plans = {(q, lang): choices for q, lang, choices in backfill.inventory()}
    work = backfill.WORK
    if not (work / "backfill.sqlite").is_file():
        raise ValueError("Missing first-pass checkpoint")
    with (
        (work / "backfill.lock").open("a") as lock,
        sqlite3.connect(work / "backfill.sqlite") as db,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = {
            (q, lang): json.loads(raw)
            for q, lang, raw in db.execute("SELECT qid,language,result FROM slots")
        }
        if rows.keys() != plans.keys():
            raise ValueError("Complete the initial backfill before running second review")
        pending = ((plans[key], row) for key, row in rows.items() if eligible(row))
        if limit is not None:
            pending = islice(pending, limit)
        print(
            json.dumps({"eligible_slots": sum(eligible(row) for row in rows.values())}), flush=True
        )
        completed = Counter()
        error = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = set()
            while True:
                while error is None and len(jobs) < workers:
                    item = next(pending, None)
                    if item is None:
                        break
                    jobs.add(pool.submit(review_slot, *item))
                if not jobs:
                    break
                ready, jobs = wait(jobs, return_when=FIRST_COMPLETED)
                for future in ready:
                    try:
                        row = future.result()
                    except Exception as exc:  # noqa: BLE001 - drain and checkpoint in-flight work
                        error = exc
                        continue
                    db.execute(
                        "UPDATE slots SET status=?, result=? WHERE qid=? AND language=?",
                        (
                            row["status"],
                            json.dumps(row, ensure_ascii=False, sort_keys=True),
                            row["question_id"],
                            row["language"],
                        ),
                    )
                    db.commit()
                    completed[row["status"]] += 1
        backfill.export(db)
        print(json.dumps({"reviewed": completed}), flush=True)
        if error is not None:
            raise error


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    run(args.workers, args.limit)
