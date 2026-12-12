"""Fill all supported abstract languages on the pinned public patent QA release."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import sqlite3
import tempfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from clir_bench.core.llm import OPENROUTER_BASE_URL, parse_json_response

REPO = "MehdiAstaraki/google-patents-generated-qa-verified-20261118"
PARENT = "054e76f2aaaebb20328381e79c90afe9dd237903"
ROOT = Path(__file__).resolve().parents[2] / "data/hf_export/patents-qa-multilingual-evidence"
WORK = ROOT / "work"
BASE = ROOT.parent / "patents-qa-4000/release"
RELEASE = ROOT / "release"
LANGS = ("de", "en", "es", "fr", "ja", "ru", "zh")
CONTRACT = "linked_publication_abstract_languages_answer_evidence_v1"
READABLE = "exports/qa_evidence_readable.csv"
RESULTS = WORK / "results.jsonl"
VERIFIER = WORK / "verifier.sqlite"
STATES = {"matched", "unsupported", "excluded_subject", "language_mismatch"}


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def fileinfo(path):
    with path.open("rb") as stream:
        return {
            "bytes": path.stat().st_size,
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }


def short_id(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def inputs(base=BASE, expected_questions=4000):
    qa = {}
    for path in sorted((base / "data/qas").glob("*.parquet")):
        qa[path.name] = pq.read_table(path)
    rows = [q for table in qa.values() for q in table.to_pylist()]
    linked = defaultdict(set)
    for path in (base / "data/source_qrels").glob("*.parquet"):
        for row in pq.read_table(path, columns=["query_id", "corpus_id", "score"]).to_pylist():
            require(row["score"] == 1, "Unexpected retrieval judgment")
            linked[row["query_id"]].add(row["corpus_id"])
    ids = set()
    for q in rows:
        pubs = linked[q["_id"]]
        require(q["corpus_id"] in pubs, "Missing source publication")
        require(
            pubs
            == {
                x["corpus_id"]
                for spans in q["evidence_all_languages"].values()
                for x in spans or []
            },
            "The original evidence and retrieval judgments reference different publications",
        )
        ids.update(pubs)
    documents = {}
    for path in sorted((base / "data/corpus").glob("*.parquet")):
        tab = pq.read_table(
            path,
            columns=["_id", "abstract", "abstract_languages", "text", "source_unit_ids"],
            filters=[("_id", "in", sorted(ids))],
        )
        documents.update({r["_id"]: r for r in tab.to_pylist()})
    require(documents.keys() == ids, "Unresolved corpus references")
    require(
        len(rows) == len(linked) == len({q["_id"] for q in rows}) == expected_questions,
        "Inconsistent parent QAs",
    )
    missing = {}
    for q in rows:
        langs = set()
        for pub in linked[q["_id"]]:
            doc = documents[pub]
            actual = {lang for lang in LANGS if (doc["abstract"][lang] or "").strip()}
            require(actual == set(doc["abstract_languages"]), "Abstract language metadata mismatch")
            langs.update(actual)
        present = {l for l, snippets in q["evidence_all_languages"].items() if snippets}
        require(present <= langs, "Parent evidence has no corresponding abstract language")
        for lang in langs - present:
            missing[q["_id"], lang] = {
                p for p in linked[q["_id"]] if lang in documents[p]["abstract_languages"]
            }
    return qa, documents, missing


def audit_receipt(con, q, lang, result, docs):
    request_hash = result.get("request_hash")
    require(
        isinstance(request_hash, str) and len(request_hash) == 64, "Missing verifier request hash"
    )
    row = con.execute(
        "SELECT stage,model,request,content,provider_id FROM calls WHERE request_hash=?",
        (request_hash,),
    ).fetchone()
    require(
        row
        and row[0]
        in {"multilingual_target_evidence", "target_evidence", "multilingual_segment_review"}
        and row[4],
        "Verifier journal lacks a completed real request",
    )
    request = json.loads(zlib.decompress(row[2]))
    identity = json.dumps(
        {"endpoint": OPENROUTER_BASE_URL + "/chat/completions", "body": request},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    require(
        hashlib.sha256(identity.encode()).hexdigest() == request_hash
        and result["provider"] == "OpenRouter"
        and request["model"] == result["model"]
        and row[1] == result["api_model"],
        "Verifier identity or model mismatch",
    )
    payload = json.loads(request["messages"][-1]["content"])
    require(
        payload["question"] == q["question"]
        and payload["answer"] == q["answer"]
        and payload["source_quote"] == q["evidence"],
        "Verifier used a different QA",
    )
    src_lang = q["evidence_language"]
    require(
        payload["source"]
        == {"language": src_lang, "abstract": docs[q["corpus_id"]]["abstract"][src_lang]}
        and payload["target"]
        == {"language": lang, "abstract": docs[result["corpus_id"]]["abstract"][lang]},
        "Verifier used a different edition",
    )
    response = parse_json_response(row[3])
    languages = (
        "source_language_matches",
        "target_language_matches",
        "question_answer_language_matches",
    )
    require(response.get("safe") is True, "Evidence verdict is not approved for release")
    require(all(type(response.get(k)) is bool for k in languages), "Missing language verdict")
    if result["status"] == "language_mismatch":
        require(any(not response[k] for k in languages), "Missing language mismatch verdict")
        return
    require(all(response[k] for k in languages), "Verifier did not confirm the languages")
    if result["status"] == "unsupported":
        require(response.get("fully_supported") is False, "Missing unsupported verdict")
        return
    require(response.get("fully_supported") is True, "Verifier did not confirm the full answer")
    if row[0] == "multilingual_segment_review":
        segments = payload["target_segments"]
        first, last = response["segment_range"]
        require(
            isinstance(segments, list)
            and all(isinstance(s, str) for s in segments)
            and "".join(segments) == payload["target"]["abstract"]
            and type(first) is int
            and type(last) is int
            and 1 <= first <= last <= len(segments),
            "Invalid verifier segment selection",
        )
        quote = "".join(segments[first - 1 : last]).strip()
    else:
        quote = response["target_quote"]
    require(quote == result["quote"], "Selected quotation differs from verifier response")


def all_positions(text, quote):
    require(quote and quote.strip(), "Empty quotation")
    found = []
    i = text.find(quote)
    while i >= 0:
        found.append(i)
        i = text.find(quote, i + 1)
    require(found, "Quotation is absent from retrieval text")
    return found


def apply_results(q, result_by_lang, docs, db):
    if not result_by_lang:
        return
    (original,) = [
        x for group in q["evidence_all_languages"].values() for x in group or [] if x["is_original"]
    ]
    for lang, r in sorted(result_by_lang.items()):
        pub = docs[r["corpus_id"]]
        unit = pub["source_unit_ids"][lang]
        require(unit and lang in pub["abstract_languages"], "Result has no target abstract edition")
        require(
            not q["evidence_all_languages"][lang]
            and not q["evidence_alignment_status"][lang]
            and not q["evidence_" + lang],
            "Cannot overwrite earlier evidence or dispositions",
        )
        success = r["status"] == "matched"
        if r["status"] in {"matched", "language_mismatch", "unsupported"}:
            audit_receipt(db, q, lang, r, docs)
        task_id = "t_" + short_id(CONTRACT, q["_id"], lang, r["corpus_id"])
        common = {
            "source_unit_id": unit,
            "anchor_id": original["anchor_id"],
            "alignment_id": task_id + ":" + original["anchor_id"],
            "validation_status": "model_verified" if success else r["status"],
            "task_id": task_id,
            "request_hash": r.get("request_hash"),
            "model": r.get("model"),
            "api_model": r.get("api_model"),
            "provider": r.get("provider"),
            "config": "corpus",
            "corpus_id": r["corpus_id"],
        }
        if success:
            quote = r["quote"]
            require(quote in pub["abstract"][lang], "Quotation is absent from the linked abstract")
            starts = all_positions(pub["text"][lang], quote)
            start = starts[0] if len(starts) == 1 else None
            q["evidence_all_languages"][lang] = [
                {
                    **common,
                    "language": lang,
                    "text": quote,
                    "origin": "cross_language_alignment",
                    "match_status": "exact",
                    "alignment_status": "matched",
                    "is_original": False,
                    "start": start,
                    "end": start + len(quote) if start is not None else None,
                    "occurrence_starts": starts,
                }
            ]
            q["evidence_" + lang] = [quote]
        else:
            require(not r.get("quote") and r.get("reason"), "A nonmatch must record its reason")
        q["evidence_alignment_status"][lang] = [
            {
                **common,
                "status": r["status"],
                "exact_match": success,
                "reason": None if success else r["reason"],
            }
        ]
    q["evidence_alignment_contract"] = CONTRACT


def read_results(missing):
    results = defaultdict(dict)
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            key = r["question_id"], r["language"]
            require(
                key in missing and r["corpus_id"] in missing[key],
                f"Unrequested QA or target edition: {key}",
            )
            require(r["language"] not in results[r["question_id"]], f"Duplicate QA language: {key}")
            require(r["status"] in STATES, "Unknown verification outcome")
            require(
                r.get("attempts") and all(a["corpus_id"] in missing[key] for a in r["attempts"]),
                "Attempt references a different publication",
            )
            require(
                any(
                    all(
                        a.get(k) == r.get(k)
                        for k in (
                            "corpus_id",
                            "status",
                            "quote",
                            "request_hash",
                            "model",
                            "api_model",
                            "provider",
                        )
                    )
                    for a in r["attempts"]
                ),
                "Final outcome differs from recorded attempts",
            )
            if r["status"] in {"unsupported", "language_mismatch"}:
                require(
                    {a["corpus_id"] for a in r["attempts"]} == missing[key]
                    and all(a.get("request_hash") for a in r["attempts"]),
                    "Unverified edition omitted from final decision",
                )
            results[key[0]][key[1]] = r
    require(
        sum(map(len, results.values())) == len(missing),
        "Not every missing QA language has a result",
    )
    return results


def write_readable(stage, qa_tables):
    with (
        (BASE / READABLE).open(encoding="utf-8", newline="") as source,
        (stage / READABLE).open("w", encoding="utf-8", newline="") as out,
    ):
        reader = csv.DictReader(source)
        writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
        writer.writeheader()
        rows = {q["_id"]: q for t in qa_tables.values() for q in t.to_pylist()}
        for old in reader:
            q = rows.pop(old["_id"])
            require(
                all(old[k] == q[k] for k in ["question", "answer", "question_language"]),
                "CSV source mismatch",
            )
            for lang in LANGS:
                field = "evidence_" + lang
                old[field] = "\n".join(q[field] or [])
            writer.writerow(old)
        require(not rows, "Incomplete readable export")


def audit_published_passages(q, docs):
    for lang, snippets in q["evidence_all_languages"].items():
        require([s["text"] for s in snippets] == q["evidence_" + lang], "Evidence fields disagree")
        for s in snippets:
            pub = docs[s["corpus_id"]]
            require(
                s["config"] == "corpus"
                and s["language"] == lang
                and s["source_unit_id"] == pub["source_unit_ids"][lang],
                "Invalid edition pointer",
            )
            text = pub["text"][lang]
            starts = all_positions(text, s["text"])
            if not s["is_original"]:
                require(s["occurrence_starts"] == starts, "Incorrect quotation occurrence list")
            if s["start"] is None:
                require(len(starts) > 1 and s["end"] is None, "Missing unique quotation offset")
            else:
                require(
                    s["start"] in starts and s["end"] == s["start"] + len(s["text"]),
                    "Incorrect corpus text offsets",
                )


def update_card(path, summary):
    text = (BASE / "README.md").read_text(encoding="utf-8")
    text = text.replace(
        "4,101 directed question–language links across all 21 pairs",
        "4,101 designated retrieval links across all 21 pairs",
    )
    text = text.replace(
        "The new alignment contract, `verified_exact_translation_answer_evidence_v1`, covers",
        "The original expansion contract, `verified_exact_translation_answer_evidence_v1`, covers",
    )
    text = text.replace(
        "The original 1,547 questions retain their previous alignment contract.",
        "Existing passages retain their recorded validation status.",
    )
    text = text.replace(
        "All evidence and source associations refer to the editions available when the questions were verified.",
        "Those original lookups refer to the editions available when the questions were verified.",
    )
    intro = "## Multilingual evidence\n"
    new = f"""
The backfill checks the supported abstract languages across each question's linked source and target publications. It uses nonempty abstracts in English, German, Spanish, French, Japanese, Russian and Chinese. Read each snippet's `corpus_id` and `source_unit_id` to identify the publication and language edition that supplied it. The designated retrieval links are recorded in `source_qrels`.

The multilingual update evaluated {summary["assessed_question_languages"]:,} additional question–language combinations across {summary["affected_questions"]:,} questions. It added {summary["added_passages"]:,} quotations. Each added quotation occurs verbatim in the publication and language identified by the snippet. A model checked whether the passage supports the full answer to the question. Every verified passage also appears in the matching `evidence_<language>` field and the [readable CSV](exports/qa_evidence_readable.csv). After the update, {summary["questions_with_evidence_in_every_available_language"]:,} of 4,000 questions have evidence in every supported abstract language of their linked publications.
"""
    if summary["unfilled_question_languages"]:
        new += f"""
For {summary["unfilled_question_languages"]:,} question–language combinations, the backfill did not return a verified supporting passage. The evidence list is empty and `evidence_alignment_status[language]` records the outcome and reason. The [release report](report.json) gives the counts by language and status.
"""
    new += f"""
The update uses the contract `{CONTRACT}` on the {summary["affected_questions"]:,} affected questions. Existing evidence keeps its original provenance and validation status.

"""
    require(text.count(intro) == 1, "Multilingual evidence section missing")
    path.write_text(text.replace(intro, intro + new), encoding="utf-8")


def summarize(qa, results):
    by_status = Counter(r["status"] for langs in results.values() for r in langs.values())
    by_language = {
        l: dict(Counter(langs[l]["status"] for langs in results.values() if l in langs))
        for l in LANGS
    }
    rows = [
        q for table in qa.values() for q in table.select(["evidence_all_languages"]).to_pylist()
    ]
    initially_filled = sum(
        bool(spans) for q in rows for spans in q["evidence_all_languages"].values()
    )
    still_incomplete = sum(
        any(r["status"] != "matched" for r in langs.values()) for langs in results.values()
    )
    return {
        "contract": CONTRACT,
        "supported_languages": list(LANGS),
        "parent_revision": PARENT,
        "affected_questions": len(results),
        "assessed_question_languages": by_status.total(),
        "added_passages": by_status["matched"],
        "unfilled_question_languages": by_status.total() - by_status["matched"],
        "available_question_languages": initially_filled + by_status.total(),
        "filled_question_languages": initially_filled + by_status["matched"],
        "questions_with_evidence_in_every_available_language": len(rows) - still_incomplete,
        "status_counts": dict(by_status),
        "by_language": by_language,
        "results_sha256": fileinfo(RESULTS)["sha256"],
    }


def build(stage):
    qa, docs, missing = inputs()
    results = read_results(missing)
    summary = summarize(qa, results)
    old = read_json(BASE / "manifest.json")
    require(
        read_json(BASE.parent / "work/verified.json")["revision"] == PARENT,
        "Incorrect local parent release",
    )
    changed = {f"data/qas/{name}" for name in qa} | {READABLE, "README.md", "report.json"}
    for name, info in old["files"].items():
        require(fileinfo(BASE / name) == info, f"Parent checksum mismatch: {name}")
        out = stage / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if name not in changed:
            os.link(BASE / name, out)
    expected_tables = {}
    with sqlite3.connect(f"file:{VERIFIER}?mode=ro", uri=True) as db:
        for name, table in qa.items():
            rows = table.to_pylist()
            for q in rows:
                apply_results(q, results.get(q["_id"]), docs, db)
            out = pa.Table.from_pylist(rows, schema=table.schema)
            require(out.to_pylist() == rows, f"Arrow silently discarded result fields: {name}")
            dst = stage / "data/qas" / name
            pq.write_table(out, dst, compression="zstd")
            require(pq.read_table(dst).equals(out), "QA shard roundtrip mismatch")
            expected_tables[name] = out
    write_readable(stage, expected_tables)
    parent = {
        "dataset": REPO,
        "revision": PARENT,
        "manifest_sha256": fileinfo(BASE / "manifest.json")["sha256"],
        "report_url": f"https://huggingface.co/datasets/{REPO}/blob/{PARENT}/report.json",
    }
    update_card(stage / "README.md", summary)
    report = read_json(BASE / "report.json")
    report.update(
        parent_release=parent,
        multilingual_evidence_backfill=summary,
        qa_export_sha256=fileinfo(stage / READABLE)["sha256"],
    )
    write_json(stage / "report.json", report)
    files = dict(old["files"])
    for key in changed:
        files[key] = fileinfo(stage / key)
    manifest = dict(
        old,
        files=files,
        previous_manifest_sha256=parent["manifest_sha256"],
        parent_release=parent,
        multilingual_evidence_backfill=summary,
    )
    write_json(stage / "manifest.json", manifest)
    return summary


def check(root=RELEASE):
    """Read the finished shards independently and compare each QA to its parent."""
    before = read_json(BASE / "manifest.json")
    after = read_json(root / "manifest.json")
    require(
        after["previous_manifest_sha256"] == fileinfo(BASE / "manifest.json")["sha256"],
        "Parent hash mismatch",
    )
    require(
        after["configs"] == before["configs"] == read_json(root / "report.json")["configs"],
        "Configuration change",
    )
    require(after["files"].keys() == before["files"].keys(), "Release file inventory changed")
    require(
        {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        == set(after["files"]) | {"manifest.json"},
        "Untracked release file",
    )
    changes = []
    for k, meta in after["files"].items():
        require(fileinfo(root / k) == meta, f"Invalid release checksum: {k}")
        if before["files"][k] != meta:
            require(
                k in {READABLE, "README.md", "report.json"} or k.startswith("data/qas/"),
                f"Unexpected change: {k}",
            )
            changes.append(k)
    qa, docs, missing = inputs()
    results = read_results(missing)
    qindex = {}
    summary = after["multilingual_evidence_backfill"]
    require(
        summary == summarize(qa, results)
        and summary == read_json(root / "report.json")["multilingual_evidence_backfill"],
        "Results digest changed",
    )
    with sqlite3.connect(f"file:{VERIFIER}?mode=ro", uri=True) as db:
        for name, table in qa.items():
            written = pq.read_table(root / "data/qas" / name)
            require(
                written.schema.equals(table.schema, check_metadata=True)
                and len(written) == len(table),
                "QA schema or question count changed",
            )
            for old, new in zip(table.to_pylist(), written.to_pylist(), strict=True):
                apply_results(old, results.get(old["_id"]), docs, db)
                require(new == old, f"Unexpected QA field change: {new['_id']}")
                audit_published_passages(new, docs)
                qindex[new["_id"]] = new
    with (root / READABLE).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            q = qindex.pop(row["_id"])
            require(
                all(row[k] == q[k] for k in ("question", "answer", "question_language")),
                "Readable QA mismatch",
            )
            require(
                all(row["evidence_" + l] == "\n".join(q["evidence_" + l]) for l in LANGS),
                "Readable evidence mismatch",
            )
        require(not qindex, "Readable export is missing questions")
    return sorted(["manifest.json", *changes])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "check"])
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.action == "build":
        # Publish a complete snapshot atomically; readers keep the previous snapshot until validation finishes.
        with (
            (WORK / "build.lock").open("a") as lock,
            tempfile.TemporaryDirectory(dir=WORK, prefix="staging-") as tmp,
        ):
            fcntl.flock(lock, fcntl.LOCK_EX)
            stage = Path(tmp) / "release"
            stage.mkdir()
            summary = build(stage)
            check(stage)
            snapshot = WORK / ("release-" + fileinfo(stage / "manifest.json")["sha256"])
            if not snapshot.exists():
                stage.rename(snapshot)
            else:
                check(snapshot)
            link = Path(tmp) / "current"
            link.symlink_to(snapshot, target_is_directory=True)
            link.replace(RELEASE)
            print(json.dumps(summary, indent=2))
    else:
        print(json.dumps({"changed_files": check()}, indent=2))


if __name__ == "__main__":
    main()
