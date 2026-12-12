"""Audit published evidence directly against the linked patent editions."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

EXPORTS = Path(__file__).resolve().parents[2] / "data/hf_export"
BASE = EXPORTS / "patents-qa-4000/release"
RELEASE = EXPORTS / "patents-qa-multilingual-evidence/release"
QA_COLUMNS = [
    "_id",
    "corpus_id",
    "question_language",
    "evidence_all_languages",
    "evidence_alignment_status",
]


def shards(root, config):
    paths = sorted((root / "data" / config).glob("*.parquet"))
    if not paths:
        raise ValueError(f"Missing {config} shards in {root}")
    return paths


def rows(root, config, columns):
    for path in shards(root, config):
        yield from pq.read_table(path, columns=columns).to_pylist()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locations(text, quote):
    starts = []
    start = text.find(quote)
    while start >= 0:
        starts.append(start)
        start = text.find(quote, start + 1)
    return starts


def audit(root, base):
    original = {q["_id"]: q for q in rows(base, "qas", QA_COLUMNS)}
    langs = list(next(iter(original.values()))["evidence_all_languages"])
    root_qrels = {p.name: file_hash(p) for p in shards(root, "source_qrels")}
    check(
        root_qrels == {p.name: file_hash(p) for p in shards(base, "source_qrels")}, "Changed qrels"
    )
    linked = defaultdict(set)
    for r in rows(root, "source_qrels", ["query_id", "corpus_id", "score"]):
        if r["score"] > 0:
            linked[r["query_id"]].add(r["corpus_id"])
    ids = sorted(set.union(*linked.values()))
    pubs = {}
    fields = ["_id", "abstract_languages", "source_unit_ids", "abstract", "text"]
    for p in shards(root, "corpus"):
        for d in pq.read_table(p, columns=fields, filters=[("_id", "in", ids)]).to_pylist():
            pubs[d["_id"]] = d
    check(set(pubs) == set(ids), "Missing linked publication")

    new_per_lang, missing_per_lang, available_dist, evidence_dist = (Counter() for _ in range(4))
    missing_status, n_missing = Counter(), 0
    seen = set()
    for q in rows(root, "qas", QA_COLUMNS + [f"evidence_{l}" for l in langs]):
        qid = q["_id"]
        check(qid in original and qid not in seen, f"Question membership mismatch for {qid}")
        seen.add(qid)
        earlier = original[qid]["evidence_all_languages"]
        available = {l for p in linked[qid] for l in pubs[p]["abstract_languages"]}
        with_evidence = {l for l, ss in q["evidence_all_languages"].items() if ss}
        check(with_evidence <= available, f"Unexpected language on {qid}")
        available_dist[len(available)] += 1
        evidence_dist[len(with_evidence)] += 1
        missing = available - with_evidence
        n_missing += bool(missing)
        missing_per_lang.update(missing)
        for l in missing:
            states = q["evidence_alignment_status"][l] or []
            missing_status[",".join(sorted({s["status"] for s in states})) or "unrecorded"] += 1
        for l, snippets in q["evidence_all_languages"].items():
            snippets = snippets or []
            old = earlier[l] or []
            check(snippets[: len(old)] == old, f"Original snippets were changed for {qid}/{l}")
            check(
                [s["text"] for s in snippets] == (q["evidence_" + l] or []),
                f"Column mismatch for {qid}/{l}",
            )
            for s in snippets[len(old) :]:
                pub = s["corpus_id"]
                check(pub in linked[qid], f"Unrelated evidence publication on {qid}/{l}")
                record = pubs[pub]
                quote = s["text"]
                check(
                    s["source_unit_id"] == record["source_unit_ids"][l] and s["language"] == l,
                    f"Wrong edition on {qid}/{l}",
                )
                check(
                    quote and quote.strip() and quote in (record["abstract"][l] or ""),
                    f"Nonverbatim abstract quotation on {qid}/{l}",
                )
                starts = locations(record["text"][l], quote)
                check(
                    starts and starts == s["occurrence_starts"],
                    f"Invalid occurrence list on {qid}/{l}",
                )
                offsets = (starts[0], starts[0] + len(quote)) if len(starts) == 1 else (None, None)
                check((s["start"], s["end"]) == offsets, f"Invalid offsets on {qid}/{l}")
                new_per_lang[l] += 1
    check(
        seen == set(original) == set(linked),
        "Questions, source qrels and before/after IDs must agree",
    )
    return {
        "questions": len(seen),
        "qrel_shards_unchanged": len(root_qrels),
        "available_language_counts": dict(sorted(available_dist.items())),
        "evidence_language_counts": dict(sorted(evidence_dist.items())),
        "new_verbatim_snippets_by_language": dict(sorted(new_per_lang.items())),
        "new_verbatim_snippets": new_per_lang.total(),
        "incomplete_questions": n_missing,
        "missing_question_languages": missing_per_lang.total(),
        "missing_by_language": dict(sorted(missing_per_lang.items())),
        "missing_by_alignment_status": dict(sorted(missing_status.items())),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--baseline", type=Path, default=BASE)
    parser.add_argument("--require-full-coverage", action="store_true")
    args = parser.parse_args()
    report = audit(args.release, args.baseline)
    print(json.dumps(report, indent=2))
    if args.require_full_coverage and report["missing_question_languages"]:
        raise SystemExit(1)
