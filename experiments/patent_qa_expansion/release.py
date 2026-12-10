"""Assemble and verify the 4,000-question release from real accepted generation records."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import sqlite3
import tempfile
import unicodedata
import zlib
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from clir_bench.core.grading import FAITHFULNESS_KEYS
from clir_bench.core.llm import parse_json_response
from clir_bench.domains.chemistry.qac.candidates import parse_candidates
from clir_bench.domains.chemistry.vocabulary import GENERATION_CLASSIFICATION_PREFIXES

WORK = Path(__file__).resolve().parents[2] / "data/hf_export/patents-qa-4000/work"
BASE = WORK.parents[1] / "patents-language-cap-250k-20261209" / "release"
RELEASE = WORK.parent / "release"
PARENT = "2e0c54c1d1730fc0a5eb3c5cd2333c3dc4dcb285"
REPO = "MehdiAstaraki/google-patents-generated-qa-verified-20261118"
LANGS = ("de", "en", "es", "fr", "ja", "ru", "zh")
TARGETS = tuple(p for p in GENERATION_CLASSIFICATION_PREFIXES if p.startswith("C"))
CONTRACT = "verified_exact_translation_answer_evidence_v1"
ADD = "train-balanced-4000.parquet"
PROV = "qa_pair_provenance"
NAMED = {"original": 1547, "added": 2453, "final": 4000}
SRC = WORK.parents[3] / "data/chemistry/ai4chem_abstract_pairs/accepted_pairs.csv"


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(
        json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fileinfo(path):
    with path.open("rb") as f:
        return {
            "bytes": path.stat().st_size,
            "sha256": hashlib.file_digest(f, "sha256").hexdigest(),
        }


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def shards(root, config):
    return sorted((root / "data" / config).glob("*.parquet"))


def rows(root, config, cols=None):
    for p in shards(root, config):
        for b in pq.ParquetFile(p).iter_batches(batch_size=1024, columns=cols):
            yield from b.to_pylist()


def source_tier(codes):
    values = ["".join(c.upper().split()) for c in (codes or []) if c and c.strip()]
    if any(c.startswith(TARGETS) for c in values):
        return 0
    if any(c.startswith("C") for c in values):
        return 1
    return 2 if values else 3


def question_index(root):
    ql = {}
    texts = set()
    for q in rows(root, "qas", ["_id", "question_language", "question"]):
        qid = q["_id"]
        key = (q["question_language"], norm(q["question"]))
        require(qid not in ql and key not in texts, "Duplicate question ID or question text")
        ql[qid] = q["question_language"]
        texts.add(key)
    return ql, texts


def coverage(root):
    directions = set()
    langs, texts = question_index(root)
    for row in rows(root, "source_qrels", ["query_id", "languages", "score"]):
        require(row["query_id"] in langs and row["score"] == 1, "Invalid source relation")
        src = langs[row["query_id"]]
        directions.update((row["query_id"], src, lang) for lang in row["languages"] if lang != src)
    require(
        len({q for q, _, _ in directions}) == len(langs), "Question missing cross-language judgment"
    )
    return Counter((a, b) for _, a, b in directions), langs, texts


def get_editions(candidates):
    selected = {r[s + "_id"] for r in candidates for s in ("source", "target")}
    selected = sorted(selected)
    pubs = {}
    cols = ["_id", "abstract", "text", "source_unit_ids", "ipc_codes", "publication_date"]
    for path in shards(BASE, "corpus"):
        table = pq.read_table(path, columns=cols, filters=[("_id", "in", selected)])
        for r in table.to_pylist():
            require(r["_id"] not in pubs, "Duplicate publication in corpus")
            pubs[r["_id"]] = r
    require(len(pubs) == len(selected), "Unknown publication in accepted generation results")
    return pubs


def occurrences(text, quote):
    require(isinstance(quote, str) and quote.strip(), "Missing evidence quotation")
    positions = []
    start = text.find(quote)
    while start >= 0:
        positions.append(start)
        start = text.find(quote, start + 1)
    require(positions, "Evidence quotation missing from linked retrieval text")
    return positions


def validate_judged_pairs(candidates, pubs):
    family, within = {}, {}
    for r in candidates:
        kind = r["exact_kind"]
        if kind == "family_exact":
            family[r["pair_id"]] = None
        elif kind == "within_exact":
            within[r["pair_id"]] = None
        else:
            require(kind in ("unjudged", "within_unjudged"), f"Unknown pair origin: {kind}")
        require(r["source_language"] != r["target_language"], "Same-language pair")
        require(
            (kind == "family_exact") == (r["source_id"] != r["target_id"]),
            "Unexpected pair endpoints",
        )

    if family:
        for p in shards(BASE, "family_pairs"):
            cols = [
                "example_id",
                "source_doc_id",
                "target_doc_id",
                "source_language",
                "target_language",
                "corpus_pair_status",
                "source_text_matches",
                "target_text_matches",
            ]
            t = pq.read_table(p, columns=cols, filters=[("example_id", "in", list(family))])
            for edge in t.to_pylist():
                require(
                    edge["corpus_pair_status"] == "exact"
                    and edge["source_text_matches"]
                    and edge["target_text_matches"],
                    "Family-pair texts lack exact confirmation",
                )
                family[edge["example_id"]] = {
                    (edge[side + "_doc_id"], edge[side + "_language"])
                    for side in ("source", "target")
                }
    if within:
        with SRC.open(encoding="utf-8", newline="") as f:
            for edge in csv.DictReader(f):
                if edge["example_id"] not in within:
                    continue
                require(
                    edge["pair_ok"].lower() in ("true", "1") and edge["judge_verdict"] == "exact",
                    "Historical within-publication pair lacks exact judgment",
                )
                within[edge["example_id"]] = (
                    edge["doc_id"],
                    edge["judge_model"],
                    {
                        edge[s + "_language"]: digest(edge[s + "_text"])
                        for s in ("source", "target")
                    },
                )

    for r in candidates:
        qid = r["question_id"]
        require(
            r["status"] == "accepted" and r["grading_status"] == "completed", f"Unverified QA {qid}"
        )
        pair = r["pair_judgment"]
        require(
            pair["judge_verdict"] == "exact" and pair["judge_model"],
            f"Missing exact-pair judgment {qid}",
        )
        hashes, edition_ids = {}, set()
        for side in ("source", "target"):
            pubid, lang = r[side + "_id"], r[side + "_language"]
            doc = pubs[pubid]
            require(
                lang in LANGS and doc["source_unit_ids"][lang], f"Missing language edition {qid}"
            )
            abstract = doc["abstract"][lang]
            require(
                abstract and doc["text"][lang] and r[side + "_abstract"] == abstract,
                f"Judged or generated abstract deviates from pinned corpus: {qid}",
            )
            hashes[lang] = digest(abstract)
            edition_ids.add((pubid, lang))
            require(pair[side + "_sha256"] == hashes[lang], f"Incorrect exact-pair text hash {qid}")
            require(
                r[side + "_quote"] in abstract and r[side + "_quote"].strip(),
                f"QA evidence missing from original abstract: {qid}",
            )
        if r["exact_kind"] == "family_exact":
            require(family[r["pair_id"]] == edition_ids, f"Incorrect family-pair join {qid}")
        elif r["exact_kind"] == "within_exact":
            require(
                within[r["pair_id"]] == (r["source_id"], pair["judge_model"], hashes),
                f"Incorrect within-publication pair join {qid}",
            )
        else:
            require(r["source_id"] == r["target_id"] and pair["judge_model"], "Unverified new pair")
        require(
            source_tier(pubs[r["source_id"]]["ipc_codes"]) == r["ipc_tier"],
            f"IPC tier must be derived from source publication: {qid}",
        )
        require(r["ipc_tier"] in (0, 1, 2), "Source lacks recorded IPC")
        for k in (
            "question",
            "answer",
            "mode",
            "generator_model_id",
            "faithfulness_verifier_model",
            "quality_verifier_model",
            "alignment_model_id",
        ):
            require(isinstance(r[k], str) and r[k].strip(), f"Missing {k} on {qid}")
        f, q, total = (r[k] for k in ("faith_overall", "qual_overall", "total_score"))
        require(
            all(isinstance(x, (float, int)) and math.isfinite(x) for x in (f, q, total))
            and 0 <= f <= 15
            and 0 <= q <= 25
            and abs(f + q - total) < 1e-6,
            f"Invalid grades {qid}",
        )


def audit_receipts(records):
    """Reconcile released observations against the journaled real provider responses."""
    checks = {
        "generator_request_hash": ("generation", "generator_model_id"),
        "faithfulness_request_hash": ("faithfulness", "faithfulness_verifier_model"),
        "quality_request_hash": ("quality", "quality_verifier_model"),
        "alignment_request_hash": ("target_evidence", "alignment_model_id"),
    }
    dbpath = Path(os.getenv("PATENT_QA_ENGINE_DB", str(WORK / "engine.sqlite")))
    by_id = {r["question_id"]: r for r in records}
    with sqlite3.connect(f"file:{dbpath}?mode=ro", uri=True) as db:
        for r in records:
            refill_audit = r.get("refill") or {}
            if refill_audit.get("phase") == "reused_new_fact":
                row = db.execute(
                    "SELECT stage,request,content FROM calls WHERE request_hash=?",
                    (refill_audit["novelty_request_hash"],),
                ).fetchone()
                require(row and row[0] == "refill_distinct_fact", "Missing distinct-fact review")
                body = json.loads(zlib.decompress(row[1]))
                payload = json.loads(body["messages"][-1]["content"])
                refs = refill_audit["existing_question_ids"]
                require(refs and all(q in by_id for q in refs), "Unknown prior fact")
                require(
                    body["model"] == refill_audit["novelty_model"]
                    and payload["proposed"]["question"] == r["question"]
                    and [v["question"] for v in payload["previous"]]
                    == [by_id[q]["question"] for q in refs]
                    and parse_json_response(row[2]) == {"distinct_from_all": True},
                    "Reused publication requires a verified distinct fact",
                )
            for key, (stage, model_key) in checks.items():
                row = db.execute(
                    "SELECT stage,request,content FROM calls WHERE request_hash=?", (r[key],)
                ).fetchone()
                require(
                    row is not None and row[0] == stage,
                    f"Missing real {stage} receipt for {r['question_id']}",
                )
                body = json.loads(zlib.decompress(row[1]))
                require(
                    body["model"] == r[model_key], f"Reported {stage} model differs from request"
                )
                result = parse_json_response(row[2])
                if stage == "generation":
                    candidates = parse_candidates(result, r["mode"])
                    require(
                        any(
                            c["question"] == r["question"]
                            and c["answer"] == r["answer"]
                            and c["evidence"] == r["source_quote"]
                            and c["evidence_language"] == r["source_language"]
                            for c in candidates
                        ),
                        "Reported question differs from provider response",
                    )
                elif stage in ("faithfulness", "quality"):
                    # The faithfulness prompt embeds plain text. The quality prompt may
                    # wrap the candidate or passage in JSON, which escapes internal quotes.
                    prompt = body["messages"][-1]["content"]
                    for field in ("question", "answer", "source_abstract"):
                        value = r[field]
                        require(
                            value in prompt
                            or json.dumps(value, ensure_ascii=False)[1:-1] in prompt,
                            f"Wrong {field} in {stage} verification request",
                        )
                    if stage == "faithfulness":
                        scores = [result[0][key] for key in FAITHFULNESS_KEYS]
                        expected = r["faith_overall"]
                    else:
                        (grade,) = result["candidates"]
                        require(grade["candidate_id"] == r["question_id"], "Incorrect graded QA ID")
                        scores = grade["scores"].values()
                        expected = r["qual_overall"]
                    require(
                        sum(scores) == expected, f"Published {stage} score differs from its grades"
                    )
                elif stage == "target_evidence":
                    payload = json.loads(body["messages"][-1]["content"])
                    require(
                        payload["question"] == r["question"]
                        and payload["answer"] == r["answer"]
                        and payload["source_quote"] == r["source_quote"],
                        "Incorrect question in alignment request",
                    )
                    for side in ("source", "target"):
                        require(
                            payload[side]
                            == {
                                "language": r[side + "_language"],
                                "abstract": r[side + "_abstract"],
                            },
                            "Alignment request has incorrect corpus endpoint",
                        )
                    flags = (
                        "source_language_matches",
                        "target_language_matches",
                        "question_answer_language_matches",
                        "safe",
                        "fully_supported",
                    )
                    require(
                        isinstance(result, dict)
                        and all(result.get(f) is True for f in flags)
                        and result.get("target_quote") == r["target_quote"],
                        "Target answer verification failed",
                    )
            if r["exact_kind"] in ("unjudged", "within_unjudged"):
                judgment = r["pair_judgment"]
                row = db.execute(
                    "SELECT stage,request,content FROM calls WHERE request_hash=?",
                    (judgment["request_hash"],),
                ).fetchone()
                require(
                    row is not None and row[0] == "pair_judgment",
                    "Missing full-abstract exact verdict",
                )
                actual = json.loads(row[2])
                state = json.loads(zlib.decompress(row[1]))["state"]
                require(
                    actual["judge_verdict"] == "exact"
                    and actual["judge_model"] == judgment["judge_model"],
                    "Full-abstract judge did not return exact",
                )
                endpoints = {
                    state[s + "_language"]: state[s + "_text"] for s in ("source", "target")
                }
                require(
                    endpoints
                    == {r[s + "_language"]: r[s + "_abstract"] for s in ("source", "target")},
                    "New exact verdict refers to different abstract texts",
                )


def audit(records):
    require(records, "No accepted questions to validate")
    pubs = get_editions(records)
    validate_judged_pairs(records, pubs)
    audit_receipts(records)
    schemas = {c: pq.read_schema(shards(BASE, c)[0]) for c in ("qas", "evidence", "source_qrels")}
    for r in records:
        q, e, rel, prov = make_rows(r, pubs)
        for c, items in (("qas", [q]), ("evidence", [e]), ("source_qrels", rel), (PROV, [prov])):
            t = pa.Table.from_pylist(items, schema=schemas.get(c))
            require(t.to_pylist() == items, f"Schema roundtrip lost information: {c}")
    return pubs


def make_rows(r, pubs):
    qid, qlang, tlang = r["question_id"], r["source_language"], r["target_language"]
    anchor = "a_" + digest(qid)
    task = "t_" + digest(qid + "|" + r["pair_id"] + "|" + tlang)
    evidence_lang = {lang: [] for lang in LANGS}
    statuses = {lang: [] for lang in LANGS}
    units = {}
    source_start = generation_start = None
    for side in ("source", "target"):
        original = side == "source"
        lang = r[side + "_language"]
        doc = pubs[r[side + "_id"]]
        unit = doc["source_unit_ids"][lang]
        units[side] = unit
        quote, abstract, text = r[side + "_quote"], doc["abstract"][lang], doc["text"][lang]
        starts = occurrences(text, quote)
        if original:
            generation_start = abstract.index(quote)
            abstract_prefix = text.find(abstract)
            require(abstract_prefix >= 0, f"Source retrieval text missing full abstract {qid}")
            source_start = abstract_prefix + generation_start
            require(source_start in starts, f"Incorrect source evidence offset {qid}")
        start = source_start if original else starts[0] if len(starts) == 1 else None
        common = {
            "source_unit_id": unit,
            "anchor_id": anchor,
            "alignment_id": ("source:" + anchor) if original else (task + ":" + anchor),
            "validation_status": "source_exact" if original else "model_verified",
            "task_id": None if original else task,
            "request_hash": None if original else r.get("alignment_request_hash"),
            "model": None if original else r["alignment_model_id"],
            "api_model": None
            if original
            else r.get("alignment_api_model", r["alignment_model_id"]),
            "provider": None if original else r.get("alignment_provider"),
            "config": "corpus",
            "corpus_id": doc["_id"],
        }
        tag = "source_exact" if original else "matched"
        evidence_lang[lang] = [
            dict(
                common,
                language=lang,
                text=quote,
                origin="evidence_spans" if original else "cross_language_alignment",
                match_status="exact",
                alignment_status=tag,
                is_original=original,
                start=start,
                end=None if start is None else start + len(quote),
                occurrence_starts=None if original else starts,
            )
        ]
        statuses[lang] = [dict(common, status=tag, exact_match=True, reason=None)]
    pubid, targetid, quote = r["source_id"], r["target_id"], r["source_quote"]
    qa = dict(
        _id=qid,
        candidate_id=qid,
        question=r["question"],
        answer=r["answer"],
        question_language=qlang,
        context_language=qlang,
        mode=r["mode"],
        generator_model_id=r["generator_model_id"],
        grading_status="completed",
        faithfulness_verifier_model=r["faithfulness_verifier_model"],
        quality_verifier_model=r["quality_verifier_model"],
        evidence=quote,
        evidence_language=qlang,
        source_unit_id=units["source"],
        support_source_unit_id=units["source"],
        generation_target_id=pubid,
        support_match_status="exact",
        corpus_id=pubid,
        parent_document_id=pubid,
        source_date=pubs[pubid]["publication_date"],
        is_best=True,
        total_score=r["total_score"],
        faith_overall=r["faith_overall"],
        qual_overall=r["qual_overall"],
        support_start=source_start,
        support_end=source_start + len(quote),
        evidence_all_languages=evidence_lang,
        evidence_alignment_status=statuses,
        evidence_alignment_contract=CONTRACT,
        evidence_alignment_eligibility="eligible",
        **{"evidence_" + l: [s["text"] for s in evidence_lang[l]] for l in LANGS},
    )
    evidence = {
        "query_id": qid,
        "source_unit_id": units["source"],
        "language": qlang,
        "text": quote,
        "origin": "evidence_spans",
        "match_status": "exact",
        "source_ref": "abstract",
        "generation_source_id": units["source"],
        "start": source_start,
        "end": source_start + len(quote),
        "span_index": 0,
        "generation_start": generation_start,
        "generation_end": generation_start + len(quote),
        "corpus_id": pubid,
        "config": "corpus",
    }
    qrels = []
    for docid in sorted({pubid, targetid}):
        langs = sorted(l for i, l in [(pubid, qlang), (targetid, tlang)] if i == docid)
        relation = (
            "generation_target_and_exact_translation"
            if pubid == targetid
            else "generation_target"
            if docid == pubid
            else "exact_translation"
        )
        qrels.append(
            {
                "query_id": qid,
                "corpus_id": docid,
                "config": "corpus",
                "score": 1,
                "relation": relation,
                "languages": langs,
                "source_unit_ids": [pubs[docid]["source_unit_ids"][l] for l in langs],
            }
        )
    judge = r["pair_judgment"]
    provenance = {
        "query_id": qid,
        "pair_id": r["pair_id"],
        "pair_origin": (
            "within_newly_judged_exact"
            if r["exact_kind"] in ("unjudged", "within_unjudged")
            else r["exact_kind"]
        ),
        "source_publication_id": pubid,
        "target_publication_id": targetid,
        "source_unit_id": units["source"],
        "target_unit_id": units["target"],
        "source_language": qlang,
        "target_language": tlang,
        "source_ipc_codes": pubs[pubid]["ipc_codes"],
        "target_ipc_codes": pubs[targetid]["ipc_codes"],
        "source_ipc_tier": ["targeted_C", "other_C", "other_recorded"][r["ipc_tier"]],
        "pair_judge_model": judge["judge_model"],
        "pair_verdict": judge["judge_verdict"],
        "source_abstract_sha256": judge["source_sha256"],
        "target_abstract_sha256": judge["target_sha256"],
        "pair_judgment_json": json.dumps(judge, sort_keys=True, ensure_ascii=False),
        "answer_verifier": r["alignment_model_id"],
        "source_reuse_review_json": json.dumps(r.get("refill"), sort_keys=True),
        **{
            k: r[k]
            for k in (
                "generator_request_hash",
                "faithfulness_request_hash",
                "quality_request_hash",
                "alignment_request_hash",
            )
        },
        "corpus_revision": PARENT,
    }
    return qa, evidence, qrels, provenance


def build_coverage(old, directions, quotas):
    pair_rows = []
    for a, b in itertools.combinations(LANGS, 2):
        before = old[a, b] + old[b, a]
        after = directions[a, b] + directions[b, a]
        pair_rows.append(
            {
                "language_a": a,
                "language_b": b,
                "before": before,
                "added": after - before,
                "after": after,
            }
        )
    require(
        Counter(r["after"] for r in pair_rows) == {195: 16, 196: 4, 197: 1},
        "Unbalanced final pairs",
    )
    direction_rows = []
    for a, b in itertools.permutations(LANGS, 2):
        before, after = old[a, b], directions[a, b]
        require(
            after > 0 and quotas[a, b] == (before, after - before), f"Incorrect quota {a} → {b}"
        )
        direction_rows.append(
            {
                "question_language": a,
                "retrieval_language": b,
                "before": before,
                "added": after - before,
                "after": after,
            }
        )
    require(
        sum(directions.values()) == 4101 and sum(old.values()) == 1648, "Incorrect coverage totals"
    )
    return pair_rows, direction_rows


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def update_card(path, expansion):
    text = (BASE / "README.md").read_text()
    front, body = text.split("---\n", 2)[1:]
    front += (
        f"- config_name: {PROV}\n  data_files:\n  - split: train\n    path: data/{PROV}/*.parquet\n"
    )
    require("**1,547 verified questions**" in body, "Unexpected parent card")
    body = body.replace("**1,547 verified questions**", "**4,000 verified questions**", 1)
    rows = "\n".join(
        f"| {r['language_a']}–{r['language_b']} | {r['before']:,} | {r['added']:,} | {r['after']:,} |"
        for r in expansion["pair_coverage"]
    )
    tiers = expansion["source_ipc_tiers"]
    section = f"""## Balanced language-pair questions

The release adds 2,453 questions to the original 1,547. Each new question is generated from one language's patent abstract. An independently verified passage in a second language supports the same answer. An exact translation can be another abstract edition of the same publication or an exact patent-family counterpart. The source and target publication IDs, edition IDs, byte-level abstract hashes, IPC codes, full-abstract verdict and judge are recorded in `qa_pair_provenance` for each addition.

Each new question contributes one designated cross-language retrieval target. The 101 original questions with two target languages contribute to both pairs. The 4,000 distinct questions therefore provide 4,101 directed question–language links across all 21 pairs and all 42 directions.

| Language pair | Original links | Added | Final links |
| --- | ---: | ---: | ---: |
{rows}

The [directional counts](exports/qa_direction_coverage.csv) count the question language first and retrieval language second. The [pair totals](exports/qa_pair_coverage.csv) combine both directions. Among the 2,453 new questions, {tiers.get("targeted_C", 0):,} use a source publication with one of the 17 targeted IPC C prefixes, {tiers.get("other_C", 0):,} use another section C code, and {tiers.get("other_recorded", 0):,} use another recorded IPC code.

For each addition, `qas.corpus_id` identifies the generator's source publication. Retrieve the `source_qrels` row for the desired target language and use its `corpus_id` and `source_unit_ids` to find the target's own corpus record. Gold target quotations and their offsets refer to that target publication. The new alignment contract, `{CONTRACT}`, covers the source and designated translation. The model-verified target passage supports the same answer and occurs verbatim in the stored abstract. The original 1,547 questions retain their previous alignment contract.

"""
    body = body.replace("## Multilingual evidence\n", section + "## Multilingual evidence\n", 1)
    body = body.replace(
        "The `qas` configuration includes the original gold passages and the results of 1,648 cross-language passage lookups for its 1,547 questions. Each question",
        "For the original 1,547 questions, the `qas` configuration includes the original gold passages and the results of 1,648 cross-language passage lookups. Each of those questions",
    )
    body = body.replace(
        "A generated `matched` span passed exact quotation validation and is marked `pending_review`",
        "In the original release, a generated `matched` span passed exact quotation validation and is marked `pending_review`",
    )
    body = body.replace(
        "the QA target edition and its directly accepted BASF translation\n  partners.",
        "the generation edition and its accepted retrieval targets. Each row refers to one publication.",
    )
    path.write_text("---\n" + front + "---\n" + body, encoding="utf-8")


def build(stage, accepted):
    old_manifest = read_json(BASE / "manifest.json")
    old_report = read_json(BASE / "report.json")
    require(
        old_report["configs"]["qas"] == 1547 and len(accepted) == 2453,
        "Require exactly 2,453 additions",
    )
    old, ids, texts = coverage(BASE)
    accepted.sort(key=lambda r: r["question_id"])
    require(
        all(r["question_id"] not in ids for r in accepted)
        and len({r["question_id"] for r in accepted}) == len(accepted),
        "Duplicate new question IDs",
    )
    new_q = {(r["source_language"], norm(r["question"])) for r in accepted}
    require(len(new_q) == len(accepted) and not new_q & texts, "Duplicate normalized QA texts")
    pubs = audit(accepted)
    modified = {"exports/qa_evidence_readable.csv", "README.md", "report.json"}
    for name, metadata in old_manifest["files"].items():
        require(fileinfo(BASE / name) == metadata, f"Pinned baseline mismatch: {name}")
        if name not in modified:
            dst = stage / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(BASE / name, dst)
    qa_rows = []
    ev_rows = []
    rel_rows = []
    provenance = []
    for r in accepted:
        qa, evidence, qrels, edge = make_rows(r, pubs)
        qa_rows.append(qa)
        ev_rows.append(evidence)
        rel_rows.extend(qrels)
        provenance.append(edge)

    for cfg, data in (
        ("qas", qa_rows),
        ("evidence", ev_rows),
        ("source_qrels", rel_rows),
        (PROV, provenance),
    ):
        schema = pq.read_schema(shards(BASE, cfg)[0]) if cfg != PROV else None
        path = stage / "data" / cfg / ADD
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(data, schema=schema), path, compression="zstd")
    counts = dict(old_manifest["configs"])
    counts.update(qas=4000, evidence=4000, source_qrels=1547 + len(rel_rows))
    counts[PROV] = 2453
    readable = "exports/qa_evidence_readable.csv"
    shutil.copyfile(BASE / readable, stage / readable)
    with (stage / readable).open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for r in qa_rows:
            w.writerow(
                [r[k] for k in ("_id", "question", "answer", "question_language")]
                + ["\n".join(r["evidence_" + lang]) for lang in LANGS]
            )
    actual, lang_by_id, _ = coverage(stage)
    require(len(lang_by_id) == 4000, "Missing question after materialization")
    with sqlite3.connect(f"file:{WORK / 'candidates.sqlite'}?mode=ro", uri=True) as db:
        quotas = {
            (a, b): (existing, added)
            for a, b, existing, added in db.execute(
                "select source_lang,target_lang,existing,additions from quotas"
            )
        }
    pair_rows, direction_rows = build_coverage(old, actual, quotas)
    for name, records in (
        ("qa_pair_coverage.csv", pair_rows),
        ("qa_direction_coverage.csv", direction_rows),
    ):
        write_csv(stage / "exports" / name, records)

    def grouped(data, key):
        return dict(sorted(Counter(r[key] for r in data).items()))

    expansion = {
        "parent_revision": PARENT,
        "questions": NAMED,
        "source_ipc_tiers": grouped(provenance, "source_ipc_tier"),
        "targeted_ipc_prefixes": list(TARGETS),
        "pair_origins": grouped(provenance, "pair_origin"),
        "pair_judges": grouped(provenance, "pair_judge_model"),
        "generators": grouped(qa_rows, "generator_model_id"),
        "faithfulness_verifiers": grouped(qa_rows, "faithfulness_verifier_model"),
        "quality_verifiers": grouped(qa_rows, "quality_verifier_model"),
        "answer_verifiers": grouped(provenance, "answer_verifier"),
        "alignment_contract": CONTRACT,
        "pair_coverage": pair_rows,
        "directional_coverage": direction_rows,
        "prior_evidence_links": 1648,
        "added_designated_evidence_links": 2453,
        "total_evidence_links": 4101,
    }
    parent = {
        "dataset": REPO,
        "revision": PARENT,
        "manifest_sha256": fileinfo(BASE / "manifest.json")["sha256"],
        "report_url": f"https://huggingface.co/datasets/{REPO}/blob/{PARENT}/report.json",
    }
    report = dict(
        old_report,
        configs=counts,
        parent_release=parent,
        qa_expansion=expansion,
        qa_export_sha256=fileinfo(stage / readable)["sha256"],
        verified_qa_languages=dict(Counter(lang_by_id.values())),
    )
    report["evidence_alignment"] = dict(
        old_report["evidence_alignment"], counts_scope="original 1,547 verified questions"
    )
    write_json(stage / "report.json", report)
    update_card(stage / "README.md", expansion)
    files = {
        p.relative_to(stage).as_posix(): fileinfo(p)
        for p in sorted(stage.rglob("*"))
        if p.is_file()
    }
    manifest = dict(
        old_manifest,
        files=files,
        configs=counts,
        parent_release=parent,
        previous_manifest_sha256=parent["manifest_sha256"],
        qa_expansion=expansion,
        evidence_alignment=report["evidence_alignment"],
    )
    write_json(stage / "manifest.json", manifest)


def check(root=RELEASE):
    parent = read_json(BASE / "manifest.json")
    manifest = read_json(root / "manifest.json")
    report = read_json(root / "report.json")
    require(report["configs"] == manifest["configs"], "Manifest counts differ from report")
    require(
        manifest["previous_manifest_sha256"] == fileinfo(BASE / "manifest.json")["sha256"],
        "Incorrect parent checksum",
    )
    require(
        {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        == set(manifest["files"]) | {"manifest.json"},
        "File inventory mismatch",
    )
    for name, entry in manifest["files"].items():
        require(fileinfo(root / name) == entry, f"File checksum mismatch {name}")
        if name in parent["files"] and name not in (
            "README.md",
            "report.json",
            "exports/qa_evidence_readable.csv",
        ):
            require(entry == parent["files"][name], f"Original data changed: {name}")
    require(set(parent["files"]) <= set(manifest["files"]), "Missing parent file")
    specs = yaml.safe_load((root / "README.md").read_text().split("---\n", 2)[1])["configs"]
    require(
        [s["config_name"] for s in specs if s.get("default")] == ["qas"],
        "QA config must remain default",
    )
    counts = {
        s["config_name"]: sum(
            pq.ParquetFile(p).metadata.num_rows for p in root.glob(s["data_files"][0]["path"])
        )
        for s in specs
    }
    require(
        counts == report["configs"] and counts["qas"] == 4000 and counts[PROV] == 2453,
        "Invalid counts",
    )
    counts, langs, _ = coverage(root)
    require(
        len(langs) == 4000 and len(counts) == 42 and sum(counts.values()) == 4101,
        "Incomplete directions",
    )
    old, _, _ = coverage(BASE)
    expansion = report["qa_expansion"]
    quotas = {
        (r["question_language"], r["retrieval_language"]): (r["before"], r["added"])
        for r in expansion["directional_coverage"]
    }
    pairs, directions = build_coverage(old, counts, quotas)
    require(
        (pairs, directions) == (expansion["pair_coverage"], expansion["directional_coverage"]),
        "Invalid report coverage",
    )
    with (root / "exports/qa_evidence_readable.csv").open(encoding="utf-8", newline="") as f:
        require(
            [r["_id"] for r in csv.DictReader(f)] == list(langs),
            "Readable CSV differs from QA order",
        )
    return sorted(
        ["manifest.json"]
        + [name for name, entry in manifest["files"].items() if entry != parent["files"].get(name)]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "check", "audit"])
    parser.add_argument("--accepted", type=Path, default=WORK / "accepted.jsonl")
    args = parser.parse_args()
    if args.command == "audit":
        records = [
            json.loads(l)
            for l in args.accepted.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        audit(records)
        print(
            f"Verified corpus provenance, real provider receipts, source and target evidence and Arrow schema for {len(records)} accepted questions."
        )
        return
    if args.command == "build":
        if RELEASE.exists():
            written = {r["query_id"] for r in rows(RELEASE, PROV, ["query_id"])}
            accepted = {
                json.loads(line)["question_id"]
                for line in args.accepted.read_text().splitlines()
                if line.strip()
            }
            require(written == accepted, "Existing release differs from requested inputs")
        else:
            records = [
                json.loads(line)
                for line in args.accepted.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            with tempfile.TemporaryDirectory(dir=WORK, prefix="stage-qa-") as tmp:
                stage = Path(tmp) / "release"
                stage.mkdir()
                build(stage, records)
                check(stage)
                stage.rename(RELEASE)
    print(json.dumps({"changed_files": check(), "release": str(RELEASE)}, indent=2))


if __name__ == "__main__":
    main()
