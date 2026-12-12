"""Align verified legal candidates against the original multilingual source editions."""

from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from clir_bench.alignment import terra
from clir_bench.alignment.runner import digest, validate_response
from clir_bench.core.llm import openrouter_client
from clir_bench.publishing.evidence import align_spans, saved_spans
from clir_bench.publishing.sources import SourceIndex, load_eurlex, load_un

from .qac_batch_content import passing


def _load_sources(index, run, profile, wanted, languages):
    if run.source == "un":
        load_un(
            index,
            {
                "documents": run.context.workspace.data("un_blocks") / "docs_en.jsonl",
                "text_prefix": run.context.workspace.data("un_parallel") / "UNv1.0.6way",
                "languages": languages,
            },
            Path("."),
            wanted,
        )
    else:
        identity = json.loads(profile)
        manifest = identity["manifest_path"]
        if manifest not in run.profiles():
            raise ValueError(f"Unknown generation profile {manifest}")
        load_eurlex(
            index, {"dataset_manifest": manifest, "languages": languages}, Path("."), wanted
        )
        first = next(index.rows(), None)
        if first is None:
            raise ValueError(f"No supporting EUR-Lex sources found in {manifest}")
        if json.loads(first["metadata_json"])["dataset_identity"] != identity:
            raise ValueError("Evidence editions differ from the generating EUR-Lex profile")


def _lookup(client, task, directory, languages, model):
    request = terra.build_request(task, languages=languages)
    # A paused question may already have individual translations from Terra.
    for previous_model in (terra.MODEL, f"openai/{terra.MODEL}"):
        if model == previous_model:
            continue
        request["model"] = previous_model
        previous = directory / f"{digest(request)}.json"
        if previous.exists():
            saved = json.loads(previous.read_text())
            saved.setdefault("provider", "openai" if previous_model == terra.MODEL else "openrouter")
            return saved
    request["model"] = model
    request_hash = digest(request)
    checkpoint = directory / f"{request_hash}.json"
    if checkpoint.exists():
        return json.loads(checkpoint.read_text())
    for _ in range(terra.MAX_ATTEMPTS):
        response = client.responses.create(**request).model_dump(mode="json")
        results, issues = validate_response(task, response, expected_model=model.removeprefix("openai/"))
        if not issues or all(r["status"] == "language_mismatch" for r in results):
            result = results[0]
            break
    else:
        # The validator prefixes quote-level issues with the anchor ID. A rejected
        # quote cannot contribute evidence, but other questions can still proceed.
        result = results[0]
        if not all(issue.startswith(f"{result['anchor_id']}: ") for issue in issues):
            raise RuntimeError(f"Invalid alignment response for {task['target_unit_id']}: {issues}")
        result.update(status="invalid", text="", exact_match=False, reason="; ".join(issues))
    result.update(provider="openrouter", model=request["model"], api_model=response["model"],
                  request_hash=request_hash)
    terra.atomic_json(checkpoint, result)
    return result


def _align_question(index, source, row, languages, lookup):
    evidence = defaultdict(list)
    statuses = []
    available = set()
    for span in align_spans(source, row, index):
        src = span["language"]
        doc_id = span.get("doc_id") if source == "un" else span["source_id"]
        editions = {
            d["language"]: d for d in index.translations(source, doc_id) if d["text"].strip()
        }
        available.update(editions)
        original = editions[src]
        evidence[src].append(
            {
                "text": span["text"],
                "source_unit_id": original["_id"],
                "start": span["document_start"],
                "end": span["document_end"],
                "origin": "source_exact",
            }
        )
        for language, target in editions.items():
            if language == src:
                continue
            task = {
                "source_language": src,
                "source_unit_id": original["_id"],
                "source_text": original["text"],
                "target_language": language,
                "target_unit_id": target["_id"],
                "target_text": target["text"],
                "anchors": [
                    {
                        "anchor_id": span["source_id"],
                        "text": span["text"],
                        "qa_links": [{"qa_id": row["candidate_id"], "question": row["question"]}],
                    }
                ],
            }
            result = lookup(task, languages)
            statuses.append(
                dict(
                    result,
                    source_unit_id=original["_id"],
                    target_unit_id=target["_id"],
                    target_language=language,
                )
            )
            if result["status"] == "matched":
                quote = result["text"]
                start = target["text"].index(quote)
                evidence[language].append(
                    {
                        "text": quote,
                        "source_unit_id": target["_id"],
                        "start": start,
                        "end": start + len(quote),
                        "origin": "cross_language_alignment",
                        "request_hash": result["request_hash"],
                    }
                )
    return {
        "evidence_all_languages": dict(evidence),
        "evidence_alignment_status": statuses,
        "available_evidence_languages": sorted(available),
        "evidence_coverage_complete": bool(available) and available == evidence.keys(),
    }


def align_winners(run):
    """Checkpoint each question and each paid lookup, including genuine nonmatches."""
    groups = defaultdict(list)
    for key, rows in run.db.execute("""
        SELECT key,rows FROM targets WHERE state='graded'
        AND key NOT IN (SELECT target FROM legal_alignment) ORDER BY key
    """):
        candidates = (r for r in json.loads(rows) if passing(r, run.source))
        best = max(candidates, key=lambda r: float(r["total_score"]), default=None)
        if best is not None:
            # Raw rows can contain large prompts and document bodies. Keep only alignment inputs.
            fields = (
                "candidate_id",
                "question",
                "evidence_contract",
                "evidence_spans",
                "target_id",
                "block_id",
                "doc_id",
                "document_id",
                "line_start",
                "line_end",
            )
            groups[best.get("eurlex_dataset_identity")].append(
                (key, {k: best[k] for k in fields if k in best})
            )

    if not groups:
        return
    languages = frozenset(run.context.domain.source(run.source).languages)
    model = run.config.get("alignment_model", f"openai/{terra.MODEL}")
    client = openrouter_client().with_options(timeout=300, max_retries=2)
    checkpoints = run.directory / "evidence_alignment"
    for profile, questions in groups.items():
        wanted = {
            s["doc_id"] if run.source == "un" else s["source_id"]
            for _, row in questions
            for s in saved_spans(row)
        }
        with TemporaryDirectory(dir=run.directory) as tmp:
            path = Path(tmp) / "sources.sqlite"
            with closing(SourceIndex(path)) as index:
                _load_sources(index, run, profile, wanted, sorted(languages))
                index.connection.commit()

            def process(item, source_path=path):
                key, row = item
                # Each worker reads the same immutable source inventory on its own connection.
                with closing(SourceIndex(source_path, read_only=True)) as reader:
                    result = _align_question(
                        reader,
                        run.source,
                        row,
                        languages,
                        lambda t, langs: _lookup(client, t, checkpoints, langs, model),
                    )
                return key, row["candidate_id"], json.dumps(result, ensure_ascii=False)

            with ThreadPoolExecutor(max_workers=run.config["workers"]) as pool:
                # Bound already-submitted paid work if one lookup fails.
                width = run.config["workers"]
                for start in range(0, len(questions), width):
                    for result in pool.map(process, questions[start : start + width]):
                        with run.db:
                            run.db.execute("INSERT INTO legal_alignment VALUES (?,?,?)", result)
