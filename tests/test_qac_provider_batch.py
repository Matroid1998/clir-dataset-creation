"""One-shot generation, out-of-order batch replies, and quota refill."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter
from dataclasses import asdict, replace
from datetime import date
from types import SimpleNamespace

import pytest
import requests

from clir_bench.cli import (
    main,
    qac_batch,
    qac_batch_alignment,
    qac_batch_content,
    qac_batch_sources,
)
from clir_bench.cli.qac_batch_eurlex import _official_inventory
from clir_bench.core import batch_api, grading
from clir_bench.domains.legal.qac.evidence import EvidenceSource
from clir_bench.domains.legal.structure import cellar, eurlex_resources
from clir_bench.domains.legal.structure.profile import ProfileArticleIndex
from test_eurlex_resources import baseline, fake_parser, formex_zip
from test_legal_batch_replay_integration import case


def test_recent_act_deficit_does_not_duplicate_older_work(tmp_path, monkeypatch):
    config = {
        "source": "eurlex", "quotas": {"en": 2}, "questions": 2, "recent_since": "2021-01-01",
        "min_recent": 1, "min_recent_share": 0.5, "workers": 1, "model_selection": None,
        "persona_weights": {}, "profiles": [], "no_act_cap": True, "retries": 0,
    }
    context = SimpleNamespace(setting=lambda key: {})
    older = qac_batch_sources.SourceTarget("older", "act1", "2020-01-01", ("en",), None)
    recent = replace(older, key="newer", parent="act2", published="2022-01-01")
    monkeypatch.setattr(qac_batch_sources, "groups", lambda *args: [([older, recent], None)])
    screened = []
    monkeypatch.setattr(qac_batch_sources, "assess",
                        lambda ctx, source, item, *args, **kwargs: screened.append(item.key))
    grade = {
        "target_id": "saved", "document_id": "act0", "source_date": "2020-01-01",
        "question_language": "en", "total_score": 30, "grading_status": "completed",
        "quality_audit_status": "clear", "evidence_spans": [{"text": "evidence"}],
    }
    with qac_batch.run_database(tmp_path) as db:
        db.execute("""INSERT INTO targets(key,parent,language,published,mode,state,rows)
                      VALUES ('saved','act0','en','2020-01-01','lookup','graded',?)""",
                   (json.dumps([grade]),))
        run = qac_batch.Run(db, tmp_path, config, context)
        run.route()
    assert screened == ["newer"]


def ready_legal(source, item, language, mode):
    _, _, _, example, _ = case(source)
    target = replace(item.value, language=language, mode=mode)
    if source == "eurlex":
        body = example.target.texts["en"]
        unit = replace(example.target, eli_id=item.key, celex_id=item.parent,
                       texts={"en": body, language: body})
        ref, kind = target.article_number, "article"
    else:
        body = example.target.texts["en"]
        unit = replace(example.target, block_id=item.key, doc_id=item.parent, line_start=1,
                       texts={"en": body, language: body})
        ref, kind = "target", "block"
    spans = {(ref, lang): EvidenceSource(
        ref, item.key, lang, body, body, kind, item.parent, 1, 1
    ) for lang in unit.texts}
    options = {"target": unit, "references": [], "text": body, "evidence_sources": spans}
    if source == "eurlex":
        options["dropped_references"] = []
    payload = replace(example, **options)
    return asdict(target), qac_batch_content.freeze_payload(source, payload, language), {}


class Provider:
    def __init__(self, source):
        self.source = source
        self.jobs = []
        self.requests = Counter()
        self.failed_grade = False

    def __call__(self, method, path="", body=None):
        if method == "POST":
            parsed = json.loads(body)
            assert parsed["endpoint"] == "/v1/chat/completions"
            self.jobs.append(parsed)
            return {"id": f"batch-{len(self.jobs)}"}
        number = int(path.split("-")[-1])
        request_data = self.jobs[number - 1]
        results = []
        for request in reversed(request_data["requests"]):
            key = request["custom_id"]
            stage = key.split("-", 1)[0]
            self.requests[key] += 1
            system, user = [message["content"] for message in request["body"]["messages"]]
            if stage == "generation":
                result = self.generation(system, user, key)
            elif stage == "faithfulness":
                result = self.faithfulness(user)
            elif not self.failed_grade:
                self.failed_grade = True
                result = {"malformed": True}
            else:
                result = self.quality(system, user)
            results.append({
                "custom_id": key, "error": None, "response": {
                    "status_code": 200, "body": {
                        "choices": [{"message": {"content": json.dumps(result)}}],
                        "usage": {"prompt_tokens": 42, "completion_tokens": 18, "cost": 0.01},
                    },
                },
            })
        return {"id": path[1:], "status": "completed", "results": results}

    def generation(self, system, user, key):
        snippets = json.loads(user.split("Verbatim evidence excerpts:\n", 1)[1])
        excerpt = snippets[0]
        if self.source == "eurlex":
            assert "exactly 3 distinct" in system
            size = 2 if sum(name.startswith("generation-") for name in self.requests) == 1 else 3
        else:
            size = 1
        rows = []
        for index in range(size):
            row = {
                "question": f"Which entity performs duty {index}?",
                "answer": excerpt["text"].split()[0], "answer_is_translation": False,
                "anchor": "entity",
            }
            if self.source == "gp":
                row.update(evidence=excerpt["text"], evidence_language=excerpt["language"],
                           question_type="reported_outcome")
            else:
                ref = excerpt["source_ref"]
                row["evidence_spans"] = [
                    {"source_ref": ref, "language": excerpt["language"], "text": row["answer"]}
                ]
                if self.source == "eurlex":
                    row["articles_involved"] = [ref]
            rows.append(row)
        return rows

    def faithfulness(self, user):
        if self.source == "gp":
            assert json.loads(user)["candidates"][0]["evidence"]
            count = 1
        else:
            assert "evidence_spans" in user
            count = 3 if self.source == "eurlex" else 1
        return [{"index": i, "grounding": 4, "precision": 4, "numerical_fidelity": 4,
                 "reason": "The evidence supports the answer."} for i in range(count)]

    def quality(self, system, user):
        candidates = json.loads(user)["candidates"]
        keys = grading.rubric_keys(system)
        return {
            "candidates": [{
                "index": index, "candidate_id": candidate["candidate_id"],
                "scores": dict.fromkeys(keys, 4 if index == 1 else 3),
                "score_notes": dict.fromkeys(keys, "Supported by the supplied source."),
                "checks": dict.fromkeys(("mode", "support", "metadata"), "pass"), "problems": [],
            } for index, candidate in enumerate(candidates)],
            "batch_diversity": "pass" if len(candidates) > 1 else "not_applicable",
        }


@pytest.mark.parametrize("source,questions", [("eurlex", 6), ("un", 6), ("gp", 7)])
def test_batch_cli_uses_existing_parsers_and_finishes_quotas(
    tmp_path, monkeypatch, source, questions, classification_release,
):
    monkeypatch.setenv("CLIR_PROMPT_SOURCE", "local")
    monkeypatch.delenv("CLIR_PROMPT_MANIFEST", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-batch-key")
    run_dir = tmp_path / source
    alignment_calls = []
    provider = Provider(source)
    monkeypatch.setattr(batch_api, "openrouter", provider)
    if source != "gp":
        from clir_bench.publishing.sources import source_row

        def load_sources(index, run, profile, wanted, languages):
            text = case(source)[3].target.texts["en"]
            for doc in wanted:
                for lang in languages:
                    index.add(source_row(source, doc, doc, lang, "document", "", text,
                                         {"line_start": 1, "line_end": 1}))

        def respond(**request):
            expected = "openai/gpt-6-luna" if source == "un" else "openai/gpt-6.1-terra"
            assert request["model"] == expected
            task = json.loads(request["input"])
            alignment_calls.append(request["input"])
            anchor = task["passages"][0]
            missing = source == "eurlex" and anchor["anchor_id"] == incomplete_key
            item = {"anchor_id": anchor["anchor_id"], "status": "not_found" if missing else "matched",
                        "text": "" if missing else anchor["text"], "reason": ""}
            if source == "un" and anchor["anchor_id"] == incomplete_key:
                item["text"] = "This is not a verbatim passage."
            payload = {"source_language_matches": True, "target_language_matches": True, "results": [item]}
            reply = {"status": "completed", "model": request["model"], "output": [{
                "content": [{"type": "output_text", "text": json.dumps(payload)}]}]}
            return SimpleNamespace(model_dump=lambda **kwargs: reply)

        client = SimpleNamespace(responses=SimpleNamespace(create=respond))
        monkeypatch.setattr(qac_batch_alignment, "_load_sources", load_sources)
        monkeypatch.setattr(qac_batch_alignment, "openrouter_client",
                            lambda: SimpleNamespace(with_options=lambda **kwargs: client))
    if source == "gp":
        data_dir = tmp_path / "data"
        monkeypatch.setenv("CLIR_DATA_DIR", str(data_dir))
        classification_release(data_dir, {
            **{f"gp-target-{index}": ([], ["C07C1/00"]) for index in range(24)},
            "old-policy-only": (["C22C38/00"], ["A61K31/00"]),
        })

    prototype = case(source)[2] if source != "gp" else None
    rounds = 0

    def groups(context, config, profiles, used, scan_limit):
        nonlocal rounds
        rounds += 1
        languages = tuple(config["languages"])
        items = []
        for i in range(24):
            if rounds == 1 and source == "eurlex" and i not in {0, 1, 2, 12, 13, 14}:
                continue
            key = f"{source}-target-{i}"
            if key in used:
                continue
            published = "2021-01-01" if i < 12 else "2020-12-31"
            if source == "eurlex":
                parent = "32021R0001" if i < 12 else "32020R0001"
                value = replace(prototype, eli_id=key, celex_id=parent)
            elif source == "gp":
                parent = key
                value = {lang: {"language": lang, "publication_number": parent,
                                "id": f"{key}_{lang}", "context": "Quartz is the disclosed material.",
                                "abstract": "Quartz is the disclosed material."}
                         for lang in languages}
            else:
                parent = prototype.doc_id
                value = replace(prototype, block_id=key)
            items.append(qac_batch_sources.SourceTarget(key, parent, published, languages, value))
        yield items, None

    def prepare(context, corpus, item, index, language, mode):
        if corpus == "gp":
            return {}, qac_batch_content.patent_payload(context, item.value[language]), {}
        return ready_legal(corpus, item, language, mode)

    monkeypatch.setattr(qac_batch_sources, "groups", groups)
    monkeypatch.setattr(qac_batch_sources, "assess", lambda *args, **kwargs: {
        "selected_modes": ["conceptual" if source == "un" else "lookup"],
        "probabilities_yes": {"conceptual" if source == "un" else "lookup": 1},
        "threshold": 0.5, "model": "test/jev",
    })
    monkeypatch.setattr(qac_batch_sources, "prepare", prepare)
    monkeypatch.setattr(qac_batch_sources, "load_un_languages", lambda *args: None)

    prefix = ["--domain", "chemistry" if source == "gp" else "legal", "qac", "batch"]
    route = ["--source", source, "--questions", str(questions), "--workers", "2"]
    if source == "eurlex":
        profile = tmp_path / "manifest.json"
        profile.write_text("{}")
        route += ["--no-act-cap", "--candidates-per-target", "3",
                  "--generation-attempts-per-target", "1", "--eurlex-reuse-profile", str(profile)]
    if source != "un":
        route += ["--recent-since", "2021-01-01", "--min-recent-share", "0.5"]
    destination = ["--run-dir", str(run_dir)]
    poll = ["--poll-seconds", "0.001"]

    assert main(prefix + ["route"] + route + destination) == 0
    if source == "gp":
        with sqlite3.connect(run_dir / "run.sqlite") as db:
            db.execute("""
                INSERT INTO targets (key, parent, language, published, mode, state)
                VALUES ('old-policy-only', 'old-policy-only', 'en', '2021-01-01', 'lookup', 'routed')
            """)
        assert main(prefix + ["generate"] + destination + poll) == 1
        assert not provider.jobs
        with sqlite3.connect(run_dir / "run.sqlite") as db:
            db.execute("DELETE FROM targets WHERE key='old-policy-only'")
    assert main(prefix + ["generate"] + destination + poll) == 0
    assert main(prefix + ["generate"] + destination + poll) == 0
    if source == "un":
        with sqlite3.connect(run_dir / "run.sqlite") as db:
            db.execute("UPDATE run_config SET config=json_set(config,'$.alignment_model','openai/gpt-6-luna')")
        assert main(prefix + ["align"] + destination) == 1
    assert main(prefix + ["verify", "--fill"] + destination + poll) == 0
    jobs = len(provider.jobs)
    assert main(prefix + ["verify", "--fill"] + destination + poll) == 0
    assert len(provider.jobs) == jobs
    assert not alignment_calls
    assert not (run_dir / "evidence_alignment").exists()
    assert all(count == 1 for count in provider.requests.values())
    assert sum(key.endswith("-2") for key in provider.requests) == 1
    assert next(key for key in provider.requests if key.endswith("-2")).startswith("quality-")
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["complete"] and summary["kept"] == questions
    assert set(summary["by_language"].values()) <= {1, 2}
    if source != "un":
        assert summary["recent_questions"] * 2 >= questions
    with (run_dir / "best.csv").open() as stream:
        winners = list(csv.DictReader(stream))
    assert len({row["target_id"] for row in winners}) == questions
    assert all(json.loads(row["evidence_spans"]) for row in winners)
    if source != "gp":
        assert "evidence_coverage_complete" not in winners[0]
        assert "evidence_all_languages" not in winners[0]
        assert not (run_dir / "best_aligned.csv").exists()
        before = {name: (run_dir / name).read_bytes()
                  for name in ("best.csv", "results.csv", "summary.json")}
        incomplete_key = winners[0]["target_key"]
        assert main(prefix + ["align"] + destination) == 0
        lookups = len(alignment_calls)
        assert lookups > 0
        with (run_dir / "best_aligned.csv").open() as stream:
            aligned = list(csv.DictReader(stream))
        assert [r["candidate_id"] for r in aligned] == [r["candidate_id"] for r in winners]
        expected = {"en", "de", "es", "fr"} if source == "eurlex" else {"ar", "en", "es", "fr", "ru", "zh"}
        assert aligned[0]["evidence_coverage_complete"] == "False"
        for row in aligned[1:]:
            assert row["evidence_coverage_complete"] == "True"
            assert set(json.loads(row["evidence_all_languages"])) == expected
        assert json.loads((run_dir / "alignment_summary.json").read_text()) == {
            "source": source, "checked": questions, "coverage_complete": questions - 1,
            "coverage_incomplete": 1,
        }
        with sqlite3.connect(run_dir / "run.sqlite") as db:
            assert db.execute("SELECT count(*) FROM legal_alignment").fetchone()[0] == questions
        # An unsuccessful lookup never causes regeneration or a change of winner.
        assert main(prefix + ["verify", "--fill"] + destination + poll) == 0
        assert main(prefix + ["verify", "--after-generation"] + destination + poll) == 0
        assert main(prefix + ["align"] + destination) == 0
        assert len(alignment_calls) == lookups
        assert len(provider.jobs) == jobs
        assert all((run_dir / name).read_bytes() == contents for name, contents in before.items())
        if source == "un":
            statuses = json.loads(aligned[0]["evidence_alignment_status"])
            assert statuses and all(r["status"] == "invalid" for r in statuses)
    if source == "eurlex":
        assert rounds > 1
        assert max(Counter(row["document_id"] for row in winners).values()) > 2
        assert all(row["question"].endswith("1?") for row in winners)
        with sqlite3.connect(run_dir / "run.sqlite") as db:
            assert db.execute("SELECT count(*) FROM targets WHERE state='failed'").fetchone()[0] == 1


def test_official_snapshot_pins_post_2022_acts(tmp_path, monkeypatch):
    def discover(start, end):
        assert start.year == end.year == 2024
        return {"results": {"bindings": [{
            "celex": {"value": "32024R0123"}, "date": {"value": "2024-02-01"},
        }]}}

    monkeypatch.setattr("clir_bench.cli.qac_batch_eurlex._discover", discover)
    manifest = _official_inventory(tmp_path / "official", "2024-01-01", date(2024, 3, 1), 42)
    assert eurlex_resources.audit(manifest)["canonical_acts"] == 1
    row = json.loads((manifest.parent / "inventory.jsonl").read_text())
    assert row["date"] == "2024-02-01"
    assert row["celex_id"] == "32024R0123"

    act = "http://data.europa.eu/eli/reg/2024/123/oj"
    names = {name: code for code, name in cellar.LANG_CODE.items()}

    def transport(url, accept, *, language=None):
        if language is None:
            return f"<identifiers><uri>{act}</uri></identifiers>".encode()
        return formex_zip(row["celex_id"], names[language])

    original = tmp_path / "baseline"
    baseline(original)
    profile = tmp_path / "prepared"
    eurlex_resources.prepare(
        manifest, original, profile, pilot_size=1, workers=1,
        parser=fake_parser([]), transport=transport,
    )
    index = ProfileArticleIndex(profile / "manifest.json")
    assert index.target_acts == {"32024R0123"}
    identifier = cellar.article_eli(act, "1")
    assert index.is_target_eligible(identifier)


def test_lost_submission_response_can_resume_without_a_duplicate(monkeypatch):
    submitted = []

    def provider(method, path="", body=None):
        if method == "POST":
            submitted.append(json.loads(body))
            raise requests.ConnectionError("connection lost after submit")
        assert path == "/remote-1"
        return {"id": "remote-1", "status": "completed", "results": [{
            "custom_id": "request-1", "response": {"status_code": 200, "body": {"choices": []}},
        }]}

    monkeypatch.setattr(batch_api, "openrouter", provider)
    db = sqlite3.connect(":memory:")
    jobs = batch_api.BatchJobs(db)
    with db:
        jobs.add("request-1", "generation", "anthropic/claude-haiku-5.5", {"messages": []})
    with pytest.raises(RuntimeError, match="unresolved"):
        jobs.execute(stages=("generation",), poll_seconds=0.001)
    with pytest.raises(RuntimeError, match="recover-job"):
        jobs.execute(stages=("generation",), poll_seconds=0.001)
    jobs.recover(1, "remote-1")
    jobs.execute(stages=("generation",), poll_seconds=0.001)
    assert len(submitted) == 1
    assert jobs.result("request-1") == {"response": {"choices": []}}
