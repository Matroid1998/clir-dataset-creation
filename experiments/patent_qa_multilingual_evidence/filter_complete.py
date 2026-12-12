"""Build and publish the subset with evidence for every available linked abstract language."""

import argparse
import csv
import itertools
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import hub_evidence as hub
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import release_evidence as r
from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

PARENT = "3fee9c11813d574c1f19d538abca727b18ee3649"
BASE = r.RELEASE
ROOT = r.ROOT.parent / "patents-qa-complete-evidence"
TITLE = "Keep questions with evidence for every linked abstract language"
CONFIG_KEYS = {
    "qas": "_id",
    "evidence": "query_id",
    "source_qrels": "query_id",
    "qa_pair_provenance": "query_id",
}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coverage(queries, judgments, added):
    links = {
        (row["query_id"], queries[row["query_id"]], l)
        for row in judgments
        for l in row["languages"]
        if l != queries[row["query_id"]]
    }
    assert {q for q, _, _ in links} == queries.keys()
    directions = Counter((a, b) for _, a, b in links)
    additions = Counter((a, b) for q, a, b in links if q in added)
    pairs, directed = [], []
    for a, b in itertools.combinations(r.LANGS, 2):
        after = directions[a, b] + directions[b, a]
        new = additions[a, b] + additions[b, a]
        pairs.append(
            {"language_a": a, "language_b": b, "before": after - new, "added": new, "after": after}
        )
    for a, b in itertools.permutations(r.LANGS, 2):
        after, new = directions[a, b], additions[a, b]
        directed.append(
            {
                "question_language": a,
                "retrieval_language": b,
                "before": after - new,
                "added": new,
                "after": after,
            }
        )
    return pairs, directed


def make(stage):
    receipt = r.read_json(r.WORK / "verified.json")
    assert (
        receipt["revision"] == PARENT
        and r.fileinfo(BASE / "manifest.json") == receipt["public_file_checksums"]["manifest.json"]
    )
    qa, docs, missing = r.inputs(BASE)
    dropped = {qid for qid, _ in missing}
    assert len(dropped) == len(missing) == 62
    queries = {}
    for table in qa.values():
        for q in table.to_pylist():
            if q["_id"] not in dropped:
                r.audit_published_passages(q, docs)
                queries[q["_id"]] = q["question_language"]
    old = r.read_json(BASE / "manifest.json")
    manifest = dict(old)
    files = dict(old["files"])
    counts = dict(old["configs"])
    rows_for = {}
    changes = set()
    for name, meta in files.items():
        f = BASE / name
        assert r.fileinfo(f) == meta
        dest = stage / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        parts = Path(name).parts
        if parts[0] != "data" or parts[1] not in CONFIG_KEYS:
            continue
        config = parts[1]
        key = CONFIG_KEYS[config]
        original = pq.read_table(f)
        assert set(original[key].to_pylist()) <= (queries.keys() | dropped)
        filtered = original.filter(
            pc.invert(pc.is_in(original[key], value_set=pa.array(sorted(dropped))))
        )
        if len(filtered) != len(original):
            pq.write_table(filtered, dest, compression="zstd")
            reread = pq.read_table(dest)
            assert reread.equals(filtered) and reread.schema.equals(
                original.schema, check_metadata=True
            )
            changes.add(name)
        rows_for.setdefault(config, []).extend(
            filtered.select([key, "languages"] if config == "source_qrels" else [key]).to_pylist()
        )
    for config, rows in rows_for.items():
        ids = {row[CONFIG_KEYS[config]] for row in rows}
        assert ids == queries.keys() if config != "qa_pair_provenance" else ids <= queries.keys()
        counts[config] = len(rows)
    added = {v["query_id"] for v in rows_for["qa_pair_provenance"]}
    pairs, directions = coverage(queries, rows_for["source_qrels"], added)
    for name, rows in [("qa_pair_coverage", pairs), ("qa_direction_coverage", directions)]:
        path = "exports/" + name + ".csv"
        write_csv(stage / path, rows)
        changes.add(path)
    with (BASE / r.READABLE).open(newline="", encoding="utf-8") as f:
        readable = [v for v in csv.DictReader(f) if v["_id"] not in dropped]
    assert len(readable) == len(queries) and {v["_id"] for v in readable} == queries.keys()
    write_csv(stage / r.READABLE, readable)
    changes.add(r.READABLE)
    parent = {
        "dataset": r.REPO,
        "revision": PARENT,
        "manifest_sha256": r.fileinfo(BASE / "manifest.json")["sha256"],
        "report_url": f"https://huggingface.co/datasets/{r.REPO}/blob/{PARENT}/report.json",
    }
    summary = {
        "input_questions": 4000,
        "removed_questions": len(dropped),
        "retained_questions": len(queries),
        "remaining_missing_languages": 0,
        "missing_languages_on_removed_questions": dict(Counter(l for _, l in missing)),
        "designated_links": sum(p["after"] for p in pairs),
        "pair_coverage": pairs,
        "directional_coverage": directions,
    }
    report = r.read_json(BASE / "report.json")
    for d in (report, manifest):
        d.update(configs=counts, parent_release=parent, complete_evidence_filter=summary)
    report.update(
        verified_qa_languages=dict(Counter(queries.values())),
        qa_export_sha256=r.fileinfo(stage / r.READABLE)["sha256"],
    )
    r.write_json(stage / "report.json", report)
    card = (
        (BASE / "README.md")
        .read_text()
        .replace("**4,000 verified questions**", f"**{len(queries):,} verified questions**")
    )
    i, j = card.index("The release adds 2,453"), card.index("For each addition,")
    card = (
        card[:i]
        + f"""This release retains {len(queries) - len(added):,} original questions and {len(added):,} expansion questions. They provide {summary["designated_links"]:,} designated retrieval links across {sum(p["after"] > 0 for p in pairs)} language pairs and {sum(d["after"] > 0 for d in directions)} directions. Each expansion question contributes one designated retrieval target. [Pair totals](exports/qa_pair_coverage.csv) · [Directional counts](exports/qa_direction_coverage.csv)

"""
        + card[j:]
    )
    i, j = card.index("The multilingual update evaluated"), card.index("Read `evidence_fr`")
    card = (
        card[:i]
        + f"""Every retained question has a passage in `evidence_all_languages` for every supported language with a nonempty abstract in its linked publications. The filter removed {len(dropped)} questions from the 4,000-question parent release. Title-only editions do not count toward this requirement. The release report records the filter results in `complete_evidence_filter`. Its expansion and backfill blocks describe earlier releases. [Release report](report.json)

"""
        + card[j:]
    )
    (stage / "README.md").write_text(card)
    changes.update(["report.json", "README.md"])
    for name in changes:
        files[name] = r.fileinfo(stage / name)
    for name in files.keys() - changes:
        os.link(BASE / name, stage / name)
    manifest.update(files=files, previous_manifest_sha256=parent["manifest_sha256"])
    r.write_json(stage / "manifest.json", manifest)
    _, _, remaining = r.inputs(stage, expected_questions=len(queries))
    r.require(not remaining, "Saved release has a missing evidence language")
    return sorted(changes | {"manifest.json"}), summary


def publish(stage, changes):
    public = HfApi(endpoint=hub.ENDPOINT, token=False)
    head, before = hub.tree(public, "main")
    assert hub.matches(BASE / "manifest.json", before["manifest.json"]) if head == PARENT else True
    if head == PARENT:
        load_dotenv(r.ROOT.parents[2] / ".env", override=False)
        api = HfApi(endpoint=hub.ENDPOINT, token=os.getenv("HF_TOKEN"))
        head = api.create_commit(
            r.REPO,
            repo_type="dataset",
            revision="main",
            parent_commit=PARENT,
            commit_message=TITLE,
            operations=[
                CommitOperationAdd(path_in_repo=n, path_or_fileobj=stage / n) for n in changes
            ],
        ).oid
    else:
        history = public.list_repo_commits(r.REPO, repo_type="dataset", revision=head)
        assert history[0].title == TITLE and history[1].commit_id == PARENT
    _, before = hub.tree(public, PARENT)
    _, after = hub.tree(public, head)
    assert before.keys() == after.keys()
    for n in after:
        if n not in changes:
            assert before[n].blob_id == after[n].blob_id
            continue
        actual = Path(
            hf_hub_download(
                r.REPO,
                n,
                repo_type="dataset",
                revision=head,
                token=False,
                cache_dir=ROOT / "public-cache",
            )
        )
        assert r.fileinfo(actual) == r.fileinfo(stage / n)
    assert hub.tree(public, "main")[0] == head
    r.write_json(
        ROOT / "verified.json",
        {
            "revision": head,
            "parent": PARENT,
            "changed_files": changes,
            "configs": r.read_json(stage / "report.json")["configs"],
        },
    )
    print("Verified public revision", head, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "publish"])
    args = ap.parse_args()
    ROOT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        changes, summary = make(stage)
        snapshot = ROOT / r.fileinfo(stage / "manifest.json")["sha256"]
        if not snapshot.exists():
            stage.rename(snapshot)
        else:
            for name in changes:
                assert r.fileinfo(stage / name) == r.fileinfo(snapshot / name)
        link = Path(tmp) / "current"
        link.symlink_to(snapshot, target_is_directory=True)
        link.replace(ROOT / "release")
        print(json.dumps({k: v for k, v in summary.items() if "coverage" not in k}), flush=True)
        if args.action == "publish":
            publish(snapshot, changes)
