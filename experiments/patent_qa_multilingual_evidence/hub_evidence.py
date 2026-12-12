"""Publish the verified multilingual evidence snapshot and read its changed files anonymously."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import release_evidence as release
from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

TITLE = "Add answer evidence in additional linked patent abstract languages"
ENDPOINT = "https://huggingface.co"


def tree(public, revision):
    info = public.dataset_info(release.REPO, revision=revision, files_metadata=True)
    release.require(info.sha and not info.private, "Expected public dataset")
    return info.sha, {f.rfilename: f for f in info.siblings}


def matches(local, remote):
    if local.stat().st_size != remote.size:
        return False
    if remote.lfs:
        return release.fileinfo(local)["sha256"] == remote.lfs.sha256
    blob = hashlib.sha1(f"blob {remote.size}\0".encode())
    with local.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            blob.update(block)
    return blob.hexdigest() == remote.blob_id


def verify(public, revision, snapshot, changes):
    """Use public pinned downloads and ensure every other repository blob stayed the same."""
    parent, before = tree(public, release.PARENT)
    actual, after = tree(public, revision)
    release.require((parent, actual) == (release.PARENT, revision), "Immutable revision mismatch")
    release.require(before.keys() == after.keys(), "Remote file inventory changed")
    counts = {}
    checksums = {}
    for name, info in after.items():
        if name not in changes:
            release.require(before[name].blob_id == info.blob_id, f"Unrelated file changed: {name}")
            continue
        local = snapshot / name
        release.require(matches(local, info), f"Remote tree checksum mismatch: {name}")
        path = Path(
            hf_hub_download(
                release.REPO,
                name,
                repo_type="dataset",
                revision=revision,
                token=False,
                endpoint=ENDPOINT,
                cache_dir=release.WORK / "hub-public-cache",
            )
        )
        checksums[name] = release.fileinfo(path)
        release.require(
            checksums[name] == release.fileinfo(local), f"Public download differs: {name}"
        )
        if name.startswith("data/qas/"):
            counts[name] = pq.ParquetFile(path).metadata.num_rows
    release.require(set(checksums) == set(changes), "Missing public paths")
    release.require(sum(counts.values()) == 4000, "Changed shards do not contain all 4,000 QAs")
    head, _ = tree(public, "main")
    release.require(head == revision, "Default dataset revision moved")
    receipt = {
        "revision": revision,
        "parent_revision": release.PARENT,
        "public_rows_by_qa_shard": counts,
        "public_file_checksums": checksums,
        "multilingual_evidence_backfill": release.read_json(snapshot / "report.json")[
            "multilingual_evidence_backfill"
        ],
    }
    temp = release.WORK / f"verified-{os.getpid()}.tmp"
    release.write_json(temp, receipt)
    temp.replace(release.WORK / "verified.json")
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "publish", "verify"])
    action = parser.parse_args().action
    snapshot = release.RELEASE.resolve(strict=True)
    changes = release.check(snapshot)
    print(json.dumps({"validated_files": changes}), flush=True)
    if action == "check":
        return
    public = HfApi(endpoint=ENDPOINT, token=False)
    head, files = tree(public, "main")
    if head == release.PARENT:
        release.require(action == "publish", "The evidence update is not on main")
        release.require(
            matches(release.BASE / "manifest.json", files["manifest.json"]),
            "Incorrect parent manifest",
        )
        load_dotenv(release.WORK.parents[3] / ".env", override=False)
        api = HfApi(endpoint=ENDPOINT, token=os.getenv("HF_TOKEN"))
        ops = [
            CommitOperationAdd(path_in_repo=name, path_or_fileobj=snapshot / name)
            for name in changes
        ]
        head = api.create_commit(
            release.REPO,
            repo_type="dataset",
            revision="main",
            parent_commit=release.PARENT,
            commit_message=TITLE,
            operations=ops,
        ).oid
    else:
        commits = public.list_repo_commits(release.REPO, repo_type="dataset", revision=head)
        release.require(
            len(commits) >= 2
            and commits[0].commit_id == head
            and commits[0].title == TITLE
            and commits[1].commit_id == release.PARENT,
            f"Default branch moved to unrelated revision {head}",
        )
    verify(public, head, snapshot, changes)


if __name__ == "__main__":
    main()
