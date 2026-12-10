"""Publish the verified expansion in one parent-guarded revision and verify its immutable files."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import release
from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

TITLE = "Expand verified patent questions to 4,000 across 21 language pairs"


def tree(api, rev):
    info = api.dataset_info(release.REPO, revision=rev, files_metadata=True)
    release.require(not info.private and info.sha, "Dataset must be publicly readable")
    return info.sha, {s.rfilename: s for s in info.siblings}


def matches(sibling, path):
    if sibling.size != path.stat().st_size:
        return False
    if sibling.lfs:
        return release.fileinfo(path)["sha256"] == sibling.lfs.sha256
    h = hashlib.sha1(f"blob {sibling.size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return sibling.blob_id == h.hexdigest()


def verify_tree(api, rev, changes):
    old, before = tree(api, release.PARENT)
    new, after = tree(api, rev)
    release.require(old == release.PARENT and new == rev, "Immutable revision mismatch")
    release.require(set(after) == set(before) | set(changes), "Remote file inventory mismatch")
    for name, info in after.items():
        if name in changes:
            release.require(
                matches(info, release.RELEASE / name), f"Remote content differs: {name}"
            )
        else:
            release.require(
                info.blob_id == before[name].blob_id, f"Unexpected asset change: {name}"
            )


def verify(api, rev, changes):
    verify_tree(api, rev, changes)
    class_counts = {}
    # Anonymous reads confirm the published metadata, downloads and new data shards.
    for name in changes:
        path = Path(
            hf_hub_download(
                release.REPO,
                name,
                repo_type="dataset",
                revision=rev,
                token=False,
                cache_dir=release.WORK / "hub-public-cache",
            )
        )
        release.require(
            release.fileinfo(path) == release.fileinfo(release.RELEASE / name),
            f"Public content mismatch: {name}",
        )
        if name.endswith(".parquet"):
            class_counts[name] = pq.ParquetFile(path).metadata.num_rows
    head, _ = tree(api, "main")
    release.require(head == rev, "The default dataset revision moved after publication")
    receipt = {
        "revision": rev,
        "parent_revision": release.PARENT,
        "changed_files": changes,
        "public_rows_by_new_shard": class_counts,
        "configs": release.read_json(release.RELEASE / "manifest.json")["configs"],
    }
    save("verified", receipt)
    print(f"Verified public main at {rev}", flush=True)


def save(name, value):
    tmp = release.WORK / (name + ".json.tmp")
    release.write_json(tmp, value)
    tmp.replace(release.WORK / (name + ".json"))


def recognize(api, head, changes):
    commits = api.list_repo_commits(release.REPO, repo_type="dataset", revision=head)
    for current, parent in itertools.pairwise(commits):
        if parent.commit_id == release.PARENT and current.title == TITLE:
            verify_tree(api, current.commit_id, changes)
            return current.commit_id
    raise ValueError(f"Default branch moved to {head} before this publication")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["check", "publish", "verify"])
    action = p.parse_args().action
    changes = release.check()
    print(json.dumps({"validated_paths": changes}, indent=2), flush=True)
    if action == "check":
        return
    public = HfApi(endpoint="https://huggingface.co", token=False)
    head, files = tree(public, "main")
    if action == "verify" or head != release.PARENT:
        rev = recognize(public, head, changes)
    else:
        release.require(
            matches(files["manifest.json"], release.BASE / "manifest.json"),
            "Published parent manifest differs from baseline",
        )
        load_dotenv(release.WORK.parents[3] / ".env")
        api = HfApi(endpoint="https://huggingface.co", token=os.getenv("HF_TOKEN"))
        ops = [
            CommitOperationAdd(path_in_repo=name, path_or_fileobj=release.RELEASE / name)
            for name in changes
        ]
        rev = api.create_commit(
            release.REPO,
            repo_type="dataset",
            revision="main",
            parent_commit=release.PARENT,
            operations=ops,
            commit_message=TITLE,
        ).oid
    save(
        "published",
        {
            "revision": rev,
            "parent_revision": release.PARENT,
            "url": f"https://huggingface.co/datasets/{release.REPO}/commit/{rev}",
        },
    )
    verify(public, rev, changes)


if __name__ == "__main__":
    main()
