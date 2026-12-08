"""Publication-level eligibility from the verified chemistry corpus release."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from pathlib import Path

from clir_bench.core.context import AppContext
from clir_bench.domains.chemistry.vocabulary import GENERATION_CLASSIFICATION_PREFIXES

RELEASE_REPO = "MehdiAstaraki/google-patents-generated-qa-verified-20261118"
RELEASE_REVISION = "ac1007ab4a8917650c98c8c11f26825380e8fd57"
RELEASE_DIR = Path("hf_export/patents-verified-20261118/release-excluding-outside-chemistry")
MANIFEST_SHA256 = "ee07b016fdbf0a1b2afac7f7b5ac6d3bb2728745fc0c55f017ff71c2d05a13b7"
CODE_FIELDS = ("ipc_codes", "cpc_codes")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release_file(local_release: Path, name: str, expected: str) -> Path:
    local = local_release / name
    if local.is_file() and _sha256(local) == expected:
        return local

    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(
        RELEASE_REPO, name, repo_type="dataset", revision=RELEASE_REVISION, token=False,
    ))
    if _sha256(path) != expected:
        raise ValueError(f"Classification file differs from {RELEASE_REPO}@{RELEASE_REVISION}: {name}")
    return path


def eligible_publications(context: AppContext, publications: Collection[str]) -> set[str]:
    """Return requested publication IDs with a matching IPC or CPC prefix."""
    if not publications:
        return set()

    import pyarrow.parquet as pq

    local_release = context.workspace.data_dir / RELEASE_DIR
    manifest = json.loads(_release_file(
        local_release, "manifest.json", MANIFEST_SHA256,
    ).read_text(encoding="utf-8"))
    shards = {
        name: file["sha256"] for name, file in manifest["files"].items()
        if name.startswith("data/corpus/") and name.endswith(".parquet")
    }
    if not shards:
        raise ValueError("The pinned classification release has no corpus shards")

    eligible = set()
    filters = [("publication_number", "in", sorted(publications))]
    for name, checksum in sorted(shards.items()):
        table = pq.read_table(
            _release_file(local_release, name, checksum),
            columns=["publication_number", *CODE_FIELDS], filters=filters,
        )
        for row in table.to_pylist():
            if any(
                "".join(code.upper().split()).startswith(GENERATION_CLASSIFICATION_PREFIXES)
                for field in CODE_FIELDS for code in (row[field] or ()) if code
            ):
                eligible.add(row["publication_number"])
    return eligible
