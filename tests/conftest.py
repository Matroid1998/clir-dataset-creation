"""Local fixtures for generation data backed by a published corpus."""

import hashlib
import json

import pytest


@pytest.fixture
def classification_release(monkeypatch):
    """Stage a small verified-release fixture with real classification columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from clir_bench.domains.chemistry.sources import classification

    def write(data_dir, publications):
        release = data_dir / classification.RELEASE_DIR
        name = "data/corpus/train-00000.parquet"
        shard = release / name
        shard.parent.mkdir(parents=True)
        pq.write_table(pa.table({
            "publication_number": list(publications),
            "ipc_codes": pa.array([ipc for ipc, _ in publications.values()], type=pa.list_(pa.string())),
            "cpc_codes": pa.array([cpc for _, cpc in publications.values()], type=pa.list_(pa.string())),
        }), shard)
        manifest = json.dumps({"files": {name: {
            "sha256": hashlib.sha256(shard.read_bytes()).hexdigest(),
        }}}).encode()
        (release / "manifest.json").write_bytes(manifest)
        monkeypatch.setattr(classification, "MANIFEST_SHA256", hashlib.sha256(manifest).hexdigest())
        return release

    return write
