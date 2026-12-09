import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clir_bench.domains.chemistry import family_pairs as pairs


def test_shared_ipc_branches():
    assert pairs.shared_branches(["B01J 23/10", "c01b 32/00"], ["B01J23/42", "C01F11/18"]) == [
        "B01J 23/00", "C01",
    ]
    assert pairs.shared_branches(["C07C7/00"], ["C07D7/00"]) == []
    assert pairs.shared_branches(["B01J23/00", "A61K47/02"], ["B01J231/00", "A61K470/00"]) == []
    assert pairs.shared_branches(None, ["C09D"]) == []


def make_input(tmp_path, monkeypatch):
    shard = tmp_path / "fixture.parquet"
    prototype = dict.fromkeys(pairs.TEXT_FIELDS, "sample")
    prototype.update(source_ipc_codes=["C08F 2/00"], target_ipc_codes=["C08F4/00"],
                     source_cpc_codes=["C07J"], target_cpc_codes=["C07J"])
    rows = [dict(prototype, example_id=str(i)) for i in range(1003)]
    rows.append(dict(prototype, example_id="cpc-only", source_ipc_codes=["C08B"], target_ipc_codes=[]))
    pq.write_table(pa.Table.from_pylist(rows), shard)
    monkeypatch.setitem(pairs.SNAPSHOT, "shards", {shard.name: pairs.sha256(shard)})
    eligible = tmp_path / "eligible.parquet"
    pairs.prepare(tmp_path, eligible)
    return eligible


def test_interrupted_checkpoint_and_final_partial_group(tmp_path, monkeypatch):
    eligible = make_input(tmp_path, monkeypatch)
    pf = pq.ParquetFile(eligible)
    assert [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)] == [1000, 3]
    output = tmp_path / "out"
    calls = Counter()

    def judge(row):
        calls[row["example_id"]] += 1
        return {"judge_model": pairs.MODEL, "judge_verdict": "high", "pair_ok": True,
                "p_exact": .1, "p_high": .85, "p_medium": .05, "p_low": 0., "p_close": .95}

    def interrupt(row):
        if row["example_id"] == "1001":
            raise RuntimeError("interrupted")
        return judge(row)

    with pytest.raises(RuntimeError, match="interrupted"):
        pairs.score(eligible, output, 1, judge=interrupt)
    assert [p.name for p in output.glob("*.parquet")] == ["part-000001.parquet"]
    pairs.score(eligible, output, 2, judge=judge)
    assert all(calls[str(i)] == 1 for i in range(1000))
    assert calls["1000"] == 1
    results = pq.read_table(sorted(output.glob("part-*.parquet"))).to_pylist()
    assert len({r["example_id"] for r in results}) == len(results) == 1003
    assert all(r["shared_ipc_branches"] == ["C08F"] and r["p_close"] == .95 for r in results)
    original_calls = calls.copy()
    pairs.score(eligible, output, 2, judge=judge)
    assert calls == original_calls
    monkeypatch.setattr(pairs, "MODEL", "different")
    with pytest.raises(ValueError, match="different input"):
        pairs.score(eligible, output, 1, judge=judge)


def test_repeated_mid_batch_stops_reuse_every_saved_score(tmp_path, monkeypatch):
    eligible = make_input(tmp_path, monkeypatch)
    output = tmp_path / "results"
    calls = Counter()
    stop = Event()

    def judge(row):
        key = row["example_id"]
        calls[key] += 1
        if key in ("36", "81", "1000"):
            stop.set()
        return {"judge_model": pairs.MODEL, "judge_verdict": "exact", "pair_ok": True,
                "p_exact": 1., "p_high": 0., "p_medium": 0., "p_low": 0., "p_close": 1.}

    for pending, parts in ((37, 0), (82, 0), (1, 1), (0, 2)):
        stop.clear()
        pairs.score(eligible, output, 1, judge=judge, stop=stop)
        with closing(sqlite3.connect(output / "progress.sqlite")) as db:
            assert db.execute("SELECT count(*) FROM pending").fetchone() == (pending,)
        assert len(list(output.glob("part-*.parquet"))) == parts
    assert len(calls) == 1003 and set(calls.values()) == {1}


def test_atomic_file_and_concurrent_writer(tmp_path):
    final = tmp_path / "part.parquet"
    with pytest.raises(KeyboardInterrupt), pairs.atomic_file(final) as staged:
        staged.write_bytes(b"incomplete")
        raise KeyboardInterrupt
    assert not final.exists()
    lock = tmp_path / ".writer.lock"
    with pairs.writer_lock(lock), ThreadPoolExecutor(1) as pool:
        def competitor():
            with pairs.writer_lock(lock):
                pytest.fail("second writer acquired lock")
        with pytest.raises(RuntimeError, match="Another writer"):
            pool.submit(competitor).result()


def test_decisions_contract(monkeypatch):
    row = {"source_language": "de", "target_language": "ja", "source_text": "A", "target_text": "B",
           "example_id": "example", "family_id": "family", "shared_ipc_branches": ["C01"]}
    probabilities = {"exact": .1, "high": .8, "medium": .09, "low": .01}

    def decide(request):
        assert request["model"] == pairs.MODEL
        assert request["state"] == {k: row[k] for k in pairs.TEXT_FIELDS if k.endswith(("_language", "_text"))}
        assert request["questions"]["alignment"]["type"] == "choice"
        return {"model": pairs.MODEL + "-20261014", "answers": {"alignment": {
            "type": "choice", "choice": "high", "probabilities": probabilities}}}

    monkeypatch.setattr(pairs.llm, "decisions", decide)
    result = pairs.score_pair(row)
    assert result["judge_verdict"] == "high" and result["pair_ok"] and result["p_close"] == pytest.approx(.9)
    probabilities["high"] = float("nan")
    with pytest.raises(ValueError, match="probabilities"):
        pairs.score_pair(row)
