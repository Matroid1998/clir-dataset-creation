"""Schedule exact translations against the remaining directed QA quotas."""

import argparse
import fcntl
import hashlib
import json
import sqlite3
import time
import unicodedata
from collections import Counter
from concurrent import futures
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
import refill
from dotenv import load_dotenv

WORK = Path(__file__).resolve().parents[2] / "data/hf_export/patents-qa-4000/work"
PARENT = WORK.parents[1] / "patents-language-cap-250k-20261209" / "release"
MODES = (
    "lookup",
    "conceptual",
    "comparison",
    "constraint_search",
    "source_finding",
    "assertion_verification",
    "process_retrieval",
)


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def normalized_question(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split()).strip("？? .")


def ledger():
    db = sqlite3.connect(WORK / "expansion.sqlite", timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS attempts (
        source TEXT, target TEXT, pair_id TEXT, pub_source TEXT, pub_target TEXT, mode TEXT,
        state TEXT, reason TEXT, retries INTEGER DEFAULT 0, record TEXT, question_key TEXT,
        PRIMARY KEY (source,target,pair_id,mode))""")
    db.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS accepted_questions ON attempts(question_key) WHERE state='accepted'"
    )
    db.commit()
    return db


def public_totals(db):
    return dict(db.execute("SELECT state,count(*) FROM attempts GROUP BY state").fetchall())


def export(db):
    dest = WORK / "accepted.jsonl"
    with dest.with_suffix(".tmp").open("w") as handle:
        for (r,) in db.execute(
            "SELECT record FROM attempts WHERE state='accepted' ORDER BY source,target,pair_id"
        ):
            handle.write(r + "\n")
    dest.with_suffix(".tmp").replace(dest)


class Expansion:
    def __init__(self):
        self.db = ledger()
        self.data = sqlite3.connect(f"file:{WORK / 'candidates.sqlite'}?mode=ro", uri=True)
        self.data.row_factory = sqlite3.Row
        self.quotas = {
            (s, t): n
            for s, t, n in self.data.execute("SELECT source_lang,target_lang,additions FROM quotas")
        }
        if len(self.quotas) != 42 or sum(self.quotas.values()) != 2453:
            raise ValueError(f"Wrong quota totals: {sum(self.quotas.values())}")
        self.counts = Counter()
        self.used = set()
        self.seen = set()
        self.questions = set()
        self.reserved = set()
        self.mode_counts = Counter()
        self.pending = Counter()
        for path in (PARENT / "data/qas").glob("*.parquet"):
            table = pq.read_table(path, columns=["question", "corpus_id"])
            self.questions.update(normalized_question(q) for q in table["question"].to_pylist())
            self.used.update(table["corpus_id"].to_pylist())
        self.legacy_sources = frozenset(self.used)
        # We hold the runner lock. Any in-flight row is from an interrupted run.
        self.db.execute("UPDATE attempts SET state='retry' WHERE state='running'")
        self.db.execute("""UPDATE attempts SET state='rejected', reason='excluded_subject'
            WHERE state='retry' AND lower(reason) LIKE '%blocked% safety%'""")
        self.db.commit()
        self.excluded = set()
        for r in self.db.execute("SELECT * FROM attempts ORDER BY rowid"):
            key = r["source"], r["target"]
            if r["reason"] == "excluded_subject":
                self.excluded.update((r["pub_source"], r["pub_target"]))
            if r["state"] == "accepted":
                self.used.update((r["pub_source"], r["pub_target"]))
                self.counts[key] += 1
                self.questions.add(r["question_key"])
            if r["state"] in ("accepted", "rejected"):
                self.mode_counts[key, r["mode"]] += 1
                self.seen.add((*key, r["pair_id"]))
        self.streams = {}
        self.deferred = {}
        self.skipped = Counter()
        # These publications span three languages in some cases. Save them for
        # the pair with only 80 candidates for its 45 additions.
        self.spanish_french = {
            pub
            for row in self.data.execute(
                "SELECT pub_a,pub_b FROM candidates WHERE lang_a='es' AND lang_b='fr'"
            )
            for pub in row
        }

    def stream(self, key):
        src, _tgt = key
        a, b = sorted(key)
        side = "a" if src == a else "b"
        return iter(
            self.data.execute(
                f"""SELECT pair_id,pub_a,pub_b FROM candidates
            WHERE lang_a=? AND lang_b=? AND tier_{side}<3
            ORDER BY tier_{side}, CASE WHEN match_kind='within_unjudged' THEN 1 ELSE 0 END, priority, pair_id""",
                (a, b),
            )
        )

    def choose(self, key):
        if key not in self.streams:
            self.streams[key] = self.stream(key)
            self.deferred[key] = []

        def availability(row):
            if (
                set(key) != {"es", "fr"}
                and self.counts["fr", "es"] < self.quotas["fr", "es"]
                and self.spanish_french.intersection((row["pub_a"], row["pub_b"]))
            ):
                return "taken"
            if (
                (*key, row["pair_id"]) in self.seen
                or self.used.intersection((row["pub_a"], row["pub_b"]))
                or self.excluded.intersection((row["pub_a"], row["pub_b"]))
            ):
                return "taken"
            if self.reserved.intersection((row["pub_a"], row["pub_b"])):
                return "pending"
            return "ready"

        parked = []
        for row in self.deferred[key]:
            state = availability(row)
            if state == "ready":
                self.deferred[key].remove(row)
                return row
            if state == "pending":
                parked.append(row)
        self.deferred[key] = parked
        for row in self.streams[key]:
            state = availability(row)
            if state == "ready":
                return row
            if state == "pending":
                self.deferred[key].append(row)
        return None

    def item(self, key, pair_id):
        r = self.data.execute("SELECT * FROM candidates WHERE pair_id=?", (pair_id,)).fetchone()
        s, t = ("a", "b") if key[0] == r["lang_a"] else ("b", "a")
        return {
            "source_language": key[0],
            "target_language": key[1],
            "source_id": r[f"pub_{s}"],
            "target_id": r[f"pub_{t}"],
            "source_abstract": r[f"abstract_{s}"],
            "target_abstract": r[f"abstract_{t}"],
            "source_text": r[f"text_{s}"],
            "target_text": r[f"text_{t}"],
            "source_ipc": json.loads(r[f"ipc_{s}"]),
            "target_ipc": json.loads(r[f"ipc_{t}"]),
            "ipc_tier": r[f"tier_{s}"],
            "pair_id": pair_id,
            "judge_model": r["judge_model"],
            "exact_kind": "unjudged" if r["match_kind"] == "within_unjudged" else r["match_kind"],
        }

    def reserve(self, key):
        candidate = self.choose(key)
        if candidate is None:
            return None
        item = self.item(key, candidate["pair_id"])
        modes = [
            m
            for m in MODES
            if m != "source_finding"
            or (
                item["source_id"] == item["target_id"]
                and item["source_id"] in item["source_abstract"]
                and item["source_id"] in item["target_abstract"]
            )
        ]
        mode = min(modes, key=lambda m: (self.mode_counts[key, m], digest(item["pair_id"] + m)))
        # Reuse the original mode on resumes so completed provider stages are reusable.
        prev = self.db.execute(
            "SELECT mode FROM attempts WHERE source=? AND target=? AND pair_id=?",
            (*key, item["pair_id"]),
        ).fetchone()
        if prev is not None:
            mode = prev["mode"]
        self.start_attempt(key, item, mode)
        return item, mode

    def start_attempt(self, key, item, mode):
        self.db.execute(
            """INSERT INTO attempts(source,target,pair_id,pub_source,pub_target,mode,state)
            VALUES(?,?,?,?,?,?,'running') ON CONFLICT(source,target,pair_id,mode) DO UPDATE SET state='running'""",
            (*key, item["pair_id"], item["source_id"], item["target_id"], mode),
        )
        self.db.commit()
        self.reserved.update((item["source_id"], item["target_id"]))
        self.seen.add((*key, item["pair_id"]))
        self.pending[key] += 1
        self.mode_counts[key, mode] += 1

    def try_refill(self, directions):
        remaining = [k for k in directions if self.counts[k] < self.quotas[k]]
        if not remaining:
            return False
        # The smallest pool has 80 candidates and shares many publications with
        # other directions. Fill it first; then prefer the lowest completed fraction.
        remaining.sort(key=lambda k: (k != ("fr", "es"), self.counts[k] / self.quotas[k], k))
        history = [dict(r) for r in self.db.execute("SELECT * FROM attempts ORDER BY rowid")]
        for key in remaining:
            choice = refill.plan(
                self.data,
                history,
                direction=key,
                busy=self.reserved,
                legacy_sources=self.legacy_sources | self.excluded,
            )
            if choice is not None:
                break
        else:
            return False
        item = self.item(key, choice.pair_id)
        self.start_attempt(key, item, choice.mode)
        try:
            result = refill.evaluate(item, choice, history)
        except Exception as exc:
            self.finish(key, item, choice.mode, {"status": "retry", "reason": type(exc).__name__})
            export(self.db)
            raise
        self.finish(key, item, choice.mode, result)
        print(json.dumps({"refill": choice.phase, "states": public_totals(self.db)}), flush=True)
        return True

    def finish(self, key, item, mode, r):
        state = r["status"]
        reason = str(r.get("reason") or r.get("rejection_reason") or "")
        if reason == "excluded_subject":
            self.excluded.update((item["source_id"], item["target_id"]))
        record = None
        qkey = None
        if state == "accepted":
            qkey = normalized_question(r["question"])
            if not qkey or qkey in self.questions:
                state, reason, qkey = "rejected", "duplicate_question", None
            else:
                for name in (
                    "source_id",
                    "target_id",
                    "source_language",
                    "target_language",
                    "pair_id",
                ):
                    if r.get(name, item[name]) != item[name]:
                        raise ValueError(f"Engine returned different {name}")
                for side in ("source", "target"):
                    quote = r[f"{side}_quote"]
                    if (
                        not quote.strip()
                        or quote not in item[f"{side}_abstract"]
                        or quote not in item[f"{side}_text"]
                    ):
                        raise ValueError(f"Invalid {side} support for {r['question_id']}")
                final = {**item, **r, "mode": mode}
                record = json.dumps(final, ensure_ascii=False, separators=(",", ":"))
                self.counts[key] += 1
                self.questions.add(qkey)
                self.used.update((item["source_id"], item["target_id"]))
        if state not in ("accepted", "rejected", "retry"):
            raise ValueError(f"Unrecognized result state {state!r}")
        self.db.execute(
            "UPDATE attempts SET state=?,reason=?,record=?,question_key=? WHERE source=? AND target=? AND pair_id=? AND mode=?",
            (state, reason[:1000], record, qkey, *key, item["pair_id"], mode),
        )
        self.db.commit()
        if state == "retry":
            self.mode_counts[key, mode] -= 1
        self.reserved.difference_update((item["source_id"], item["target_id"]))
        self.pending[key] -= 1

    def run(self, args):
        import engine

        completed_at_start = sum(self.counts.values())
        directions = list(self.quotas)
        if args.direction:
            direction = tuple(args.direction.split("-"))
            if direction not in self.quotas:
                raise ValueError(f"Unknown direction: {args.direction}")
            directions = [direction]
        open_quota = sum(self.quotas[k] - self.counts[k] for k in directions)
        goal = completed_at_start + (min(open_quota, args.limit) if args.limit else open_quota)
        jobs = {}
        runs = 0
        last_log = 0
        fatal = None
        with futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            while jobs or (not fatal and sum(self.counts.values()) < goal):
                while (
                    not fatal
                    and len(jobs) < args.workers
                    and sum(self.counts.values()) + len(jobs) < goal
                ):
                    remaining = [
                        k for k in directions if self.counts[k] + self.pending[k] < self.quotas[k]
                    ]
                    remaining.sort(
                        key=lambda k: (
                            (self.counts[k] + self.pending[k]) / max(self.quotas[k], 1),
                            self.skipped[k],
                            -self.quotas[k],
                            k,
                        )
                    )
                    for key in remaining:
                        picked = self.reserve(key)
                        if picked:
                            item, mode = picked
                            jobs[pool.submit(engine.evaluate, item, mode=mode)] = (
                                key,
                                item,
                                mode,
                                0,
                            )
                            break
                        self.skipped[key] += 1
                    else:
                        break
                if not jobs:
                    if not fatal and sum(self.counts.values()) < goal:
                        if self.try_refill(directions):
                            continue
                        missing = {
                            str(k): v - self.counts[k]
                            for k, v in self.quotas.items()
                            if self.counts[k] < v
                        }
                        fatal = RuntimeError(
                            f"Remaining pair quotas need additional candidate reserves: {missing}"
                        )
                    break
                done, _ = futures.wait(jobs, timeout=10, return_when=futures.FIRST_COMPLETED)
                for fut in done:
                    key, item, mode, retry = jobs.pop(fut)
                    try:
                        result = fut.result()
                    except engine.TransientFailure as exc:
                        if retry < 2 and not fatal:
                            jobs[pool.submit(engine.evaluate, item, mode=mode)] = (
                                key,
                                item,
                                mode,
                                retry + 1,
                            )
                            continue
                        fatal = exc
                        result = {"status": "retry", "reason": f"{type(exc).__name__}: {exc}"}
                    except Exception as exc:  # noqa: BLE001 - drain other paid calls, then re-raise
                        fatal = exc
                        result = {"status": "retry", "reason": f"{type(exc).__name__}: {exc}"}
                    self.finish(key, item, mode, result)
                    runs += 1
                if time.monotonic() - last_log >= 30:
                    totals = public_totals(self.db)
                    msg = {
                        "at": datetime.now(timezone.utc).isoformat(),
                        "states": totals,
                        "inflight": len(jobs),
                        "completed_this_run": runs,
                    }
                    print(json.dumps(msg), flush=True)
                    last_log = time.monotonic()
        export(self.db)
        if fatal:
            raise fatal
        print(json.dumps(public_totals(self.db)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "status", "export"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--direction", help="Schedule only one ordered pair, e.g. fr-es")
    args = parser.parse_args()
    if args.command == "status":
        db = ledger()
        print(json.dumps(public_totals(db)))
        return
    with (WORK / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "export":
            export(ledger())
            return
        load_dotenv(WORK.parents[3] / ".env")
        Expansion().run(args)


if __name__ == "__main__":
    main()
