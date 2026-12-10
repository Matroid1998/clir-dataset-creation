"""Plan pair/direction quotas and index exact or reviewable bilingual patent abstracts."""

import csv
import hashlib
import heapq
import itertools
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as arrow
import pyarrow.parquet as pq

from clir_bench.domains.chemistry.vocabulary import GENERATION_CLASSIFICATION_PREFIXES

WORK = Path(__file__).resolve().parents[2] / "data/hf_export/patents-qa-4000/work"
EXPORT = WORK.parents[1]
PARENT = EXPORT / "patents-language-cap-250k-20261209"
DATA = PARENT / "release/data"
REV = "2e0c54c1d1730fc0a5eb3c5cd2333c3dc4dcb285"
PAIRS = EXPORT.parent / "chemistry/ai4chem_abstract_pairs/accepted_pairs.csv"
LANGS = ("de", "en", "es", "fr", "ja", "ru", "zh")
TARGETED = tuple(k for k in GENERATION_CLASSIFICATION_PREFIXES if k.startswith("C"))
# More than ten possible sources for each desired question of most language tiers.
POOL_LIMIT = 2500
FAMILY_MODEL = "typesafe/jev-1.14-20261014"
# The generator draws on ordinary materials, industrial, and household chemistry.
EXCLUDED_IPC = (
    "C06",
    "C12",
    "C07K",
    "C07H21",
    "A61K39",
    "A61K48",
    "A01N",
    "F41",
    "F42",
    "G21",
    "G06F21",
    "H04L9",
    "H04L63",
    "C07C201",
)
RISK = re.compile(
    "|".join(  # noqa: FLY002 - independent multilingual pattern groups
        (
            r"virus|v[ií]ric|viralen|virol|viral|вирус|ウイルス|病毒|바이러스",
            r"bacteri|bakteri|bact[ée]ri|бактери|細菌|细菌|微生物|патоген|pathog|pat[oó]gen|病原",
            r"toxin|toxine|toxina|токсин|毒素|毒性ガス|毒ガス|神经毒|神経毒|нейротокс",
            r"plasmid|genom|g[ée]nom|геном|ゲノム|基因|遺伝子|clone of|recombin|rekombin|рекомбин|重组|組換|encod.{0,4}protein|nucleic acid|nucleins[aä]ure|nucl[ée]ique|nucleico|нуклеин|核酸",
            r"weapon|armament|munition|explosiv|explosif|explosib|explosive|fus[ée]e|bomb|blast charge|detona|d[ée]tona|spreng|waffe|[вз]зрыв|оружи|боеприпас|炸药|爆炸|爆薬|爆弾|火薬|火炮|武器|弹药|兵器",
            r"propellan|treiblad|固体推进剂|推進薬|nerve agent|kampfstoff|warfare|sarin|soman|tabun|novichok|ricin\b|ботули|botulin|anthrax|炭疽",
            r"malware|exploit code|cyberattack|cyber.attack|ransomware|恶意软件|кибератак",
        )
    ),
    re.IGNORECASE,
)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compact_ipc(values):
    return tuple("".join(x.upper().split()) for x in values or [] if x and x.strip())


def tier(codes):
    if any(c.startswith(TARGETED) for c in codes):
        return 0
    if any(c.startswith("C") for c in codes):
        return 1
    return 2 if codes else 3


def table_rows(config, columns, batch_size=8192):
    for path in sorted((DATA / config).glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=batch_size):
            yield from zip(*(c.to_pylist() for c in batch.columns))


def baseline(db):
    queries = {
        qid: (lang, pub)
        for qid, lang, pub in table_rows("qas", ["_id", "question_language", "corpus_id"])
    }
    records = {
        (qid, queries[qid][0], target)
        for qid, langs in table_rows("source_qrels", ["query_id", "languages"])
        for target in langs
        if target != queries[qid][0]
    }
    assert len(queries) == 1547 and len(records) == 1648
    existing = Counter((a, b) for _, a, b in records)
    planned = existing.copy()
    pairs = list(itertools.combinations(LANGS, 2))
    # Water fill unordered counts first; fill the smaller direction on every increment.
    for _ in range(4000 - len(queries)):
        a, b = min(pairs, key=lambda p: (planned[p] + planned[p[::-1]], p))
        way = min([(a, b), (b, a)], key=lambda p: (planned[p], p))
        planned[way] += 1
    for a, b in itertools.permutations(LANGS, 2):
        db.execute(
            "INSERT INTO quotas VALUES(?,?,?,?)",
            (a, b, existing[a, b], planned[a, b] - existing[a, b]),
        )
    assert all(planned[a, b] > 0 for a, b in itertools.permutations(LANGS, 2))
    assert Counter(planned[p] + planned[p[::-1]] for p in pairs) == {195: 16, 196: 4, 197: 1}
    print(
        "Directed additions:",
        {f"{a}->{b}": planned[a, b] - existing[a, b] for a, b in itertools.permutations(LANGS, 2)},
        flush=True,
    )
    return {pub for _, pub in queries.values()}


def legacy():
    index = {}
    with PAIRS.open() as stream:
        for row in csv.DictReader(stream):
            a, b = row["source_language"], row["target_language"]
            ah, bh = sha(row["source_text"]), sha(row["target_text"])
            if b < a:
                a, b, ah, bh = b, a, bh, ah
            index[row["doc_id"], a, b] = (
                row["example_id"],
                row["judge_model"],
                row["judge_verdict"],
                ah,
                bh,
            )
    return index


def select_pools(old, legacy_pairs):
    pools = defaultdict(list)

    def add(a, b, pa, pb, aid, kind, model, ta, tb):
        if ta == 3 and tb == 3:
            return
        rank = int(sha(aid)[:16], 16)
        item = (-rank, a, b, pa, pb, aid, kind, model)
        pool = pools[a, b, kind, ta, tb]
        if len(pool) < POOL_LIMIT:
            heapq.heappush(pool, item)
        elif item > pool[0]:
            heapq.heapreplace(pool, item)

    for pub, langs, values in table_rows("corpus", ["_id", "abstract_languages", "ipc_codes"]):
        if pub in old or len(langs or []) < 2:
            continue
        codes = compact_ipc(values)
        t = tier(codes)
        if t == 3 or any(c.startswith(EXCLUDED_IPC) for c in codes):
            continue
        for a, b in itertools.combinations(sorted(langs), 2):
            known = legacy_pairs.get((pub, a, b))
            if known and known[2] != "exact":
                continue
            if known:
                add(a, b, pub, pub, known[0], "within_exact", known[1], t, t)
            else:
                add(a, b, pub, pub, f"pub:abstract:{a}-{b}:{pub}", "within_unjudged", "", t, t)
    cols = [
        "source_doc_id",
        "target_doc_id",
        "source_language",
        "target_language",
        "example_id",
        "corpus_pair_status",
        "source_text_matches",
        "target_text_matches",
        "source_ipc_codes",
        "target_ipc_codes",
    ]
    for pa, pb, a, b, pid, status, matcha, matchb, ca, cb in table_rows("family_pairs", cols):
        if status != "exact" or not (matcha and matchb) or pa in old or pb in old:
            continue
        ca, cb = compact_ipc(ca), compact_ipc(cb)
        if any(c.startswith(EXCLUDED_IPC) for c in ca + cb):
            continue
        if b < a:
            a, b, pa, pb, ca, cb = b, a, pb, pa, cb, ca
        add(a, b, pa, pb, pid, "family_exact", FAMILY_MODEL, tier(ca), tier(cb))
    return [x for pool in pools.values() for x in pool]


def old_hashes(old):
    return {
        h
        for pub, h in table_rows("duplicate_abstracts", ["publication_id", "abstract_sha256"])
        if pub in old
    }


def load_cache(db, needed, olds):
    written = 0
    fields = ["_id", "ipc_codes", "abstract", "text", "title"]
    for path in sorted((DATA / "corpus").glob("*.parquet")):
        rows = []
        for batch in pq.ParquetFile(path).iter_batches(columns=fields, batch_size=4096):
            indices = [i for i, pub in enumerate(batch.column("_id").to_pylist()) if pub in needed]
            if not indices:
                continue
            slim = batch.take(arrow.array(indices))
            for row in slim.to_pylist():
                pub = row["_id"]
                ipc = row["ipc_codes"] or []
                norm = compact_ipc(ipc)
                if any(c.startswith(EXCLUDED_IPC) for c in norm):
                    continue
                langs = needed[pub]
                for lang in langs:
                    abstract = row["abstract"][lang] or ""
                    retrieval = row["text"][lang] or ""
                    if len(abstract.strip()) < 48 or abstract not in retrieval:
                        continue
                    h = sha(abstract)
                    if h in olds or RISK.search(abstract) or RISK.search(row["title"][lang] or ""):
                        continue
                    rows.append((pub, lang, json.dumps(ipc), tier(norm), abstract, retrieval, h))
            if len(rows) > 5000:
                db.executemany("INSERT INTO endpoints VALUES (?,?,?,?,?,?,?)", rows)
                written += len(rows)
                rows.clear()
        db.executemany("INSERT INTO endpoints VALUES (?,?,?,?,?,?,?)", rows)
        written += len(rows)
    return written


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    assert json.loads((PARENT / "work/verified.json").read_text())["revision"] == REV
    path = WORK / "candidates.sqlite"
    staging = WORK / f"candidates-build-{os.getpid()}.sqlite"
    db = sqlite3.connect(staging)
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA temp_store=FILE")
    db.executescript("""
        CREATE TABLE quotas(source_lang TEXT,target_lang TEXT,existing INTEGER,additions INTEGER,
                              PRIMARY KEY(source_lang,target_lang)) WITHOUT ROWID;
        CREATE TEMP TABLE endpoints(pub TEXT,lang TEXT,ipc TEXT,tier INTEGER,abstract TEXT,text TEXT,hash TEXT,
                                    PRIMARY KEY(pub,lang)) WITHOUT ROWID;
        CREATE TEMP TABLE pairs(pair_id TEXT PRIMARY KEY,lang_a TEXT,lang_b TEXT,pub_a TEXT,pub_b TEXT,
                                match_kind TEXT,judge_model TEXT,priority TEXT,required_a TEXT,required_b TEXT);
        CREATE TABLE candidates(pair_id TEXT PRIMARY KEY,lang_a TEXT,lang_b TEXT,pub_a TEXT,pub_b TEXT,
                                abstract_a TEXT,abstract_b TEXT,text_a TEXT,text_b TEXT,ipc_a TEXT,ipc_b TEXT,
                                tier_a INTEGER,tier_b INTEGER,match_kind TEXT,judge_model TEXT,priority TEXT,
                                hash_a TEXT,hash_b TEXT, UNIQUE(lang_a,lang_b,hash_a,hash_b));
    """)
    old = baseline(db)
    seen_legacy = legacy()
    pools = select_pools(old, seen_legacy)
    print("Indexed candidate edges before content filters:", len(pools), flush=True)
    needed = defaultdict(set)
    for rank, a, b, pa, pb, pid, kind, model in pools:
        needed[pa].add(a)
        needed[pb].add(b)
        ha, hb = seen_legacy[pa, a, b][3:] if kind == "within_exact" else (None, None)
        db.execute(
            "INSERT INTO pairs VALUES (?,?,?,?,?,?,?,?,?,?)",
            (pid, a, b, pa, pb, kind, model, f"{-rank:016x}", ha, hb),
        )
    print("Selected publications:", len(needed), flush=True)
    print("Eligible endpoints:", load_cache(db, needed, old_hashes(old)), flush=True)
    db.execute("""
        INSERT OR IGNORE INTO candidates
        SELECT p.pair_id,p.lang_a,p.lang_b,p.pub_a,p.pub_b,a.abstract,b.abstract,a.text,b.text,a.ipc,b.ipc,
               a.tier,b.tier,p.match_kind,p.judge_model,p.priority,a.hash,b.hash
        FROM pairs p JOIN endpoints a ON a.pub=p.pub_a AND a.lang=p.lang_a
                     JOIN endpoints b ON b.pub=p.pub_b AND b.lang=p.lang_b
        WHERE (p.required_a IS NULL OR (p.required_a=a.hash AND p.required_b=b.hash))
        AND a.hash<>b.hash
        ORDER BY CASE WHEN p.match_kind='within_unjudged' THEN 1 ELSE 0 END,a.tier+b.tier,p.priority
    """)
    for col in ["tier_a", "tier_b"]:
        db.execute(f"CREATE INDEX ix_{col} ON candidates(lang_a,lang_b,{col},match_kind,priority)")
    for a, b, n in db.execute(
        "SELECT source_lang,target_lang,additions FROM quotas WHERE additions>0"
    ):
        langs = sorted([a, b])
        side = "a" if a == langs[0] else "b"
        count = db.execute(
            f"SELECT count(*) FROM candidates WHERE lang_a=? AND lang_b=? AND tier_{side}<3", langs
        ).fetchone()[0]
        if count < n:
            raise ValueError(f"Too few eligible {a}->{b} candidates: {count} for {n} additions")
    db.commit()
    print(
        "Ready:",
        db.execute("SELECT count(*) FROM candidates").fetchone()[0],
        "candidates",
        flush=True,
    )
    db.close()
    staging.replace(path)


if __name__ == "__main__":
    main()
