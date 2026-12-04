import datetime as dt
import hashlib
import os
import json
import uuid
from collections import defaultdict
import pyarrow as pa
import pyarrow.parquet as pq
from news_db import config
from news_db.store import schema


def hid(*parts) -> str:
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def to_utc(value) -> dt.datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, dt.datetime):
        d = value
    else:
        from dateutil import parser
        d = parser.parse(str(value))
    return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)


def _prepare(table: str, row: dict) -> dict:
    out = {}
    for f in schema.TABLES[table]:
        v = row.get(f.name)
        if f.name.endswith("_at") or f.name in ("event_date", "obs_date", "effective_date", "scheduled_date", "actual_date", "release_date"):
            v = to_utc(v)
        elif f.name == "keywords" and isinstance(v, list):
            v = json.dumps(v, ensure_ascii=False)
        elif f.name in ("rule_hits", "raw", "extra") and isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False)
        out[f.name] = v
    return out


def _date_key(table: str, row: dict) -> str:
    d = row[schema.DATE_COL[table]]
    return f"y={d.year}/m={d.month:02d}" if d else "y=unknown/m=00"


BATCH = 50_000
FLUSH = object()   # yield this from a row iterator to force buffered rows to disk before it resumes


def _write_partition(table: str, key: str, rs: list[dict]) -> None:
    sch = schema.TABLES[table]
    arrays = {f.name: [r[f.name] for r in rs] for f in sch}
    t = pa.Table.from_pydict(arrays, schema=sch)
    dest = config.PARQUET_DIRS[table] / key
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / f"part-{uuid.uuid4().hex[:8]}.parquet"
    tmp = final.with_suffix(".parquet.tmp")
    pq.write_table(t, tmp, compression="zstd")
    os.replace(tmp, final)   # a killed worker must never leave a half-written parquet behind


def write_table(table: str, rows) -> int:
    """Streams rows to partitioned parquet, flushing every BATCH rows so memory stays bounded."""
    buckets = defaultdict(list)
    n = 0

    def flush():
        for key, rs in buckets.items():
            _write_partition(table, key, rs)
        buckets.clear()

    for r in rows:
        if r is FLUSH:
            flush()
            continue
        r = _prepare(table, r)
        buckets[_date_key(table, r)].append(r)
        n += 1
        if n % BATCH == 0:
            flush()
    flush()
    return n


def read_table(table: str, where: str = "TRUE", src: str | None = None, limit: int | None = None) -> list[dict]:
    con = schema.resource_duck()
    try:
        sql = f"SELECT * FROM {src or table} WHERE {where}" + (f" LIMIT {limit}" if limit else "")
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        con.close()


def latest(table: str, key: str) -> str:
    order = "updated_at" if table == "article_scores" else ("created_at" if table == "coarse" else "retrieved_at")
    return f"(SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY {key} ORDER BY {order} DESC) AS _rn FROM {table}) WHERE _rn = 1)"


def upsert_duck(table: str, rows: list[dict], pk: str) -> None:
    con = schema.resource_duck()
    try:
        con.execute("BEGIN")
        for r in rows:
            cols = list(r)
            con.execute(f"DELETE FROM {table} WHERE {pk} = ?", [r[pk]])
            con.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})", [r[c] for c in cols])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def query_duck(table: str, where: str = "TRUE") -> list[dict]:
    con = schema.resource_duck()
    try:
        cur = con.execute(f"SELECT * FROM {table} WHERE {where}")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        con.close()


def iter_chunks(table: str, where: str, chunk: int):
    con = schema.resource_duck()
    try:
        cur = con.execute(f"SELECT * FROM {table} WHERE {where}")
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                return
            yield [dict(zip(cols, r)) for r in rows]
    finally:
        con.close()
