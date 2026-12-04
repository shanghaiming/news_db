import datetime as dt
import logging
from news_db import config, registry, resource
from news_db.ingest import api, bigquery, bulk_file, ccnews, hf_shards, site_archive
from news_db.store import io

log = logging.getLogger("news_db.ingest")
TRANSPORTS = {"bulk_file": bulk_file.fetch, "api": api.fetch, "bigquery": bigquery.fetch, "site_archive": site_archive.fetch, "ccnews": ccnews.fetch, "hf_shards": hf_shards.fetch}
TARGET_TABLES = {"events_coded", "series"}


def route_rows(source, rows):
    now = io.now_utc()
    for r in rows:
        if r is io.FLUSH:   # streaming transports' flush marker must reach write_table untouched
            yield r
            continue
        if source.target in TARGET_TABLES:
            yield r
            continue
        r.setdefault("source_id", source.id)
        r["kind"] = source.kind
        r["retrieved_at"] = now
        r["raw_id"] = io.hid(source.id, r.get("url"), r.get("published_at"))
        yield r


def _parse_date(s, default):
    if not s:
        return default
    return dt.date.fromisoformat(str(s)[:10])


def get_watermark(source_id: str) -> dict:
    rows = io.query_duck("watermarks", f"source_id = '{source_id}'")
    wm = rows[0] if rows else {"source_id": source_id, "last_success_at": None, "last_published_at": None, "cursor": None}
    for k in ("last_success_at", "last_published_at"):
        wm[k] = io.to_utc(wm.get(k))   # DuckDB TIMESTAMP comes back naive UTC; make it aware
    return wm


def set_watermark(source_id: str, **fields) -> None:
    wm = get_watermark(source_id)
    wm.update(fields)
    io.upsert_duck("watermarks", [wm], pk="source_id")


def run_source(source_id: str, since: str | None = None, until: str | None = None) -> dict:
    src = registry.load_registry()[source_id]
    resource.check(need_ram_gb=1.0)
    today = dt.date.today()
    wm = get_watermark(source_id)
    start = _parse_date(since, None) or _parse_date(wm.get("last_published_at"), None) or _parse_date(src.start_date, today)
    # month/year-granular archive transports (ccnews, hf_shards) must not let the -2 day buffer pull in
    # the previous month — or, for a Jan-1 start, the previous year's shards
    since_d = start if src.transport in ("ccnews", "hf_shards") else start - dt.timedelta(days=2)
    until_d = _parse_date(until, today)
    if src.end_date:
        until_d = min(until_d, _parse_date(src.end_date, today))   # archives that stop at a fixed date
    run_id = io.hid(source_id, io.now_utc().isoformat())
    started = io.now_utc()
    io.upsert_duck("ingest_runs", [{"run_id": run_id, "source_id": source_id, "started_at": started, "finished_at": None,
                                    "status": "running", "records": 0, "error": None}], pk="run_id")
    if missing := registry.missing_env(src):
        return _finish(run_id, source_id, started, 0, "failed", f"missing env {missing}")
    if src.params.get("robots_blocked"):
        return _finish(run_id, source_id, started, 0, "blocked", "site robots.txt forbids crawling; needs a wayback transport")
    if src.params.get("blocked"):
        local = list(config.RAW_DL.glob(f"{source_id}/{src.params['local_dir']}")) if src.params.get("local_dir") else []
        if not local:
            return _finish(run_id, source_id, started, 0, "blocked", str(src.params["blocked"]))
    if until_d < since_d:
        return _finish(run_id, source_id, started, 0, "success", None)
    try:
        rows = route_rows(src, TRANSPORTS[src.transport](src, since_d, until_d))
        table = src.target if src.target in TARGET_TABLES else "raw"
        n = io.write_table(table, rows)
        max_pub = until_d if src.transport == "ccnews" else _max_published(table, source_id)
        fields = {"last_success_at": io.now_utc(), "cursor": None}
        if max_pub or n:   # a run that wrote nothing must not pull the watermark forward (e.g. a parser bug found later)
            fields["last_published_at"] = max_pub or until_d
        set_watermark(source_id, **fields)
        return _finish(run_id, source_id, started, n, "success", None, max_pub=max_pub, since=since_d.isoformat(), until=until_d.isoformat())
    except Exception as e:  # noqa: BLE001
        log.exception("source %s failed", source_id)
        return _finish(run_id, source_id, started, 0, "failed", str(e)[:2000])


def _max_published(table: str, source_id: str) -> dt.datetime | None:
    con = resource.duck_connect()
    try:
        if table == "raw":
            col, where = "published_at", f"source_id = '{source_id}'"
        elif table == "events_coded":
            col, where = "event_date", f"scheme = '{_scheme(source_id)}'"
        else:
            col, where = "obs_date", f"source_id = '{source_id}'"
        return con.execute(f"SELECT max({col}) FROM {table} WHERE {where}").fetchone()[0]
    finally:
        con.close()


def _scheme(source_id: str) -> str:
    return {"gdelt1-events": "gdelt1", "gdelt2-agg": "gdelt2", "icews": "icews", "gta": "gta", "ucdp-ged": "ucdp", "gsdb": "gsdb"}.get(source_id, source_id)


def _finish(run_id, source_id, started, n, status, error, **extra) -> dict:
    io.upsert_duck("ingest_runs", [{"run_id": run_id, "source_id": source_id, "started_at": started, "finished_at": io.now_utc(),
                                    "status": status, "records": n, "error": error}], pk="run_id")
    return {"run_id": run_id, "status": status, "records": n, "error": error, **extra}


def run_many(source_ids: list[str], **kw) -> list[dict]:
    return [run_source(s, **kw) for s in source_ids]
