import datetime as dt
import pytest
from news_db import config, resource
from news_db.store import io, schema
from news_db.ingest import base


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "RUNS", tmp_path / "data" / "runs")
    monkeypatch.setattr(config, "DUCK_FILE", tmp_path / "data" / "news_db.duckdb")
    for k, v in schema.dir_layout(tmp_path / "data").items():
        config.PARQUET_DIRS[k] = v
    schema.init_store()
    yield


def test_run_source_records_runs_and_watermark(store, monkeypatch):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    def fake_fetch(source, since, until):
        yield {"url": "https://x/1", "title": "A", "text": "body", "published_at": t}
        yield {"url": "https://x/2", "title": "B", "text": "body2", "published_at": t + dt.timedelta(days=1)}
    monkeypatch.setitem(base.TRANSPORTS, "api", fake_fetch)
    monkeypatch.setattr(base.registry, "load_registry", lambda path=None: {
        "guardian": base.registry.Source(id="guardian", layer="B", transport="api", cadence="weekly", start_date="2024-01-01")})
    res = base.run_source("guardian", since="2024-01-01", until="2024-01-31")
    assert res["status"] == "success" and res["records"] == 2
    rows = io.read_table("raw")
    assert len(rows) == 2 and rows[0]["kind"] == "article" and rows[0]["source_id"] == "guardian"
    assert all(r["raw_id"] for r in rows)
    wm = base.get_watermark("guardian")
    assert wm["last_published_at"] == t + dt.timedelta(days=1) and wm["last_success_at"] is not None
    runs = io.query_duck("ingest_runs")
    assert len(runs) == 1 and runs[0]["status"] == "success"


def test_run_source_failure_is_recorded(store, monkeypatch):
    def boom(source, since, until):
        raise RuntimeError("network down")
        yield
    monkeypatch.setitem(base.TRANSPORTS, "api", boom)
    monkeypatch.setattr(base.registry, "load_registry", lambda path=None: {
        "guardian": base.registry.Source(id="guardian", layer="B", transport="api", cadence="weekly", start_date="2024-01-01")})
    res = base.run_source("guardian")
    assert res["status"] == "failed" and "network down" in res["error"]
    assert io.query_duck("ingest_runs")[0]["status"] == "failed"


def test_run_source_blocks_robots_denied(store, monkeypatch):
    monkeypatch.setattr(base.registry, "load_registry", lambda path=None: {
        "cn-pboc": base.registry.Source(id="cn-pboc", layer="C", transport="site_archive", kind="official", cadence="weekly", start_date="2024-01-01", params={"robots_blocked": True})})
    res = base.run_source("cn-pboc")
    assert res["status"] == "blocked" and res["records"] == 0
    assert io.query_duck("ingest_runs")[0]["status"] == "blocked"
