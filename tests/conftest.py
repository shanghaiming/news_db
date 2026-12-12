import pytest
from news_db import config
from news_db.ingest import http
from news_db.store import schema


@pytest.fixture(autouse=True)
def _scratch_dirs(tmp_path, monkeypatch):
    # quota files, resume markers and caches always go to tmp, never to the real data/ tree
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(http, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(config, "FEATURES", tmp_path / "features")
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(config, "FINE_PACE", 0.0)   # no 20s pacing between fine groups in tests


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "RUNS", tmp_path / "data" / "runs")
    monkeypatch.setattr(http, "RUNS", tmp_path / "data" / "runs")
    monkeypatch.setattr(config, "DUCK_FILE", tmp_path / "data" / "news_db.duckdb")
    for k, v in schema.dir_layout(tmp_path / "data").items():
        config.PARQUET_DIRS[k] = v
    schema.init_store()
    yield
