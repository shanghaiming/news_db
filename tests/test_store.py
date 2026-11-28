import datetime as dt
import pytest
from news_db import config, resource
from news_db.store import io, schema


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "RUNS", tmp_path / "data" / "runs")
    monkeypatch.setattr(config, "DUCK_FILE", tmp_path / "data" / "news_db.duckdb")
    for k, v in schema.dir_layout(tmp_path / "data").items():
        config.PARQUET_DIRS[k] = v
    schema.init_store()
    yield


def test_write_read_dedupe_latest(store):
    t = dt.datetime(2024, 3, 5, tzinfo=dt.timezone.utc)
    rows = [
        {"article_id": "a1", "source_id": "guardian", "url": "https://x/1", "title": "T", "lead": None,
         "body": None, "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": "r1"},
        {"article_id": "a1", "source_id": "guardian", "url": "https://x/1", "title": "T", "lead": None,
         "body": None, "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t + dt.timedelta(days=1), "raw_id": "r1"},
    ]
    assert io.write_table("articles", rows) == 2
    assert (config.PARQUET_DIRS["articles"] / "y=2024" / "m=03").exists()
    got = io.read_table("articles", src=io.latest("articles", "article_id"))
    assert len(got) == 1 and got[0]["retrieved_at"] == t + dt.timedelta(days=1)
    io.write_table("article_scores", [
        {"article_id": "a1", "rule_score": 0.2, "rule_hits": "{}", "sub_topic_emb": None, "max_sim": 0.0,
         "relevant_score": 0.2, "stage": "rules", "updated_at": t},
        {"article_id": "a1", "rule_score": 0.2, "rule_hits": "{}", "sub_topic_emb": "energy", "max_sim": 0.8,
         "relevant_score": 0.8, "stage": "embedded", "updated_at": t + dt.timedelta(hours=1)},
    ])
    got = io.read_table("article_scores", src=io.latest("article_scores", "article_id"))
    assert len(got) == 1 and got[0]["stage"] == "embedded"


def test_write_table_flush_sentinel(store):
    t = dt.datetime(2024, 3, 5, tzinfo=dt.timezone.utc)
    def row(i):
        return {"article_id": f"a{i}", "source_id": "guardian", "url": f"https://x/{i}", "title": "T", "lead": None,
                "body": None, "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": f"r{i}"}
    assert io.write_table("articles", [row(1), io.FLUSH, row(2), io.FLUSH, row(3)]) == 3
    parts = list((config.PARQUET_DIRS["articles"] / "y=2024" / "m=03").glob("*.parquet"))
    assert len(parts) == 3
    assert sorted(r["article_id"] for r in io.read_table("articles")) == ["a1", "a2", "a3"]


def test_upsert_duck(store):
    io.upsert_duck("watermarks", [{"source_id": "guardian", "last_success_at": None, "last_published_at": None, "cursor": "c1"}], pk="source_id")
    io.upsert_duck("watermarks", [{"source_id": "guardian", "last_success_at": None, "last_published_at": None, "cursor": "c2"}], pk="source_id")
    rows = io.query_duck("watermarks")
    assert rows == [{"source_id": "guardian", "last_success_at": None, "last_published_at": None, "cursor": "c2"}]
