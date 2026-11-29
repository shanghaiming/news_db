import datetime as dt
import shutil

import pyarrow as pa
import pyarrow.parquet as pq

from news_db import registry
from news_db.ingest import hf_shards
from news_db.store import io

DM = {"zeit.de": "zeit", "bbc.com": "bbc"}


def _src():
    return registry.Source(id="ccnews-hf", layer="B", transport="hf_shards", cadence="monthly",
                           start_date="2016-08-01", target="raw", kind="article",
                           params={"domain_map": DM})


def test_fetch_filters_maps_and_resumes(tmp_path, monkeypatch):
    t = pa.table({
        "requested_url": ["https://zeit.de/a", "https://zeit.de/short", "https://bbc.com/b", "https://other.example/x"],
        "article_title": ["Zeit A", "Zeit Short", "BBC B", "Other"],
        "plain_text": ["x" * 250, "y" * 10, "z" * 250, "w" * 250],
        "published_date": ["2020-05-01", "2020-05-02", "2020-05-05", "2020-05-06"],
        "publisher": ["zeit.de", "zeit.de", "bbc.com", "other.example"],
        "language": ["de", "de", "en", "fr"],
    })
    p = tmp_path / "2016_0000.parquet"
    pq.write_table(t, str(p))
    monkeypatch.setattr(hf_shards, "repo_files", lambda: [{"path": "2016_0000.parquet", "size": 1}])

    def fake_download(url, tmp):
        shutil.copy(str(p), tmp)
        return tmp

    monkeypatch.setattr(hf_shards, "download_shard", fake_download)
    out = list(hf_shards.fetch(_src(), dt.date(2016, 8, 1), dt.date(2017, 1, 1)))
    rows = [r for r in out if r is not io.FLUSH]
    assert [r["source_id"] for r in rows] == ["zeit", "bbc"]
    assert rows[0]["url"] == "https://zeit.de/a"
    assert rows[0]["published_at"] == "2020-05-01"
    assert rows[0]["extra"]["lang"] == "de"
    assert rows[0]["extra"]["host"] == "zeit.de"
    assert out[-1] is io.FLUSH
    done = hf_shards.config.RUNS / hf_shards.DONE_FILE
    assert done.read_text().split() == ["2016_0000.parquet"]
    out2 = list(hf_shards.fetch(_src(), dt.date(2016, 8, 1), dt.date(2017, 1, 1)))
    assert out2 == []


def test_resolve_cols_accepts_alternate_names():
    got = hf_shards.resolve_cols(["requested_url", "plain_text", "publisher", "title", "published_date", "language"])
    assert got["url"] == "requested_url" and got["text"] == "plain_text" and got["domain"] == "publisher"
    assert hf_shards.resolve_cols(["url", "text", "domain"]) == {"url": "url", "text": "text", "domain": "domain"}
    assert hf_shards.resolve_cols(["nonsense"]) is None
