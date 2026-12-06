import datetime as dt
import gzip
import io
from types import SimpleNamespace
import httpx
import pytest
from warcio.archiveiterator import ArchiveIterator
from warcio.warcwriter import WARCWriter
from warcio.statusandheaders import StatusAndHeaders
from news_db.ingest import ccnews, http
from news_db.store import io as store_io

HTML = ("<html><head><title>OPEC+ agrees to cut output by 1.2 million bpd</title></head><body><article>"
        + "".join(f"<p>Oil prices rose after producers agreed to deepen cuts, paragraph {i} says demand may tighten next quarter.</p>" for i in range(8))
        + "</article></body></html>").encode()
DOMAINS = {"theguardian.com": "guardian", "nytimes.com": "nyt", "bbc.co.uk": "bbc"}
ARTICLE = "https://www.theguardian.com/business/2024/jan/02/opec-cut"
PATHS = ("crawl-data/CC-NEWS/2024/01/CC-NEWS-20240101003000-00000.warc.gz\n"
         "crawl-data/CC-NEWS/2024/01/CC-NEWS-20240101013000-00001.warc.gz\n")
WARC_URLS = ["https://data.commoncrawl.org/" + p for p in PATHS.split()]


def _warc(path):
    with open(path, "wb") as f:
        writer = WARCWriter(f, gzip=True)
        for uri in [ARTICLE, "https://example.org/other"]:
            http_headers = StatusAndHeaders("200 OK", [("Content-Type", "text/html"), ("Content-Length", str(len(HTML)))])
            record = writer.create_warc_record(uri, "response", payload=io.BytesIO(HTML), http_headers=http_headers, warc_headers_dict={"WARC-Date": "2024-01-02T10:00:00Z"})
            writer.write_record(record)
    return path


def test_outlet_suffix_match():
    assert ccnews.outlet_for("www.theguardian.com", DOMAINS) == "guardian"
    assert ccnews.outlet_for("nytimes.com", DOMAINS) == "nyt"
    assert ccnews.outlet_for("guardian.example.com", DOMAINS) is None


def test_months_between_clamped():
    assert list(ccnews.months_between(dt.date(2016, 1, 1), dt.date(2016, 10, 15))) == [(2016, 8), (2016, 9), (2016, 10)]


def test_iter_records_filters_and_extracts(tmp_path):
    p = _warc(tmp_path / "x.warc.gz")
    with open(p, "rb") as f:
        recs = list(ccnews.iter_records(f, DOMAINS))
    assert len(recs) == 1
    outlet, uri, date, body = recs[0]
    assert outlet == "guardian" and date == "2024-01-02T10:00:00Z" and body == HTML
    row = ccnews.to_row(outlet, uri, date, body)
    assert row["source_id"] == "guardian" and "OPEC+" in row["title"] and len(row["text"]) > 500 and row["url"] == uri


def _client(warc_bytes: bytes):
    hits = []

    def handler(request):
        if request.url.path.endswith("warc.paths.gz"):
            if "2024/02" in request.url.path:
                return httpx.Response(404)
            return httpx.Response(200, content=gzip.compress(PATHS.encode()))
        hits.append(str(request.url))
        return httpx.Response(200, content=warc_bytes, headers={"content-type": "binary/octet-stream"})

    c = http.PoliteClient(rate=1000.0, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    return c, hits


def test_month_list_reads_paths_manifest():
    c, _ = _client(b"")
    assert ccnews.month_list(c, 2024, 1) == WARC_URLS
    assert ccnews.month_list(c, 2024, 2) == []


def test_fetch_streams_and_resumes_per_file(tmp_path, monkeypatch):
    monkeypatch.setattr(ccnews, "FLUSH_EVERY", 1)
    c, hits = _client(_warc(tmp_path / "x.warc.gz").read_bytes())
    src = SimpleNamespace(params={"domain_map": DOMAINS})
    out = list(ccnews.fetch(src, dt.date(2024, 1, 1), dt.date(2024, 1, 31), client=c))
    rows = [r for r in out if r is not store_io.FLUSH]
    assert [r["url"] for r in rows] == [ARTICLE, ARTICLE] and out.count(store_io.FLUSH) == 2
    assert hits == WARC_URLS
    done = tmp_path / "runs" / "ccnews_done.txt"
    assert done.read_text().split() == WARC_URLS
    hits.clear()
    assert list(ccnews.fetch(src, dt.date(2024, 1, 1), dt.date(2024, 1, 31), client=c)) == []
    assert hits == []


def test_guarded_reconnects_on_trickle(monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr(ccnews.time, "monotonic", lambda: clock["t"])
    # 1 MB every 10 s: 30 s into the stream only 3 MB arrived -> trickle; a fast stream passes through
    slow = (clock.__setitem__("t", clock["t"] + 10) or b"x" * (1 << 20) for _ in range(10))
    with pytest.raises(ccnews._Trickle):
        list(ccnews._guarded(slow, 0.0))
    fast = (b"x" * (1 << 20) for _ in range(50))
    assert sum(len(c) for c in ccnews._guarded(fast, 0.0)) == 50 << 20
