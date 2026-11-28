import io
import time
import httpx
import pytest
from news_db.ingest import http


def _client(handler, **kw):
    transport = httpx.MockTransport(handler)
    return http.PoliteClient(rate=1000.0, transport=transport, **kw)


def test_get_retries_on_503():
    calls = {"n": 0}
    def handler(request):
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, text="ok")
    c = _client(handler, sleep=lambda s: None)
    assert c.get("https://a.test/x").text == "ok" and calls["n"] == 3


def test_robots_denied():
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private\n")
        return httpx.Response(200, text="x")
    c = _client(handler)
    with pytest.raises(httpx.HTTPError):
        c.get("https://a.test/private/1")


def test_robots_exempt_host(monkeypatch, tmp_path):
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /")
        return httpx.Response(200, text="x")
    monkeypatch.setattr(http, "RUNS", tmp_path)
    c = _client(handler)
    assert c.get("https://data.commoncrawl.org/crawl-data/x").text == "x"
    with pytest.raises(httpx.HTTPError):
        c.get("https://other.test/x")


def test_direct_hosts_bypass_proxy(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:2")
    made = []
    class FakeClient:
        def __init__(self, **kw):
            made.append(kw)
        def close(self):
            pass
    monkeypatch.setattr(http.httpx, "Client", FakeClient)
    c = http.PoliteClient(rate=1000.0)
    c._client_for("https://data.commoncrawl.org/x"); c._client_for("https://a.test/x")
    assert [m.get("proxy") for m in made] == ["http://127.0.0.1:2", None]
    c._client_for("https://data.commoncrawl.org/y")
    assert len(made) == 2


def test_daily_quota(monkeypatch, tmp_path):
    def handler(request):
        return httpx.Response(200, text="x")
    monkeypatch.setattr(http, "RUNS", tmp_path)
    c = _client(handler, daily_quota=2)
    c.get("https://a.test/1"); c.get("https://a.test/2")
    assert c.daily_count("a.test") == 2
    with pytest.raises(http.QuotaExceeded):
        c.get("https://a.test/3")


def test_download_streams(tmp_path):
    def handler(request):
        return httpx.Response(200, content=b"abc" * 1000)
    c = _client(handler)
    p = c.download("https://a.test/f.zip", tmp_path / "f.zip")
    assert p.stat().st_size == 3000


def test_env_proxy_skips_socks(monkeypatch):
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:2")
    assert http.env_proxy() == "http://127.0.0.1:2"
    monkeypatch.delenv("HTTPS_PROXY")
    assert http.env_proxy() is None
