import datetime as dt
import json
import httpx
import pytest
from news_db import registry
from news_db.ingest import api, http


def _src(api, target=None, params=None, env=None):
    return registry.Source(id="t", layer="D" if target else "B", transport="api", api=api, cadence="weekly",
                           start_date="2024-01-01", target=target, params=params or {}, env_key=env, rate=1000.0)


def _client(routes):
    def handler(request):
        for prefix, payload in routes:
            if str(request.url).startswith(prefix):
                return httpx.Response(200, json=payload)
        return httpx.Response(404, text=str(request.url))
    return http.PoliteClient(rate=1000.0, transport=httpx.MockTransport(handler), sleep=lambda s: None)


def test_guardian_two_windows(monkeypatch):
    monkeypatch.setenv("K", "x")
    pages = {"n": 0}
    def handler(request):
        pages["n"] += 1
        return httpx.Response(200, json={"response": {"status": "ok", "pages": 1, "total": 1, "results": [
            {"webUrl": f"https://www.theguardian.com/world/2024/jan/0{pages['n']}", "webTitle": "T", "webPublicationDate": "2024-01-0%dT10:00:00Z" % pages["n"],
             "fields": {"headline": "H", "bodyText": "body", "trailText": "lead"}, "tags": [{"id": "world/china"}]}]}})
    c = http.PoliteClient(rate=1000.0, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    s = _src("guardian", params={"tag": "world"}, env="K")
    rows = list(api.guardian(s, dt.date(2024, 1, 1), dt.date(2024, 2, 15), client=c))
    assert len(rows) == 2 and rows[0]["extra"]["lead"] == "lead" and rows[0]["extra"]["keywords"] == ["world/china"]


def test_nyt_paginates_per_day(monkeypatch):
    monkeypatch.setenv("K", "x")
    calls = []
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /")
        page = int(request.url.params["page"])
        calls.append((request.url.params["begin_date"], page))
        docs = [{"web_url": f"https://www.nytimes.com/2024/01/01/{page}", "headline": {"main": f"T{page}"},
                 "lead_paragraph": "L", "abstract": "A", "pub_date": "2024-01-01T05:00:00+00:00",
                 "keywords": [{"value": "Oil"}], "section_name": "Business", "type_of_material": "News"}] if page == 0 else []
        return httpx.Response(200, json={"response": {"docs": docs}})
    c = http.PoliteClient(rate=1000.0, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    s = _src("nyt", params={"fq": 'section_name:("Business")'}, env="K")
    rows = list(api.nyt(s, dt.date(2024, 1, 1), dt.date(2024, 1, 1), client=c))
    assert len(rows) == 1 and rows[0]["extra"]["keywords"] == ["Oil"] and calls == [("20240101", 0), ("20240101", 1)]


def test_fred_skips_missing_values(monkeypatch):
    monkeypatch.setenv("K", "x")
    c = _client([("https://api.stlouisfed.org/fred/series/observations", {"observations": [
        {"date": "2024-01-01", "value": "7.1"}, {"date": "2024-01-02", "value": "."}]})])
    s = _src("fred", target="series", params={"series": ["DEXCHUS"], "freq": "daily"}, env="K")
    rows = list(api.fred(s, dt.date(2024, 1, 1), dt.date(2024, 1, 31), client=c))
    assert rows == [{"series_id": "fred.DEXCHUS", "freq": "daily", "obs_date": "2024-01-01", "value": 7.1,
                     "release_date": None, "vintage": "v1", "unit": None, "source_id": "t"}]


def test_eia_and_comtrade(monkeypatch):
    monkeypatch.setenv("K", "x")
    c = _client([
        ("https://api.eia.gov/v2/petroleum/stoc/wceus/data", {"response": {"data": [
            {"period": "2024-01", "value": 420000.0, "series": "WCESTUS1", "series-description": "Crude ending stocks"}]}}),
        ("https://comtradeapi.un.org/public/v1/preview/C/A/HS", {"data": [
            {"reporterCode": 156, "partnerCode": 0, "flowCode": "X", "period": 2024, "primaryValue": 3.5e12}]}),
    ])
    s = _src("eia", target="series", params={"routes": [{"path": "petroleum/stoc/wceus", "series": ["WCESTUS1"]}], "freq": "monthly"}, env="K")
    rows = list(api.eia(s, dt.date(2024, 1, 1), dt.date(2024, 12, 31), client=c))
    assert rows[0]["series_id"] == "eia.petroleum_stoc_wceus.WCESTUS1" and rows[0]["obs_date"] == "2024-01-01"
    s = _src("comtrade", target="series", params={"reporters": [156], "partners": [0], "freq": "A"})
    rows = list(api.comtrade(s, dt.date(2024, 1, 1), dt.date(2024, 12, 31), client=c))
    assert rows[0]["series_id"] == "comtrade.156.X.0" and rows[0]["value"] == 3.5e12
