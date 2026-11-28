import datetime as dt
import httpx
import pytest
from news_db import registry
from news_db.ingest import http, site_archive as sa

LIST = """<html><body><ul class="list">
<li><a href="/xwfb/202401/t20240102_123.html">央行开展1000亿逆回购</a><span>2024-01-02</span></li>
<li><a href="/xwfb/202401/t20240101_122.html">发布会纪要</a><span>2024年1月1日</span></li>
<li><a href="/xwfb/202312/t20231231_121.html">旧文</a><span>2023-12-31</span></li>
</ul><a href="https://www.pbc.gov.cn/xwfb/index_1.html">下一页</a></body></html>"""
DETAIL = """<html><body><h1>央行开展1000亿逆回购</h1><div class="content"><p>2024年1月2日，人民银行以利率招标方式开展了1000亿元逆回购操作。</p></div></body></html>"""


def _src(**params):
    return registry.Source(id="cn-pboc", layer="C", transport="site_archive", kind="official", cadence="weekly", start_date="2024-01-01",
                           params={"list_urls": ["https://www.pbc.gov.cn/xwfb/"], "item_selector": "ul.list li", "link_selector": "a",
                                   "title_selector": "a", "date_selector": "span", "body_selector": "div.content",
                                   "agency": "PBoC", "country": "CHN", "doc_type_map": {"xwfb": "statement"},
                                   "release_series_map": {"逆回购": "pboc_omo"}, "scheduled": False, **params})


def test_parse_date_variants():
    assert sa.parse_date("2024-01-02") == "2024-01-02"
    assert sa.parse_date("2024年1月1日") == "2024-01-01"
    assert sa.parse_date("发布时间：2024.03.05 10:00") == "2024-03-05"
    assert sa.parse_date("02/01/2024") == "2024-02-01"
    assert sa.parse_date("n/a") is None
    assert sa.date_from_url("http://paper.people.com.cn/rmrb/pc/content/202411/27/content_30012345.html") == "2024-11-27"


def test_extract_items_and_body():
    items = sa.extract_items(LIST, "https://www.pbc.gov.cn/xwfb/", _src().params)
    assert [i["url"] for i in items][0] == "https://www.pbc.gov.cn/xwfb/202401/t20240102_123.html"
    assert items[0]["date_text"] == "2024-01-02" and items[1]["date_text"] == "2024年1月1日"
    title, body = sa.extract_body(DETAIL, items[0]["url"], _src().params)
    assert title == "央行开展1000亿逆回购" and "1000亿元" in body


def test_paged_urls():
    assert list(sa.paged_urls("https://h/xwfb/", {"max_pages": 3})) == ["https://h/xwfb/", "https://h/xwfb/index_1.html", "https://h/xwfb/index_2.html"]
    assert list(sa.paged_urls("https://h/a.html", {})) == ["https://h/a.html"]


def test_fetch_official_rows_and_stop_on_old(monkeypatch):
    pages = {"https://www.pbc.gov.cn/xwfb/": LIST, "https://www.pbc.gov.cn/xwfb/index_1.html": LIST.replace("2024", "2023")}
    details = {"https://www.pbc.gov.cn/xwfb/202401/t20240102_123.html": DETAIL}
    def handler(request):
        u = str(request.url)
        if u in pages: return httpx.Response(200, text=pages[u], headers={"content-type": "text/html; charset=utf-8"})
        if u in details: return httpx.Response(200, text=details[u], headers={"content-type": "text/html; charset=utf-8"})
        return httpx.Response(200, text="<html><body><p>" + "正文" * 60 + "</p></body></html>", headers={"content-type": "text/html; charset=utf-8"})
    c = http.PoliteClient(rate=1000.0, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    rows = list(sa.fetch(_src(), dt.date(2024, 1, 1), dt.date(2024, 1, 31), client=c))
    assert len(rows) == 2
    assert rows[0]["extra"]["agency"] == "PBoC" and rows[0]["extra"]["doc_type"] == "statement"
    assert rows[0]["extra"]["release_series_id"] == "pboc_omo" and rows[0]["published_at"] == "2024-01-02"
    assert all(r["published_at"] >= "2024-01-01" for r in rows)


def test_fetch_series_table(monkeypatch):
    html = "<table><tr><th>指数</th><th>日期</th><th>本期</th></tr><tr><td>欧洲航线</td><td>2024-01-05</td><td>1,025.3</td></tr></table>"
    def handler(request): return httpx.Response(200, text=html)
    c = http.PoliteClient(rate=1000.0, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    s = registry.Source(id="scfi", layer="D", transport="site_archive", kind="series", cadence="weekly", start_date="2002-01-01",
                        params={"list_urls": ["https://en.sse.net.cn/indices/scfinew.jsp"], "series_id": "scfi", "freq": "weekly", "body_selector": "table"})
    rows = list(sa.fetch(s, dt.date(2024, 1, 1), dt.date(2024, 1, 31), client=c))
    assert rows[0]["series_id"] == "scfi.europe" and rows[0]["value"] == 1025.3
