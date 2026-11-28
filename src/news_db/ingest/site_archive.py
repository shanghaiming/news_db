import datetime as dt
import re
from urllib.parse import urljoin
import trafilatura
from selectolax.lexbor import LexborHTMLParser
from news_db.ingest import loaders
from news_db.ingest.http import PoliteClient

SLUG_MAP = {"欧洲航线": "europe", "地中海航线": "mediterranean", "美西航线": "uswc", "美东航线": "usec", "综合指数": "composite"}
MIN_BODY = 20


def parse_date(text) -> str | None:
    if not text:
        return None
    t = re.sub(r"(发布时间|发布|时间|日期|[:：|\[\]])", " ", str(text)).strip()
    m = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})", t)
    if m:
        return "%04d-%02d-%02d" % tuple(int(x) for x in m.groups())
    m = re.search(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", t)
    if m:
        return "%04d-%02d-%02d" % tuple(int(x) for x in m.groups())
    m = re.search(r"(\d{1,2})[/ ](\d{1,2})[/ ,]+(\d{4})", t)
    if m:
        return "%04d-%02d-%02d" % (int(m.group(3)), int(m.group(1)), int(m.group(2)))
    return None


def date_from_url(url: str) -> str | None:
    m = re.search(r"(\d{4})[-/]?(\d{2})[-/]?(\d{2})(?!\d)", url)
    return "-".join(m.groups()) if m else None


def extract_items(html: str, base_url: str, params: dict) -> list[dict]:
    tree = LexborHTMLParser(html)
    items = []
    if params.get("item_selector"):
        for node in tree.css(params["item_selector"]):
            a = node.css_first(params.get("link_selector", "a"))
            if a is None or "href" not in a.attributes:
                continue
            tnode = node.css_first(params["title_selector"]) if params.get("title_selector") else a
            dnode = node.css_first(params["date_selector"]) if params.get("date_selector") else None
            items.append({"url": urljoin(base_url, a.attributes["href"]), "title": (tnode.text() if tnode else "").strip(),
                          "date_text": dnode.text() if dnode else None})
        return items
    rx = re.compile(params["item_href_re"])
    seen = set()
    for a in tree.css("a"):
        href = a.attributes.get("href")
        if not href:
            continue
        full = urljoin(base_url, href)
        if full in seen or not rx.search(full):
            continue
        seen.add(full)
        items.append({"url": full, "title": a.text().strip(), "date_text": None})
    return items


def extract_body(html: str, url: str, params: dict) -> tuple[str, str]:
    tree = LexborHTMLParser(html)
    for n in tree.css("script, style, noscript, nav, footer"):
        n.decompose()
    tnode = (tree.css_first(params["title_selector"]) if params.get("title_selector") else None) or tree.css_first("h1")
    title = tnode.text().strip() if tnode else ""
    for sel in (s.strip() for s in params["body_selector"].split(",")):
        node = tree.css_first(sel) if sel else None
        if node is not None and len(node.text()) > MIN_BODY:
            return title, re.sub(r"[ \t]+\n", "\n", node.text(separator="\n")).strip()
    doc = trafilatura.bare_extraction(html, url=url, include_comments=False, output_format="python")
    if doc is not None:
        return (doc.title or title or "").strip(), (doc.text or "").strip()
    body = tree.css_first("body")
    return title, body.text(separator="\n").strip() if body else ""


def paged_urls(list_url: str, params: dict):
    max_pages = int(params.get("max_pages", 100))
    if list_url.endswith("/"):
        yield list_url
        stem = list_url + "index"
    elif list_url.endswith("index.html"):
        yield list_url
        stem = list_url[: -len("index.html")]
    else:
        yield list_url
        return
    for i in range(1, max_pages):
        yield f"{stem}_{i}.html"


def _doc_type(url: str, mapping: dict) -> str | None:
    for key, val in mapping.items():
        if key in url:
            return val
    return None


def _series_id(title: str, mapping: dict) -> str | None:
    for pattern, sid in mapping.items():
        if re.search(pattern, title):
            return sid
    return None


def _row(source, url, title, body, ds, params):
    extra = {"lead": None}
    if source.kind == "official":
        extra.update(agency=params.get("agency"), country=params.get("country"), doc_type=_doc_type(url, params.get("doc_type_map", {})),
                     release_series_id=_series_id(title, params.get("release_series_map", {})), scheduled=bool(params.get("scheduled")))
    return {"url": url, "title": title, "text": body, "published_at": ds, "extra": extra}


def parse_series_table(html: str, params: dict, source):
    tree = LexborHTMLParser(html)
    for tr in tree.css("table tr"):
        cells = [td.text().strip() for td in tr.css("td")]
        if len(cells) < 3:
            continue
        ds = parse_date(cells[1])
        v = loaders._f(cells[2].replace(",", ""))
        if not ds or v is None:
            continue
        name = SLUG_MAP.get(cells[0]) or re.sub(r"[^A-Za-z0-9]+", "_", cells[0]).strip("_").lower() or "value"
        yield {"series_id": f"{params['series_id']}.{name}", "freq": params["freq"], "obs_date": ds, "value": v,
               "release_date": None, "vintage": "v1", "unit": None, "source_id": source.id}


def _item_date(it: dict, d: dt.date | None, params: dict) -> str | None:
    if params.get("date_from") == "list_url":
        return d.isoformat() if d else date_from_url(it["url"])
    return parse_date(it["date_text"]) or date_from_url(it["url"]) or (d.isoformat() if d else None)


def expand_list_urls(urls: list[str], since: dt.date, until: dt.date):
    for u in urls:
        if "{year" in u:
            for y in range(since.year, until.year + 1):
                yield u.replace("{year}", str(y))
        else:
            yield u


def fetch(source, since: dt.date, until: dt.date, client=None):
    c = client or PoliteClient(rate=source.rate or 1.0)
    p = source.params
    try:
        if source.kind == "series":
            for u in p["list_urls"]:
                r = c.get(u)
                r.raise_for_status()
                yield from parse_series_table(r.text, p, source)
            return
        list_urls = list(expand_list_urls(p["list_urls"], since, until))
        daily = any("{date" in u for u in list_urls)
        dates = [since + dt.timedelta(days=i) for i in range((until - since).days + 1)] if daily else [None]
        seen: set[str] = set()
        for d in dates:
            for list_url in list_urls:
                urls = list_pages_for_day(list_url, d, p) if d is not None else paged_urls(list_url, p)
                stop = False
                for u in urls:
                    if stop:
                        break
                    r = c.get(u)
                    if r.status_code == 404:
                        continue
                    r.raise_for_status()
                    items = extract_items(r.text, u, p)
                    if not items:
                        break
                    for it in items:
                        if it["url"] in seen:
                            continue
                        seen.add(it["url"])
                        ds = _item_date(it, d, p)
                        if not ds or ds < since.isoformat() or ds > until.isoformat():
                            continue
                        det = c.get(it["url"])
                        if det.status_code != 200:
                            continue
                        title, body = extract_body(det.text, it["url"], p)
                        if len(body) >= 30:
                            yield _row(source, it["url"], title or it["title"], body, ds, p)
                    if d is None and all((parse_date(i["date_text"]) or "9999-12-31") < since.isoformat() for i in items):
                        stop = True
    finally:
        if client is None:
            c.close()


def list_pages_for_day(list_url: str, d: dt.date, params: dict) -> list[str]:
    if "{page" in list_url:
        a, b = params.get("list_range", [1, 1])
        return [list_url.format(date=d, page=n) for n in range(int(a), int(b) + 1)]
    return [list_url.format(date=d)]
