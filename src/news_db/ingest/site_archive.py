import datetime as dt
import json
import re
from urllib.parse import urljoin
import trafilatura
from selectolax.lexbor import LexborHTMLParser
from news_db.ingest import loaders
from news_db.ingest.http import PoliteClient

SLUG_MAP = {"欧洲航线": "europe", "地中海航线": "mediterranean", "美西航线": "uswc", "美东航线": "usec", "综合指数": "composite"}
MIN_BODY = 20


MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}


def parse_date(text) -> str | None:
    if not text:
        return None
    t = re.sub(r"(发布时间|发布|时间|日期|[:：|\[\]])", " ", str(text)).replace("\xa0", " ").strip()
    m = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})", t)
    if m:
        return "%04d-%02d-%02d" % tuple(int(x) for x in m.groups())
    m = re.search(r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", t)
    if m:
        return "%04d-%02d-%02d" % tuple(int(x) for x in m.groups())
    m = re.search(r"(\d{1,2})[/ ](\d{1,2})[/ ,]+(\d{4})", t)
    if m:
        return "%04d-%02d-%02d" % (int(m.group(3)), int(m.group(1)), int(m.group(2)))
    # English month names ("Dec. 19, 2024", "Meeting on December 18 and 19, 2024")
    m = re.search(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s*(\d{1,2})(?:\s+and\s+\d{1,2})?\s*,?\s+(\d{4})", t, re.I)
    if m:
        return "%04d-%02d-%02d" % (int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2)))
    return None


def date_from_url(url: str) -> str | None:
    m = re.search(r"(\d{4})[-/]?(\d{2})[-/]?(\d{2})(?!\d)", url)
    return "-".join(m.groups()) if m else None


def extract_json_items(text: str, base_url: str, params: dict) -> list[dict]:
    """List items straight from a JSON payload when a site has no crawlable HTML list (e.g. treasury's news-data shards)."""
    spec = params["json_items"]
    data = json.loads(text)
    rows = data.get(spec.get("items_key", "items"), []) if isinstance(data, dict) else data
    out = []
    for it in rows:
        u = it.get(spec.get("url_key", "url")) or ""
        if not u:
            continue
        out.append({"url": urljoin(base_url, u), "title": str(it.get(spec.get("title_key", "title")) or "").strip(),
                    "date_text": it.get(spec.get("date_key", "date"))})
    return out


def foedb_items(c, params: dict, since: dt.date, until: dt.date) -> list[dict]:
    """Items from an ECB-style 'foedb' static JSON database, enumerated through its year index
    (the public list pages render client-side only). Record layout is row-major flattened per metadata.header."""
    base = params["foedb_base"].rstrip("/") + "/"
    ver = c.get(base + "versions.json").json()[0]
    root = f"{base}{ver['version']}/{ver['hash']}/"
    md = c.get(root + "metadata.json").json()
    hdr, cs, cg = md["header"], int(md["chunk_size"]), int(md["chunk_group_size"])
    wanted = set(range(since.year, until.year + 1))
    entries = [e for e in c.get(root + f"indexes/{params.get('foedb_year_field', 'year')}/index.json").json()
               if str(e.get("value", "")).isdigit() and int(e["value"]) in wanted]
    keep = None
    if params.get("foedb_type_names"):
        tb = params["foedb_types_base"].rstrip("/") + "/"
        tv = c.get(tb + "versions.json").json()[0]
        troot = f"{tb}{tv['version']}/{tv['hash']}/"
        tmd = c.get(troot + "metadata.json").json()
        thdr, tn = tmd["header"], len(tmd["header"])
        td = c.get(troot + "data/0/chunk_0.json").json()
        names = {dict(zip(thdr, td[i:i + tn]))["id_publication_type"]: dict(zip(thdr, td[i:i + tn]))["publication_name"]
                 for i in range(0, len(td), tn)}
        keep = {k for k, v in names.items() if v in set(params["foedb_type_names"])}
    out: list[dict] = []
    chunks: dict[int, list] = {}
    n = len(hdr)
    for e in entries:
        for first, last in zip(e["first_sort_id_per_chunk"], e["last_sort_id_per_chunk"]):
            for cid in range(first // cs, last // cs + 1):
                if cid not in chunks:
                    chunks[cid] = c.get(f"{root}data/{cid // cg}/chunk_{cid}.json").json()
                d = chunks[cid]
                for i in range(len(d) // n):
                    rec = dict(zip(hdr, d[i * n:(i + 1) * n]))
                    if keep is not None and rec.get("type") not in keep:
                        continue
                    if not rec.get("pub_timestamp"):
                        continue
                    u = next((x for x in (rec.get("documentTypes") or []) if str(x).endswith(".en.html")), None)
                    if not u:
                        continue
                    ds = dt.datetime.fromtimestamp(int(rec["pub_timestamp"]), dt.timezone.utc).date().isoformat()
                    out.append({"url": u if u.startswith("http") else urljoin(root, u),
                                "title": str((rec.get("publicationProperties") or {}).get("Title", "")).strip(),
                                "date_text": ds})
    return out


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
    ext = params.get("page_ext", "html")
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
        yield f"{stem}_{i}.{ext}"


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


def list_pages(c, list_url: str, d, p: dict, since=None, until=None):
    """Yield (base_url, items) for every list page behind one list_url (HTML, JSON or foedb-backed)."""
    if p.get("foedb_base"):
        yield "", foedb_items(c, p, since, until)
        return
    urls = list_pages_for_day(list_url, d, p) if d is not None else paged_urls(list_url, p)
    for u in urls:
        r = c.get(u)
        if r.status_code == 404:
            continue
        r.raise_for_status()
        items = extract_json_items(r.text, u, p) if p.get("json_items") else extract_items(r.text, u, p)
        yield u, items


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
                stop = False
                for u, items in list_pages(c, list_url, d, p, since, until):
                    if stop:
                        break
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
