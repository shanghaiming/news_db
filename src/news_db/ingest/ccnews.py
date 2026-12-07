import datetime as dt
import gzip
import logging
import time
from urllib.parse import urlparse
import httpx
import trafilatura
from selectolax.lexbor import LexborHTMLParser
from warcio.archiveiterator import ArchiveIterator
from news_db import config
from news_db.ingest.http import PoliteClient
from news_db.store import io

log = logging.getLogger("news_db.ingest.ccnews")
BASE = "https://data.commoncrawl.org/"
MAX_BODY = 2 * 1024 * 1024
MIN_TEXT = 200
FIRST_MONTH = (2016, 8)
DONE_FILE = "ccnews_done.txt"   # under config.RUNS: WARC URLs fully streamed, so an interrupted run resumes after them
FLUSH_EVERY = 12                # WARC files (~12 GB) between a durable flush and the done-marker that follows it
ATTEMPTS = 6
FILE_DEADLINE = 5400            # hard cap per attempt (2 GB at the 400 KB/s floor ≈ 85 min)
TRICKLE_BYTES, TRICKLE_SECS = 12 << 20, 30   # < 400 KB/s: reconnect at once (healthy streams do 1.8-2.5 MB/s; 1 GB must fit the deadline)


class _Trickle(httpx.ReadError):
    pass


def _guarded(chunks, started: float):
    """Byte stream with a per-attempt deadline and a trickle floor (a fresh connection is usually fast)."""
    t_mark, got = None, 0
    for chunk in chunks:
        now = time.monotonic()
        if now - started > FILE_DEADLINE:
            raise httpx.ReadError(f"file exceeded {FILE_DEADLINE}s")
        if t_mark is None:
            t_mark, got = now, 0
        got += len(chunk)
        if got >= TRICKLE_BYTES:
            t_mark, got = now, 0          # window satisfied, start a new one
        elif now - t_mark >= TRICKLE_SECS:
            raise _Trickle(f"trickle: fewer than {TRICKLE_BYTES} B in {TRICKLE_SECS}s")
        yield chunk


def months_between(since: dt.date, until: dt.date):
    y, m = max((since.year, since.month), FIRST_MONTH)
    while (y, m) <= (until.year, until.month):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def month_list(client, year: int, month: int) -> list[str]:
    """WARC URLs of one CC-NEWS month from its warc.paths.gz manifest (anonymous bucket listing is disabled)."""
    r = client.get(f"{BASE}crawl-data/CC-NEWS/{year:04d}/{month:02d}/warc.paths.gz")
    if r.status_code == 404:
        return []
    r.raise_for_status()
    lines = gzip.decompress(r.content).decode("utf-8").splitlines()
    return [BASE + line.strip() for line in lines if line.strip().endswith(".warc.gz")]


def outlet_for(host: str, domain_map: dict) -> str | None:
    parts = host.lower().split(".")
    for i in range(len(parts)):
        hit = domain_map.get(".".join(parts[i:]))
        if hit:
            return hit
    return None


class _Reader:
    """Minimal file-like view over an iterator of byte chunks (warcio needs .read/.tell)."""
    def __init__(self, chunks):
        self._it, self._buf, self._pos = iter(chunks), b"", 0

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            data, self._buf = self._buf + b"".join(self._it), b""
        else:
            while len(self._buf) < n:
                try:
                    self._buf += next(self._it)
                except StopIteration:
                    break
            data, self._buf = self._buf[:n], self._buf[n:]
        self._pos += len(data)
        return data

    def tell(self) -> int:
        return self._pos


def iter_records(stream, domain_map: dict):
    if not hasattr(stream, "read"):
        stream = _Reader(stream)
    for rec in ArchiveIterator(stream):
        if rec.rec_type != "response":
            continue
        ctype = (rec.http_headers.get_header("Content-Type") or "") if rec.http_headers else ""
        if ctype and "html" not in ctype.lower():   # feeds, images, pdfs on panel domains
            continue
        uri = rec.rec_headers.get_header("WARC-Target-URI") or ""
        outlet = outlet_for(urlparse(uri).netloc, domain_map)
        if not outlet:
            continue
        yield outlet, uri, rec.rec_headers.get_header("WARC-Date"), rec.content_stream().read(MAX_BODY)


def _html_title(body: bytes) -> str:
    try:
        tree = LexborHTMLParser(body)
        for n in tree.css('meta[property="og:title"]'):
            if n.attributes.get("content", "").strip():
                return n.attributes["content"].strip()
        for sel in ("h1", "title"):
            n = tree.css_first(sel)
            if n and n.text().strip():
                return n.text().strip()
    except Exception:
        pass
    return ""


def to_row(outlet: str, uri: str, date: str, body: bytes) -> dict | None:
    doc = trafilatura.bare_extraction(body, url=uri, include_comments=False, output_format="python")
    if doc is None or not doc.text or len(doc.text) < MIN_TEXT:
        return None
    return {"source_id": outlet, "url": uri, "title": (doc.title or "").strip() or _html_title(body), "text": doc.text,
            "published_at": date, "extra": {"host": urlparse(uri).netloc, "lang": doc.language}}


def _done() -> set[str]:
    p = config.RUNS / DONE_FILE
    return set(p.read_text().split()) if p.exists() else set()


def _mark_done(urls: list[str]) -> None:
    config.RUNS.mkdir(parents=True, exist_ok=True)
    with open(config.RUNS / DONE_FILE, "a") as f:
        f.write("".join(u + "\n" for u in urls))


def _file_rows(c, url: str, domain_map: dict):
    for attempt in range(ATTEMPTS):
        started = time.monotonic()
        try:
            with c.stream(url) as r:
                r.raise_for_status()
                chunks = r.iter_bytes(chunk_size=1 << 20)
                for outlet, uri, date, body in iter_records(_guarded(chunks, started), domain_map):
                    row = to_row(outlet, uri, date, body)
                    if row:
                        yield row
            return
        except httpx.HTTPError as e:
            if isinstance(e, _Trickle):
                log.warning("%s trickling (%s); reconnecting", url, e)
                time.sleep(2)
                continue
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(15 * (attempt + 1))   # CC 503 bursts last minutes; ride out before failing the month
            log.warning("%s failed (%s); retrying", url, e)


def fetch(source, since: dt.date, until: dt.date, client=None):
    c = client or PoliteClient(rate=4.0)
    try:
        done = _done()
        pending: list[str] = []
        # the window is month-granular: a -2 day ingest buffer must not pull in the previous month
        for y, m in months_between(dt.date(since.year, since.month, 1), dt.date(until.year, until.month, 1)):
            for url in month_list(c, y, m):
                if url in done:
                    continue
                yield from _file_rows(c, url, source.params["domain_map"])
                pending.append(url)
                if len(pending) >= FLUSH_EVERY:
                    yield io.FLUSH   # rows are durable once the consumer resumes us, so the files can be marked done
                    _mark_done(pending)
                    pending = []
        if pending:
            yield io.FLUSH
            _mark_done(pending)
    finally:
        if client is None:
            c.close()
