import logging
import os
import re
import shutil
import time
import urllib.parse

import httpx
import pyarrow.parquet
from news_db import config, resource
from news_db.store import io

log = logging.getLogger("news_db.ingest.hf_shards")

REPO = "stanford-oval/ccnews"
DONE_FILE = "ccnews_hf_done.txt"
MIN_DISK_GB = 50
ATTEMPTS = 40
FLOOR_BYTES = 6 << 20      # a connection delivering less than this ...
FLOOR_SECS = 30            # ... per window is throttled to a trickle; reconnect (fresh connections are fast)


class _Trickle(httpx.ReadError):
    pass


def _release_memory():
    import ctypes
    import pyarrow as pa
    pa.default_memory_pool().release_unused()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)   # pyarrow/glibc keep ~2GB after a shard parse on a shared machine
    except OSError:
        pass
SHARD_RE = re.compile(r"^(\d{4})_\d{4}\.parquet$")

COLS = {
    "url": ("requested_url", "article_url", "url", "source_article_url"),
    "title": ("title", "article_title", "headline"),
    "text": ("plain_text", "article_text", "text", "content", "body"),
    "date": ("published_date", "article_published_date", "publish_date", "crawl_date"),
    "domain": ("publisher", "source_domain", "sitename", "domain", "site"),
    "lang": ("language", "lang"),
}


LIST_CACHE = "ccnews_hf_files.json"


def repo_files() -> list[dict]:
    """Parquet shards of the repo via the HF API (hf-mirror, anonymous); cached 1h for all instances."""
    import json
    cache = config.RUNS / LIST_CACHE
    if cache.exists() and time.time() - cache.stat().st_mtime < 3600:
        return json.loads(cache.read_text())
    files = _repo_files_remote()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(files))
    return files


def _repo_files_remote() -> list[dict]:
    files = []
    cursor = ""
    while True:
        url = "https://hf-mirror.com/api/datasets/" + REPO + "/tree/main"
        if cursor:
            url += "?cursor=" + cursor
        for attempt in range(6):   # several year instances list the repo at once; hf-mirror answers 429
            r = httpx.get(url, timeout=30, trust_env=False, follow_redirects=True)
            if r.status_code != 429:
                break
            time.sleep(20 * (attempt + 1))
        r.raise_for_status()
        files.extend(x for x in r.json() if SHARD_RE.match(x["path"]))
        m = re.search(r"cursor=([^&>]+)", r.headers.get("Link") or "")
        cursor = m.group(1) if m else ""
        if not cursor:
            return files


def outlet_for(host: str, domain_map: dict):
    parts = (host or "").lower().split(".")
    for i in range(len(parts)):
        hit = domain_map.get(".".join(parts[i:]))
        if hit:
            return hit
    return None


def resolve_cols(names):
    """Map dataset columns to our fields; None if the layout is unrecognized."""
    avail = set(names)
    out = {}
    for field, candidates in COLS.items():
        hit = None
        for c in candidates:
            if c in avail:
                hit = c
                break
        if hit:
            out[field] = hit
    for must in ("url", "text", "domain"):
        if must not in out:
            log.error("unrecognized schema %s", sorted(avail))
            return None
    return out


_proxy_down_until = 0.0


def _proxy_for(attempt: int):
    """Clash exit by default (see config.HF_PROXY); go direct for 10 min after the proxy refuses connections."""
    if not config.HF_PROXY or time.monotonic() < _proxy_down_until:
        return None
    return config.HF_PROXY


def download_shard(url, tmp):
    """Stream one shard (~2 GB) with range-resume into tmp; caller deletes it after parsing.

    httpx.get() buffers the whole body in RAM — must stream via Client.stream() (shared machine)."""
    start = 0
    if os.path.exists(tmp):
        start = os.path.getsize(tmp)
    # the xethub CDN drops long transfers every few hundred MB; each drop is resumed from the tmp size
    for attempt in range(ATTEMPTS):
        try:
            headers = {"Range": "bytes=%d-" % start}
            # HTTP/2: the xethub CDN serves httpx's default HTTP/1.1 at ~1/4 the speed (measured 0.3 vs 1.4 MB/s)
            with httpx.Client(http2=True, trust_env=False, proxy=_proxy_for(attempt), follow_redirects=True,
                              timeout=httpx.Timeout(30, read=60)) as cl:
                with cl.stream("GET", url, headers=headers) as r:
                    if r.status_code == 416:
                        return tmp
                    r.raise_for_status()
                    mode = "wb" if (r.status_code == 200 and start > 0) else "ab"   # server ignored Range
                    with open(tmp, mode) as f:
                        t_mark, got_mark, got = time.monotonic(), 0, 0
                        for chunk in r.iter_bytes(1 << 20):
                            f.write(chunk)
                            got += len(chunk)
                            if got - got_mark >= FLOOR_BYTES:
                                t_mark, got_mark = time.monotonic(), got
                            elif time.monotonic() - t_mark >= FLOOR_SECS:
                                raise _Trickle(f"trickle: {got - got_mark} B in {FLOOR_SECS}s; reconnecting")
            return tmp
        except httpx.HTTPError as e:
            global _proxy_down_until
            if os.path.exists(tmp):
                start = os.path.getsize(tmp)
            if isinstance(e, httpx.ProxyError):
                _proxy_down_until = time.monotonic() + 600
                log.warning("proxy %s unreachable; going direct for 10 min", config.HF_PROXY)
            if isinstance(e, _Trickle):
                log.warning("shard %s trickling (%s); reconnecting at %d MB", tmp.rsplit("/", 1)[-1], e, start >> 20)
                time.sleep(2)
                continue
            if attempt == ATTEMPTS - 1:
                raise
            log.warning("shard transfer dropped (%s); resuming at %d MB", str(e)[:80], start >> 20)
            time.sleep(min(15 * (attempt + 1), 120))
    return tmp


def _parse_lock():
    import fcntl
    config.RUNS.mkdir(parents=True, exist_ok=True)
    f = open(config.RUNS / "ccnews_hf_parse.lock", "w")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def _shard_rows(tmp, name, dm):
    pf = pyarrow.parquet.ParquetFile(tmp)
    cols = resolve_cols(pf.schema_arrow.names)
    if cols is None:
        raise RuntimeError("unrecognized columns in %s" % name)
    keep = [cols[k] for k in ("domain", "url", "title", "text", "date", "lang") if k in cols]
    for batch in pf.iter_batches(batch_size=8192, columns=keep):
        for row in batch.to_pylist():
            outlet = outlet_for(row[cols["domain"]], dm)
            if not outlet:
                continue
            text = row[cols["text"]] or ""
            if len(text) < 200:
                continue
            yield {
                "source_id": outlet,
                "url": row[cols["url"]],
                "title": (row[cols["title"]] or "").strip() if cols.get("title") else "",
                "text": text,
                "published_at": row[cols["date"]] if cols.get("date") else None,
                "extra": {"host": row[cols["domain"]], "lang": row.get(cols["lang"]) if cols.get("lang") else None},
            }


def fetch(source, since, until):
    """Yield article rows from stanford-oval/ccnews shards, one shard per FLUSH."""
    resource.hf_env()   # drop broken socks env; direct to the domestic mirror
    dm = source.params["domain_map"]
    year_from = max(since.year, 2016)
    year_to = min(until.year, 2024)
    shards = []
    for x in repo_files():
        m = SHARD_RE.match(x["path"])
        if m and year_from <= int(m.group(1)) <= year_to:
            shards.append(x)
    done = set()
    dp = config.RUNS / DONE_FILE
    if dp.exists():
        done = set(dp.read_text().split())
    shard_dir = config.RAW_DL / "ccnews-hf"
    shard_dir.mkdir(parents=True, exist_ok=True)
    log.info("hf_shards: %d shards for %d-%d (%d already done)", len(shards), year_from, year_to, len(done))
    for x in shards:
        name = x["path"]
        if name in done:
            continue
        free = shutil.disk_usage(str(config.RAW_DL)).free
        if free < MIN_DISK_GB * (1 << 30):
            raise RuntimeError("disk below %dG, pausing hf ingest" % MIN_DISK_GB)
        url = "https://hf-mirror.com/datasets/" + REPO + "/resolve/main/" + urllib.parse.quote(name)
        tmp = str(shard_dir / (name + ".part"))
        try:
            download_shard(url, tmp)
        except httpx.HTTPError as e:   # skip a shard the CDN keeps dropping; the supervisor's next pass retries it
            log.error("shard %s skipped: %s", name, str(e)[:120])
            continue
        # a shard is one 1M-row row group: pyarrow decompresses whole column chunks (~2 GB RSS), so only one
        # instance parses at a time (the machine is shared; 8 instances parsing together would exhaust RAM)
        with _parse_lock():
            try:
                yield from _shard_rows(tmp, name, dm)
            except Exception:
                os.remove(tmp)   # e.g. "Corrupt snappy compressed data" from a transfer two instances wrote into
                raise
        os.remove(tmp)
        _release_memory()
        yield io.FLUSH
        dp.parent.mkdir(parents=True, exist_ok=True)
        with open(dp, "a") as f:
            f.write(name + "\n")
