import json
import os
import time
import urllib.robotparser
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse
import httpx
from news_db import config

RUNS = config.RUNS


class QuotaExceeded(RuntimeError):
    pass


def env_proxy() -> str | None:
    """First usable proxy from the environment; a `socks://` ALL_PROXY (invalid for httpx) yields to http(s) proxies."""
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        v = os.environ.get(k, "").strip()
        if v and not v.startswith("socks://"):
            return v
    return None


class PoliteClient:
    def __init__(self, rate: float = config.RATE_LIMIT, daily_quota: int | None = None,
                 transport: httpx.BaseTransport | None = None, sleep=time.sleep):
        self._c = httpx.Client(follow_redirects=True, timeout=30, headers={"User-Agent": config.USER_AGENT},
                               transport=transport, trust_env=False, proxy=None if transport else env_proxy())
        self.rate = rate
        self.daily_quota = daily_quota
        self._sleep = sleep
        self._last: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser] = {}

    def close(self):
        self._c.close()

    def _host(self, url: str) -> str:
        return urlparse(url).netloc

    def _throttle(self, url: str):
        host = self._host(url)
        wait = self._last.get(host, 0.0) + 1.0 / self.rate - time.monotonic()
        if wait > 0:
            self._sleep(wait)
        self._last[host] = time.monotonic()

    def _allowed(self, url: str) -> bool:
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self._c.get(urljoin(origin, "/robots.txt"), timeout=10)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except httpx.HTTPError:
                rp.parse([])
            self._robots[origin] = rp
        return self._robots[origin].can_fetch(config.USER_AGENT, url)

    def _quota_file(self, host: str) -> Path:
        RUNS.mkdir(parents=True, exist_ok=True)
        return RUNS / f"quota_{host}_{date.today().isoformat()}.json"

    def daily_count(self, host: str) -> int:
        f = self._quota_file(host)
        return json.loads(f.read_text())["n"] if f.exists() else 0

    def _bump(self, host: str):
        f = self._quota_file(host)
        f.write_text(json.dumps({"n": self.daily_count(host) + 1}))

    def _request(self, method: str, url: str, **kw) -> httpx.Response:
        host = self._host(url)
        if self.daily_quota is not None and self.daily_count(host) >= self.daily_quota:
            raise QuotaExceeded(f"{host}: daily quota {self.daily_quota} reached")
        self._throttle(url)
        if not self._allowed(url):
            raise httpx.HTTPError(f"robots.txt disallows {url}")
        for attempt in range(4):
            r = self._c.request(method, url, **kw)
            self._bump(host)
            if r.status_code not in (429, 500, 502, 503, 504):
                return r
            self._sleep(2 ** attempt)
        r.raise_for_status()
        return r

    def get(self, url: str, **kw) -> httpx.Response:
        return self._request("GET", url, **kw)

    def stream(self, url: str):
        return self._c.stream("GET", url, headers={"User-Agent": config.USER_AGENT})

    def download(self, url: str, dest: Path, chunk: int = 1 << 20) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        tmp = dest.with_suffix(dest.suffix + ".part")
        self._throttle(url)
        with self.stream(url) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for b in r.iter_bytes(chunk):
                    f.write(b)
        tmp.rename(dest)
        return dest
