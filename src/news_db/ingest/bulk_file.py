import datetime as dt
import zipfile
from pathlib import Path
from news_db import config
from news_db.ingest import loaders
from news_db.ingest.http import PoliteClient

RAW_DL = config.RAW_DL


def file_urls(source, since: dt.date, until: dt.date, client=None) -> list[str]:
    files = source.params["files"]
    urls = []
    for spec in [v for v in files.values() if isinstance(v, str)]:
        if spec.startswith("page:"):
            # the host rotates the direct link every edition (e.g. World Bank CMO); resolve it from the landing page
            page_url = spec[5:]
            c = client or PoliteClient(rate=1.0)
            r = c.get(page_url)
            r.raise_for_status()
            import re
            hits = re.findall(r'https?://[^\s"\'<>]+/' + re.escape(source.params["page_pattern"]), r.text)
            if not hits:
                raise RuntimeError(f"no {source.params['page_pattern']} linked from {page_url}")
            urls.append(hits[-1])
            if client is None:
                c.close()
    if "yearly" in files:
        last_year = int(files.get("yearly_until", until.year))
        for y in range(since.year, min(until.year, last_year) + 1):
            urls.append(files["yearly"].format(year=y))
    if "monthly" in files and not str(files["monthly"]).startswith("page:"):
        since_m = files.get("monthly_since")
        if since_m:
            y, mo = map(int, since_m.split("-"))
            if (y, mo) > (since.year, since.month):
                since = dt.date(y, mo, 1)
        m = (since.year, since.month)
        for _ in range(12 * (until.year - since.year) + until.month - since.month + 1):
            urls.append(files["monthly"].format(month=f"{m[0]}{m[1]:02d}"))
            m = (m[0] + m[1] // 12, m[1] % 12 + 1)
    if "daily" in files:
        d = max(since, dt.date(int(files.get("yearly_until", 0)) + 1, 1, 1))
        while d <= until:
            urls.append(files["daily"].format(date=d))
            d += dt.timedelta(days=1)
    # any other single-file spec key ("monthly", "one_shot", …) is a plain URL
    for name, spec in files.items():
        if name not in ("yearly", "monthly", "daily", "yearly_until", "monthly_since") and isinstance(spec, str) and not spec.startswith("page:"):
            urls.append(spec)
    return list(dict.fromkeys(urls))


def _unzip_if_needed(path: Path) -> Path:
    if path.suffix != ".zip":
        return path
    out = path.with_suffix("")
    if not out.exists():
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
    return next(p for p in out.iterdir() if p.is_file())


def fetch(source, since: dt.date, until: dt.date):
    client = PoliteClient()
    try:
        local = source.params.get("local_dir")
        if local:
            d = RAW_DL / source.id
            for f in sorted(d.glob(local)):
                yield from loaders.LOADERS[source.loader](_unzip_if_needed(f), source)
            return
        for url in file_urls(source, since, until, client=client):
            dest = RAW_DL / source.id / url.rsplit("/", 1)[-1]
            client.download(url, dest)
            local = _unzip_if_needed(dest)
            yield from loaders.LOADERS[source.loader](local, source)
    finally:
        client.close()
