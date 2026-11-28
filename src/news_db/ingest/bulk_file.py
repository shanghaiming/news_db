import datetime as dt
import zipfile
from pathlib import Path
from news_db import config
from news_db.ingest import loaders
from news_db.ingest.http import PoliteClient

RAW_DL = config.RAW_DL


def file_urls(source, since: dt.date, until: dt.date) -> list[str]:
    files = source.params["files"]
    urls = []
    if "yearly" in files:
        last_year = int(files.get("yearly_until", until.year))
        for y in range(since.year, min(until.year, last_year) + 1):
            urls.append(files["yearly"].format(year=y))
    if "daily" in files:
        d = max(since, dt.date(int(files.get("yearly_until", 0)) + 1, 1, 1))
        while d <= until:
            urls.append(files["daily"].format(date=d))
            d += dt.timedelta(days=1)
    return urls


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
        for url in file_urls(source, since, until):
            dest = RAW_DL / source.id / url.rsplit("/", 1)[-1]
            client.download(url, dest)
            local = _unzip_if_needed(dest)
            yield from loaders.LOADERS[source.loader](local, source)
    finally:
        client.close()
