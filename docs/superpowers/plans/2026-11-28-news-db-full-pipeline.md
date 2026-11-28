# news_db Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `news_db`: a local Parquet + DuckDB database of 1996–2026 CN/US/JP/EU news, coded events, official texts and market series, with a rules → embedding → local-4B → GLM-5.3-Flash extraction pipeline (the API stage runs through the user's Claude Code CLI on the GLM Coding Plan) and weekly/monthly feature tables.

**Architecture:** One Python package with seven modules (`sources`, `ingest`, `extract`, `store`, `features`, `update`, `validate`). Transports write raw rows to partitioned Parquet; extraction stages append to side tables keyed by `article_id`; DuckDB views expose latest state. Everything streams in bounded chunks under a hard memory budget because the machine is shared.

**Tech Stack:** Python 3.12 (uv), pyarrow, duckdb, httpx, trafilatura, selectolax, warcio, pyyaml, langdetect, openpyxl, python-dateutil, sentence-transformers + torch (BGE-M3), transformers + bitsandbytes (Qwen3-4B 4-bit), the `claude` CLI in headless mode (`claude -p`, GLM-5.3-Flash on the user's GLM Coding Plan — no model API key in this project), google-cloud-bigquery (GDELT 2.0), pytest.

**Spec:** `docs/superpowers/specs/2026-11-27-news-db-design.md`

## Global Constraints

- Shared machine: other tasks are running. **Never OOM.** Every heavy step runs one process at a time, calls `resource.check()` first, uses DuckDB `memory_limit='4GB'` and `threads=4`, and streams data in the chunk sizes stated in each task. `nice -n 10` is applied by the CLI entrypoint for all commands except `init` and tests.
- Python 3.12 via `uv`; never use the system Python 3.14.
- All timestamps are timezone-aware UTC stored as `pa.timestamp("us", tz="UTC")`. Every record has `published_at` and `retrieved_at`.
- Extracted events carry `extractor_version = config.EXTRACTOR_VERSION` and `prompt_version = config.PROMPT_VERSION`.
- HTTP: `User-Agent = config.USER_AGENT`, ≤ 2 req/s per host unless the registry sets `rate`, respect `robots.txt`, honor per-source `daily_quota`.
- GDELT 2.0 is aggregated in BigQuery to day × actor × target × CAMEO code; never store 15-minute rows.
- Local LLM stage runs only when ≥ 3.5 GB VRAM is free; otherwise it raises `ResourceError` and is retried later (never falls back to loading the model in RAM).
- Fine extraction never calls a model API from Python and no key lives in the project: it runs the user's `claude` CLI headless (`claude -p --safe-mode --model glm-5.3-flash --tools ""`, prompt on stdin), which spends the GLM Coding Plan quota. Quota errors (`429 … Limit Exhausted`) stop the stage and leave the remaining groups queued for the next run — never retry them in a loop.
- Tests are offline: inline fixtures and `httpx.MockTransport`; anything hitting the network is marked `@pytest.mark.skipif(not os.environ.get("NEWS_DB_NET"))`.
- Commits: conventional prefix (`feat:`/`test:`/`docs:`), message ends with `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`. Commit with `git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit ...` (no global git config on this machine).
- Do not commit `data/` (gitignored). Do not write API keys to disk outside `.env` (gitignored).

## File Structure

```
pyproject.toml
.env.example
src/news_db/
  __main__.py            # python -m news_db → cli.main()
  cli.py                 # argparse: init/backfill/update/extract/features/validate/report/cron/fixture
  config.py              # paths, limits, model names, versions
  resource.py            # free RAM/VRAM probe, ResourceError, duck connect, nice
  registry.py            # Source dataclass + load_registry()
  sources/registry.yaml  # all sources (layers A/B/C/D)
  store/schema.py        # pyarrow schemas, DuckDB views, duck tables
  store/io.py            # hid(), write_table(), read_table(), latest(), upsert_duck()
  ingest/http.py         # PoliteClient: rate limit, robots, quota, retries, streaming
  ingest/loaders.py      # bulk file normalizers (gdelt1, icews, gta, ucdp, wide_to_long)
  ingest/bulk_file.py    # download/unzip → loader → rows
  ingest/api.py          # guardian, nyt, fred, dbnomics, eia, acled fetchers
  ingest/bigquery.py     # GDELT 2.0 aggregation export
  ingest/site_archive.py # selector-driven list-page crawler (news + official)
  ingest/ccnews.py       # streaming CC-NEWS WARC filter
  ingest/base.py         # run_source(), TRANSPORTS registry, run records, watermark
  extract/normalize.py   # raw → articles (canonical url, dedupe, lang)
  extract/taxonomy.py    # load taxonomy.yaml, prototypes, coded_map
  extract/rules.py       # lexicon scoring → article_scores
  extract/embed.py       # BGE-M3 → similarity → article_scores
  extract/coarse.py      # Qwen3-4B 4-bit → coarse table
  extract/fine.py        # Claude Code headless worker (GLM-5.3-Flash) → events_extracted
  extract/taxonomy.yaml
  extract/lexicon.yaml
  extract/prompts/fine_system.md
  features/aggregate.py  # weekly/monthly features + release_calendar
  update/runner.py       # watermarks, update(weekly|monthly), cron lines
  validate/checks.py     # fixtures, known events, continuity, PIT, report
tests/                   # one test file per module
scripts/backfill_all.sh  # ordered long-running backfill, one job at a time
```

---

## Part 1 — Foundation

### Task 1: Project scaffold, config, resource guard, CLI `init`

**Files:**
- Create: `pyproject.toml`, `.env.example`, `src/news_db/__main__.py`, `src/news_db/cli.py`, `src/news_db/config.py`, `src/news_db/resource.py`
- Test: `tests/test_resource.py`

**Interfaces:**
- Produces: `config.Paths` constants (`ROOT, DATA, RAW, ARTICLES, OFFICIAL, EVENTS_CODED, EVENTS_EXTRACTED, SERIES, RAW_DL, RUNS, CACHE, DUCK_FILE`), `config.DUCK_MEMORY: str`, `config.DUCK_THREADS: int`, `config.MIN_FREE_RAM_GB: float`, `config.MIN_FREE_VRAM_GB: float`, `config.USER_AGENT: str`, `config.RATE_LIMIT: float`, `config.EMBED_MODEL`, `config.COARSE_MODEL`, `config.FINE_MODEL`, `config.FINE_GROUP: int`, `config.FINE_WORKERS: int`, `config.CLAUDE_BIN: str`, `config.EXTRACTOR_VERSION`, `config.PROMPT_VERSION`; `resource.free_ram_gb() -> float`, `resource.free_vram_gb() -> float`, `resource.check(need_ram_gb=0.0, need_vram_gb=0.0) -> None`, `resource.ResourceError`, `resource.duck_connect() -> duckdb.DuckDBPyConnection`, `resource.apply_nice()`; `cli.main(argv=None) -> int`.

- [ ] **Step 1: Create the project files**

`pyproject.toml`:
```toml
[project]
name = "news_db"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = [
  "pyarrow>=17", "duckdb>=1.0", "httpx>=0.27", "trafilatura>=1.12", "selectolax>=0.3",
  "warcio>=1.7", "pyyaml>=6", "langdetect>=1.0.9", "openpyxl>=3.1", "python-dateutil>=2.9",
  "numpy>=1.26",
]
[project.optional-dependencies]
ml = ["sentence-transformers>=3", "torch>=2.4", "transformers>=4.45", "bitsandbytes>=0.44", "accelerate>=0.33"]
gcp = ["google-cloud-bigquery>=3.25"]
dev = ["pytest>=8"]
[project.scripts]
news_db = "news_db.cli:main"
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
[tool.hatch.build.targets.wheel]
packages = ["src/news_db"]
```

`.env.example` (no model key: the fine stage uses the `claude` CLI, which carries the GLM Coding Plan credentials itself):
```
GUARDIAN_API_KEY=
NYT_API_KEY=
FRED_API_KEY=
EIA_API_KEY=
ACLED_KEY=
ACLED_EMAIL=
USDA_NASS_KEY=
```

`src/news_db/__main__.py`:
```python
import sys
from news_db.cli import main
sys.exit(main())
```

`src/news_db/config.py`:
```python
import os
from pathlib import Path

ROOT = Path(os.environ.get("NEWS_DB_ROOT", Path.cwd()))
DATA = ROOT / "data"
RAW, ARTICLES, OFFICIAL = DATA / "raw", DATA / "articles", DATA / "official_docs"
EVENTS_CODED, EVENTS_EXTRACTED, SERIES = DATA / "events_coded", DATA / "events_extracted", DATA / "series"
FEATURES, RUNS, CACHE, RAW_DL = DATA / "features", DATA / "runs", DATA / "_cache", DATA / "_downloads"
DUCK_FILE = DATA / "news_db.duckdb"
DUCK_MEMORY = os.environ.get("NEWS_DB_DUCK_MEMORY", "4GB")
DUCK_THREADS = int(os.environ.get("NEWS_DB_DUCK_THREADS", "4"))
MIN_FREE_RAM_GB = float(os.environ.get("NEWS_DB_MIN_FREE_RAM_GB", "6"))
MIN_FREE_VRAM_GB = float(os.environ.get("NEWS_DB_MIN_FREE_VRAM_GB", "3.5"))
USER_AGENT = "news_db/0.1 (personal research; contact 1451264383@qq.com)"
RATE_LIMIT = 2.0
# data.commoncrawl.org/robots.txt disallows crawlers but explicitly welcomes HTTPS data downloads
ROBOTS_EXEMPT_HOSTS = frozenset({"data.commoncrawl.org"})
# CloudFront is ~40x faster directly than through the local proxy (measured 9 MB/s vs 0.2 MB/s)
DIRECT_HOSTS = frozenset({"data.commoncrawl.org"})
EMBED_MODEL = "BAAI/bge-m3"
COARSE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
FINE_MODEL = os.environ.get("NEWS_DB_FINE_MODEL", "glm-5.3-flash")
FINE_GROUP = int(os.environ.get("NEWS_DB_FINE_GROUP", "25"))
FINE_WORKERS = int(os.environ.get("NEWS_DB_FINE_WORKERS", "2"))
CLAUDE_BIN = os.environ.get("NEWS_DB_CLAUDE_BIN", "claude")
# settings file passed to the worker CLI (`claude --settings …`); picks up the user's glm53 profile when present
CLAUDE_SETTINGS = os.environ.get("NEWS_DB_CLAUDE_SETTINGS") or str(Path.home() / ".claude" / "glm53.setting.json")
EXTRACTOR_VERSION = "0.1.0"
PROMPT_VERSION = "p1"
PARQUET_DIRS = {
    "raw": RAW, "articles": ARTICLES, "official_docs": OFFICIAL, "events_coded": EVENTS_CODED,
    "events_extracted": EVENTS_EXTRACTED, "series": SERIES, "article_scores": DATA / "article_scores",
    "coarse": DATA / "coarse", "release_calendar": DATA / "release_calendar",
}
```

`src/news_db/resource.py`:
```python
import os
import re
import subprocess
import duckdb
from news_db import config


class ResourceError(RuntimeError):
    pass


def _meminfo(key: str) -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def free_ram_gb() -> float:
    return _meminfo("MemAvailable")


def free_vram_gb() -> float:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout.strip().splitlines()
        return float(out[0]) / 1024
    except Exception:
        return 0.0


def check(need_ram_gb: float = 0.0, need_vram_gb: float = 0.0) -> None:
    ram, vram = free_ram_gb(), free_vram_gb()
    if ram < max(need_ram_gb, config.MIN_FREE_RAM_GB):
        raise ResourceError(f"free RAM {ram:.1f} GB below required {max(need_ram_gb, config.MIN_FREE_RAM_GB):.1f} GB")
    if need_vram_gb and vram < max(need_vram_gb, config.MIN_FREE_VRAM_GB):
        raise ResourceError(f"free VRAM {vram:.1f} GB below required {need_vram_gb:.1f} GB")


def duck_connect() -> duckdb.DuckDBPyConnection:
    config.DUCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(config.DUCK_FILE))
    con.execute(f"SET memory_limit='{config.DUCK_MEMORY}'")
    con.execute(f"SET threads={config.DUCK_THREADS}")
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET TimeZone='UTC'")   # naive TIMESTAMP columns read/write in UTC regardless of the host zone
    return con


def apply_nice() -> None:
    try:
        os.nice(10)
    except OSError:
        pass
```

`src/news_db/cli.py` (skeleton for this task; later tasks add commands):
```python
import argparse
import logging
from news_db import resource


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="news_db")
    sub = p.add_subparsers(dest="cmd", required=True)
    init = sub.add_parser("init", help="create data dirs, duckdb views and tables")
    init.set_defaults(func=_init)
    return p


def _init(args) -> int:
    from news_db.store.schema import init_store
    init_store()
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.cmd not in ("init", "cron", "report"):
        resource.apply_nice()
    try:
        return args.func(args)
    except resource.ResourceError as e:
        logging.getLogger("news_db").error(str(e))
        return 3
```

- [ ] **Step 2: Write the failing test**

`tests/test_resource.py`:
```python
import pytest
from news_db import config, resource


def test_meminfo_parsing(monkeypatch):
    monkeypatch.setattr(resource, "_meminfo", lambda k: 10.5 if k == "MemAvailable" else 0.0)
    monkeypatch.setattr(resource, "free_vram_gb", lambda: 4.2)
    resource.check(need_vram_gb=3.5)
    monkeypatch.setattr(resource, "_meminfo", lambda k: 1.0)
    with pytest.raises(resource.ResourceError):
        resource.check()


def test_duck_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DUCK_FILE", tmp_path / "t.duckdb")
    con = resource.duck_connect()
    assert int(con.execute("SELECT current_setting('threads')").fetchone()[0]) == config.DUCK_THREADS
    mem = str(con.execute("SELECT current_setting('memory_limit')").fetchone()[0])   # e.g. "3.7 GiB" on DuckDB 2.x
    assert float(mem.split()[0]) == pytest.approx(4.0, abs=0.4) and mem.upper().endswith("GIB")
    con.close()
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_resource.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db'`

- [ ] **Step 4: Set up the environment and run tests**

Run: `uv python install 3.12 && uv venv --python 3.12 && uv sync --extra dev && uv run pytest tests/test_resource.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .env.example src/news_db/__main__.py src/news_db/cli.py src/news_db/config.py src/news_db/resource.py tests/test_resource.py uv.lock
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: scaffold news_db package with config and resource guard

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 2: Store — schemas, Parquet I/O, DuckDB views and tables

**Files:**
- Create: `src/news_db/store/__init__.py`, `src/news_db/store/schema.py`, `src/news_db/store/io.py`
- Test: `tests/test_store.py`

**Interfaces:**
- Consumes: `config.PARQUET_DIRS`, `config.DUCK_FILE`, `resource.duck_connect()`
- Produces: `schema.TABLES: dict[str, pa.Schema]` with keys `raw, articles, article_scores, coarse, official_docs, events_coded, events_extracted, series, release_calendar`; `schema.DATE_COL: dict[str, str]`; `schema.dir_layout(data_dir) -> dict[str, Path]`; `schema.init_store() -> None`; `io.hid(*parts) -> str`; `io.now_utc() -> datetime`; `io.to_utc(value) -> datetime | None`; `io.write_table(table: str, rows: Iterable[dict]) -> int`; `io.read_table(table: str, where: str = "TRUE", src: str | None = None, limit: int | None = None) -> list[dict]` (`src` is an optional relation SQL, e.g. `io.latest(...)`); `io.latest(table: str, key: str) -> str` (returns a relation SQL string selecting the latest row per key); `io.upsert_duck(table: str, rows: list[dict], pk: str) -> None`; `io.query_duck(table: str, where: str = "TRUE") -> list[dict]`; `io.iter_chunks(table: str, where: str, chunk: int) -> Iterator[list[dict]]`.

- [ ] **Step 1: Write the failing test**

`tests/test_store.py`:
```python
import datetime as dt
import pytest
from news_db import config, resource
from news_db.store import io, schema


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "RUNS", tmp_path / "data" / "runs")
    monkeypatch.setattr(config, "DUCK_FILE", tmp_path / "data" / "news_db.duckdb")
    for k, v in schema.dir_layout(tmp_path / "data").items():
        config.PARQUET_DIRS[k] = v
    schema.init_store()
    yield


def test_write_read_dedupe_latest(store):
    t = dt.datetime(2024, 3, 5, tzinfo=dt.timezone.utc)
    rows = [
        {"article_id": "a1", "source_id": "guardian", "url": "https://x/1", "title": "T", "lead": None,
         "body": None, "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": "r1"},
        {"article_id": "a1", "source_id": "guardian", "url": "https://x/1", "title": "T", "lead": None,
         "body": None, "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t + dt.timedelta(days=1), "raw_id": "r1"},
    ]
    assert io.write_table("articles", rows) == 2
    assert (config.PARQUET_DIRS["articles"] / "y=2024" / "m=03").exists()
    got = io.read_table("articles", src=io.latest("articles", "article_id"))
    assert len(got) == 1 and got[0]["retrieved_at"] == t + dt.timedelta(days=1)
    io.write_table("article_scores", [
        {"article_id": "a1", "rule_score": 0.2, "rule_hits": "{}", "sub_topic_emb": None, "max_sim": 0.0,
         "relevant_score": 0.2, "stage": "rules", "updated_at": t},
        {"article_id": "a1", "rule_score": 0.2, "rule_hits": "{}", "sub_topic_emb": "energy", "max_sim": 0.8,
         "relevant_score": 0.8, "stage": "embedded", "updated_at": t + dt.timedelta(hours=1)},
    ])
    got = io.read_table("article_scores", src=io.latest("article_scores", "article_id"))
    assert len(got) == 1 and got[0]["stage"] == "embedded"


def test_upsert_duck(store):
    io.upsert_duck("watermarks", [{"source_id": "guardian", "last_success_at": None, "last_published_at": None, "cursor": "c1"}], pk="source_id")
    io.upsert_duck("watermarks", [{"source_id": "guardian", "last_success_at": None, "last_published_at": None, "cursor": "c2"}], pk="source_id")
    rows = io.query_duck("watermarks")
    assert rows == [{"source_id": "guardian", "last_success_at": None, "last_published_at": None, "cursor": "c2"}]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_store.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.store'`

- [ ] **Step 3: Implement schema and io**

`src/news_db/store/__init__.py`: empty file.

`src/news_db/store/schema.py`:
```python
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from news_db import config
from news_db.store import io

TS = pa.timestamp("us", tz="UTC")
S = pa.string()
F32 = pa.float32()
F64 = pa.float64()
I64 = pa.int64()


def _schema(fields):
    return pa.schema([pa.field(n, t, nullable=True) for n, t in fields])


TABLES = {
    "raw": _schema([("raw_id", S), ("source_id", S), ("kind", S), ("url", S), ("title", S), ("text", S),
                    ("published_at", TS), ("retrieved_at", TS), ("extra", S)]),
    "articles": _schema([("article_id", S), ("source_id", S), ("url", S), ("title", S), ("lead", S), ("body", S),
                         ("keywords", S), ("lang", S), ("published_at", TS), ("retrieved_at", TS), ("raw_id", S)]),
    "article_scores": _schema([("article_id", S), ("rule_score", F32), ("rule_hits", S), ("sub_topic_emb", S),
                               ("max_sim", F32), ("relevant_score", F32), ("stage", S), ("updated_at", TS)]),
    "coarse": _schema([("article_id", S), ("is_event", pa.bool_()), ("sector", S), ("sub_topic", S), ("direction", S),
                       ("is_opinion", pa.bool_()), ("confidence", F32), ("needs_review", pa.bool_()),
                       ("extractor_version", S), ("prompt_version", S), ("created_at", TS)]),
    "official_docs": _schema([("doc_id", S), ("source_id", S), ("agency", S), ("country", S), ("doc_type", S),
                              ("title", S), ("body", S), ("published_at", TS), ("retrieved_at", TS), ("url", S),
                              ("scheduled", pa.bool_()), ("release_series_id", S), ("policy_stance", S), ("raw_id", S)]),
    "events_coded": _schema([("source_event_id", S), ("scheme", S), ("event_date", TS), ("actor_country", S),
                             ("action_country", S), ("event_code", S), ("event_label", S), ("sector", S),
                             ("sub_topic", S), ("goldstein", F32), ("tone", F32), ("mentions", I64), ("magnitude_value", F64),
                             ("magnitude_unit", S), ("raw", S)]),
    "events_extracted": _schema([("event_id", S), ("article_id", S), ("doc_id", S), ("published_at", TS), ("sector", S),
                                 ("sub_topic", S), ("event_type", S), ("actor_country", S), ("actor_entity", S),
                                 ("target_country", S), ("target_entity", S), ("instrument", S), ("direction", S),
                                 ("magnitude_value", F64), ("magnitude_unit", S), ("status", S), ("effective_date", TS),
                                 ("policy_stance", S), ("confidence", F32), ("extractor_version", S), ("prompt_version", S)]),
    "series": _schema([("series_id", S), ("freq", S), ("obs_date", TS), ("value", F64), ("release_date", TS),
                       ("vintage", S), ("unit", S), ("source_id", S)]),
    "release_calendar": _schema([("release_series_id", S), ("agency", S), ("country", S), ("scheduled_date", TS),
                                 ("actual_date", TS), ("name", S)]),
}
DATE_COL = {"raw": "published_at", "articles": "published_at", "article_scores": "updated_at", "coarse": "created_at",
            "official_docs": "published_at", "events_coded": "event_date", "events_extracted": "published_at",
            "series": "obs_date", "release_calendar": "scheduled_date"}
DUCK_TABLES = {
    "watermarks": "CREATE TABLE IF NOT EXISTS watermarks (source_id VARCHAR PRIMARY KEY, last_success_at TIMESTAMP, last_published_at TIMESTAMP, cursor VARCHAR)",
    "ingest_runs": "CREATE TABLE IF NOT EXISTS ingest_runs (run_id VARCHAR, source_id VARCHAR, started_at TIMESTAMP, finished_at TIMESTAMP, status VARCHAR, records INTEGER, error VARCHAR)",
    "batches": "CREATE TABLE IF NOT EXISTS batches (batch_id VARCHAR PRIMARY KEY, n_requests INTEGER, created_at TIMESTAMP, status VARCHAR, model VARCHAR, prompt_tokens INTEGER, completion_tokens INTEGER, error VARCHAR)",
    "fine_runs": "CREATE TABLE IF NOT EXISTS fine_runs (custom_id VARCHAR PRIMARY KEY, item_type VARCHAR, item_id VARCHAR, batch_id VARCHAR, status VARCHAR, attempts INTEGER DEFAULT 0)",
}


def dir_layout(data_dir) -> dict[str, Path]:
    return {name: Path(data_dir) / name for name in TABLES}


def init_store() -> None:
    config.DATA.mkdir(parents=True, exist_ok=True)
    config.RUNS.mkdir(parents=True, exist_ok=True)
    for d in config.PARQUET_DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    for name, sch in TABLES.items():
        empty = config.PARQUET_DIRS[name] / "_empty.parquet"
        if not empty.exists():
            pq.write_table(sch.empty_table(), empty)
    con = resource_duck()
    for name in TABLES:
        pattern = (config.PARQUET_DIRS[name] / "**" / "*.parquet").as_posix()
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{pattern}', union_by_name=true, hive_partitioning=false)")
    con.execute("CREATE OR REPLACE VIEW articles_v AS SELECT a.*, s.rule_score, s.rule_hits, s.sub_topic_emb, s.max_sim, s.relevant_score, s.stage FROM articles a LEFT JOIN (" + io.latest("article_scores", "article_id") + ") s USING (article_id)")
    con.execute("CREATE OR REPLACE VIEW coarse_v AS SELECT * FROM (" + io.latest("coarse", "article_id") + ")")
    for ddl in DUCK_TABLES.values():
        con.execute(ddl)
    con.close()


def resource_duck():
    from news_db import resource
    return resource.duck_connect()
```

`src/news_db/store/io.py`:
```python
import datetime as dt
import hashlib
import json
import uuid
from collections import defaultdict
import pyarrow as pa
import pyarrow.parquet as pq
from news_db import config
from news_db.store import schema


def hid(*parts) -> str:
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def to_utc(value) -> dt.datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, dt.datetime):
        d = value
    else:
        from dateutil import parser
        d = parser.parse(str(value))
    return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)


def _prepare(table: str, row: dict) -> dict:
    out = {}
    for f in schema.TABLES[table]:
        v = row.get(f.name)
        if f.name.endswith("_at") or f.name in ("event_date", "obs_date", "effective_date", "scheduled_date", "actual_date", "release_date"):
            v = to_utc(v)
        elif f.name == "keywords" and isinstance(v, list):
            v = json.dumps(v, ensure_ascii=False)
        elif f.name in ("rule_hits", "raw", "extra") and isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False)
        out[f.name] = v
    return out


def _date_key(table: str, row: dict) -> str:
    d = row[schema.DATE_COL[table]]
    return f"y={d.year}/m={d.month:02d}" if d else "y=unknown/m=00"


BATCH = 50_000


def _write_partition(table: str, key: str, rs: list[dict]) -> None:
    sch = schema.TABLES[table]
    arrays = {f.name: [r[f.name] for r in rs] for f in sch}
    t = pa.Table.from_pydict(arrays, schema=sch)
    dest = config.PARQUET_DIRS[table] / key
    dest.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, dest / f"part-{uuid.uuid4().hex[:8]}.parquet", compression="zstd")


def write_table(table: str, rows) -> int:
    """Streams rows to partitioned parquet, flushing every BATCH rows so memory stays bounded."""
    buckets = defaultdict(list)
    n = 0
    for r in rows:
        r = _prepare(table, r)
        buckets[_date_key(table, r)].append(r)
        n += 1
        if n % BATCH == 0:
            for key, rs in buckets.items():
                _write_partition(table, key, rs)
            buckets.clear()
    for key, rs in buckets.items():
        _write_partition(table, key, rs)
    return n


def read_table(table: str, where: str = "TRUE", src: str | None = None, limit: int | None = None) -> list[dict]:
    con = schema.resource_duck()
    try:
        sql = f"SELECT * FROM {src or table} WHERE {where}" + (f" LIMIT {limit}" if limit else "")
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        con.close()


def latest(table: str, key: str) -> str:
    order = "updated_at" if table == "article_scores" else ("created_at" if table == "coarse" else "retrieved_at")
    return f"(SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY {key} ORDER BY {order} DESC) AS _rn FROM {table}) WHERE _rn = 1)"


def upsert_duck(table: str, rows: list[dict], pk: str) -> None:
    con = schema.resource_duck()
    try:
        con.execute("BEGIN")
        for r in rows:
            cols = list(r)
            con.execute(f"DELETE FROM {table} WHERE {pk} = ?", [r[pk]])
            con.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})", [r[c] for c in cols])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def query_duck(table: str, where: str = "TRUE") -> list[dict]:
    con = schema.resource_duck()
    try:
        cur = con.execute(f"SELECT * FROM {table} WHERE {where}")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        con.close()


def iter_chunks(table: str, where: str, chunk: int):
    con = schema.resource_duck()
    try:
        cur = con.execute(f"SELECT * FROM {table} WHERE {where}")
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                return
            yield [dict(zip(cols, r)) for r in rows]
    finally:
        con.close()
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_store.py -v`
Expected: 2 passed

- [ ] **Step 5: Wire `init` and run it**

Run: `uv run news_db init && ls data/`
Expected: directory listing shows the nine table dirs and `news_db.duckdb`, no errors.

- [ ] **Step 6: Commit**

```bash
git add src/news_db/store tests/test_store.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: parquet store with duckdb views and latest-row semantics

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 3: Source registry

**Files:**
- Create: `src/news_db/registry.py`, `src/news_db/sources/registry.yaml`
- Test: `tests/test_registry.py`

**Interfaces:**
- Produces: `registry.Source` dataclass (`id, layer, transport, cadence, start_date, end_date, region, lang, kind, target, loader, api, env_key, rate, daily_quota, params`), `registry.load_registry(path=None) -> dict[str, Source]`, `registry.missing_env(source) -> str | None`.

- [ ] **Step 1: Write the failing test**

`tests/test_registry.py`:
```python
from news_db import registry

REQUIRED = {"gdelt1-events", "gdelt2-agg", "icews", "gta", "guardian", "nyt", "peoples-daily", "ccnews-panel",
            "cn-pboc", "cn-nbs", "us-fed", "jp-boj", "eu-ecb", "pink-sheet", "fred-fx"}


def test_registry_loads_and_is_consistent():
    reg = registry.load_registry()
    assert REQUIRED <= set(reg)
    for s in reg.values():
        assert s.transport in {"bulk_file", "api", "site_archive", "ccnews", "bigquery"}, s.id
        assert s.cadence in {"daily", "weekly", "monthly", "yearly"}, s.id
        if s.transport == "bulk_file":
            assert s.loader and s.target, s.id
        if s.transport == "api":
            assert s.api, s.id
        if s.transport == "site_archive":
            assert "list_urls" in s.params and "body_selector" in s.params, s.id


def test_missing_env(monkeypatch):
    reg = registry.load_registry()
    monkeypatch.delenv("GUARDIAN_API_KEY", raising=False)
    assert registry.missing_env(reg["guardian"]) == "GUARDIAN_API_KEY"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_registry.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.registry'`

- [ ] **Step 3: Implement registry.py**

```python
import os
from dataclasses import dataclass, field
from pathlib import Path
import yaml

REGISTRY_PATH = Path(__file__).parent / "sources" / "registry.yaml"
TRANSPORTS = {"bulk_file", "api", "site_archive", "ccnews", "bigquery"}


@dataclass
class Source:
    id: str
    layer: str
    transport: str
    cadence: str
    start_date: str
    end_date: str | None = None
    region: str = ""
    lang: str = ""
    kind: str = "article"
    target: str | None = None
    loader: str | None = None
    api: str | None = None
    env_key: str | None = None
    rate: float | None = None
    daily_quota: int | None = None
    params: dict = field(default_factory=dict)


def load_registry(path: Path | None = None) -> dict[str, Source]:
    data = yaml.safe_load((path or REGISTRY_PATH).read_text(encoding="utf-8"))
    out = {}
    for raw in data["sources"]:
        s = Source(**raw)
        if s.transport not in TRANSPORTS:
            raise ValueError(f"{s.id}: bad transport {s.transport}")
        out[s.id] = s
    return out


def missing_env(source: Source) -> str | None:
    if source.env_key and not os.environ.get(source.env_key):
        return source.env_key
    return None
```

- [ ] **Step 4: Write registry.yaml**

```yaml
sources:
  # ---------- A layer: coded events and indices ----------
  - id: gdelt1-events
    layer: A
    transport: bulk_file
    target: events_coded
    loader: gdelt1
    cadence: yearly
    start_date: 1996-01-01
    end_date: 2015-01-31
    params:
      countries: [USA, CHN, JPN, DEU, GBR, FRA, ITA, ESP, NLD, BEL, POL, AUT, CHE, SWE, NOR, FIN, DNK, IRL]
      files:
        yearly: "http://data.gdeltproject.org/events/{year}.zip"
        yearly_until: 2012
        daily: "http://data.gdeltproject.org/events/{date:%Y%m%d}.export.CSV.zip"
  - id: gdelt2-agg
    layer: A
    transport: bigquery
    target: events_coded
    loader: gdelt2
    cadence: monthly
    start_date: 2015-02-01
    params:
      countries: [US, CH, JA, GM, UK, FR, IT, SP, NE, BE, PO, AU, SZ, SW, NO, FI, DK, IE, EU]
  - id: icews
    layer: A
    transport: bulk_file
    target: events_coded
    loader: icews
    cadence: yearly
    start_date: 1996-01-01
    end_date: 2020-03-31
    params:
      files: {yearly: "https://dataverse.harvard.edu/api/access/datafile/:persistentId?persistentId=doi:10.7910/DVN/28075/&year={year}"}
      countries: [CHN, USA, JPN, DEU, GBR, FRA, ITA, ESP, NLD, BEL, POL, AUT, CHE, SWE, NOR, FIN, DNK, IRL, RUS]
  - id: gta
    layer: A
    transport: bulk_file
    target: events_coded
    loader: gta
    cadence: monthly
    start_date: 2008-11-01
    params:
      files: {yearly: "https://www.globaltradealert.org/downloads/{year}.csv"}
      columns: {id: intervention id, date: date announced, implementer: implementing jurisdiction, affected: affected jurisdiction, measure: measure type, sector: affected sector, title: title, url: url}
  - id: ucdp-ged
    layer: A
    transport: bulk_file
    target: events_coded
    loader: ucdp
    cadence: yearly
    start_date: 1996-01-01
    params:
      files: {yearly: "https://ucdp.uu.se/downloads/caled/ged201-csv.zip"}
  - id: vdem
    layer: A
    transport: bulk_file
    target: series
    loader: wide_to_long
    cadence: yearly
    start_date: 1996-01-01
    params:
      files: {yearly: "https://v-dem.net/media/datasets/the_v-dem_dataset/country/Country_Level_V-Dem_Core.csv"}
      id_cols: [country_id, country_name, year]
      iso_col: country_id
      prefix: vdem
      freq: yearly
      value_cols: [v2x_polyarchy, v2x_civlib, v2x_rule, v2x_exclusion, v2x_gender, v2clphyct, v2cseeorgs]
  - id: dpi
    layer: A
    transport: bulk_file
    target: series
    loader: wide_to_long
    cadence: yearly
    start_date: 1996-01-01
    params:
      files: {yearly: "https://raw.githubusercontent.com/ericdramos/dpi/main/DPI2020.csv"}
      id_cols: [countryname, ifscode, year]
      iso_col: ifscode
      prefix: dpi
      freq: yearly
      value_cols: [execrnd, govfrac, stexhogl, oppmgt, fraud, ststrict]
  - id: reign
    layer: A
    transport: bulk_file
    target: series
    loader: wide_to_long
    cadence: monthly
    start_date: 1996-01-01
    params:
      files: {yearly: "https://raw.githubusercontent.com/OEFData/REIGN/master/REIGN_YYYYMM.csv"}
      id_cols: [ccode, leader, year, month]
      iso_col: ccode
      prefix: reign
      freq: monthly
      value_cols: [age, tenure, months_in_office, coup_capt, attempted_coup, protest]
  - id: epu
    layer: A
    transport: bulk_file
    target: series
    loader: wide_to_long
    cadence: monthly
    start_date: 1996-01-01
    params:
      files: {yearly: "https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv"}
      id_cols: [date]
      prefix: epu_daily
      freq: daily
      value_cols: [US, China, Japan, Europe, Germany, France, UK, Italy, Spain]
  - id: gsdb
    layer: A
    transport: bulk_file
    target: events_coded
    loader: gsdb
    cadence: yearly
    start_date: 1996-01-01
    params:
      files: {yearly: "https://sites.tcdn.unibo.it/gsdb/wp-content/uploads/2024/06/GSDB dataset_V2024.xlsx"}

  # ---------- B layer: narrative panel ----------
  - id: guardian
    layer: B
    transport: api
    api: guardian
    region: UK
    lang: en
    cadence: weekly
    start_date: 1999-01-01
    rate: 1.0
    daily_quota: 480
    env_key: GUARDIAN_API_KEY
    params:
      tag: "world|business|environment|politics|global-development|economy|china|japan|europe-news|us-news|uk-news"
  - id: nyt
    layer: B
    transport: api
    api: nyt
    region: US
    lang: en
    cadence: weekly
    start_date: 1996-01-01
    rate: 0.15
    env_key: NYT_API_KEY
    params:
      fq: 'section_name:("World" "Business" "U.S." "Politics" "Opinion" "Financial" "Energy" "Climate" "Economy" "Trade" "New York")'
  - id: ccnews-panel
    layer: B
    transport: ccnews
    region: multi
    cadence: monthly
    start_date: 2016-08-01
    params:
      domain_map:
        theguardian.com: guardian
        nytimes.com: nyt
        bbc.co.uk: bbc
        bbc.com: bbc
        politico.com: politico
        bbc.co.uk: bbc
        xinhuanet.com: xinhua
        news.cn: xinhua
        chinadaily.com.cn: china-daily
        caixin.com: caixin
        scmp.com: scmp
        globaltimes.cn: global-times
        asia.nikkei.com: nikkei-asia
        japantimes.co.jp: japan-times
        mainichi.jp: mainichi-en
        kyodonews.net: kyodo-en
        nhk.or.jp: nhk-world
        elpais.com: el-pais
        zeit.de: zeit
        spiegel.de: spiegel
        lemonde.fr: le-monde
        faz.net: faz
        euractiv.com: euractiv
        euobserver.com: euobserver
        dw.com: dw
        euronews.com: euronews
  - id: peoples-daily
    layer: B
    transport: site_archive
    region: CN
    lang: zh
    cadence: daily
    start_date: 1996-01-01
    params:
      list_urls: ["http://paper.people.com.cn/rmrb/pc/layout/{date:%Y%m/%d}/node_{page:02d}.html"]
      list_range: [1, 20]
      item_href_re: "content_\\d+/\\d+/\\d+/content_\\d+\\.html|/content/\\d{6}/\\d{2}/content_\\d+\\.html"
      date_from: list_url
      title_selector: "h1, h3, .article-title"
      body_selector: "div#articleContent, div.article, div.content, div.pic-con"
  - id: el-pais
    layer: B
    transport: site_archive
    region: EU
    lang: es
    cadence: monthly
    start_date: 1996-01-01
    end_date: 2016-07-31
    params:
      list_urls: ["https://elpais.com/hemeroteca/elpois/{date:%Y/%m/%d}/index.html"]
      list_range: [1, 1]
      item_href_re: "/\\d{4}/\\d{2}-\\d{2}/[^/]+/[^/]+\\.html"
      date_from: list_url
      title_selector: "h1"
      body_selector: "div.a_c_clearfix, article.p-f"
  - id: zeit
    layer: B
    transport: site_archive
    region: EU
    lang: de
    cadence: monthly
    start_date: 1996-01-01
    end_date: 2016-07-31
    params:
      list_urls: ["https://www.zeit.de/index/{date:%Y-%m-%d}"]
      list_range: [1, 1]
      item_href_re: "/\\d{4}/\\d{2}/[^/]+"
      date_from: list_url
      title_selector: "h1"
      body_selector: "article, div.article-page, div.paragraph"
  - id: japan-times
    layer: B
    transport: site_archive
    region: JP
    lang: en
    cadence: monthly
    start_date: 1999-01-01
    end_date: 2016-07-31
    params:
      list_urls: ["https://www.japantimes.co.jp/news/{date:%Y/%m/%d}/"]
      list_range: [1, 1]
      item_href_re: "/news/\\d{4}/\\d{2}/\\d{2}/[^/]+/"
      date_from: list_url
      title_selector: "h1"
      body_selector: "div.article-main, article"

  # ---------- C layer: official texts ----------
  - id: cn-pboc
    layer: C
    transport: site_archive
    kind: official
    region: CN
    lang: zh
    cadence: weekly
    start_date: 1996-01-01
    params:
      list_urls: ["http://www.pbc.gov.cn/goutongjiaoliu/113456/113469/index.html", "http://www.pbc.gov.cn/zhengcehuobisi/125207/125227/125957/index.html"]
      list_range: [1, 1]
      item_selector: "ul.list li, div.list li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "span, em"
      body_selector: "div.content, div.xxgk_content, td.detail"
      agency: PBoC
      country: CHN
      doc_type_map: {"index.html": statement, "zhengcehuobisi": statement, "goutongjiaoliu": presser}
  - id: cn-nbs
    layer: C
    transport: site_archive
    kind: official
    region: CN
    lang: zh
    cadence: weekly
    start_date: 1996-01-01
    params:
      list_urls: ["https://www.stats.gov.cn/sj/zxfb/", "https://www.stats.gov.cn/sj/sjjd/"]
      list_range: [1, 1]
      item_selector: "ul.listContent li, div.list li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "span"
      body_selector: "div.TRS_Editor, div.pages_content, div.detail"
      agency: NBS
      country: CHN
      doc_type_map: {zxfb: release, sjjd: release}
      scheduled: true
      release_series_map: {"居民消费价格": cn_cpi, "工业生产者": cn_ppi, "采购经理指数|PMI": cn_pmi, "规模以上工业": cn_ip, "社会消费品零售": cn_retail, "固定资产投资": cn_fai, "国内生产总值|GDP": cn_gdp}
  - id: cn-gacc
    layer: C
    transport: site_archive
    kind: official
    region: CN
    lang: zh
    cadence: weekly
    start_date: 1996-01-01
    params:
      list_urls: ["http://www.customs.gov.cn/customs/302249/302274/302277/index.html"]
      list_range: [1, 1]
      item_selector: "ul.list li, div.list li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "span"
      body_selector: "div.content, div.TRS_Editor, div.detail"
      agency: GACC
      country: CHN
      doc_type_map: {index: release}
      scheduled: true
      release_series_map: {"进出口": cn_trade}
  - id: cn-mof
    layer: C
    transport: site_archive
    kind: official
    region: CN
    lang: zh
    cadence: weekly
    start_date: 1996-01-01
    params:
      list_urls: ["http://www.mof.gov.cn/zhengwuxinxi/caizhengxinwen/", "http://www.mof.gov.cn/gkml/caizhengshuju/"]
      list_range: [1, 1]
      item_selector: "ul.list li, div.list li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "span"
      body_selector: "div.content, div.TRS_Editor, div.detail"
      agency: MOF
      country: CHN
      doc_type_map: {caizhengxinwen: statement, caizhengshuju: release}
  - id: cn-ndrc
    layer: C
    transport: site_archive
    kind: official
    region: CN
    lang: zh
    cadence: weekly
    start_date: 1996-01-01
    params:
      list_urls: ["https://www.ndrc.gov.cn/xwdt/xwfb/", "https://www.ndrc.gov.cn/xxgk/zcfb/"]
      list_range: [1, 1]
      item_selector: "ul.list li, div.list li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "span"
      body_selector: "div.content, div.TRS_Editor, div.detail"
      agency: NDRC
      country: CHN
      doc_type_map: {xwfb: presser, zcfb: notice}
  - id: cn-mofcom
    layer: C
    transport: site_archive
    kind: official
    region: CN
    lang: zh
    cadence: weekly
    start_date: 1996-01-01
    params:
      list_urls: ["http://www.mofcom.gov.cn/xwfb/xwfyrth/", "http://www.mofcom.gov.cn/article/xwfb/xwfyzj/"]
      list_range: [1, 1]
      item_selector: "ul.list li, div.list li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "span"
      body_selector: "div.content, div.TRS_Editor, div.detail"
      agency: MOFCOM
      country: CHN
      doc_type_map: {xwfyrth: presser, xwfyzj: statement}
  - id: cn-mee
    layer: C
    transport: site_archive
    kind: official
    region: CN
    lang: zh
    cadence: weekly
    start_date: 1996-01-01
    params:
      list_urls: ["https://www.mee.gov.cn/ywdt/xwfb/", "https://www.mee.gov.cn/ywdt/dfnews/"]
      list_range: [1, 1]
      item_selector: "ul.list li, div.list li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "span"
      body_selector: "div.content, div.TRS_Editor, div.detail"
      agency: MEE
      country: CHN
      doc_type_map: {xwfb: notice, dfnews: statement}
  - id: us-fed
    layer: C
    transport: site_archive
    kind: official
    region: US
    lang: en
    cadence: weekly
    start_date: 1996-01-01
    params:
      list_urls: ["https://www.federalreserve.gov/newsevents/pressreleases.htm", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"]
      list_range: [1, 1]
      item_selector: "div.panel-prefilter li, div.fomc-meeting__month li, ul.list-unstyled li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "time, .panel__time"
      body_selector: "div.col-xs-12.col-sm-8.col-md-8, article, div.panel-prefilter"
      agency: Fed
      country: USA
      doc_type_map: {pressreleases: statement, fomccalendars: minutes, minutes: minutes}
      scheduled: true
      release_series_map: {"FOMC statement": fomc_statement, "minutes": fomc_minutes}
  - id: us-treasury
    layer: C
    transport: site_archive
    kind: official
    region: US
    lang: en
    cadence: weekly
    start_date: 1996-01-01
    params:
      list_urls: ["https://home.treasury.gov/news/press-releases"]
      list_range: [1, 1]
      item_selector: "div.views-row, li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "time, span.date"
      body_selector: "div.field--name-field-detailed-summary, div.field--name-body, article"
      agency: Treasury
      country: USA
      doc_type_map: {press-releases: statement}
  - id: jp-boj
    layer: C
    transport: site_archive
    kind: official
    region: JP
    lang: en
    cadence: weekly
    start_date: 1996-01-01
    params:
      list_urls: ["https://www.boj.or.jp/en/announcements/index.htm"]
      list_range: [1, 1]
      item_selector: "ul.list li, dl.whatsnew li, li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "span, time"
      body_selector: "div.contents, div.main-contents, article"
      agency: BOJ
      country: JPN
      doc_type_map: {announcements: statement, "minutes": minutes, "outlook": statement}
      scheduled: true
  - id: eu-ecb
    layer: C
    transport: site_archive
    kind: official
    region: EU
    lang: en
    cadence: weekly
    start_date: 1999-01-01
    params:
      list_urls: ["https://www.ecb.europa.eu/press/pr/html/index.en.html", "https://www.ecb.europa.eu/press/govc/pr/mpr/html/index.en.html"]
      list_range: [1, 1]
      item_selector: "dl.definitions dt, li"
      link_selector: "a"
      title_selector: "a"
      date_selector: "span.date, time"
      body_selector: "div.main, article, div.section"
      agency: ECB
      country: EUU
      doc_type_map: {press: statement, "govc": minutes}
      scheduled: true

  # ---------- D layer: series ----------
  - id: pink-sheet
    layer: D
    transport: bulk_file
    target: series
    loader: wide_to_long
    cadence: monthly
    start_date: 1996-01-01
    params:
      files: {yearly: "https://thedocs.worldbank.org/en/doc/5d903e848db1d1b83e0ec8f743e55570-0350012021/related/CMO-Historical-Data-Monthly.xlsx"}
      id_cols: [date]
      prefix: pink
      freq: monthly
      unit: USD
  - id: fred-fx
    layer: D
    transport: api
    api: fred
    target: series
    cadence: monthly
    start_date: 1996-01-01
    env_key: FRED_API_KEY
    params: {series: [DEXCHUS, DEXJPUS, DEXUSEU, DEXUSUK, DEXCAUS, DEXSFUS], freq: daily}
  - id: fred-rates
    layer: D
    transport: api
    api: fred
    target: series
    cadence: monthly
    start_date: 1996-01-01
    env_key: FRED_API_KEY
    params: {series: [DFF, DGS2, DGS10, T10Y2Y, T5YIE], freq: daily}
  - id: fred-commodities
    layer: D
    transport: api
    api: fred
    target: series
    cadence: monthly
    start_date: 1996-01-01
    env_key: FRED_API_KEY
    params: {series: [DCOILBRENTEU, DCOILWTICO, DPNGASUSUSDM, DHOILNYH], freq: daily}
  - id: eia
    layer: D
    transport: api
    api: eia
    target: series
    cadence: monthly
    start_date: 1996-01-01
    env_key: EIA_API_KEY
    params:
      routes: [petroleum/stoc/wceus, natural-gas/sto/nus, coal/prod/sum, electricity/retail-sales]
      freq: monthly
  - id: scfi
    layer: D
    transport: site_archive
    kind: series
    cadence: weekly
    start_date: 2002-01-01
    params:
      list_urls: ["https://en.sse.net.cn/indices/scfinew.jsp"]
      list_range: [1, 1]
      item_selector: "table tr"
      link_selector: "a"
      title_selector: "td:nth-child(1)"
      date_selector: "td:nth-child(2)"
      body_selector: "table"
      series_id: scfi
      freq: weekly
  - id: comtrade
    layer: D
    transport: api
    api: comtrade
    target: series
    cadence: yearly
    start_date: 1996-01-01
    params: {reporters: [156, 842, 392, 380], partners: [0], freq: A}
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_registry.py -v`
Expected: 2 passed

- [ ] **Step 6: Commit**

```bash
git add src/news_db/registry.py src/news_db/sources/registry.yaml tests/test_registry.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: source registry with all A/B/C/D layer sources

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 4: Polite HTTP client

**Files:**
- Create: `src/news_db/ingest/__init__.py`, `src/news_db/ingest/http.py`
- Test: `tests/test_http.py`

**Interfaces:**
- Produces: `http.PoliteClient(rate: float = config.RATE_LIMIT, daily_quota: int | None = None, transport: httpx.BaseTransport | None = None, sleep=time.sleep)`; methods `get(url, **kw) -> httpx.Response`, `download(url, dest: Path) -> Path`, `stream(url) -> contextmanager[httpx.Response]` (use `with client.stream(url) as r: r.iter_bytes(chunk)`), `daily_count(host) -> int`; `http.QuotaExceeded(RuntimeError)`.

- [ ] **Step 1: Write the failing test**

`tests/test_http.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_http.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.ingest'`

- [ ] **Step 3: Implement http.py**

```python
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
```

`src/news_db/ingest/__init__.py`: empty file.

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_http.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/news_db/ingest tests/test_http.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: polite http client with rate limit, robots and quota

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 5: Bulk-file transport and dataset loaders

**Files:**
- Create: `src/news_db/ingest/loaders.py`, `src/news_db/ingest/bulk_file.py`
- Test: `tests/test_bulk.py`

**Interfaces:**
- Consumes: `registry.Source`, `http.PoliteClient.download`, `config.RAW_DL`
- Produces: `loaders.LOADERS: dict[str, Callable]` with keys `gdelt1, icews, gta, ucdp, gsdb, wide_to_long`; each `loader(path: Path, source) -> Iterator[dict]` yielding rows for `source.target`; `loaders.cameo(code) -> str`; `bulk_file.file_urls(source, since: date, until: date) -> list[str]`; `bulk_file.fetch(source, since, until) -> Iterator[dict]`.

- [ ] **Step 1: Write the failing test**

`tests/test_bulk.py`:
```python
import datetime as dt
import zipfile
import openpyxl
import pytest
from news_db import registry
from news_db.ingest import bulk_file, loaders


def _src(**kw):
    base = dict(id="t", layer="A", transport="bulk_file", cadence="yearly", start_date="1996-01-01",
                target="events_coded", loader="gdelt1", params={"countries": ["CHN", "USA"], "files": {}})
    base.update(kw)
    return registry.Source(**base)


def test_file_urls_yearly_and_daily():
    s = _src(params={"files": {"yearly": "http://x/{year}.zip", "yearly_until": 2012,
                               "daily": "http://x/{date:%Y%m%d}.zip"}})
    urls = bulk_file.file_urls(s, dt.date(2011, 12, 30), dt.date(2013, 1, 2))
    assert urls[:2] == ["http://x/2011.zip", "http://x/2012.zip"]
    assert urls[2:] == ["http://x/20130101.zip", "http://x/20130102.zip"]


def test_gdelt1_loader_filters_countries(tmp_path):
    row = ["1"] * 58
    row[1], row[7], row[17], row[26], row[28], row[32], row[57] = "19960305", "CH", "US", "190", "-10.0", "-2.5", "http://x/a"
    other = list(row); other[7], other[17] = "AF", "PK"
    p = tmp_path / "y.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("y.csv", "\n".join(",".join(r) for r in [row, other]))
    rows = list(loaders.gdelt1(p, _src()))
    assert len(rows) == 1
    r = rows[0]
    assert r["actor_country"] == "CHN" and r["action_country"] == "USA" and r["event_code"] == "190"
    assert r["event_date"] == "1996-03-05"          # ISO string; io.write_table converts to datetime
    assert r["scheme"] == "gdelt1" and r["goldstein"] == -10.0 and r["tone"] == -2.5


def test_wide_to_long_xlsx(tmp_path):
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append(["date", "country_id", "country_name", "year", "v2x_polyarchy"])
    ws.append([None, 156, "China", 2020, 0.05]); ws.append([None, 840, "USA", 2020, 0.7])
    p = tmp_path / "d.xlsx"; wb.save(p)
    s = _src(loader="wide_to_long", target="series", params={"id_cols": ["country_id", "country_name", "year"],
                                                             "iso_col": "country_id", "prefix": "vdem", "freq": "yearly",
                                                             "value_cols": ["v2x_polyarchy"]})
    rows = list(loaders.wide_to_long(p, s))
    assert {(r["series_id"], r["value"]) for r in rows} == {("vdem.v2x_polyarchy.156", 0.05), ("vdem.v2x_polyarchy.840", 0.7)}
    assert rows[0]["obs_date"] == "2020-12-01" and rows[0]["freq"] == "yearly"


def test_fetch_writes_rows(tmp_path, monkeypatch):
    s = _src(params={"countries": ["CHN"], "files": {"yearly": "http://x/{year}.zip"}})
    z = tmp_path / "1996.zip"
    with zipfile.ZipFile(z, "w") as zz:
        row = ["1"] * 58; row[1], row[7] = "19960101", "CH"
        zz.writestr("1996.csv", ",".join(row))
    monkeypatch.setattr(bulk_file, "RAW_DL", tmp_path / "dl")
    def fake_download(self, url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        return z.replace(dest) or dest
    monkeypatch.setattr(bulk_file.PoliteClient, "download", fake_download)
    rows = list(bulk_file.fetch(s, dt.date(1996, 1, 1), dt.date(1996, 12, 31)))
    assert len(rows) == 1 and rows[0]["scheme"] == "gdelt1"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_bulk.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement loaders.py and bulk_file.py**

`src/news_db/ingest/loaders.py`:
```python
import csv
import io
import re
import zipfile
from pathlib import Path
import openpyxl
from news_db.ingest.http import PoliteClient  # noqa: F401  (kept for monkeypatch in tests)

CAMEO = {"US": "USA", "CH": "CHN", "JA": "JPN", "GM": "DEU", "UK": "GBR", "FR": "FRA", "IT": "ITA", "SP": "ESP",
         "NE": "NLD", "BE": "BEL", "PO": "POL", "AU": "AUT", "SZ": "CHE", "SW": "SWE", "NO": "NOR", "FI": "FIN",
         "DK": "DNK", "IE": "IRL", "EU": "EUU", "RS": "RUS"}
NAMES = {"China": "CHN", "United States": "USA", "USA": "USA", "US": "USA", "Japan": "JPN", "Germany": "DEU",
         "France": "FRA", "United Kingdom": "GBR", "UK": "GBR", "Italy": "ITA", "Spain": "ESP", "Netherlands": "NLD",
         "Belgium": "BEL", "Poland": "POL", "Austria": "AUT", "Switzerland": "CHE", "Sweden": "SWE", "Norway": "NOR",
         "Finland": "FIN", "Denmark": "DNK", "Ireland": "IRL", "Russia": "RUS", "European Union": "EUU"}


def cameo(code: str) -> str:
    return CAMEO.get(code, code)


def name_iso(name: str) -> str:
    return NAMES.get(name, name)


def _date(s: str) -> str:
    return s[:4] + "-" + s[4:6] + "-" + s[6:8]


def _open_text(path: Path, inner: str | None = None):
    if path.suffix == ".zip":
        z = zipfile.ZipFile(path)
        name = inner or z.namelist()[0]
        return io.TextIOWrapper(z.open(name), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _f(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _coded(**kw) -> dict:
    base = {"source_event_id": None, "scheme": None, "event_date": None, "actor_country": None, "action_country": None,
            "event_code": None, "event_label": None, "sector": None, "sub_topic": None, "goldstein": None, "tone": None,
            "mentions": None, "magnitude_value": None, "magnitude_unit": None, "raw": None}
    base.update(kw)
    return base


def gdelt1(path: Path, source):
    countries = set(source.params["countries"])
    with _open_text(path) as f:
        for row in csv.reader(f):
            if len(row) < 58:
                continue
            a, b = cameo(row[7]), cameo(row[17])
            if a not in countries and b not in countries:
                continue
            yield _coded(source_event_id=f"gdelt1:{row[0]}", scheme="gdelt1", event_date=_date(row[1]), actor_country=a,
                         action_country=b, event_code=row[26], event_label=None, goldstein=_f(row[28]),
                         mentions=int(_f(row[29], 0)), tone=_f(row[32]), raw={"url": row[57]})


def icews(path: Path, source):
    countries = set(source.params["countries"])
    with _open_text(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            a, b = name_iso(row.get("Actor Country", "")), name_iso(row.get("Target Country", ""))
            if a not in countries and b not in countries:
                continue
            yield _coded(source_event_id=f"icews:{row['Event ID']}", scheme="icews", event_date=row["Event Date"],
                         actor_country=a, action_country=b, event_code=row.get("Event Type"), event_label=row.get("Event Text"),
                         goldstein=_f(row.get("Intensity")), raw={"source": row.get("Story Source")})


def gta(path: Path, source):
    cols = source.params["columns"]
    with _open_text(path) as f:
        for row in csv.DictReader(f):
            d = row.get(cols["date"], "")
            if not d:
                continue
            yield _coded(source_event_id=f"gta:{row.get(cols['id'])}", scheme="gta", event_date=d,
                         actor_country=name_iso(row.get(cols["implementer"], "")), action_country=name_iso(row.get(cols["affected"], "")),
                         event_code=row.get(cols["measure"]), event_label=row.get(cols["title"]), sector=row.get(cols["sector"]),
                         sub_topic="trade_policy", raw={"url": row.get(cols["url"])})


def ucdp(path: Path, source):
    with _open_text(path) as f:
        for row in csv.DictReader(f):
            yield _coded(source_event_id=f"ucdp:{row.get('id')}", scheme="ucdp", event_date=row.get("date_start"),
                         actor_country=name_iso(row.get("country", "")), event_code=row.get("type_of_violence"),
                         event_label=f"{row.get('side_a')} vs {row.get('side_b')}", sector="geopolitics", sub_topic="conflict",
                         magnitude_value=_f(row.get("best")), magnitude_unit="deaths")


def gsdb(path: Path, source):
    wb = openpyxl.load_workbook(path, read_only=True)
    ws = wb.active
    rows = ws.iter_rows(values_only=True)
    header = [str(h).strip().lower() if h else "" for h in next(rows)]
    idx = {h: i for i, h in enumerate(header)}
    for r in rows:
        g = lambda k: r[idx[k]] if k in idx else None
        yield _coded(source_event_id=f"gsdb:{g('case_id')}", scheme="gsdb", event_date=str(g("year")),
                     actor_country=name_iso(str(g("sender") or "")), action_country=name_iso(str(g("target") or "")),
                     event_code=str(g("type")), event_label=str(g("sanction type") or ""), sector="trade_policy",
                     sub_topic="sanctions", raw={"success": g("success")})


def wide_to_long(path: Path, source):
    p = source.params
    id_cols, iso_col, prefix, freq = [c.lower() for c in p["id_cols"]], (p.get("iso_col") or "").lower(), p["prefix"], p["freq"]
    if path.suffix == ".xlsx":
        it = openpyxl.load_workbook(path, read_only=True).active.iter_rows(values_only=True)
        header = [str(h).strip() if h else "" for h in next(it)]
    else:
        header = next(csv.reader(_open_text(path)))
        it = csv.DictReader(_open_text(path), fieldnames=header)
        it = (r for r in it)
    cols = {h.lower(): h for h in header}
    value_cols = [c.lower() for c in p["value_cols"]] if p.get("value_cols") else [h.lower() for h in header if h.lower() not in id_cols]
    for raw in it:
        r = {k.lower(): v for k, v in zip(header, raw)} if isinstance(raw, tuple) else {k.lower(): v for k, v in raw.items()}
        keys = {c: r.get(c) for c in id_cols}
        obs_date = _obs_date(keys)
        iso = keys.get(iso_col) if iso_col else None
        for col in value_cols:
            v = _f(r.get(col))
            if v is None or obs_date is None:
                continue
            tail = [str(iso)] if iso is not None else [str(keys[c]) for c in id_cols if c not in ("date", "year", "month")]
            sid = ".".join([prefix, re.sub(r"[^A-Za-z0-9]+", "_", col).strip("_")] + tail)
            yield {"series_id": sid, "freq": freq, "obs_date": obs_date, "value": v, "release_date": None,
                   "vintage": "v1", "unit": p.get("unit"), "source_id": source.id}


def _obs_date(keys: dict) -> str | None:
    if keys.get("date"):
        return str(keys["date"])
    y = keys.get("year")
    if not y:
        return None
    m = keys.get("month") or 12
    return f"{int(y)}-{int(m):02d}-01"


LOADERS = {"gdelt1": gdelt1, "icews": icews, "gta": gta, "ucdp": ucdp, "gsdb": gsdb, "wide_to_long": wide_to_long}
```

`src/news_db/ingest/bulk_file.py`:
```python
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
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_bulk.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/news_db/ingest/loaders.py src/news_db/ingest/bulk_file.py tests/test_bulk.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: bulk-file transport with gdelt/icews/gta/ucdp/gsdb/wide loaders

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 6: Ingest runner with run records and watermarks

**Files:**
- Create: `src/news_db/ingest/base.py`
- Modify: `src/news_db/cli.py` (add `backfill` and `update --dry-run` placeholders are NOT allowed — `update` is wired in Task 17; this task adds `backfill` only)
- Test: `tests/test_ingest_base.py`

**Interfaces:**
- Consumes: `registry.load_registry`, `io.write_table`, `io.upsert_duck`, `io.query_duck`, `io.hid`, `io.now_utc`, `resource.check`
- Produces: `base.TRANSPORTS: dict[str, Callable]`; `base.route_rows(source, rows) -> Iterator[dict]` (adds `raw_id, kind, retrieved_at` for raw-bound sources); `base.run_source(source_id: str, since: str | None = None, until: str | None = None) -> dict` (`run_id, status, records, error, since, until`); `base.get_watermark(source_id) -> dict`; `base.set_watermark(source_id, **fields)`; `base.run_many(source_ids: list[str], **kw) -> list[dict]`.

- [ ] **Step 1: Write the failing test**

`tests/test_ingest_base.py`:
```python
import datetime as dt
import pytest
from news_db import config, resource
from news_db.store import io, schema
from news_db.ingest import base


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "RUNS", tmp_path / "data" / "runs")
    monkeypatch.setattr(config, "DUCK_FILE", tmp_path / "data" / "news_db.duckdb")
    for k, v in schema.dir_layout(tmp_path / "data").items():
        config.PARQUET_DIRS[k] = v
    schema.init_store()
    yield


def test_run_source_records_runs_and_watermark(store, monkeypatch):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    def fake_fetch(source, since, until):
        yield {"url": "https://x/1", "title": "A", "text": "body", "published_at": t}
        yield {"url": "https://x/2", "title": "B", "text": "body2", "published_at": t + dt.timedelta(days=1)}
    monkeypatch.setitem(base.TRANSPORTS, "api", fake_fetch)
    monkeypatch.setattr(base.registry, "load_registry", lambda path=None: {
        "guardian": base.registry.Source(id="guardian", layer="B", transport="api", cadence="weekly", start_date="2024-01-01")})
    res = base.run_source("guardian", since="2024-01-01", until="2024-01-31")
    assert res["status"] == "success" and res["records"] == 2
    rows = io.read_table("raw")
    assert len(rows) == 2 and rows[0]["kind"] == "article" and rows[0]["source_id"] == "guardian"
    assert all(r["raw_id"] for r in rows)
    wm = base.get_watermark("guardian")
    assert wm["last_published_at"] == t + dt.timedelta(days=1) and wm["last_success_at"] is not None
    runs = io.query_duck("ingest_runs")
    assert len(runs) == 1 and runs[0]["status"] == "success"


def test_run_source_failure_is_recorded(store, monkeypatch):
    def boom(source, since, until):
        raise RuntimeError("network down")
        yield
    monkeypatch.setitem(base.TRANSPORTS, "api", boom)
    monkeypatch.setattr(base.registry, "load_registry", lambda path=None: {
        "guardian": base.registry.Source(id="guardian", layer="B", transport="api", cadence="weekly", start_date="2024-01-01")})
    res = base.run_source("guardian")
    assert res["status"] == "failed" and "network down" in res["error"]
    assert io.query_duck("ingest_runs")[0]["status"] == "failed"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ingest_base.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.ingest.base'`

- [ ] **Step 3: Implement base.py**

```python
import datetime as dt
import logging
from news_db import registry, resource
from news_db.ingest import bulk_file
from news_db.store import io

log = logging.getLogger("news_db.ingest")
TRANSPORTS = {"bulk_file": bulk_file.fetch}
TARGET_TABLES = {"events_coded", "series"}


def route_rows(source, rows):
    now = io.now_utc()
    for r in rows:
        if source.target in TARGET_TABLES:
            yield r
            continue
        r.setdefault("source_id", source.id)
        r["kind"] = source.kind
        r["retrieved_at"] = now
        r["raw_id"] = io.hid(source.id, r.get("url"), r.get("published_at"))
        yield r


def _parse_date(s, default):
    if not s:
        return default
    return dt.date.fromisoformat(str(s)[:10])


def get_watermark(source_id: str) -> dict:
    rows = io.query_duck("watermarks", f"source_id = '{source_id}'")
    wm = rows[0] if rows else {"source_id": source_id, "last_success_at": None, "last_published_at": None, "cursor": None}
    for k in ("last_success_at", "last_published_at"):
        wm[k] = io.to_utc(wm.get(k))   # DuckDB TIMESTAMP comes back naive UTC; make it aware
    return wm


def set_watermark(source_id: str, **fields) -> None:
    wm = get_watermark(source_id)
    wm.update(fields)
    io.upsert_duck("watermarks", [wm], pk="source_id")


def run_source(source_id: str, since: str | None = None, until: str | None = None) -> dict:
    src = registry.load_registry()[source_id]
    resource.check(need_ram_gb=1.0)
    today = dt.date.today()
    wm = get_watermark(source_id)
    start = _parse_date(since, None) or _parse_date(wm.get("last_published_at"), None) or _parse_date(src.start_date, today)
    since_d = start - dt.timedelta(days=2)
    until_d = _parse_date(until, today)
    run_id = io.hid(source_id, io.now_utc().isoformat())
    started = io.now_utc()
    io.upsert_duck("ingest_runs", [{"run_id": run_id, "source_id": source_id, "started_at": started, "finished_at": None,
                                    "status": "running", "records": 0, "error": None}], pk="run_id")
    if missing := registry.missing_env(src):
        return _finish(run_id, source_id, started, 0, "failed", f"missing env {missing}")
    if until_d < since_d:
        return _finish(run_id, source_id, started, 0, "success", None)
    try:
        rows = route_rows(src, TRANSPORTS[src.transport](src, since_d, until_d))
        table = src.target if src.target in TARGET_TABLES else "raw"
        n = io.write_table(table, rows)
        max_pub = until_d if src.transport == "ccnews" else _max_published(table, source_id)
        set_watermark(source_id, last_success_at=io.now_utc(), last_published_at=max_pub or until_d, cursor=None)
        return _finish(run_id, source_id, started, n, "success", None, max_pub=max_pub, since=since_d.isoformat(), until=until_d.isoformat())
    except Exception as e:  # noqa: BLE001
        log.exception("source %s failed", source_id)
        return _finish(run_id, source_id, started, 0, "failed", str(e)[:2000])


def _max_published(table: str, source_id: str) -> dt.datetime | None:
    con = resource.duck_connect()
    try:
        if table == "raw":
            col, where = "published_at", f"source_id = '{source_id}'"
        elif table == "events_coded":
            col, where = "event_date", f"scheme = '{_scheme(source_id)}'"
        else:
            col, where = "obs_date", f"source_id = '{source_id}'"
        return con.execute(f"SELECT max({col}) FROM {table} WHERE {where}").fetchone()[0]
    finally:
        con.close()


def _scheme(source_id: str) -> str:
    return {"gdelt1-events": "gdelt1", "gdelt2-agg": "gdelt2", "icews": "icews", "gta": "gta", "ucdp-ged": "ucdp", "gsdb": "gsdb"}.get(source_id, source_id)


def _finish(run_id, source_id, started, n, status, error, **extra) -> dict:
    io.upsert_duck("ingest_runs", [{"run_id": run_id, "source_id": source_id, "started_at": started, "finished_at": io.now_utc(),
                                    "status": status, "records": n, "error": error}], pk="run_id")
    return {"run_id": run_id, "status": status, "records": n, "error": error, **extra}


def run_many(source_ids: list[str], **kw) -> list[dict]:
    return [run_source(s, **kw) for s in source_ids]
```

Note: `events_coded` rows carry `scheme`, not `source_id`; `_max_published` therefore aggregates by scheme for that table. The scheme map is explicit in `_scheme`.

- [ ] **Step 4: Add `backfill` to cli.py**

Add to `build_parser()` before `return p`:
```python
    bf = sub.add_parser("backfill", help="run one or more sources over a date range")
    bf.add_argument("--source", action="append", required=True)
    bf.add_argument("--since", default=None)
    bf.add_argument("--until", default=None)
    bf.set_defaults(func=_backfill)
```
and the handler:
```python
def _backfill(args) -> int:
    from news_db.ingest import base
    results = base.run_many(args.source, since=args.since, until=args.until)
    for r in results:
        print(r)
    return 0 if all(r["status"] == "success" for r in results) else 1
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_ingest_base.py -v`
Expected: 2 passed

- [ ] **Step 6: Commit**

```bash
git add src/news_db/ingest/base.py src/news_db/cli.py tests/test_ingest_base.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: ingest runner with run records and watermarks

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

## Part 2 — Transports

### Task 7: API fetchers (Guardian, NYT, FRED, EIA, Comtrade, ACLED)

**Files:**
- Create: `src/news_db/ingest/api.py`
- Modify: `src/news_db/ingest/base.py` (register `"api": api.fetch` in `TRANSPORTS`), `src/news_db/sources/registry.yaml` (fix `eia.routes` shape, add `acled`)
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `registry.Source` (`env_key`, `rate`, `daily_quota`, `params`, `target`), `http.PoliteClient`
- Produces: `api.FETCHERS: dict[str, Callable]`; `api.fetch(source, since: date, until: date) -> Iterator[dict]`; each fetcher has signature `(source, since, until, client: PoliteClient | None = None) -> Iterator[dict]`. Article fetchers yield raw rows `{url, title, text, published_at, extra}`; series fetchers yield `series` rows; `acled` yields `events_coded` rows.

- [ ] **Step 1: Write the failing test**

`tests/test_api.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.ingest.api'`

- [ ] **Step 3: Implement api.py**

```python
import datetime as dt
import os
import re
from news_db import config
from news_db.ingest import loaders
from news_db.ingest.http import PoliteClient


def _key(source) -> str:
    return os.environ[source.env_key]


def _series(sid, freq, obs_date, value, source, unit=None):
    return {"series_id": sid, "freq": freq, "obs_date": obs_date, "value": value, "release_date": None,
            "vintage": "v1", "unit": unit, "source_id": source.id}


def _period(p: str) -> str:
    """ISO-ish observation date: '2024-01' (EIA monthly) and '2024' (Comtrade yearly) become the first day of the period."""
    return p + "-01" if re.fullmatch(r"\d{4}-\d{2}", p) else (p + "-01-01" if re.fullmatch(r"\d{4}", p) else p)


def _days(since, until):
    d = since
    while d <= until:
        yield d
        d += dt.timedelta(days=1)


def guardian(source, since, until, client=None):
    c = client or PoliteClient(rate=source.rate or config.RATE_LIMIT, daily_quota=source.daily_quota)
    try:
        d = since
        while d <= until:
            to = min(d + dt.timedelta(days=30), until)
            page = 1
            while True:
                r = c.get("https://content.guardianapis.com/search", params={
                    "api-key": _key(source), "from-date": d.isoformat(), "to-date": to.isoformat(),
                    "page-size": 200, "page": page, "show-fields": "bodyText,headline,trailText,lang",
                    "tag": source.params["tag"]})
                r.raise_for_status()
                resp = r.json()["response"]
                for it in resp.get("results", []):
                    f = it.get("fields") or {}
                    yield {"url": it["webUrl"], "title": f.get("headline") or it.get("webTitle") or "",
                           "text": f.get("bodyText") or f.get("trailText") or "", "published_at": it["webPublicationDate"],
                           "extra": {"lead": f.get("trailText"), "keywords": [t["id"] for t in it.get("tags", [])]}}
                if page >= int(resp.get("pages", 1)):
                    break
                page += 1
            d = to + dt.timedelta(days=1)
    finally:
        if client is None:
            c.close()


def nyt(source, since, until, client=None):
    c = client or PoliteClient(rate=source.rate or 0.15)
    try:
        for d in _days(since, until):
            for page in range(10):
                r = c.get("https://api.nytimes.com/svc/search/v2/articlesearch.json", params={
                    "api-key": _key(source), "begin_date": d.strftime("%Y%m%d"), "end_date": d.strftime("%Y%m%d"),
                    "fq": source.params["fq"], "page": page})
                r.raise_for_status()
                docs = r.json()["response"]["docs"]
                if not docs:
                    break
                for it in docs:
                    h = it.get("headline") or {}
                    yield {"url": it["web_url"], "title": h.get("main") or h.get("print_headline") or "",
                           "text": it.get("lead_paragraph") or it.get("abstract") or it.get("snippet") or "",
                           "published_at": it["pub_date"],
                           "extra": {"lead": it.get("abstract"), "keywords": [k["value"] for k in it.get("keywords", [])],
                                     "section": it.get("section_name"), "doc_type": it.get("type_of_material")}}
    finally:
        if client is None:
            c.close()


def fred(source, since, until, client=None):
    c = client or PoliteClient()
    try:
        for sid in source.params["series"]:
            r = c.get("https://api.stlouisfed.org/fred/series/observations", params={
                "series_id": sid, "api_key": _key(source), "file_type": "json",
                "observation_start": since.isoformat(), "observation_end": until.isoformat()})
            r.raise_for_status()
            for o in r.json()["observations"]:
                try:
                    v = float(o["value"])
                except ValueError:
                    continue
                yield _series(f"fred.{sid}", source.params["freq"], o["date"], v, source)
    finally:
        if client is None:
            c.close()


def eia(source, since, until, client=None):
    c = client or PoliteClient()
    try:
        for route in source.params["routes"]:
            r = c.get(f"https://api.eia.gov/v2/{route['path']}/data", params={
                "api_key": _key(source), "frequency": source.params["freq"], "data[0]": "value",
                "start": since.strftime("%Y-%m"), "end": until.strftime("%Y-%m"),
                "facets[series][]": ",".join(route["series"])})
            r.raise_for_status()
            for d in r.json()["response"]["data"]:
                if d.get("value") is None:
                    continue
                yield _series(f"eia.{re.sub(r'[^A-Za-z0-9]+', '_', route['path'])}.{d['series']}", source.params["freq"],
                              _period(str(d["period"])), float(d["value"]), source, d.get("units"))
    finally:
        if client is None:
            c.close()


def comtrade(source, since, until, client=None):
    c = client or PoliteClient(rate=0.5)
    try:
        p = source.params
        for rep in p["reporters"]:
            for partner in p["partners"]:
                for year in range(since.year, until.year + 1):
                    r = c.get("https://comtradeapi.un.org/public/v1/preview/C/A/HS", params={
                        "reporterCode": rep, "period": year, "partnerCode": partner, "flowCode": "X,M"})
                    if r.status_code == 204:
                        continue
                    r.raise_for_status()
                    for d in r.json().get("data", []):
                        if d.get("primaryValue") is None:
                            continue
                        yield _series(f"comtrade.{rep}.{d['flowCode']}.{d['partnerCode']}", "yearly", f"{year}-01-01",
                                      float(d["primaryValue"]), source, "USD")
    finally:
        if client is None:
            c.close()


def acled(source, since, until, client=None):
    c = client or PoliteClient(rate=1.0)
    try:
        for year in range(since.year, until.year + 1):
            r = c.get("https://api.acleddata.com/acled/read", params={
                "key": _key(source), "email": os.environ["ACLED_EMAIL"], "year": year, "terms": "accept", "limit": 1000000})
            r.raise_for_status()
            for e in r.json().get("data", []):
                yield loaders._coded(source_event_id=f"acled:{e.get('event_id_cnty')}", scheme="acled", event_date=e.get("event_date"),
                                     actor_country=e.get("iso3") or loaders.name_iso(e.get("country", "")), action_country=None,
                                     event_code=e.get("event_type"), event_label=e.get("sub_event_type"), sector="geopolitics",
                                     sub_topic="conflict", magnitude_value=loaders._f(e.get("fatalities")), magnitude_unit="deaths",
                                     raw={"actors": [e.get("actor1"), e.get("actor2")], "location": e.get("location")})
    finally:
        if client is None:
            c.close()


FETCHERS = {"guardian": guardian, "nyt": nyt, "fred": fred, "eia": eia, "comtrade": comtrade, "acled": acled}


def fetch(source, since, until):
    return FETCHERS[source.api](source, since, until)
```

- [ ] **Step 4: Register the transport and fix registry entries**

In `src/news_db/ingest/base.py` change `TRANSPORTS = {"bulk_file": bulk_file.fetch}` to:
```python
from news_db.ingest import api, bulk_file
TRANSPORTS = {"bulk_file": bulk_file.fetch, "api": api.fetch}
```
In `registry.yaml` replace the `eia.params.routes` list with:
```yaml
      routes:
        - {path: petroleum/stoc/wceus, series: [WCESTUS1]}
        - {path: natural-gas/sto/nus, series: [NUS2NUS2]}
        - {path: coal/prod/sum, series: [CISPUS]}
      freq: monthly
```
and append after the `comtrade` entry:
```yaml
  - id: acled
    layer: A
    transport: api
    api: acled
    target: events_coded
    cadence: yearly
    start_date: 2018-01-01
    env_key: ACLED_KEY
    params: {countries: [China, United States, Japan, Germany, France, United Kingdom, Italy, Spain, Netherlands, Belgium, Poland]}
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_api.py tests/test_registry.py tests/test_ingest_base.py -v`
Expected: all passed

- [ ] **Step 6: Commit**

```bash
git add src/news_db/ingest/api.py src/news_db/ingest/base.py src/news_db/sources/registry.yaml tests/test_api.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: api fetchers for guardian, nyt, fred, eia, comtrade, acled

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 8: GDELT 2.0 BigQuery aggregation export

**Files:**
- Create: `src/news_db/ingest/bigquery.py`
- Modify: `src/news_db/ingest/base.py` (add `"bigquery": bigquery.fetch`)
- Test: `tests/test_bigquery.py`

**Interfaces:**
- Consumes: `registry.Source` (`params.countries` as CAMEO codes, `start_date`), `loaders.cameo`
- Produces: `bigquery.build_sql(countries: list[str], start: str, end: str) -> str`; `bigquery.rows_to_coded(rows: Iterable, scheme="gdelt2") -> Iterator[dict]`; `bigquery.fetch(source, since, until, client=None) -> Iterator[dict]` (client is `google.cloud.bigquery.Client`; created lazily so tests never import the library).

- [ ] **Step 1: Write the failing test**

`tests/test_bigquery.py`:
```python
import datetime as dt
import pytest
from news_db import registry
from news_db.ingest import bigquery


def test_build_sql_prunes_partitions_and_filters_countries():
    sql = bigquery.build_sql(["CH", "US"], "2015-02-01", "2015-02-28")
    assert "gdelt-bq.gdeltv2.events_partitioned" in sql
    assert "'2015-02-01'" in sql and "'2015-02-28'" in sql and "20150201" in sql and "20150228" in sql
    assert "Actor1CountryCode IN UNNEST(@countries) OR Actor2CountryCode IN UNNEST(@countries)" in sql
    assert "GROUP BY 1,2,3,4" in sql and "SQLDATE" in sql


def test_rows_to_coded_maps_cameo_and_counts():
    class R(dict):
        pass
    rows = [R(event_date=dt.date(2015, 3, 1), actor_country="CH", action_country="US", event_code="190", goldstein=-5.0, tone=-1.2, mentions=120, n=7)]
    out = list(bigquery.rows_to_coded(rows))
    assert len(out) == 1
    r = out[0]
    assert r["scheme"] == "gdelt2" and r["actor_country"] == "CHN" and r["action_country"] == "USA"
    assert r["event_date"] == "2015-03-01" and r["mentions"] == 120 and r["magnitude_value"] == 7 and r["magnitude_unit"] == "events"
    assert r["source_event_id"].startswith("gdelt2:")


def test_fetch_streams_chunks(monkeypatch):
    class FakeResult:
        def __init__(self, rows): self.rows = rows
        def result(self, page_size=None): return self
        def __iter__(self): return iter(self.rows)
    class FakeClient:
        def __init__(self): self.queries = []
        def query(self, sql, job_config=None): self.queries.append(sql); return FakeResult([
            dict(event_date=dt.date(2015, 2, 1), actor_country="JA", action_country=None, event_code="40", goldstein=0.0, tone=0.5, mentions=3, n=1)])
    src = registry.Source(id="gdelt2-agg", layer="A", transport="bigquery", cadence="monthly", start_date="2015-02-01",
                          target="events_coded", loader="gdelt2", params={"countries": ["JA", "CH"]})
    rows = list(bigquery.fetch(src, dt.date(2015, 2, 1), dt.date(2015, 2, 28), client=FakeClient()))
    assert len(rows) == 1 and rows[0]["actor_country"] == "JPN"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_bigquery.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.ingest.bigquery'`

- [ ] **Step 3: Implement bigquery.py**

```python
from news_db.ingest import loaders
from news_db.store import io

PAGE = 50_000


def build_sql(countries: list[str], start: str, end: str) -> str:
    sd, ed = start.replace("-", ""), end.replace("-", "")
    return f"""
SELECT PARSE_DATE('%Y%m%d', CAST(SQLDATE AS STRING)) AS event_date,
       Actor1CountryCode AS actor_country, Actor2CountryCode AS action_country, EventCode AS event_code,
       AVG(GoldsteinScale) AS goldstein, AVG(AvgTone) AS tone, SUM(NumMentions) AS mentions, COUNT(*) AS n
FROM `gdelt-bq.gdeltv2.events_partitioned`
WHERE _PARTITIONTIME >= DATE '{start}' AND _PARTITIONTIME <= DATE '{end}'
  AND SQLDATE BETWEEN {sd} AND {ed}
  AND (Actor1CountryCode IN UNNEST(@countries) OR Actor2CountryCode IN UNNEST(@countries))
GROUP BY 1,2,3,4
""".strip()


def rows_to_coded(rows):
    for r in rows:
        yield loaders._coded(
            source_event_id="gdelt2:" + io.hid("gdelt2", r["event_date"], r["actor_country"], r["action_country"], r["event_code"]),
            scheme="gdelt2", event_date=r["event_date"].isoformat(), actor_country=loaders.cameo(r["actor_country"] or ""),
            action_country=loaders.cameo(r["action_country"] or ""), event_code=r["event_code"], event_label=None,
            goldstein=float(r["goldstein"] or 0), tone=float(r["tone"] or 0), mentions=int(r["mentions"] or 0),
            magnitude_value=int(r["n"]), magnitude_unit="events", raw=None)


def fetch(source, since, until, client=None):
    if client is None:
        from google.cloud.bigquery import Client
        client = Client()
    sql = build_sql(source.params["countries"], since.isoformat(), until.isoformat())
    job = client.query(sql, job_config=_config(source.params["countries"]))
    rows = job.result(page_size=PAGE)   # server pages of PAGE rows; never materialised in full
    yield from rows_to_coded(rows)


def _config(countries):
    try:
        from google.cloud.bigquery import ArrayQueryParameter, QueryJobConfig
    except ImportError:   # library not installed (tests inject a fake client)
        return None
    return QueryJobConfig(query_parameters=[ArrayQueryParameter("countries", "STRING", countries)])
```

- [ ] **Step 4: Register the transport and verify against BigQuery before the big run**

In `base.py`: `TRANSPORTS = {..., "bigquery": bigquery.fetch}` with `from news_db.ingest import bigquery`.

Run: `uv sync --extra gcp && uv run python -c "from google.cloud.bigquery import Client; c=Client(); print(c.query('SELECT MIN(SQLDATE) AS d, COUNT(*) AS n FROM \`gdelt-bq.gdeltv2.events_partitioned\` WHERE _PARTITIONTIME = DATE \'2015-02-01\'').result().to_dataframe())"`
Expected: one row with `d` ≈ 20150201 and a positive `n`. If authentication fails, run `! gcloud auth application-default login` in the session and retry.
Then check the dry-run scan size for one year: `c.query(bigquery.build_sql([...], '2019-01-01', '2019-12-31'), job_config=bigquery._config([...]), )` with `job_config.dry_run = True` and print `job.total_bytes_processed`. Expected < 1 TB per year; if larger, run the backfill year by year (Task 19) instead of the full range.

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_bigquery.py -v`
Expected: 3 passed

- [ ] **Step 6: Commit**

```bash
git add src/news_db/ingest/bigquery.py src/news_db/ingest/base.py tests/test_bigquery.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: gdelt 2.0 bigquery daily aggregation export

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 9: Selector-driven site archive crawler (news panels, official texts, series tables)

**Files:**
- Create: `src/news_db/ingest/site_archive.py`
- Modify: `src/news_db/ingest/base.py` (add `"site_archive": site_archive.fetch`), `src/news_db/sources/registry.yaml` (`scfi.target: series`)
- Test: `tests/test_site_archive.py`

**Interfaces:**
- Consumes: `registry.Source` (`params.list_urls, list_range, item_selector, link_selector, title_selector, date_selector, body_selector, item_href_re, date_from, doc_type_map, release_series_map, scheduled, agency, country, series_id, freq, max_pages`), `http.PoliteClient`
- Produces: `site_archive.parse_date(text) -> str | None` (ISO date); `site_archive.date_from_url(url) -> str | None`; `site_archive.extract_items(html, base_url, params) -> list[dict]` (`{url, title, date_text}`); `site_archive.extract_body(html, url, params) -> tuple[str, str]`; `site_archive.paged_urls(list_url, params) -> Iterator[str]`; `site_archive.parse_series_table(html, params, source) -> Iterator[dict]`; `site_archive.fetch(source, since, until, client=None) -> Iterator[dict]`.

- [ ] **Step 1: Write the failing test**

`tests/test_site_archive.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_site_archive.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.ingest.site_archive'`

- [ ] **Step 3: Implement site_archive.py**

```python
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
    tnode = tree.css_first("h1") or (tree.css_first(params["title_selector"]) if params.get("title_selector") else None)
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
        daily = any("{date" in u for u in p["list_urls"])
        dates = [since + dt.timedelta(days=i) for i in range((until - since).days + 1)] if daily else [None]
        seen: set[str] = set()
        for d in dates:
            for list_url in p["list_urls"]:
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
```

- [ ] **Step 4: Register the transport**

In `base.py` `TRANSPORTS` add `"site_archive": site_archive.fetch` (import `site_archive`).

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_site_archive.py -v`
Expected: 5 passed

- [ ] **Step 6: Verify selectors against live sites (manual, networked)**

For each `site_archive` source, save a sample and print what the parser sees:
Run: `for s in cn-pboc cn-nbs cn-gacc us-fed eu-ecb jp-boj peoples-daily el-pais zeit japan-times scfi; do uv run news_db fixture --source $s; done`
(The `fixture` command is added in Task 18; it fetches the first list page and one detail page, stores them under `src/news_db/validate/fixtures/<source_id>/` and prints `{url, title, date_text}` per item plus the body length of the first item.)
Expected: each source prints ≥ 1 item with a non-null date and a body length ≥ 200. For any source with 0 items or short bodies, open the saved list HTML, find the correct CSS selectors, update `registry.yaml` for that source, and re-run. Repeat until all listed sources pass.

- [ ] **Step 7: Commit**

```bash
git add src/news_db/ingest/site_archive.py src/news_db/ingest/base.py src/news_db/sources/registry.yaml src/news_db/validate/fixtures tests/test_site_archive.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: selector-driven site archive crawler for panels, official texts and series

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 10: CC-NEWS streaming WARC filter

**Files:**
- Create: `src/news_db/ingest/ccnews.py`
- Modify: `src/news_db/config.py` (`ROBOTS_EXEMPT_HOSTS`, `DIRECT_HOSTS`), `src/news_db/ingest/http.py` (robots exemption + per-host direct client), `src/news_db/store/io.py` (`FLUSH` sentinel honoured by `write_table`)
- Modify: `src/news_db/ingest/base.py` (add `"ccnews": ccnews.fetch`; in `run_source` use `until_d` as the watermark for `ccnews`)
- Test: `tests/test_ccnews.py`, `tests/test_http.py`, `tests/test_store.py`

**Interfaces:**
- Consumes: `registry.Source` (`params.domain_map`), `http.PoliteClient.get/stream`
- Produces: `ccnews.months_between(since: date, until: date) -> Iterator[tuple[int, int]]` (clamped to ≥ 2016-08); `ccnews.month_list(client, year: int, month: int) -> list[str]` (from the per-month `crawl-data/CC-NEWS/YYYY/MM/warc.paths.gz` manifest — anonymous S3 listing is disabled, `?prefix=` serves an HTML shell); `ccnews.outlet_for(host: str, domain_map: dict) -> str | None`; `ccnews.iter_records(stream, domain_map) -> Iterator[tuple[str, str, str, bytes]]` (`outlet, uri, warc_date, body`; HTML responses only); `ccnews.to_row(outlet, uri, date, body) -> dict | None`; `ccnews.fetch(source, since, until, client=None) -> Iterator[dict]` that also yields `io.FLUSH` every `FLUSH_EVERY` files and appends finished files to `data/runs/ccnews_done.txt`, so an interrupted run (a month is 130–690 WARC files of ~1 GB) resumes after the last durable flush; `io.FLUSH` (sentinel row: flush buffered rows to parquet before the producer resumes).

**Live facts (2026-11-28):** `data.commoncrawl.org/robots.txt` is `Disallow: /` with the comment that HTTPS downloads are welcome; the local proxy streams this host at ~0.2 MB/s while a direct connection does ~9 MB/s, so the host is in `DIRECT_HOSTS`.

- [ ] **Step 1: Write the failing test**

`tests/test_ccnews.py`:
```python
import datetime as dt
import gzip
import io
from types import SimpleNamespace
import httpx
from warcio.archiveiterator import ArchiveIterator
from warcio.warcwriter import WARCWriter
from warcio.statusandheaders import StatusAndHeaders
from news_db import config
from news_db.ingest import ccnews, http
from news_db.store import io as store_io

HTML = ("<html><head><title>OPEC+ agrees to cut output by 1.2 million bpd</title></head><body><article>"
        + "".join(f"<p>Oil prices rose after producers agreed to deepen cuts, paragraph {i} says demand may tighten next quarter.</p>" for i in range(8))
        + "</article></body></html>").encode()
DOMAINS = {"theguardian.com": "guardian", "nytimes.com": "nyt", "bbc.co.uk": "bbc"}
ARTICLE = "https://www.theguardian.com/business/2024/jan/02/opec-cut"
PATHS = ("crawl-data/CC-NEWS/2024/01/CC-NEWS-20240101003000-00000.warc.gz\n"
         "crawl-data/CC-NEWS/2024/01/CC-NEWS-20240101013000-00001.warc.gz\n")
WARC_URLS = ["https://data.commoncrawl.org/" + p for p in PATHS.split()]


def _warc(path):
    with open(path, "wb") as f:
        writer = WARCWriter(f, gzip=True)
        for uri in [ARTICLE, "https://example.org/other"]:
            http_headers = StatusAndHeaders("200 OK", [("Content-Type", "text/html"), ("Content-Length", str(len(HTML)))])
            record = writer.create_warc_record(uri, "response", payload=io.BytesIO(HTML), http_headers=http_headers, warc_headers_dict={"WARC-Date": "2024-01-02T10:00:00Z"})
            writer.write_record(record)
    return path


def test_outlet_suffix_match():
    assert ccnews.outlet_for("www.theguardian.com", DOMAINS) == "guardian"
    assert ccnews.outlet_for("nytimes.com", DOMAINS) == "nyt"
    assert ccnews.outlet_for("guardian.example.com", DOMAINS) is None


def test_months_between_clamped():
    assert list(ccnews.months_between(dt.date(2016, 1, 1), dt.date(2016, 10, 15))) == [(2016, 8), (2016, 9), (2016, 10)]


def test_iter_records_filters_and_extracts(tmp_path):
    p = _warc(tmp_path / "x.warc.gz")
    with open(p, "rb") as f:
        recs = list(ccnews.iter_records(f, DOMAINS))
    assert len(recs) == 1
    outlet, uri, date, body = recs[0]
    assert outlet == "guardian" and date == "2024-01-02T10:00:00Z" and body == HTML
    row = ccnews.to_row(outlet, uri, date, body)
    assert row["source_id"] == "guardian" and "OPEC+" in row["title"] and len(row["text"]) > 500 and row["url"] == uri


def _client(warc_bytes: bytes):
    hits = []

    def handler(request):
        if request.url.path.endswith("warc.paths.gz"):
            if "2024/02" in request.url.path:
                return httpx.Response(404)
            return httpx.Response(200, content=gzip.compress(PATHS.encode()))
        hits.append(str(request.url))
        return httpx.Response(200, content=warc_bytes, headers={"content-type": "binary/octet-stream"})

    c = http.PoliteClient(rate=1000.0, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    return c, hits


def test_month_list_reads_paths_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS", tmp_path)
    monkeypatch.setattr(http, "RUNS", tmp_path)
    c, _ = _client(b"")
    assert ccnews.month_list(c, 2024, 1) == WARC_URLS
    assert ccnews.month_list(c, 2024, 2) == []


def test_fetch_streams_and_resumes_per_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(http, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(ccnews, "FLUSH_EVERY", 1)
    c, hits = _client(_warc(tmp_path / "x.warc.gz").read_bytes())
    src = SimpleNamespace(params={"domain_map": DOMAINS})
    out = list(ccnews.fetch(src, dt.date(2024, 1, 1), dt.date(2024, 1, 31), client=c))
    rows = [r for r in out if r is not store_io.FLUSH]
    assert [r["url"] for r in rows] == [ARTICLE, ARTICLE] and out.count(store_io.FLUSH) == 2
    assert hits == WARC_URLS
    done = tmp_path / "runs" / "ccnews_done.txt"
    assert done.read_text().split() == WARC_URLS
    hits.clear()
    assert list(ccnews.fetch(src, dt.date(2024, 1, 1), dt.date(2024, 1, 31), client=c)) == []
    assert hits == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ccnews.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.ingest.ccnews'`

- [ ] **Step 3: Implement ccnews.py**

```python
import datetime as dt
import gzip
import logging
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
ATTEMPTS = 3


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
        try:
            with c.stream(url) as r:
                r.raise_for_status()
                for outlet, uri, date, body in iter_records(r.iter_bytes(chunk_size=1 << 20), domain_map):
                    row = to_row(outlet, uri, date, body)
                    if row:
                        yield row
            return
        except httpx.HTTPError as e:
            if attempt == ATTEMPTS - 1:
                raise
            log.warning("%s failed (%s); retrying", url, e)


def fetch(source, since: dt.date, until: dt.date, client=None):
    c = client or PoliteClient(rate=4.0)
    try:
        done = _done()
        pending: list[str] = []
        for y, m in months_between(since, until):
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
```

Memory note: `ArchiveIterator` reads from the httpx byte stream record by record; at most one record (capped at `MAX_BODY` = 2 MB) is in memory, and `write_table` flushes every 50,000 rows or at each `io.FLUSH` (every 12 WARC files), so a 600 GB month never touches RAM as a whole. Measured on the smoke test: RSS ≈ 105 MB while streaming at 9 MB/s.

- [ ] **Step 4: Robots exemption, direct route for the data host, and the flush sentinel**

In `config.py` after `RATE_LIMIT`:
```python
# data.commoncrawl.org/robots.txt disallows crawlers but explicitly welcomes HTTPS data downloads
ROBOTS_EXEMPT_HOSTS = frozenset({"data.commoncrawl.org"})
# CloudFront is ~40x faster directly than through the local proxy (measured 9 MB/s vs 0.2 MB/s)
DIRECT_HOSTS = frozenset({"data.commoncrawl.org"})
```
In `http.py`: extract the client keyword arguments into `_client_kwargs(transport)` (`follow_redirects`, `timeout`, `User-Agent`, `transport`, `trust_env=False`), keep `self._direct = None`, add:
```python
    def _client_for(self, url: str) -> httpx.Client:
        if urlparse(url).hostname in config.DIRECT_HOSTS:
            if self._direct is None:
                self._direct = httpx.Client(**_client_kwargs(self._transport))
            return self._direct
        return self._c
```
use `self._client_for(url)` in `_request` and `stream`, close both clients in `close()`, and start `_allowed` with `if p.hostname in config.ROBOTS_EXEMPT_HOSTS: return True`.
In `store/io.py` add `FLUSH = object()` next to `BATCH`, and make `write_table` skip a row that `is FLUSH` after calling a local `flush()` helper (also used for the `BATCH` and final flushes).
Tests — `tests/test_http.py`:
```python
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
```
`tests/test_store.py`:
```python
def test_write_table_flush_sentinel(store):
    t = dt.datetime(2024, 3, 5, tzinfo=dt.timezone.utc)
    def row(i):
        return {"article_id": f"a{i}", "source_id": "guardian", "url": f"https://x/{i}", "title": "T", "lead": None,
                "body": None, "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": f"r{i}"}
    assert io.write_table("articles", [row(1), io.FLUSH, row(2), io.FLUSH, row(3)]) == 3
    parts = list((config.PARQUET_DIRS["articles"] / "y=2024" / "m=03").glob("*.parquet"))
    assert len(parts) == 3
    assert sorted(r["article_id"] for r in io.read_table("articles")) == ["a1", "a2", "a3"]
```

- [ ] **Step 5: Register the transport and the watermark rule**

In `base.py`: add `from news_db.ingest import ccnews` and `"ccnews": ccnews.fetch` in `TRANSPORTS`. In `run_source`, after `n = io.write_table(table, rows)` change the watermark line to:
```python
        max_pub = until_d if src.transport == "ccnews" else _max_published(table, source_id)
```
(CC-NEWS rows carry the outlet's `source_id`, so the panel-level max is the end of the processed month.)

- [ ] **Step 6: Run tests**

Run: `uv run pytest tests/test_ccnews.py tests/test_http.py tests/test_store.py tests/test_ingest_base.py -v`
Expected: all passed (16)

- [ ] **Step 7: Smoke test one real WARC file (manual, networked)**

Run (in the background; the file is 1 GB):
```bash
uv run python -c "from news_db.ingest import ccnews, http; c=http.PoliteClient(rate=4.0); u=ccnews.month_list(c,2016,8)[0]; print(u); n=0
with c.stream(u) as r: r.raise_for_status()
for o,uri,d,b in ccnews.iter_records(r.iter_bytes(chunk_size=1<<20), {'theguardian.com':'guardian','nytimes.com':'nyt'}): n+=1; row=ccnews.to_row(o,uri,d,b); print(n, uri, d, len(row['text']) if row else None) if n<=3 else None
print('records', n)"
```
Expected: a URL under `https://data.commoncrawl.org/crawl-data/CC-NEWS/2016/08/`, three printed rows with non-None text lengths (theguardian.com articles), ~9 MB/s direct download, `records` count > 0, process RSS ≈ 100 MB (`grep VmHWM /proc/<pid>/status`); `free -g` available memory must not drop by more than ~2 GB.

- [ ] **Step 8: Commit**

```bash
git add src/news_db/ingest/ccnews.py src/news_db/ingest/base.py src/news_db/ingest/http.py src/news_db/config.py src/news_db/store/io.py tests/test_ccnews.py tests/test_http.py tests/test_store.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: streaming cc-news warc filter with domain map

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

## Part 3 — Extraction

### Task 11: Normalize raw rows into articles and official docs (dedupe, language)

**Files:**
- Create: `src/news_db/extract/__init__.py`, `src/news_db/extract/normalize.py`, `tests/conftest.py`
- Modify: `tests/test_store.py` (drop its local `store` fixture), `tests/test_http.py`, `tests/test_ccnews.py` (drop manual `RUNS` remaps)
- Test: `tests/test_normalize.py`

**Interfaces:**
- Consumes: `raw` view, `io.write_table`, `io.hid`, `resource.duck_connect`
- Produces: `normalize.canonical_url(url) -> str`; `normalize.simhash64(text) -> int`; `normalize.hamming(a, b) -> int`; `normalize.detect_lang(text) -> str` (`zh-cn`/`zh-tw` → `zh`); `normalize.run(source_id: str | None = None, chunk: int = 5000) -> dict` (`{"articles": n, "official_docs": n, "duplicates": n}`; `articles` counts unique new articles); selects raw rows whose `raw_id` is absent from both target tables. Every raw article row is written (so the anti-join is idempotent); a repeat — same canonical URL, or simhash within `HAMMING_TOLERANCE` = 3 found through four 16-bit bands, same source and day — is written with the first row's `article_id`, so `latest()` collapses it. Language comes from the registry `lang` of the source (`ccnews` rows carry the outlet id) and falls back to `langdetect`.

`tests/conftest.py` provides two fixtures for the whole suite: an autouse `_scratch_dirs` that points `config.RUNS`, `http.RUNS`, `config.FEATURES`, `config.CACHE` at tmp (quota files and resume markers never land in the real `data/`), and `store` (the Task 2 fixture, moved here):

```python
import pytest
from news_db import config
from news_db.ingest import http
from news_db.store import schema


@pytest.fixture(autouse=True)
def _scratch_dirs(tmp_path, monkeypatch):
    # quota files, resume markers and caches always go to tmp, never to the real data/ tree
    monkeypatch.setattr(config, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(http, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(config, "FEATURES", tmp_path / "features")
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "RUNS", tmp_path / "data" / "runs")
    monkeypatch.setattr(http, "RUNS", tmp_path / "data" / "runs")
    monkeypatch.setattr(config, "DUCK_FILE", tmp_path / "data" / "news_db.duckdb")
    for k, v in schema.dir_layout(tmp_path / "data").items():
        config.PARQUET_DIRS[k] = v
    schema.init_store()
    yield
```

- [ ] **Step 1: Write the failing test**

`tests/test_normalize.py`:
```python
import datetime as dt
from news_db.store import io
from news_db.extract import normalize


def test_canonical_url():
    assert normalize.canonical_url("https://www.Example.com/a/b/?utm_source=x&fbclid=y&id=3#frag") == "https://example.com/a/b?id=3"
    assert normalize.canonical_url("http://www.bbc.co.uk/news/articles/c123?xtor=ES-211-") == "http://bbc.co.uk/news/articles/c123"


PARA = ("Oil prices rose on Tuesday after producers agreed to deepen output cuts, traders said, although gains were limited by a stronger dollar "
        "and lingering concerns about demand growth in Asia. Brent crude futures settled 2.1 percent higher at $78.40 a barrel while WTI closed at $73.85. "
        "Analysts said the market would watch inventories data due on Wednesday, with several banks revising their price forecasts upward "
        "following the announcement of the cuts, which take effect next month and run through the end of the year. " * 2)
OTHER = ("The central bank left its policy rate unchanged on Thursday but signalled that further easing remains possible if inflation cools. " * 2)


def test_simhash_near_duplicates():
    a = normalize.simhash64(PARA)
    b = normalize.simhash64(PARA + " Sources say the deal could be extended if prices remain volatile.")
    c = normalize.simhash64(OTHER)
    assert normalize.hamming(a, b) <= 3 and normalize.hamming(a, c) > 6


def test_detect_lang():
    assert normalize.detect_lang("Oil prices rose on Tuesday after producers agreed to deepen output cuts.") == "en"
    assert normalize.detect_lang("人民银行开展逆回购操作，释放长期资金约一万亿元。") == "zh"


def test_run_dedupes_and_splits_official(store):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    rows = [
        {"raw_id": "r1", "source_id": "guardian", "kind": "article", "url": "https://www.theguardian.com/a?utm_source=x", "title": "OPEC+ cuts", "text": "Oil prices rose on Tuesday after producers agreed to deepen output cuts, traders said. " * 3, "published_at": t, "retrieved_at": t, "extra": {"lead": "lead", "keywords": ["oil"]}},
        {"raw_id": "r2", "source_id": "guardian", "kind": "article", "url": "https://www.theguardian.com/a", "title": "OPEC+ cuts", "text": "Oil prices rose on Tuesday after producers agreed to deepen output cuts, traders said. " * 3, "published_at": t, "retrieved_at": t, "extra": {"lead": "lead", "keywords": []}},
        {"raw_id": "r3", "source_id": "cn-pboc", "kind": "official", "url": "https://www.pbc.gov.cn/x/1", "title": "逆回购", "text": "人民银行开展操作。" * 10, "published_at": t, "retrieved_at": t, "extra": {"agency": "PBoC", "country": "CHN", "doc_type": "statement", "release_series_id": "pboc_omo", "scheduled": False}},
    ]
    io.write_table("raw", rows)
    out = normalize.run()
    assert out == {"articles": 1, "official_docs": 1, "duplicates": 1}
    arts = io.read_table("articles")
    assert len(arts) == 2   # the repeat is written too, sharing the first row's article_id and arts[0]["article_id"] == arts[1]["article_id"]
    arts = io.read_table("articles", src=io.latest("articles", "article_id"))
    assert len(arts) == 1
    assert arts[0]["url"] == "https://theguardian.com/a" and arts[0]["lead"] == "lead" and arts[0]["lang"] == "en"
    assert arts[0]["keywords"] == '["oil"]' and arts[0]["article_id"] == normalize.io.hid("guardian", "https://theguardian.com/a")
    docs = io.read_table("official_docs")
    assert docs[0]["agency"] == "PBoC" and docs[0]["doc_type"] == "statement" and docs[0]["release_series_id"] == "pboc_omo"
    assert normalize.run() == {"articles": 0, "official_docs": 0, "duplicates": 0}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_normalize.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.extract'` (then, after a first implementation: the short-sentence simhash test and the second `run()` expose the two design points above — repeats must be written with the shared `article_id`)

- [ ] **Step 3: Implement normalize.py**

`src/news_db/extract/__init__.py`: empty file.

```python
import hashlib
import json
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException
from news_db import registry, resource
from news_db.store import io

DetectorFactory.seed = 0
STRIP_PARAMS = {"fbclid", "gclid", "ref", "ref_src", "mc_cid", "mc_eid", "xtor"}
HAMMING_TOLERANCE = 3
_LANG_ALIAS = {"zh-cn": "zh", "zh-tw": "zh"}


def canonical_url(url: str) -> str:
    parts = urlsplit((url or "").strip())
    q = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False) if not k.startswith("utm_") and k not in STRIP_PARAMS]
    host = parts.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    path = re.sub(r"/+$", "", parts.path) or "/"
    return urlunsplit((parts.scheme.lower() or "http", host, path, urlencode(q), ""))


def simhash64(text: str) -> int:
    toks = re.findall(r"\w+", (text or "").lower())
    if not toks:
        return 0
    shingles = toks if len(toks) < 3 else [" ".join(toks[i:i + 3]) for i in range(len(toks) - 2)]
    v = [0] * 64
    for s in shingles:
        h = int(hashlib.md5(s.encode("utf-8")).hexdigest()[:16], 16)
        for i in range(64):
            v[i] += 1 if (h >> i) & 1 else -1
    return sum(1 << i for i in range(64) if v[i] > 0)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def detect_lang(text: str) -> str:
    if not text or len(text) < 20:
        return ""
    try:
        code = detect(text[:1000])
    except LangDetectException:
        return ""
    return _LANG_ALIAS.get(code, code)


_LANGS: dict[str, str] | None = None


def _source_lang(source_id: str) -> str:
    """Registry language for the source (ccnews rows carry the outlet id as source_id); empty when unknown."""
    global _LANGS
    if _LANGS is None:
        _LANGS = {s.id: s.lang for s in registry.load_registry().values()}
    return _LANGS.get(source_id, "")


def _pending_sql(source_id: str | None, kind: str) -> str:
    f = f"r.source_id = '{source_id}' AND " if source_id else ""
    return f"""
        SELECT r.* FROM raw r
        LEFT JOIN (SELECT DISTINCT raw_id FROM articles UNION SELECT DISTINCT raw_id FROM official_docs) d ON r.raw_id = d.raw_id
        WHERE d.raw_id IS NULL AND r.kind = '{kind}' AND {f}TRUE
        ORDER BY r.source_id, r.published_at, r.raw_id"""


def _iter_pending(source_id, kind, chunk):
    con = resource.duck_connect()
    try:
        cur = con.execute(_pending_sql(source_id, kind))
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                return
            yield [dict(zip(cols, r)) for r in rows]
    finally:
        con.close()


def _extra(r: dict) -> dict:
    try:
        return json.loads(r.get("extra") or "{}")
    except json.JSONDecodeError:
        return {}


def _bands(h: int) -> list[int]:
    return [(h >> (16 * i)) & 0xFFFF for i in range(4)]   # distance <= 3 forces at least one identical 16-bit band


def _article_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """Every raw row becomes an article row; repeats (same canonical URL or simhash within tolerance, same source and
    day) get the first row's article_id so `latest()` collapses them and the anti-join stays idempotent."""
    out, dups = [], 0
    urls: dict[tuple, dict[str, str]] = {}
    bands: dict[tuple, list[tuple[int, str]]] = {}
    for r in rows:
        ex = _extra(r)
        curl = canonical_url(r["url"])
        day = (r["source_id"], (r["published_at"] or io.now_utc()).date())
        text = (r.get("title") or "") + " " + (r.get("text") or "")
        h = simhash64(text)
        seen = urls.setdefault(day, {})
        aid = seen.get(curl)
        if aid is None:
            for i, b in enumerate(_bands(h)):
                for h0, a0 in bands.get(day + (i, b), []):
                    if hamming(h, h0) <= HAMMING_TOLERANCE:
                        aid = a0
                        break
                if aid:
                    break
        dups += aid is not None
        if aid is None:
            aid = io.hid(r["source_id"], curl)
            seen[curl] = aid
            for i, b in enumerate(_bands(h)):
                bands.setdefault(day + (i, b), []).append((h, aid))
        out.append({"article_id": aid, "source_id": r["source_id"], "url": curl,
                    "title": r.get("title"), "lead": ex.get("lead"), "body": r.get("text"),
                    "keywords": ex.get("keywords") or [], "lang": _source_lang(r["source_id"]) or detect_lang(text),
                    "published_at": r["published_at"], "retrieved_at": r["retrieved_at"], "raw_id": r["raw_id"]})
    return out, dups


def _official_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ex = _extra(r)
        out.append({"doc_id": io.hid(r["source_id"], canonical_url(r["url"])), "source_id": r["source_id"],
                    "agency": ex.get("agency"), "country": ex.get("country"), "doc_type": ex.get("doc_type"),
                    "title": r.get("title"), "body": r.get("text"), "published_at": r["published_at"],
                    "retrieved_at": r["retrieved_at"], "url": r["url"], "scheduled": bool(ex.get("scheduled")),
                    "release_series_id": ex.get("release_series_id"), "policy_stance": None, "raw_id": r["raw_id"]})
    return out


def run(source_id: str | None = None, chunk: int = 5000) -> dict:
    n_art = n_doc = n_dup = 0
    for rows in _iter_pending(source_id, "article", chunk):
        out, d = _article_rows(rows)
        n_art += io.write_table("articles", out) - d
        n_dup += d
    for rows in _iter_pending(source_id, "official", chunk):
        n_doc += io.write_table("official_docs", _official_rows(rows))
    return {"articles": n_art, "official_docs": n_doc, "duplicates": n_dup}
```

Memory note: `_pending_sql` is an anti-join executed by DuckDB under the 4 GB limit with spilling to disk; rows are fetched 5,000 at a time, so RAM stays flat regardless of raw table size.

- [ ] **Step 4: Run tests**

Run: `uv run pytest -q`
Expected: 41 passed

- [ ] **Step 5: Commit**

```bash
git add src/news_db/extract tests/conftest.py tests/test_normalize.py tests/test_store.py tests/test_http.py tests/test_ccnews.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: normalize raw rows into articles and official docs with dedupe

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 12: Taxonomy, lexicon rules and coded-event mapping

**Files:**
- Create: `src/news_db/extract/taxonomy.py`, `src/news_db/extract/taxonomy.yaml`, `src/news_db/extract/lexicon.yaml`, `src/news_db/extract/rules.py`
- Modify: `src/news_db/ingest/loaders.py` (`gdelt1`, `icews` call `taxonomy.map_coded`), `src/news_db/ingest/bigquery.py` (`rows_to_coded` calls `taxonomy.map_coded`)
- Test: `tests/test_rules.py`

**Interfaces:**
- Produces: `taxonomy.load(path=None) -> dict` (parsed YAML); `taxonomy.sectors() -> list[str]`; `taxonomy.sub_topics(sector) -> list[str]`; `taxonomy.all_sub_topics() -> dict[str, str]` (sub-topic → sector); `taxonomy.map_coded(scheme: str, code: str | None, label: str | None) -> tuple[str | None, str | None]` — GDELT (`gdelt1`/`gdelt2`) by two-digit CAMEO prefix, GTA by measure + title (`gta_labels`, default `quotas`), ICEWS by its event-type label (`icews_labels`), `gsdb`/`ties` → sanctions, `ucdp`/`acled` → conflict; `rules.compile_lexicon(path=None) -> dict[str, re.Pattern]`; `rules.score(text: str, lexicon=None) -> tuple[float, dict]` (`min(1, hits / THRESHOLD_HITS=3)`, `{sub_topic: hits}`); `rules.run(chunk: int = 5000) -> int` (scores each `article_id` without an `article_scores` row — `GROUP BY article_id` with `any_value`, so repeat rows from Task 11 score once; writes `article_scores` rows with `stage="rules"`).
Lexicon matching conventions: ASCII terms match whole words only (`war` never hits `toward`, `mine` is not a term), a trailing `*` matches any suffix (`sanction*`, `tariff*`, `refin*`), CJK terms match as substrings, everything is case-insensitive.

- [ ] **Step 1: Write the failing test**

`tests/test_rules.py`:
```python
import datetime as dt
from news_db.store import io
from news_db.extract import rules, taxonomy


def test_taxonomy_shapes():
    assert "energy" in taxonomy.sectors()
    assert "opec_quota" in taxonomy.sub_topics("energy")
    assert taxonomy.all_sub_topics()["opec_quota"] == "energy"
    assert taxonomy.map_coded("gdelt1", "190", None) == ("geopolitics", "conflict")
    assert taxonomy.map_coded("gdelt1", "042", None) == ("geopolitics", "diplomacy")
    assert taxonomy.map_coded("gdelt2", "190", None) == ("geopolitics", "conflict")
    assert taxonomy.map_coded("icews", None, "Fight with artillery and tanks") == ("geopolitics", "conflict")
    assert taxonomy.map_coded("icews", None, "Make statement") == ("geopolitics", "diplomacy")
    assert taxonomy.map_coded("gta", "Tariff", "US raises tariffs on steel") == ("trade_policy", "tariffs")
    assert taxonomy.map_coded("gta", "Export ban", "China bans exports of gallium") == ("trade_policy", "export_controls")
    assert taxonomy.map_coded("gta", "Mystery measure", "Something") == ("trade_policy", "quotas")
    assert taxonomy.map_coded("gsdb", None, "") == ("trade_policy", "sanctions")
    assert taxonomy.map_coded("ucdp", None, None) == ("geopolitics", "conflict")


def test_rule_score_hits_subtopics():
    lex = rules.compile_lexicon()
    s, hits = rules.score("OPEC+ agrees to deepen oil output cuts by 1.2 million barrels per day", lex)
    assert s > 0.5 and hits.get("opec_quota", 0) >= 2 and "supply_disruption" not in hits
    s2, hits2 = rules.score("人民银行宣布降准0.5个百分点，释放长期资金约1万亿元", lex)
    assert s2 > 0.3 and hits2.get("rates_decision", 0) >= 1
    s3, hits3 = rules.score("The team won the championship after a thrilling final", lex)
    assert s3 == 0.0 and hits3 == {}
    s4, hits4 = rules.score("A friend of mine voted toward the warehouse district", lex)
    assert hits4 == {}   # ascii terms match whole words only


def test_rule_score_prefix_terms():
    lex = rules.compile_lexicon()
    _, hits = rules.score("The EU imposed sanctions on Russian oil; tariffs take effect", lex)
    assert hits["sanctions"] == 1 and hits["tariffs"] == 1


def test_rules_run_scores_pending(store):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    art = {"source_id": "guardian", "url": "u", "lead": None, "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": "r1"}
    io.write_table("articles", [dict(art, article_id="a1", title="OPEC+ agrees to output cut", body="Oil rose."),
                                dict(art, article_id="a1", title="OPEC+ agrees to output cut", body="Oil rose."),   # repeat row, same article_id
                                dict(art, article_id="a2", title="Team wins final", body="What a match.")])
    assert rules.run() == 2
    rows = io.read_table("article_scores", src=io.latest("article_scores", "article_id"))
    assert sorted(r["stage"] for r in rows) == ["rules", "rules"] and len(rows) == 2
    a1 = next(r for r in rows if r["article_id"] == "a1")
    assert a1["rule_score"] > 0.5 and a1["relevant_score"] == a1["rule_score"] and '"opec_quota"' in a1["rule_hits"]
    assert rules.run() == 0
```
(`tests/conftest.py` from Task 11 already provides `store`.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_rules.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.extract.taxonomy'`

- [ ] **Step 3: Write taxonomy.yaml**

```yaml
sectors:
  energy: [supply_disruption, opec_quota, inventories, refining_outage, lng, coal, power, strategic_reserve]
  metals_minerals: [mine_disruption, export_restriction, smelter_curtailment, inventory, china_demand, battery_metals]
  agriculture: [weather, crop_condition, export_ban_quota, state_purchases, crop_report, livestock]
  softs_newenergy: [sugar, cotton, coffee, rubber, fertilizers, lithium_cobalt, rare_earth]
  freight: [capacity, rates, port_congestion, canal_blockage, strikes, bunker_fuel, sanctions_shipping]
  fx: [intervention, devaluation, rate_differential, capital_controls]
  macro: [rates_decision, inflation_release, gdp, stimulus, credit, labor_market]
  trade_policy: [tariffs, sanctions, export_controls, anti_dumping, trade_deal, quotas]
  geopolitics: [conflict, election, protest, diplomacy, embargo]
prototypes:
  opec_quota: ["OPEC+ agrees to cut oil output", "石油输出国组织决定减产", "OPEC+ prolongs production cuts", "産油国協会が減産を決定"]
  supply_disruption: ["Hurricane shuts Gulf of Mexico oil production", "油田因袭击停产", "Pipeline explosion halts crude flows"]
  inventories: ["US crude inventories rose by 3 million barrels", "美国原油库存增加"]
  rates_decision: ["Federal Reserve raises interest rates by 25 basis points", "人民银行降准0.5个百分点", "ECB cuts deposit rate", "日本銀行が利上げを決定"]
  tariffs: ["US imposes 25% tariff on steel imports", "美国对钢铝加征关税", "EU approves tariffs on Chinese EVs"]
  sanctions: ["US sanctions Iranian oil exports", "美国制裁伊朗石油出口", "EU adopts new sanctions package on Russia"]
  export_controls: ["China bans exports of gallium and germanium", "中国对镓锗实施出口管制", "Japan restricts chipmaking equipment exports"]
  port_congestion: ["Port congestion delays container ships", "港口拥堵导致船舶等待"]
  canal_blockage: ["Container ship blocks Suez Canal", "苏伊士运河堵塞"]
  mine_disruption: ["Copper mine suspended after accident", "铜矿因事故停产"]
  weather: ["Drought cuts wheat yields in Australia", "干旱影响小麦产量"]
  crop_report: ["USDA raises corn yield estimate", "美国农业部上调玉米单产预估"]
  intervention: ["Japan intervenes to support the yen", "日本干预汇市支撑日元"]
  devaluation: ["China devalues the yuan by 1.9 percent", "人民币中间价下调"]
  conflict: ["Russia launches invasion of Ukraine", "俄罗斯对乌克兰发动军事行动", "Missile strikes hit Kyiv"]
  election: ["Opposition wins general election", "反对党赢得大选"]
  stimulus: ["China announces stimulus package for infrastructure", "中国推出基建刺激计划"]
coded_map:
  gdelt:
    "01": [geopolitics, diplomacy]
    "02": [geopolitics, diplomacy]
    "03": [geopolitics, diplomacy]
    "04": [geopolitics, diplomacy]
    "05": [geopolitics, diplomacy]
    "06": [geopolitics, diplomacy]
    "07": [macro, stimulus]
    "08": [geopolitics, diplomacy]
    "09": [geopolitics, dispute]
    "10": [geopolitics, dispute]
    "11": [geopolitics, dispute]
    "12": [geopolitics, dispute]
    "13": [geopolitics, conflict]
    "14": [geopolitics, protest]
    "15": [geopolitics, conflict]
    "16": [trade_policy, sanctions]
    "17": [geopolitics, conflict]
    "18": [geopolitics, conflict]
    "19": [geopolitics, conflict]
    "20": [geopolitics, conflict]
  icews_labels:   # ICEWS 'Event Type' labels, matched as lowercase substrings in order
    protest: [geopolitics, protest]
    rally: [geopolitics, protest]
    sanction: [trade_policy, sanctions]
    embargo: [geopolitics, embargo]
    fight: [geopolitics, conflict]
    assault: [geopolitics, conflict]
    massacre: [geopolitics, conflict]
    violence: [geopolitics, conflict]
    military: [geopolitics, conflict]
    attack: [geopolitics, conflict]
    abduct: [geopolitics, conflict]
    arrest: [geopolitics, conflict]
    execute: [geopolitics, conflict]
    seize: [geopolitics, conflict]
    deploy: [geopolitics, conflict]
    mobilize: [geopolitics, conflict]
    threaten: [geopolitics, conflict]
    expel: [geopolitics, diplomacy]
    default: [geopolitics, diplomacy]
  gta_labels:
    tariff: [trade_policy, tariffs]
    anti-dumping: [trade_policy, anti_dumping]
    anti-subsidy: [trade_policy, anti_dumping]
    export ban: [trade_policy, export_controls]
    export restriction: [trade_policy, export_controls]
    quota: [trade_policy, quotas]
    sanction: [trade_policy, sanctions]
    subsidy: [trade_policy, trade_deal]
    incentive: [trade_policy, trade_deal]
    investment: [trade_policy, trade_deal]
    default: [trade_policy, quotas]
```

- [ ] **Step 4: Write lexicon.yaml (starter, extend during evaluation)**

```yaml
# Starter lexicon (extend during evaluation). Terms are matched case-insensitively; a term made of
# ASCII letters/digits matches whole words only ("war" never hits "toward"); a trailing * matches any
# suffix ("sanction*" hits sanctions, sanctioned); CJK terms match as substrings.
opec_quota: [OPEC, 石油输出国组织, 产油国, 减产, 增产, production cut*, output cut*, output quota*, 产量配额]
supply_disruption: [supply disruption*, 供应中断, force majeure, 不可抗力, pipeline explosion*, 管道爆炸, outage*, 停产, hurricane*, 飓风, strike halt*, 袭击油田]
inventories: [inventor*, 库存, stockpile*, crude stocks, strategic reserve, 战略储备, SPR release*]
refining_outage: [refin*, 炼厂, 炼油]
lng: [LNG, 液化天然气, liquefied natural gas, gas tanker*]
coal: [coal, 煤炭, thermal coal, 动力煤, coking coal, 焦煤]
power: [electricity, 电力, power generation, 发电量, grid*, 电网, blackout*, 停电]
strategic_reserve: [strategic petroleum reserve, 战略石油储备, strategic reserve*, 国家储备, reserve release*]
mine_disruption: [mining, 矿山, 铜矿, 铁矿, mine suspended, mine collapse*, 矿难, landslide*, tailings, 尾矿]
export_restriction: [export restriction*, 出口限制, export licence*, 出口许可, export quota*, 出口配额]
smelter_curtailment: [smelter*, 冶炼厂, curtail*, 限产, 减产, power rationing, 限电]
china_demand: [China demand, 中国需求, property sector, 房地产, infrastructure spending, 基建, stimulus, 刺激]
battery_metals: [lithium, 锂, cobalt, 钴, nickel, 镍, battery, 电池]
weather: [drought*, 干旱, flood*, 洪水, hurricane*, 飓风, frost, 霜冻, heatwave*, 热浪, La Niña, El Niño, 厄尔尼诺, 拉尼娜]
crop_condition: [crop condition*, 作物长势, harvest*, 收割, planting, 播种, crop yield*, 单产]
export_ban_quota: [export ban*, 出口禁令, export quota*, 出口配额, export curb*, 限制出口]
state_purchases: [state purchases, 收储, reserve purchases, 拍卖, tender*, 招标]
crop_report: [USDA, 美国农业部, WASDE, crop report*, 供需报告, production estimate*, 产量预估]
rates_decision: [interest rate*, 利率, rate hike*, 加息, rate cut*, 降息, 降准, RRR, reserve requirement*, Federal Reserve, 美联储, FOMC, ECB, 欧洲央行, BOJ, 日本央行, 人民银行, PBoC, central bank*, 央行, policy rate*, benchmark rate*, LPR]
inflation_release: [inflation, 通胀, CPI, PPI, consumer price*, 消费者价格, producer price*, 生产者价格]
gdp: [GDP, 国内生产总值, economic growth, 经济增长, recession*, 衰退]
stimulus: [stimulus, 刺激, fiscal package*, 财政, special bonds, 专项债, infrastructure plan*, 基建计划]
credit: [credit growth, 社融, social financing, new loans, 新增贷款, M2, lending, 信贷]
labor_market: [unemployment, 失业率, nonfarm payroll*, 非农, jobs report*, 就业]
tariffs: [tariff*, 关税, dut*, Section 232, Section 301, 301调查, 加征]
sanctions: [sanction*, 制裁, entity list, 实体清单, SDN, OFAC]
export_controls: [export control*, 出口管制, export ban*, 出口禁令, gallium, 镓, germanium, 锗, graphite, 石墨, chip export*, 芯片出口]
anti_dumping: [anti-dumping, 反倾销, anti-subsidy, 反补贴, countervailing dut*]
trade_deal: [trade deal*, 贸易协定, free trade agreement*, 自贸协定, WTO, 世贸]
quotas: [quota*, 配额, 关税配额]
intervention: [interven*, 干预, currency intervention, 汇市干预, buying yen, selling dollars]
devaluation: [devalue*, devaluation, 贬值, 中间价, guidance rate, currency weak*]
rate_differential: [yield spread*, 利差, rate differential, carry trade*]
capital_controls: [capital control*, 资本管制, capital outflow*, 资本外流]
conflict: [missile*, 导弹, invasion*, 入侵, airstrike*, 空袭, war, 战争, 战事, troops, 军队, attack*, 袭击, ceasefire, 停火]
election: [election*, 大选, 选举, referendum*, 公投]
protest: [protest*, 抗议, riot*, 骚乱, demonstration*, 示威, strike*, 罢工]
diplomacy: [summit*, 峰会, 会晤, talks, 谈判, negotiation*, 外交, diplomat*, peace talks, 停战谈判]
embargo: [embargo*, 禁运, blockade*, 封锁]
port_congestion: [port congestion, 港口拥堵, backlog*, 滞港, waiting time, 等待时间, berthing]
canal_blockage: [Suez, 苏伊士, Panama Canal, 巴拿马运河, canal*, 运河, blockage, 堵塞, Cape of Good Hope]
rates: [freight rate*, 运价, freight index, SCFI, BDI, Baltic Dry, 波罗的海, container rate*, 集装箱运价, spot rate*]
capacity: [shipping capacity, 运力, container ship order*, vessel*, 船舶, blank sailing*, 停航]
strikes: [dockworker*, 码头工人罢工, port strike*, 港口罢工, walkout*]
bunker_fuel: [bunker fuel, 燃油附加费, fuel surcharge*, IMO 2020]
sanctions_shipping: [sanctioned tanker*, dark fleet, shadow fleet, oil tanker*, 油轮, price cap, 价格上限]
lithium_cobalt: [lithium, 锂, cobalt, 钴]
rare_earth: [rare earth*, 稀土, gallium, 镓, germanium, 锗]
fertilizers: [fertilizer*, 化肥, urea, 尿素, potash, 钾肥]
sugar: [sugar, 糖, sugarcane*, 甘蔗, ethanol]
cotton: [cotton, 棉花, xinjiang cotton]
coffee: [coffee, 咖啡, arabica, robusta]
rubber: [rubber, 橡胶, TSR, latex]
```

- [ ] **Step 5: Implement taxonomy.py and rules.py**

`src/news_db/extract/taxonomy.py`:
```python
from pathlib import Path
import yaml

PATH = Path(__file__).parent / "taxonomy.yaml"
_TX = None


def load(path: Path | None = None) -> dict:
    global _TX
    if _TX is None or path is not None:
        _TX = yaml.safe_load((path or PATH).read_text(encoding="utf-8"))
    return _TX


def sectors() -> list[str]:
    return list(load()["sectors"])


def sub_topics(sector: str) -> list[str]:
    return list(load()["sectors"][sector])


def all_sub_topics() -> dict[str, str]:
    return {st: sec for sec, sts in load()["sectors"].items() for st in sts}


def map_coded(scheme: str, code: str | None, label: str | None) -> tuple[str | None, str | None]:
    """Sector and sub-topic for a coded-event scheme; `code` is the CAMEO code for GDELT, the GTA measure
    or the ICEWS event-type label."""
    tx = load()
    if scheme in ("gsdb", "ties"):
        return "trade_policy", "sanctions"
    if scheme in ("ucdp", "acled"):
        return "geopolitics", "conflict"
    text = f"{code or ''} {label or ''}".lower()
    table = {"gta": "gta_labels", "icews": "icews_labels"}.get(scheme)
    if table:
        for key, val in tx["coded_map"][table].items():
            if key != "default" and key in text:
                return tuple(val)
        return tuple(tx["coded_map"][table]["default"])
    prefix = (code or "").strip()[:2]
    return tuple(tx["coded_map"]["gdelt"].get(prefix, ["geopolitics", "diplomacy"]))
```

`src/news_db/extract/rules.py`:
```python
import re
from pathlib import Path
import yaml
from news_db import resource
from news_db.store import io

LEXICON_PATH = Path(__file__).parent / "lexicon.yaml"
THRESHOLD_HITS = 3.0   # this many lexicon hits saturate the score


def _term(t: str) -> str:
    t = t.strip()
    ascii_word = bool(re.match(r"[A-Za-z0-9]", t)) and bool(re.search(r"[A-Za-z]", t))
    if t.endswith("*"):
        body = re.escape(t[:-1]) + r"\w*"
    else:
        body = re.escape(t)
    return rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])" if ascii_word and not t.endswith("*") else (
        rf"(?<![A-Za-z0-9]){body}" if ascii_word else body)


def compile_lexicon(path: Path | None = None) -> dict[str, re.Pattern]:
    raw = yaml.safe_load((path or LEXICON_PATH).read_text(encoding="utf-8"))
    return {st: re.compile("|".join(_term(t) for t in sorted(terms, key=len, reverse=True)), re.IGNORECASE) for st, terms in raw.items()}


def score(text: str, lexicon: dict[str, re.Pattern] | None = None) -> tuple[float, dict]:
    lex = lexicon or compile_lexicon()
    hits = {st: len(p.findall(text or "")) for st, p in lex.items()}
    hits = {k: v for k, v in hits.items() if v}
    return min(1.0, sum(hits.values()) / THRESHOLD_HITS), hits


def _pending_sql() -> str:
    latest = io.latest("article_scores", "article_id")
    return (f"SELECT a.article_id, any_value(a.title) AS title, any_value(a.lead) AS lead, any_value(a.body) AS body "
            f"FROM articles a LEFT JOIN {latest} s ON s.article_id = a.article_id "
            f"WHERE s.article_id IS NULL GROUP BY a.article_id ORDER BY a.article_id")


def run(chunk: int = 5000) -> int:
    lex = compile_lexicon()
    n = 0
    con = resource.duck_connect()
    try:
        cur = con.execute(_pending_sql())
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                return n
            out = []
            for r in rows:
                r = dict(zip(cols, r))
                s, hits = score(" ".join(x for x in (r["title"], r["lead"], (r["body"] or "")[:2000]) if x), lex)
                out.append({"article_id": r["article_id"], "rule_score": s, "rule_hits": hits, "sub_topic_emb": None,
                            "max_sim": None, "relevant_score": s, "stage": "rules", "updated_at": io.now_utc()})
            n += io.write_table("article_scores", out)
    finally:
        con.close()
```

- [ ] **Step 6: Apply the coded map in loaders and bigquery**

`from news_db.extract import taxonomy` at the top of `loaders.py` and `bigquery.py`. In `loaders.gdelt1` after the country filter:
```python
            sector, sub = taxonomy.map_coded("gdelt1", row[26], None)
```
and pass `sector=sector, sub_topic=sub` to `_coded`. In `loaders.icews` (ICEWS has CAMEO *labels*, not codes):
```python
            sector, sub = taxonomy.map_coded("icews", None, row.get("Event Type"))
```
In `loaders.gta` (GTA's own sector column is the affected industry, kept in `raw`):
```python
            sector, sub = taxonomy.map_coded("gta", row.get(cols["measure"]), row.get(cols["title"]))
            ... event_code=row.get(cols["measure"]), event_label=row.get(cols["title"]), sector=sector, sub_topic=sub,
                raw={"url": row.get(cols["url"]), "gta_sector": row.get(cols["sector"])}
```
In `bigquery.rows_to_coded`:
```python
        sector, sub = taxonomy.map_coded("gdelt2", r["event_code"], None)
```
passed as `sector=sector, sub_topic=sub`. In `tests/test_bulk.py` add `assert r["sector"] == "geopolitics" and r["sub_topic"] == "conflict"` to `test_gdelt1_loader_filters_countries`, and the same assertion to `tests/test_bigquery.py::test_rows_to_coded_maps_cameo_and_counts`.

- [ ] **Step 7: Run tests**

Run: `uv run pytest -q`
Expected: 45 passed

- [ ] **Step 8: Commit**

```bash
git add src/news_db/extract/taxonomy.py src/news_db/extract/taxonomy.yaml src/news_db/extract/lexicon.yaml src/news_db/extract/rules.py src/news_db/ingest/loaders.py src/news_db/ingest/bigquery.py tests/test_rules.py tests/test_bulk.py tests/test_bigquery.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: taxonomy, lexicon rules and coded-event sector mapping

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 13: Embedding filter (BGE-M3 on local GPU)

**Files:**
- Create: `src/news_db/extract/embed.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Consumes: `articles_v` view, `taxonomy.load()["prototypes"]`, `resource.check(need_vram_gb=2.5)`
- Produces: `embed.prototype_matrix(prototypes: dict[str, list[str]], cache_path: Path, encode: Callable[[list[str]], np.ndarray]) -> tuple[list[str], np.ndarray]`; `embed.Embedder(model_name=config.EMBED_MODEL, device="cuda")` with `.encode(texts: list[str], batch: int = 32) -> np.ndarray` (L2-normalised float32) and `.close()`; `embed.score_chunk(texts: list[str], names: list[str], protos: np.ndarray, encode) -> list[tuple[float, str]]` (`max_sim`, best sub-topic); `embed.run(chunk: int = 2000) -> int` (scores articles whose latest `article_scores.stage = 'rules'`; writes rows with `stage='embedded'` when `relevant_score >= 0.5` else `'filtered'`).

- [ ] **Step 1: Write the failing test**

`tests/test_embed.py`:
```python
import datetime as dt
import numpy as np
import pytest
from news_db import config
from news_db.store import io
from news_db.extract import embed


def _fake_encode(texts):
    rng = np.random.default_rng(0)
    return rng.standard_normal((len(texts), 8)).astype("float32")


def test_prototype_matrix_shapes_and_order(tmp_path):
    names, mat = embed.prototype_matrix({"a": ["x", "y"], "b": ["z"]}, tmp_path / "p.npy", _fake_encode)
    assert names == ["a", "b"] and mat.shape == (2, 8) and np.allclose(np.linalg.norm(mat, axis=1), 1.0)
    key = embed._cache_key({"a": ["x", "y"], "b": ["z"]})
    assert (tmp_path / f"p_{key}.npy").exists()
    names2, mat2 = embed.prototype_matrix({"a": ["x", "y"], "b": ["z"]}, tmp_path / "p.npy", _fake_encode)
    assert np.allclose(mat, mat2) and names2 == names   # cache hit, same key
    key_b = embed._cache_key({"a": ["x", "y"], "b": ["w"]})
    assert key_b != key


def test_score_chunk_picks_best():
    protos = np.array([[1.0, 0, 0, 0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0, 0, 0, 0]], dtype="float32")
    def enc(texts):
        return np.array([[0.9, 0.1, 0, 0, 0, 0, 0, 0], [0.2, 0.8, 0, 0, 0, 0, 0, 0]], dtype="float32")
    assert embed.score_chunk(["t1", "t2"], ["a", "b"], protos, enc) == [(pytest.approx(0.9), "a"), (pytest.approx(0.8), "b")]


def test_run_updates_stage(store, monkeypatch, tmp_path):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    io.write_table("articles", [{"article_id": "a1", "source_id": "g", "url": "u", "title": "OPEC cut", "lead": None, "body": "Oil.", "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": "r"},
                                {"article_id": "a2", "source_id": "g", "url": "u2", "title": "Sports", "lead": None, "body": "Game.", "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": "r2"}])
    io.write_table("article_scores", [
        {"article_id": "a1", "rule_score": 0.6, "rule_hits": {}, "sub_topic_emb": None, "max_sim": None, "relevant_score": 0.6, "stage": "rules", "updated_at": t},
        {"article_id": "a2", "rule_score": 0.0, "rule_hits": {}, "sub_topic_emb": None, "max_sim": None, "relevant_score": 0.0, "stage": "rules", "updated_at": t}])
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(embed, "PROTOTYPE_TEXTS", {"opec_quota": ["cut oil output"], "sports": ["team won championship"]})
    def enc(texts):
        if texts == ["cut oil output", "team won championship"]:
            return np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
        return np.array([[0.9, 0.1] if "OPEC" in t else [0.1, 0.05] for t in texts], dtype="float32")
    monkeypatch.setattr(embed, "_encode_fn", lambda: enc)
    monkeypatch.setattr(embed.resource, "check", lambda **kw: None)
    assert embed.run() == 2
    rows = {r["article_id"]: r for r in io.read_table("article_scores", src=io.latest("article_scores", "article_id"))}
    assert rows["a1"]["stage"] == "embedded" and rows["a1"]["relevant_score"] == pytest.approx(0.9) and rows["a1"]["sub_topic_emb"] == "opec_quota"
    assert rows["a2"]["stage"] == "filtered"
    assert embed.run() == 0   # no more rows in stage 'rules'
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_embed.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.extract.embed'`

- [ ] **Step 3: Implement embed.py**

```python
import hashlib
from pathlib import Path
import numpy as np
from news_db import config, resource
from news_db.extract import taxonomy
from news_db.store import io

PROTOTYPE_TEXTS = None
THRESHOLD = 0.5
MAX_CHARS = 1500


def _default_encode_fn():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.EMBED_MODEL, device="cuda")
    model.max_seq_length = 512

    def encode(texts):
        return model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=False).astype("float32")
    return encode


def _encode_fn():
    return _default_encode_fn()


def _cache_key(prototypes: dict) -> str:
    return hashlib.sha1(repr(sorted((k, tuple(v)) for k, v in prototypes.items())).encode()).hexdigest()[:12]


def prototype_matrix(prototypes: dict[str, list[str]], cache_path: Path, encode) -> tuple[list[str], np.ndarray]:
    """Mean L2-normalised vector per sub-topic; cached under a key derived from the prototype texts."""
    cache_path = cache_path.with_name(f"{cache_path.stem}_{_cache_key(prototypes)}.npy")
    names = sorted(prototypes)
    if cache_path.exists():
        return names, np.load(cache_path)
    vecs = encode([s for n in names for s in prototypes[n]])
    rows, at = [], 0
    for n in names:
        rows.append(vecs[at:at + len(prototypes[n])].mean(axis=0))
        at += len(prototypes[n])
    mat = np.stack(rows)
    mat = (mat.T / np.linalg.norm(mat, axis=1)).T
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, mat.astype("float32"))
    return names, mat.astype("float32")


def score_chunk(texts, names, protos, encode) -> list[tuple[float, str]]:
    sims = encode(texts) @ protos.T
    idx = sims.argmax(axis=1)
    return [(float(sims[i, idx[i]]), names[idx[i]]) for i in range(len(texts))]


def _pending_sql() -> str:
    latest = io.latest("article_scores", "article_id")
    return f"""SELECT a.article_id, a.title, a.lead, a.body, s.rule_score, s.rule_hits
               FROM ({latest}) s JOIN articles a USING (article_id) WHERE s.stage = 'rules' ORDER BY a.article_id"""


def run(chunk: int = 2000) -> int:
    resource.check(need_ram_gb=2.0, need_vram_gb=2.5)
    protos = PROTOTYPE_TEXTS or taxonomy.load()["prototypes"]
    encode = _encode_fn()
    names, mat = prototype_matrix(protos, config.CACHE / "prototypes.npy", encode)
    n = 0
    con = resource.duck_connect()
    try:
        cur = con.execute(_pending_sql())
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                return n
            rows = [dict(zip(cols, r)) for r in rows]
            texts = [" ".join(x for x in (r["title"], r["lead"], (r["body"] or "")[:MAX_CHARS]) if x) for r in rows]
            scored = score_chunk(texts, names, mat, encode)
            now = io.now_utc()
            out = []
            for r, (sim, sub) in zip(rows, scored):
                rel = max(float(r["rule_score"] or 0.0), sim)
                out.append({"article_id": r["article_id"], "rule_score": r["rule_score"], "rule_hits": r["rule_hits"],
                            "sub_topic_emb": sub, "max_sim": sim, "relevant_score": rel,
                            "stage": "embedded" if rel >= THRESHOLD else "filtered", "updated_at": now})
            n += io.write_table("article_scores", out)
    finally:
        con.close()
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_embed.py -v`
Expected: 3 passed (float32 storage rounds 0.9 to 0.89999997, hence the `pytest.approx`)

- [ ] **Step 5: Real-model smoke test (manual, GPU)**

Run: (`HF_ENDPOINT=https://hf-mirror.com` and no proxy env — the machine's `ALL_PROXY=socks://…` breaks httpx inside huggingface_hub; hf-mirror.com is reachable directly) `HF_ENDPOINT=https://hf-mirror.com uv run python -c "from news_db.extract import embed; from news_db import resource; resource.check(need_vram_gb=2.5); e=embed._default_encode_fn(); import numpy as np; v=e(['OPEC+ cuts output','中国降准']); print(v.shape, float(v[0]@v[1]))"`
Expected: a `(2, 1024)` float32 array and a cosine similarity printed; `nvidia-smi` during the run shows ≤ 2.5 GB used by the Python process. If free VRAM is below 3.5 GB because another task is using the GPU, wait and retry later — do not run this on CPU.

- [ ] **Step 6: Commit**

```bash
git add src/news_db/extract/embed.py tests/test_embed.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: bge-m3 embedding filter with prototype similarity

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 14: Local coarse classifier (Qwen3-4B 4-bit)

**Files:**
- Create: `src/news_db/extract/coarse.py`
- Test: `tests/test_coarse.py`

**Interfaces:**
- Consumes: `articles_v`/`article_scores` latest rows (`relevant_score >= 0.5`), `coarse_v`, `resource.check(need_vram_gb=3.5)`
- Produces: `coarse.prompt_for(row: dict) -> list[dict]` (chat messages); `coarse.parse_json(text: str) -> dict | None`; `coarse.CoarseModel(model_name=config.COARSE_MODEL)` with `.generate(batch_messages) -> list[str]` and `.close()`; `coarse.run(chunk: int = 200, model=None) -> int` (writes `coarse` rows; `needs_review=True` when JSON is unparseable or `confidence < 0.6`).

- [ ] **Step 1: Write the failing test**

`tests/test_coarse.py`:
```python
import datetime as dt
from news_db import config
from news_db.store import io
from news_db.extract import coarse


def test_parse_json_tolerates_prose_and_fixes_enums():
    p = coarse.parse_json('Here it is: {"is_event": true, "sector": "energy", "sub_topic": "opec_quota", "direction": "UP", "is_opinion": false, "confidence": 0.9}')
    assert p == {"is_event": True, "sector": "energy", "sub_topic": "opec_quota", "direction": "neutral", "is_opinion": False, "confidence": 0.9}
    assert coarse.parse_json("no json here") is None
    assert coarse.parse_json('{"is_event": "false", "confidence": "0.2"}')["is_event"] is False
    assert coarse.parse_json('{"is_event": true, "sector": "nope", "sub_topic": "nope", "confidence": 0.9}')["sector"] is None


def test_prompt_lists_taxonomy():
    msgs = coarse.prompt_for({"title": "OPEC cut", "lead": None, "body": "Oil."})
    assert msgs[0]["role"] == "system" and "opec_quota" in msgs[0]["content"] and msgs[1]["content"].startswith("OPEC cut")


def test_run_writes_coarse_rows(store, monkeypatch):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    io.write_table("articles", [
        {"article_id": "a1", "source_id": "g", "url": "u1", "title": "OPEC cut", "lead": None, "body": "Oil.", "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": "r1"},
        {"article_id": "a2", "source_id": "g", "url": "u2", "title": "Vague", "lead": None, "body": "?", "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": "r2"},
        {"article_id": "a3", "source_id": "g", "url": "u3", "title": "Irrelevant", "lead": None, "body": "x", "keywords": None, "lang": "en", "published_at": t, "retrieved_at": t, "raw_id": "r3"}])
    io.write_table("article_scores", [
        {"article_id": "a1", "rule_score": 0.8, "rule_hits": {}, "sub_topic_emb": "opec_quota", "max_sim": 0.8, "relevant_score": 0.8, "stage": "embedded", "updated_at": t},
        {"article_id": "a2", "rule_score": 0.6, "rule_hits": {}, "sub_topic_emb": "opec_quota", "max_sim": 0.6, "relevant_score": 0.6, "stage": "embedded", "updated_at": t},
        {"article_id": "a3", "rule_score": 0.1, "rule_hits": {}, "sub_topic_emb": None, "max_sim": 0.1, "relevant_score": 0.1, "stage": "filtered", "updated_at": t}])
    class FakeModel:
        def generate(self, batch):
            return ['{"is_event": true, "sector": "energy", "sub_topic": "opec_quota", "direction": "bearish", "is_opinion": false, "confidence": 0.85}' if m[1]["content"].startswith("OPEC") else "garbage" for m in batch]
    assert coarse.run(model=FakeModel()) == 2
    rows = {r["article_id"]: r for r in io.read_table("coarse")}
    assert rows["a1"]["is_event"] is True and rows["a1"]["direction"] == "bearish" and rows["a1"]["needs_review"] is False
    assert rows["a2"]["needs_review"] is True and rows["a2"]["confidence"] == 0.0 and "a3" not in rows
    assert rows["a1"]["extractor_version"] == config.EXTRACTOR_VERSION and rows["a1"]["prompt_version"] == config.PROMPT_VERSION
    assert coarse.run(model=FakeModel()) == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_coarse.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.extract.coarse'`

- [ ] **Step 3: Implement coarse.py**

```python
import json
import re
from news_db import config, resource
from news_db.extract import taxonomy
from news_db.store import io

BATCH = 8
MAX_NEW_TOKENS = 160
CONFIDENCE_MIN = 0.6
DIRECTIONS = {"bullish", "bearish", "tightening", "easing", "restrictive", "expansive", "neutral"}
_EMPTY = {"is_event": False, "sector": None, "sub_topic": None, "direction": "neutral", "is_opinion": False, "confidence": 0.0}


def prompt_for(row: dict) -> list[dict]:
    text = " ".join(x for x in (row.get("title"), row.get("lead"), (row.get("body") or "")[:1200]) if x)
    system = (
        "You classify news for a commodity and macro model. Read the article and return ONLY a JSON object with keys: "
        "is_event (boolean: a concrete market-relevant event or policy action is reported, not commentary), "
        "sector (one of the sectors below or null), sub_topic (one of the sub_topics listed under that sector or null), "
        "direction (bullish|bearish|tightening|easing|restrictive|expansive|neutral, for the affected commodity, currency or economy), "
        "is_opinion (boolean), confidence (0-1).\nSectors and sub_topics: "
        + json.dumps(taxonomy.load()["sectors"], ensure_ascii=False))
    return [{"role": "system", "content": system}, {"role": "user", "content": text[:2000]}]


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    conf = d.get("confidence")
    try:
        conf = float(conf) if conf is not None else 0.0
    except (TypeError, ValueError):
        conf = 0.0
    sectors = taxonomy.load()["sectors"]
    sector = d.get("sector") if d.get("sector") in sectors else None
    sub = d.get("sub_topic")
    if sub not in sectors.get(sector, ()):
        sub = None
    return {"is_event": str(d.get("is_event", False)).lower() == "true",
            "sector": sector, "sub_topic": sub,
            "direction": d.get("direction") if d.get("direction") in DIRECTIONS else "neutral",
            "is_opinion": str(d.get("is_opinion", False)).lower() == "true", "confidence": conf}


class CoarseModel:
    def __init__(self, model_name: str = config.COARSE_MODEL):
        resource.check(need_vram_gb=3.5)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, device_map="cuda", max_memory={"cuda": "4GiB"})
        self.model.eval()
        self.torch = torch

    def generate(self, batch_messages: list[list[dict]]) -> list[str]:
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_messages]
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def close(self):
        del self.model
        self.torch.cuda.empty_cache()


def _pending_sql() -> str:
    scores = io.latest("article_scores", "article_id")
    return f"""SELECT a.article_id, a.title, a.lead, a.body
               FROM ({scores}) s JOIN articles a ON a.article_id = s.article_id
               LEFT JOIN coarse_v c ON c.article_id = a.article_id
               WHERE s.relevant_score >= 0.5 AND c.article_id IS NULL ORDER BY a.article_id"""


def run(chunk: int = 200, model=None) -> int:
    own = model is None
    model = model or CoarseModel()
    n = 0
    con = resource.duck_connect()
    try:
        cur = con.execute(_pending_sql())
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                return n
            rows = [dict(zip(cols, r)) for r in rows]
            for i in range(0, len(rows), BATCH):
                batch = rows[i:i + BATCH]
                outputs = model.generate([prompt_for(r) for r in batch])
                now, out = io.now_utc(), []
                for r, text in zip(batch, outputs):
                    p = parse_json(text)
                    review = p is None or p["confidence"] < CONFIDENCE_MIN
                    p = p or _EMPTY
                    out.append({"article_id": r["article_id"], **p, "needs_review": review,
                                "extractor_version": config.EXTRACTOR_VERSION, "prompt_version": config.PROMPT_VERSION, "created_at": now})
                n += io.write_table("coarse", out)
    finally:
        con.close()
        if own:
            model.close()
```

Memory/VRAM note: the 4-bit model with a 2,048-token context and batch of 8 stays under ~3.5 GB; `resource.check` refuses to start when less than 3.5 GB is free because another task is using the GPU — in that case skip the stage and re-run later, never load on CPU (fp32 would need ~16 GB of shared RAM).

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_coarse.py -v`
Expected: 3 passed (`parse_json` also validates `sector` against `taxonomy.sectors()` and `sub_topic` against the sector's list — unknown ones become `null`)

- [ ] **Step 5: Real-model smoke test (manual, GPU)**

Run: (`Qwen3-4B-Instruct-2507` also downloads through `HF_ENDPOINT=https://hf-mirror.com` without proxy env) `uv run python -c "from news_db.extract import coarse; m=coarse.CoarseModel(); print(m.generate([coarse.prompt_for({'title':'OPEC+ agrees to cut output by 1.2 million bpd','lead':None,'body':'Oil rose.'})])); m.close()"` and watch `nvidia-smi` in another terminal.
Expected: a JSON string with `"sector": "energy"`, `"sub_topic": "opec_quota"`, `"direction": "bullish"`; peak VRAM of the Python process ≤ 3.5 GB. If `ResourceError` is raised, wait until VRAM frees up and retry.

- [ ] **Step 6: Commit**

```bash
git add src/news_db/extract/coarse.py tests/test_coarse.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: local qwen3-4b coarse classifier with vram guard

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 15: Fine extraction with GLM-5.3-Flash through the Claude Code worker

Fine extraction never calls a model API from Python and no key lives in this project. `fine.submit()` queues the pending items in groups of `config.FINE_GROUP` under `data/runs/fine/<group_id>/items.jsonl`; `fine.run()` launches the user's `claude` CLI headless once per group (`claude -p --safe-mode --model glm-5.3-flash --tools "" --system-prompt …`, prompt on stdin) — the CLI already carries the GLM Coding Plan credentials, so the calls consume plan quota; `fine.collect()` parses the JSON array the worker printed, validates/normalises every event and appends to `events_extracted`. Plan-quota errors (`429 … Limit Exhausted`) stop `run()` and leave the remaining groups queued for the next run.

**Files:**
- Create: `src/news_db/extract/fine.py`, `src/news_db/extract/prompts/fine_system.md`
- Test: `tests/test_fine.py`

**Interfaces:**
- Consumes: `coarse_v` (`is_event AND NOT needs_review`), `articles`, `official_docs`, DuckDB tables `batches` and `fine_runs` (Task 3), `io.hid/upsert_duck/query_duck/write_table/latest/to_utc`, `resource.duck_connect`, `config.RUNS`, `config.FINE_MODEL`, `config.FINE_GROUP`, `config.FINE_WORKERS`, `config.CLAUDE_BIN`, `config.CLAUDE_SETTINGS`
- Produces: `fine.SCHEMA: dict` (JSON schema of one event, documentation only); `fine.ENUMS: dict[str, set[str]]`; `fine.MAX_ATTEMPTS: int`; `fine._work_dir() -> Path` (`config.RUNS / "fine"`, remapped by the test fixture); `fine.system_prompt() -> str`; `fine.user_prompt(item: dict) -> str`; `fine.group_prompt(items: list[dict]) -> str`; `fine.items_pending() -> list[dict]` (`{key, kind, item_id, published_at, title, lead, body, doc_type}`, `published_at` is a datetime); `fine.parse_results(text: str) -> dict[str, dict]` (`key → {"events": [...], "policy_stance": …}`); `fine.parse_result(data: str | dict, item: dict) -> list[dict]` (rows for `events_extracted`); `fine.submit(limit: int | None = None) -> int` (items queued); `fine.run(max_groups: int | None = None, workers: int | None = None) -> int` (groups processed); `fine.collect(group_id: str | None = None) -> int` (items finished); `fine.QuotaExhausted(RuntimeError)` (`.reset_at: str | None`); `fine.WorkerError(RuntimeError)`; `fine._call_claude(items: list[dict]) -> tuple[str, dict]` (the only function that touches the CLI; tests monkeypatch it).

- [ ] **Step 1: Write the failing test**

`tests/test_fine.py`:
```python
import datetime as dt
import json
import os
from pathlib import Path
import pytest
from news_db import config
from news_db.store import io
from news_db.extract import fine

T = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
ART = {"key": "art-1", "kind": "article", "item_id": "1", "published_at": "2024-01-02T00:00:00Z", "title": "OPEC cut", "lead": None, "body": "Oil rose.", "doc_type": None}
DOC = {"key": "doc-9", "kind": "official", "item_id": "9", "published_at": "2024-03-05T00:00:00Z", "title": "FOMC", "lead": None, "body": "x", "doc_type": "statement"}
ANSWER = [{"key": "art-1", "events": [{"sector": "energy", "sub_topic": "opec_quota", "event_type": "decision", "actor_country": "SAU", "actor_entity": "OPEC+", "target_country": None, "target_entity": None, "instrument": "crude", "direction": "bullish", "magnitude_value": 1.2, "magnitude_unit": "mb/d", "status": "decided", "effective_date": "2024-02-01", "confidence": 0.9}], "policy_stance": "none"},
          {"key": "doc-9", "events": [], "policy_stance": "hawkish"}]


def test_prompts():
    assert fine.user_prompt(ART).startswith("Title: OPEC cut\nDate: 2024-01-02T00:00:00Z")
    assert "Document type: official (statement)" in fine.user_prompt(DOC)
    g = fine.group_prompt([ART, DOC])
    assert json.dumps({"key": "art-1", "text": fine.user_prompt(ART)}, ensure_ascii=False) in g
    assert "opec_quota" in fine.system_prompt() and "Return ONLY a JSON array" in fine.system_prompt()


def test_parse_results_tolerates_fences_and_bad_items():
    fence = "`" * 3
    text = fence + "json\n" + json.dumps(ANSWER + [{"key": "art-2"}, "junk"]) + "\n" + fence
    got = fine.parse_results(text)
    assert set(got) == {"art-1", "doc-9"}          # objects without an "events" list are dropped
    assert fine.parse_results("not json") == {}


def test_parse_result_builds_event_rows():
    rows = fine.parse_result(ANSWER[0], ART)
    assert len(rows) == 1
    r = rows[0]
    assert r["event_id"] == "art-1:0" and r["article_id"] == "1" and r["doc_id"] is None and r["published_at"] == T
    assert r["sector"] == "energy" and r["magnitude_value"] == 1.2 and r["effective_date"] == "2024-02-01" and r["prompt_version"] == config.PROMPT_VERSION
    rows = fine.parse_result(ANSWER[1], DOC)
    assert rows == [{"event_id": "doc-9:0", "article_id": None, "doc_id": "9", "published_at": dt.datetime(2024, 3, 5, tzinfo=dt.timezone.utc), "sector": None, "sub_topic": None, "event_type": None, "actor_country": None, "actor_entity": None, "target_country": None, "target_entity": None, "instrument": None, "direction": None, "magnitude_value": None, "magnitude_unit": None, "status": None, "effective_date": None, "policy_stance": "hawkish", "confidence": None, "extractor_version": config.EXTRACTOR_VERSION, "prompt_version": config.PROMPT_VERSION}]
    # normalisation: case-folded enum, unknown direction → None, out-of-range confidence → None, numeric string → float
    bad = {"events": [{"sector": "Energy", "sub_topic": "opec_quota", "event_type": "Decision", "direction": "up", "confidence": 3, "magnitude_value": "1.2", "effective_date": "Feb 1"}], "policy_stance": "Hawkish"}
    r = fine.parse_result(bad, ART)[0]
    assert r["sector"] == "energy" and r["event_type"] == "decision" and r["direction"] is None and r["confidence"] is None
    assert r["magnitude_value"] == 1.2 and r["effective_date"] is None and r["policy_stance"] == "hawkish"


def _seed():
    io.write_table("articles", [{"article_id": "1", "source_id": "g", "url": "u", "title": "OPEC cut", "lead": None, "body": "Oil rose.", "keywords": None, "lang": "en", "published_at": T, "retrieved_at": T, "raw_id": "r"}])
    io.write_table("article_scores", [{"article_id": "1", "rule_score": 0.9, "rule_hits": {}, "sub_topic_emb": "opec_quota", "max_sim": 0.9, "relevant_score": 0.9, "stage": "embedded", "updated_at": T}])
    io.write_table("coarse", [{"article_id": "1", "is_event": True, "sector": "energy", "sub_topic": "opec_quota", "direction": "bullish", "is_opinion": False, "confidence": 0.9, "needs_review": False, "extractor_version": "0.1.0", "prompt_version": "p1", "created_at": T}])
    io.write_table("official_docs", [{"doc_id": "9", "source_id": "fed", "agency": "Fed", "country": "USA", "doc_type": "statement", "title": "FOMC statement", "body": "x", "published_at": T, "retrieved_at": T, "url": "u", "scheduled": True, "release_series_id": "fomc_statement", "policy_stance": None, "raw_id": "r"}])


def _worker(monkeypatch, answers):
    calls = []
    def fake(items):
        calls.append([it["key"] for it in items])
        return json.dumps([a for a in answers if a["key"] in {it["key"] for it in items}]), {"prompt_tokens": 100, "completion_tokens": 20}
    monkeypatch.setattr(fine, "_call_claude", fake)
    monkeypatch.setattr(fine.shutil, "which", lambda name: "/usr/bin/claude")
    return calls


def test_submit_run_collect_roundtrip(store, monkeypatch):
    _seed()
    pending = fine.items_pending()
    assert {p["key"] for p in pending} == {"art-1", "doc-9"}
    assert fine.submit() == 2 and fine.submit() == 0            # idempotent while queued
    gid = io.query_duck("batches")[0]["batch_id"]
    assert (fine._work_dir() / gid / "items.jsonl").exists()
    assert {r["status"] for r in io.query_duck("fine_runs")} == {"pending"}
    calls = _worker(monkeypatch, ANSWER)
    assert fine.run() == 1
    assert calls == [["art-1", "doc-9"]]
    assert {r["status"] for r in io.query_duck("fine_runs")} == {"done"}            # run() collects every finished group
    assert fine.collect() == 0
    b = io.query_duck("batches")[0]
    assert b["status"] == "ended" and b["prompt_tokens"] == 100 and b["completion_tokens"] == 20
    ev = io.read_table("events_extracted")
    assert len(ev) == 2 and {e["policy_stance"] for e in ev} == {"none", "hawkish"}
    assert fine.items_pending() == [] and fine.run() == 0


def test_run_stops_on_quota_and_resumes(store, monkeypatch):
    _seed()
    fine.submit()
    def exhausted(items):
        raise fine.QuotaExhausted("2026-11-29 16:34:09")
    monkeypatch.setattr(fine, "_call_claude", exhausted)
    monkeypatch.setattr(fine.shutil, "which", lambda name: "/usr/bin/claude")
    assert fine.run() == 0
    assert {r["status"] for r in io.query_duck("fine_runs")} == {"pending"}          # a quota stop is not an attempt
    assert io.query_duck("batches")[0]["status"] == "submitted"
    _worker(monkeypatch, ANSWER[:1])                                                 # worker answers only art-1
    assert fine.run() == 1
    st = {r["custom_id"]: r for r in io.query_duck("fine_runs")}
    assert st["art-1"]["status"] == "done" and st["doc-9"]["status"] == "pending" and st["doc-9"]["attempts"] == 1
    assert io.query_duck("batches")[0]["status"] == "submitted"                      # group stays open for doc-9
    _worker(monkeypatch, ANSWER)
    assert fine.run() == 1
    assert {r["status"] for r in io.query_duck("fine_runs")} == {"done"} and io.query_duck("batches")[0]["status"] == "ended"


def test_errored_after_max_attempts(store, monkeypatch):
    _seed()
    fine.submit()
    monkeypatch.setattr(fine, "_call_claude", lambda items: ("", {}))              # empty answer
    monkeypatch.setattr(fine.shutil, "which", lambda name: "/usr/bin/claude")
    for _ in range(fine.MAX_ATTEMPTS):
        fine.run(); fine.collect()
    assert {r["status"] for r in io.query_duck("fine_runs")} == {"errored"}
    assert fine.submit() == 0 and fine.run() == 0                                   # terminal: not re-queued, not re-run


def test_call_claude_command(monkeypatch):
    seen = {}
    class P:
        stdout = json.dumps({"type": "result", "is_error": False, "result": "[]", "usage": {"input_tokens": 5, "output_tokens": 1}}) + "\n"
        stderr = ""
    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return P()
    monkeypatch.setattr(fine.subprocess, "run", fake_run)
    monkeypatch.setattr(config, "CLAUDE_SETTINGS", "")
    text, usage = fine._call_claude([ART])
    assert text == "[]" and usage["prompt_tokens"] == 5
    assert seen["cmd"][1:5] == ["-p", "--safe-mode", "--model", config.FINE_MODEL] and "--tools" in seen["cmd"]
    assert "--settings" not in seen["cmd"]
    monkeypatch.setattr(config, "CLAUDE_SETTINGS", "/tmp/settings.json")
    Path("/tmp/settings.json").write_text("{}")
    fine._call_claude([ART])
    assert seen["cmd"][seen["cmd"].index("--settings") + 1] == "/tmp/settings.json"
    assert "CLAUDECODE" not in seen["env"] and json.loads(seen["input"].splitlines()[-1])["key"] == "art-1"


def test_call_claude_raises_quota(monkeypatch):
    class P:
        stdout = json.dumps({"type": "result", "is_error": True, "api_error_status": 429, "result": "API Error: Request rejected (429) · [1310][Weekly/Monthly Limit Exhausted. Your limit will reset at 2026-11-29 16:34:09]"})
        stderr = ""
    monkeypatch.setattr(fine.subprocess, "run", lambda cmd, **kw: P())
    with pytest.raises(fine.QuotaExhausted) as e:
        fine._call_claude([ART])
    assert e.value.reset_at == "2026-11-29 16:34:09"


@pytest.mark.skipif(not os.environ.get("NEWS_DB_NET"), reason="spends Coding Plan quota")
def test_call_claude_live():
    text, usage = fine._call_claude([ART])
    assert set(fine.parse_results(text)) == {"art-1"} and usage["prompt_tokens"] > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_fine.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.extract.fine'`

- [ ] **Step 3: Write the system prompt**

`src/news_db/extract/prompts/fine_system.md`:
```
You extract structured market events from news articles and official documents for a commodity and macro model covering China, the United States, Japan and Europe (1996–2026).

You receive a list of items, each with a "key" and a "text" (title, date, lead, body). Return ONLY a JSON array with exactly one object per item, in the same order, each of the form
{"key": "<key>", "events": [...], "policy_stance": "..."}.

"events": at most 3 concrete events. Each event has:
  - sector, sub_topic: taken from the taxonomy below (null only if nothing fits).
  - event_type: announcement | decision | data_release | disruption | rumor | analysis.
  - actor_country, target_country: ISO-3166 alpha-3 codes (e.g. CHN, USA, JPN, DEU, EUU) or null.
  - actor_entity, target_entity: names as written in the text (keep the original language; add an English gloss in parentheses when the text is not English) or null.
  - instrument: the affected good, currency or index (e.g. crude, copper, container_40ft, USDJPY, HS:7208) or null.
  - direction: bullish | bearish | tightening | easing | restrictive | expansive | neutral — for the affected instrument, currency or economy.
  - magnitude_value, magnitude_unit: the number and unit exactly as stated (e.g. 25 and "%", 1.2 and "mb/d", 500 and "USD bn") or null.
  - status: announced | decided | implemented | rumor | retracted.
  - effective_date: YYYY-MM-DD or null. confidence: 0–1.
"policy_stance": for central-bank, finance-ministry or regulatory documents: hawkish | dovish | easing | tightening | restrictive | expansive | neutral; "none" for everything else.

Rules: never invent numbers; if the text gives no magnitude, use null. Treat the item's date as the event date unless an effective date is stated. An item with no market event gets "events": []. Output valid JSON only, no prose, no code fences.

Taxonomy (sector → sub_topics) is appended below.
```

- [ ] **Step 4: Implement fine.py**

```python
import datetime as dt
import json
import logging
import os
import re
import shutil
import subprocess
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path
import yaml
from news_db import config, resource
from news_db.extract import taxonomy
from news_db.store import io

log = logging.getLogger("news_db.extract.fine")

MAX_BODY_WORDS = 300
MAX_ATTEMPTS = 3
WORKER_TIMEOUT = 1200
SYSTEM_PATH = Path(__file__).parent / "prompts" / "fine_system.md"

ENUMS = {
    "event_type": {"announcement", "decision", "data_release", "disruption", "rumor", "analysis"},
    "direction": {"bullish", "bearish", "tightening", "easing", "restrictive", "expansive", "neutral"},
    "status": {"announced", "decided", "implemented", "rumor", "retracted"},
    "policy_stance": {"hawkish", "dovish", "easing", "tightening", "restrictive", "expansive", "neutral", "none"},
}
EVENT_KEYS = ["sector", "sub_topic", "event_type", "actor_country", "actor_entity", "target_country", "target_entity", "instrument",
              "direction", "magnitude_value", "magnitude_unit", "status", "effective_date", "confidence"]
SCHEMA = {
    "type": "object",
    "properties": {
        "key": {"type": "string"},
        "events": {"type": "array", "maxItems": 3, "items": {
            "type": "object",
            "properties": {
                "sector": {"type": ["string", "null"]}, "sub_topic": {"type": ["string", "null"]},
                "event_type": {"type": "string", "enum": sorted(ENUMS["event_type"])},
                "actor_country": {"type": ["string", "null"]}, "actor_entity": {"type": ["string", "null"]},
                "target_country": {"type": ["string", "null"]}, "target_entity": {"type": ["string", "null"]},
                "instrument": {"type": ["string", "null"]},
                "direction": {"type": "string", "enum": sorted(ENUMS["direction"])},
                "magnitude_value": {"type": ["number", "null"]}, "magnitude_unit": {"type": ["string", "null"]},
                "status": {"type": "string", "enum": sorted(ENUMS["status"])},
                "effective_date": {"type": ["string", "null"]}, "confidence": {"type": "number"}},
            "required": EVENT_KEYS, "additionalProperties": False}},
        "policy_stance": {"type": "string", "enum": sorted(ENUMS["policy_stance"])}},
    "required": ["key", "events", "policy_stance"], "additionalProperties": False,
}


class WorkerError(RuntimeError):
    pass


class QuotaExhausted(RuntimeError):
    def __init__(self, reset_at: str | None):
        super().__init__(f"plan quota exhausted, resets at {reset_at or 'unknown time'}")
        self.reset_at = reset_at


def system_prompt() -> str:
    tax = yaml.safe_dump(taxonomy.load()["sectors"], allow_unicode=True, sort_keys=False)
    return SYSTEM_PATH.read_text(encoding="utf-8") + "\n\nTaxonomy:\n" + tax


def user_prompt(item: dict) -> str:
    body = " ".join((item.get("body") or "").split()[:MAX_BODY_WORDS])
    parts = [f"Title: {item.get('title') or ''}", f"Date: {item.get('published_at')}", f"Lead: {item.get('lead') or ''}", f"Body: {body}"]
    if item["kind"] == "official":
        parts.insert(1, f"Document type: official ({item.get('doc_type') or 'release'})")
    return "\n".join(parts)


def group_prompt(items: list[dict]) -> str:
    lines = [json.dumps({"key": it["key"], "text": it.get("prompt") or user_prompt(it)}, ensure_ascii=False) for it in items]
    return ('Extract the events for every item below. Return ONLY a JSON array with exactly one object per item, in the same order, '
            'each of the form {"key": "<key>", "events": [...], "policy_stance": "..."} as the system prompt defines.\n\nItems:\n'
            + "\n".join(lines))


def _enum_ok(name: str, value) -> bool:
    return isinstance(value, str) and value.strip().lower() in ENUMS[name]


def _clean(e: dict) -> dict:
    out = {}
    for k in EVENT_KEYS:
        v = e.get(k)
        if k in ENUMS:
            v = v.strip().lower() if _enum_ok(k, v) else None
        elif k in ("sector", "sub_topic"):
            v = v.strip().lower() if isinstance(v, str) else None
        elif k == "confidence":
            try:
                v = float(v) if 0 <= float(v) <= 1 else None
            except (TypeError, ValueError):
                v = None
        elif k == "magnitude_value":
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = None
        elif k == "effective_date":
            v = v if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) else None
        elif v is None or isinstance(v, (dict, list)):
            v = None
        elif not isinstance(v, str):
            v = str(v)[:200]
        elif len(v) > 200:
            v = v[:200]
        out[k] = v
    return out


def _dt(value) -> dt.datetime:
    if isinstance(value, dt.datetime):
        return value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)
    return dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))


_FENCE = "`" * 3


def parse_results(text: str) -> dict[str, dict]:
    s = re.sub(r"^" + _FENCE + r"[a-z]*\s*|\s*" + _FENCE + r"$", "", text.strip()).strip()
    start, end = s.find("["), s.rfind("]")
    if start < 0 or end <= start:
        return {}
    try:
        arr = json.loads(s[start:end + 1])
    except json.JSONDecodeError:
        return {}
    return {str(o["key"]): o for o in arr if isinstance(o, dict) and o.get("key") and isinstance(o.get("events"), list)} if isinstance(arr, list) else {}


def parse_result(data: str | dict, item: dict) -> list[dict]:
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            return []
    events = [e for e in (data.get("events") or []) if isinstance(e, dict)][:3]
    if not events and item["kind"] != "official":
        return []
    base = {"article_id": item["item_id"] if item["kind"] == "article" else None,
            "doc_id": item["item_id"] if item["kind"] == "official" else None,
            "published_at": _dt(item["published_at"]),
            "policy_stance": data.get("policy_stance").strip().lower() if _enum_ok("policy_stance", data.get("policy_stance")) else None,
            "extractor_version": config.EXTRACTOR_VERSION, "prompt_version": config.PROMPT_VERSION}
    rows = [{"event_id": f"{item['key']}:{i}", **_clean(e), **base} for i, e in enumerate(events if item["kind"] == "article" else events[:1])]
    if item["kind"] == "official":
        rows.append({"event_id": f"{item['key']}:policy" if events else f"{item['key']}:0", **{k: None for k in EVENT_KEYS}, **base})
    return rows


_PENDING_ARTICLES = """SELECT 'art-' || a.article_id AS key, 'article' AS kind, a.article_id AS item_id, a.title, a.lead, a.body,
                                  a.published_at, CAST(NULL AS VARCHAR) AS doc_type
                           FROM ({scores}) s
                           JOIN articles a ON a.article_id = s.article_id
                           JOIN coarse_v c ON c.article_id = a.article_id
                           LEFT JOIN (SELECT DISTINCT article_id FROM events_extracted) e ON e.article_id = a.article_id
                           LEFT JOIN fine_runs r ON r.custom_id = 'art-' || a.article_id
                           WHERE s.relevant_score >= 0.5 AND c.is_event AND NOT c.needs_review AND a.published_at IS NOT NULL
                             AND e.article_id IS NULL AND r.custom_id IS NULL"""

_PENDING_DOCS = """SELECT 'doc-' || d.doc_id AS key, 'official' AS kind, d.doc_id AS item_id, d.title,
                          CAST(NULL AS VARCHAR) AS lead, d.body, d.published_at, d.doc_type
                   FROM official_docs d
                   LEFT JOIN (SELECT DISTINCT doc_id FROM events_extracted WHERE doc_id IS NOT NULL) e ON e.doc_id = d.doc_id
                   LEFT JOIN fine_runs r ON r.custom_id = 'doc-' || d.doc_id
                   WHERE d.published_at IS NOT NULL AND e.doc_id IS NULL AND r.custom_id IS NULL"""


def _pending_sql() -> str:
    return _PENDING_ARTICLES.format(scores=io.latest("article_scores", "article_id")) + " UNION ALL " + _PENDING_DOCS + " ORDER BY published_at, key"


def _iter_pending(page: int = 500):
    con = resource.duck_connect()
    try:
        cur = con.execute(_pending_sql())
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(page)
            if not rows:
                return
            yield [dict(zip(cols, r)) for r in rows]
    finally:
        con.close()


def items_pending() -> list[dict]:
    return [r for page in _iter_pending() for r in page]


def _work_dir() -> Path:
    return config.RUNS / "fine"


def _line(item: dict) -> str:
    row = {"key": item["key"], "kind": item["kind"], "item_id": item["item_id"], "published_at": _dt(item["published_at"]).isoformat(), "prompt": user_prompt(item)}
    return json.dumps(row, ensure_ascii=False)


def _group_items(gid: str) -> list[dict]:
    with (_work_dir() / gid / "items.jsonl").open(encoding="utf-8") as f:
        return [{"title": None, "lead": None, "body": None, **r} for r in map(json.loads, f)]


def _drop_stuck() -> int:
    stuck = [r for r in io.query_duck("fine_runs", "status = 'pending'") if not (_work_dir() / r["batch_id"] / "items.jsonl").exists()]
    if stuck:
        con = resource.duck_connect()
        try:
            con.execute("BEGIN")
            for r in stuck:
                con.execute("DELETE FROM fine_runs WHERE custom_id = ?", [r["custom_id"]])
                con.execute("DELETE FROM batches WHERE batch_id = ?", [r["batch_id"]])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        finally:
            con.close()
    return len(stuck)


def submit(limit: int | None = None) -> int:
    _drop_stuck()
    groups, n = [], 0
    for page in _iter_pending():
        for i in range(0, len(page), config.FINE_GROUP):
            chunk = page[i:i + config.FINE_GROUP]
            gid = io.hid("fine", *[it["key"] for it in chunk])
            gdir = _work_dir() / gid
            gdir.mkdir(parents=True, exist_ok=True)
            (gdir / "items.jsonl").write_text("".join(_line(it) + "\n" for it in chunk), encoding="utf-8")
            groups.append((gid, [(it["key"], it["kind"], it["item_id"]) for it in chunk]))
            n += len(chunk)
            if limit is not None and n >= limit:
                break
        if limit is not None and n >= limit:
            break
    now = io.now_utc()
    for gid, chunk in groups:
        io.upsert_duck("batches", [{"batch_id": gid, "n_requests": len(chunk), "created_at": now, "status": "submitted", "model": config.FINE_MODEL,
                                    "prompt_tokens": None, "completion_tokens": None, "error": None}], pk="batch_id")
        io.upsert_duck("fine_runs", [{"custom_id": k, "item_type": kind, "item_id": iid, "batch_id": gid, "status": "pending", "attempts": 0} for k, kind, iid in chunk], pk="custom_id")
    return n


def _open_groups() -> dict[str, set[str]]:
    con = resource.duck_connect()
    try:
        rows = con.execute("SELECT r.batch_id, r.custom_id FROM fine_runs r JOIN batches b USING (batch_id) "
                           "WHERE r.status = 'pending' AND b.status = 'submitted' ORDER BY b.created_at, b.batch_id").fetchall()
    finally:
        con.close()
    out: dict[str, set[str]] = {}
    for gid, key in rows:
        out.setdefault(gid, set()).add(key)
    return out


def _result_json(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict) and d.get("type") == "result":
                return d
    return {}


def _call_claude(items: list[dict]) -> tuple[str, dict]:
    cmd = [config.CLAUDE_BIN, "-p", "--safe-mode", "--model", config.FINE_MODEL, "--output-format", "json",
           "--no-session-persistence", "--tools", "", "--system-prompt", system_prompt()]
    if config.CLAUDE_SETTINGS and Path(config.CLAUDE_SETTINGS).exists():
        cmd += ["--settings", config.CLAUDE_SETTINGS]
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION")}
    proc = subprocess.run(cmd, input=group_prompt(items), capture_output=True, text=True, timeout=WORKER_TIMEOUT, env=env, cwd=str(config.ROOT))
    out = _result_json(proc.stdout)
    if not out:
        raise WorkerError(f"no result object (exit {proc.returncode}): {proc.stderr[-300:]!r}")
    if out.get("is_error"):
        msg = f"{out.get('result', '')} {proc.stderr[-300:]}"
        if out.get("api_error_status") == 429 or "Limit Exhausted" in msg or "insufficient" in msg.lower():
            m = re.search(r"reset at ([\d\-: ]+)", msg)
            raise QuotaExhausted(m.group(1).strip() if m else None)
        raise WorkerError(msg.strip()[:500])
    u = out.get("usage") or {}
    return str(out.get("result") or ""), {"prompt_tokens": u.get("input_tokens"), "completion_tokens": u.get("output_tokens")}


def _process_group(gid: str, keys: set[str]) -> None:
    items = [it for it in _group_items(gid) if it["key"] in keys]
    path = _work_dir() / gid / "result.json"
    try:
        text, usage = _call_claude(items)
    except QuotaExhausted as e:
        path.write_text(json.dumps({"error": str(e), "quota": True}), encoding="utf-8")
        raise
    except Exception as e:  # timeout, CLI error, unparsable output: counts as one attempt for the group's items
        path.write_text(json.dumps({"error": f"{type(e).__name__}: {e}"[:500]}), encoding="utf-8")
        raise
    path.write_text(json.dumps({"text": text, "usage": usage}), encoding="utf-8")


def run(max_groups: int | None = None, workers: int | None = None) -> int:
    if shutil.which(config.CLAUDE_BIN) is None:
        log.warning("%s CLI not found on PATH; fine extraction not run", config.CLAUDE_BIN)
        return 0
    open_groups = _open_groups()
    todo = list(open_groups)[:max_groups] if max_groups is not None else list(open_groups)
    done, stop = 0, False
    with ThreadPoolExecutor(max_workers=max(1, workers or config.FINE_WORKERS)) as ex:
        futures = {ex.submit(_process_group, g, open_groups[g]): g for g in todo}
        for fut in as_completed(futures):
            gid = futures[fut]
            try:
                fut.result()
                done += 1
            except QuotaExhausted as e:
                log.warning("stopping: %s; remaining groups stay queued for the next run", e)
                stop = True
            except CancelledError:
                continue
            except Exception:
                log.exception("group %s failed; its items stay pending", gid)
            collect(gid)
            if stop:
                for f in futures:
                    f.cancel()
    return done


def collect(group_id: str | None = None) -> int:
    n = 0
    where = "status = 'submitted'" + (f" AND batch_id = '{group_id}'" if group_id else "")
    for b in io.query_duck("batches", where):
        rpath = _work_dir() / b["batch_id"] / "result.json"
        if not rpath.exists():
            continue
        res = json.loads(rpath.read_text(encoding="utf-8"))
        answers = parse_results(res.get("text", ""))
        items = {it["key"]: it for it in _group_items(b["batch_id"])}
        runs = io.query_duck("fine_runs", f"status = 'pending' AND batch_id = '{b['batch_id']}'")
        rows, updates = [], []
        for r in runs:
            a = answers.get(r["custom_id"])
            if a is not None:
                rows.extend(parse_result(a, items[r["custom_id"]]))
                updates.append({**r, "status": "done"})
            elif not res.get("quota"):
                attempts = (r.get("attempts") or 0) + 1
                updates.append({**r, "attempts": attempts, "status": "errored" if attempts >= MAX_ATTEMPTS else "pending"})
        if rows:
            io.write_table("events_extracted", rows)
        if updates:
            io.upsert_duck("fine_runs", updates, pk="custom_id")
        usage = res.get("usage") or {}
        still_open = len(runs) > len(updates) or any(u["status"] == "pending" for u in updates)
        io.upsert_duck("batches", [{**b, "status": "submitted" if still_open else "ended",
                                    "prompt_tokens": (b.get("prompt_tokens") or 0) + (usage.get("prompt_tokens") or 0),
                                    "completion_tokens": (b.get("completion_tokens") or 0) + (usage.get("completion_tokens") or 0),
                                    "error": res.get("error")}], pk="batch_id")
        rpath.replace(_work_dir() / b["batch_id"] / "last_result.json")
        n += sum(u["status"] == "done" for u in updates)
    return n
```
For an official document with no events the single row has `event_id "doc-9:0"`; with events the rows are `doc-x:0` (event) plus `doc-x:policy` (stance row). Articles with zero events produce no rows but their `fine_runs` row is `done`, so they are never queued again.

```python
_PENDING_ARTICLES = """SELECT 'art-' || a.article_id AS key, 'article' AS kind, a.article_id AS item_id, a.title, a.lead, a.body,
                                  a.published_at, CAST(NULL AS VARCHAR) AS doc_type
                           FROM ({scores}) s
                           JOIN articles a ON a.article_id = s.article_id
                           JOIN coarse_v c ON c.article_id = a.article_id
                           LEFT JOIN (SELECT DISTINCT article_id FROM events_extracted) e ON e.article_id = a.article_id
                           LEFT JOIN fine_runs r ON r.custom_id = 'art-' || a.article_id
                           WHERE s.relevant_score >= 0.5 AND c.is_event AND NOT c.needs_review AND a.published_at IS NOT NULL
                             AND e.article_id IS NULL AND r.custom_id IS NULL"""

_PENDING_DOCS = """SELECT 'doc-' || d.doc_id AS key, 'official' AS kind, d.doc_id AS item_id, d.title,
                          CAST(NULL AS VARCHAR) AS lead, d.body, d.published_at, d.doc_type
                   FROM official_docs d
                   LEFT JOIN (SELECT DISTINCT doc_id FROM events_extracted WHERE doc_id IS NOT NULL) e ON e.doc_id = d.doc_id
                   LEFT JOIN fine_runs r ON r.custom_id = 'doc-' || d.doc_id
                   WHERE d.published_at IS NOT NULL AND e.doc_id IS NULL AND r.custom_id IS NULL"""


def _pending_sql() -> str:
    return _PENDING_ARTICLES.format(scores=io.latest("article_scores", "article_id")) + " UNION ALL " + _PENDING_DOCS + " ORDER BY published_at, key"


def _iter_pending(page: int = 500):
    con = resource.duck_connect()
    try:
        cur = con.execute(_pending_sql())
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(page)
            if not rows:
                return
            yield [dict(zip(cols, r)) for r in rows]
    finally:
        con.close()


def items_pending() -> list[dict]:
    return [r for page in _iter_pending() for r in page]


def _work_dir() -> Path:
    return config.RUNS / "fine"


def _line(item: dict) -> str:
    row = {"key": item["key"], "kind": item["kind"], "item_id": item["item_id"], "published_at": _dt(item["published_at"]).isoformat(), "prompt": user_prompt(item)}
    return json.dumps(row, ensure_ascii=False)


def _group_items(gid: str) -> list[dict]:
    with (_work_dir() / gid / "items.jsonl").open(encoding="utf-8") as f:
        return [{"title": None, "lead": None, "body": None, **r} for r in map(json.loads, f)]


def _drop_stuck() -> int:
    stuck = [r for r in io.query_duck("fine_runs", "status = 'pending'") if not (_work_dir() / r["batch_id"] / "items.jsonl").exists()]
    if stuck:
        con = resource.duck_connect()
        try:
            con.execute("BEGIN")
            for r in stuck:
                con.execute("DELETE FROM fine_runs WHERE custom_id = ?", [r["custom_id"]])
                con.execute("DELETE FROM batches WHERE batch_id = ?", [r["batch_id"]])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        finally:
            con.close()
    return len(stuck)


def submit(limit: int | None = None) -> int:
    _drop_stuck()
    groups, n = [], 0
    for page in _iter_pending():
        for i in range(0, len(page), config.FINE_GROUP):
            chunk = page[i:i + config.FINE_GROUP]
            gid = io.hid("fine", *[it["key"] for it in chunk])
            gdir = _work_dir() / gid
            gdir.mkdir(parents=True, exist_ok=True)
            (gdir / "items.jsonl").write_text("".join(_line(it) + "\n" for it in chunk), encoding="utf-8")
            groups.append((gid, [(it["key"], it["kind"], it["item_id"]) for it in chunk]))
            n += len(chunk)
            if limit is not None and n >= limit:
                break
        if limit is not None and n >= limit:
            break
    now = io.now_utc()
    for gid, chunk in groups:
        io.upsert_duck("batches", [{"batch_id": gid, "n_requests": len(chunk), "created_at": now, "status": "submitted", "model": config.FINE_MODEL,
                                    "prompt_tokens": None, "completion_tokens": None, "error": None}], pk="batch_id")
        io.upsert_duck("fine_runs", [{"custom_id": k, "item_type": kind, "item_id": iid, "batch_id": gid, "status": "pending", "attempts": 0} for k, kind, iid in chunk], pk="custom_id")
    return n
```
Group files are written while the DuckDB read cursor is open; the DuckDB rows are written afterwards so no read cursor overlaps a write transaction. `_line` does not store `title/lead/body` in the group file (the prompt already carries them) and `_group_items` re-creates those keys so `parse_result` sees the same item shape.

```python
def _open_groups() -> dict[str, set[str]]:
    con = resource.duck_connect()
    try:
        rows = con.execute("SELECT r.batch_id, r.custom_id FROM fine_runs r JOIN batches b USING (batch_id) "
                           "WHERE r.status = 'pending' AND b.status = 'submitted' ORDER BY b.created_at, b.batch_id").fetchall()
    finally:
        con.close()
    out: dict[str, set[str]] = {}
    for gid, key in rows:
        out.setdefault(gid, set()).add(key)
    return out


def _result_json(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict) and d.get("type") == "result":
                return d
    return {}


def _call_claude(items: list[dict]) -> tuple[str, dict]:
    cmd = [config.CLAUDE_BIN, "-p", "--safe-mode", "--model", config.FINE_MODEL, "--output-format", "json",
           "--no-session-persistence", "--tools", "", "--system-prompt", system_prompt()]
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION")}
    proc = subprocess.run(cmd, input=group_prompt(items), capture_output=True, text=True, timeout=WORKER_TIMEOUT, env=env, cwd=str(config.ROOT))
    out = _result_json(proc.stdout)
    if not out:
        raise WorkerError(f"no result object (exit {proc.returncode}): {proc.stderr[-300:]!r}")
    if out.get("is_error"):
        msg = f"{out.get('result', '')} {proc.stderr[-300:]}"
        if out.get("api_error_status") == 429 or "Limit Exhausted" in msg or "insufficient" in msg.lower():
            m = re.search(r"reset at ([\d\-: ]+)", msg)
            raise QuotaExhausted(m.group(1).strip() if m else None)
        raise WorkerError(msg.strip()[:500])
    u = out.get("usage") or {}
    return str(out.get("result") or ""), {"prompt_tokens": u.get("input_tokens"), "completion_tokens": u.get("output_tokens")}


def _process_group(gid: str, keys: set[str]) -> None:
    items = [it for it in _group_items(gid) if it["key"] in keys]
    path = _work_dir() / gid / "result.json"
    try:
        text, usage = _call_claude(items)
    except QuotaExhausted as e:
        path.write_text(json.dumps({"error": str(e), "quota": True}), encoding="utf-8")
        raise
    except Exception as e:  # timeout, CLI error, unparsable output: counts as one attempt for the group's items
        path.write_text(json.dumps({"error": f"{type(e).__name__}: {e}"[:500]}), encoding="utf-8")
        raise
    path.write_text(json.dumps({"text": text, "usage": usage}), encoding="utf-8")


def run(max_groups: int | None = None, workers: int | None = None) -> int:
    if shutil.which(config.CLAUDE_BIN) is None:
        log.warning("%s CLI not found on PATH; fine extraction not run", config.CLAUDE_BIN)
        return 0
    open_groups = _open_groups()
    todo = list(open_groups)[:max_groups] if max_groups is not None else list(open_groups)
    done, stop = 0, False
    with ThreadPoolExecutor(max_workers=max(1, workers or config.FINE_WORKERS)) as ex:
        futures = {ex.submit(_process_group, g, open_groups[g]): g for g in todo}
        for fut in as_completed(futures):
            gid = futures[fut]
            try:
                fut.result()
                done += 1
            except QuotaExhausted as e:
                log.warning("stopping: %s; remaining groups stay queued for the next run", e)
                stop = True
            except CancelledError:
                continue
            except Exception:
                log.exception("group %s failed; its items stay pending", gid)
            collect(gid)
            if stop:
                for f in futures:
                    f.cancel()
    return done


def collect(group_id: str | None = None) -> int:
    n = 0
    where = "status = 'submitted'" + (f" AND batch_id = '{group_id}'" if group_id else "")
    for b in io.query_duck("batches", where):
        rpath = _work_dir() / b["batch_id"] / "result.json"
        if not rpath.exists():
            continue
        res = json.loads(rpath.read_text(encoding="utf-8"))
        answers = parse_results(res.get("text", ""))
        items = {it["key"]: it for it in _group_items(b["batch_id"])}
        runs = io.query_duck("fine_runs", f"status = 'pending' AND batch_id = '{b['batch_id']}'")
        rows, updates = [], []
        for r in runs:
            a = answers.get(r["custom_id"])
            if a is not None:
                rows.extend(parse_result(a, items[r["custom_id"]]))
                updates.append({**r, "status": "done"})
            elif not res.get("quota"):
                attempts = (r.get("attempts") or 0) + 1
                updates.append({**r, "attempts": attempts, "status": "errored" if attempts >= MAX_ATTEMPTS else "pending"})
        if rows:
            io.write_table("events_extracted", rows)
        if updates:
            io.upsert_duck("fine_runs", updates, pk="custom_id")
        usage = res.get("usage") or {}
        still_open = len(runs) > len(updates) or any(u["status"] == "pending" for u in updates)
        io.upsert_duck("batches", [{**b, "status": "submitted" if still_open else "ended",
                                    "prompt_tokens": (b.get("prompt_tokens") or 0) + (usage.get("prompt_tokens") or 0),
                                    "completion_tokens": (b.get("completion_tokens") or 0) + (usage.get("completion_tokens") or 0),
                                    "error": res.get("error")}], pk="batch_id")
        rpath.replace(_work_dir() / b["batch_id"] / "last_result.json")
        n += sum(u["status"] == "done" for u in updates)
    return n
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_fine.py -v`
Expected: 8 passed, 1 skipped (`test_call_claude_live`).

Optional live check (one `claude -p` call on the Coding Plan): `NEWS_DB_NET=1 uv run pytest tests/test_fine.py -k live -v`. If it reports `QuotaExhausted`, the plan quota is spent for the current window — note the reset time and skip; the stage is designed to be re-run later.

- [ ] **Step 6: Commit**

```bash
git add src/news_db/extract/fine.py src/news_db/extract/prompts/fine_system.md tests/test_fine.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: fine extraction via Claude Code headless worker (GLM-5.3-Flash)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

## Part 4 — Features, updates, validation, runbooks

### Task 16: Weekly/monthly feature aggregation

**Files:**
- Create: `src/news_db/features/__init__.py`, `src/news_db/features/aggregate.py`
- Modify: `src/news_db/store/schema.py` (add `events_all` view in `init_store`)
- Note: `config.FEATURES` is already remapped for every test by `tests/conftest.py`'s autouse `_scratch_dirs` fixture
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: views `events_coded`, `events_extracted`, `articles_v`, table `series`
- Produces: `aggregate.build(freq: str, since: str | None = None, until: str | None = None) -> dict` (`{"events": n, "series": n}`) writing `config.FEATURES / f"features_{freq}.parquet"` and `series_{freq}.parquet`; `aggregate.build_release_calendar() -> int`; `aggregate.pivot(df) -> pd.DataFrame` (optional helper, pandas-free: returns a DuckDB relation description — implement as a SQL string `pivot_sql(freq)` returning wide SQL).

- [ ] **Step 1: Write the failing test**

`tests/test_features.py`:
```python
import datetime as dt
import pyarrow.parquet as pq
from news_db import config
from news_db.store import io
from news_db.features import aggregate


def _rows():
    t1 = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)   # Tue
    t2 = dt.datetime(2024, 1, 7, tzinfo=dt.timezone.utc)   # Sun, same ISO week
    t3 = dt.datetime(2024, 2, 15, tzinfo=dt.timezone.utc)
    coded = [{"source_event_id": f"c{i}", "scheme": "gdelt2", "event_date": d, "actor_country": "RUS", "action_country": "UKR", "event_code": "190",
              "event_label": None, "sector": "geopolitics", "sub_topic": "conflict", "goldstein": -10.0, "tone": -3.0, "mentions": 10, "magnitude_value": None, "magnitude_unit": None, "raw": None}
             for i, d in enumerate([t1, t2, t2])]
    extracted = [{"event_id": f"e{i}", "article_id": f"a{i}", "doc_id": None, "published_at": d, "sector": "energy", "sub_topic": "opec_quota", "event_type": "decision",
                  "actor_country": "SAU", "actor_entity": "OPEC+", "target_country": None, "target_entity": None, "instrument": "crude", "direction": "bullish",
                  "magnitude_value": 1.2, "magnitude_unit": "mb/d", "status": "decided", "effective_date": None, "policy_stance": "none", "confidence": 0.9,
                  "extractor_version": "0.1.0", "prompt_version": "p1"} for i, d in enumerate([t1, t3])]
    series = [{"series_id": "fred.DEXCHUS", "freq": "daily", "obs_date": dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc), "value": 7.1, "release_date": None, "vintage": "v1", "unit": None, "source_id": "fred-fx"},
              {"series_id": "fred.DEXCHUS", "freq": "daily", "obs_date": dt.datetime(2024, 1, 5, tzinfo=dt.timezone.utc), "value": 7.2, "release_date": None, "vintage": "v1", "unit": None, "source_id": "fred-fx"}]
    return coded, extracted, series


def test_monthly_and_weekly_aggregates(store):
    coded, extracted, series = _rows()
    io.write_table("events_coded", coded); io.write_table("events_extracted", extracted); io.write_table("series", series)
    out = aggregate.build("monthly")
    assert out["events"] == 3   # jan geopolitics/conflict, jan energy/opec_quota, feb energy/opec_quota
    df = pq.read_table(config.FEATURES / "features_monthly.parquet").to_pylist()
    jan = [r for r in df if r["period_end"].year == 2024 and r["period_end"].month == 1]
    assert {(r["sector"], r["sub_topic"], r["actor_country"]) for r in jan} == {("geopolitics", "conflict", "RUS"), ("energy", "opec_quota", "SAU")}
    conf = next(r for r in jan if r["sector"] == "geopolitics")
    assert conf["n_coded"] == 3 and conf["n_extracted"] == 0 and conf["avg_tone"] == -3.0
    assert next(r for r in jan if r["sector"] == "energy")["n_bullish"] == 1
    s = pq.read_table(config.FEATURES / "series_monthly.parquet").to_pylist()
    assert [(r["series_id"], r["value"]) for r in s] == [("fred.DEXCHUS", 7.2)]
    aggregate.build("weekly")
    dfw = pq.read_table(config.FEATURES / "features_weekly.parquet").to_pylist()
    week = [r for r in dfw if r["period_end"] == dt.date(2024, 1, 7)]
    assert sum(r["n_coded"] + r["n_extracted"] for r in week) == 4   # 3 coded + 1 extracted in the week ending Sun 7 Jan
    assert all(r["period_end"].weekday() == 6 for r in dfw)


def test_release_calendar(store):
    t = dt.datetime(2024, 3, 5, tzinfo=dt.timezone.utc)
    io.write_table("official_docs", [{"doc_id": "d1", "source_id": "cn-nbs", "agency": "NBS", "country": "CHN", "doc_type": "release", "title": "CPI", "body": "x", "published_at": t, "retrieved_at": t, "url": "u", "scheduled": True, "release_series_id": "cn_cpi", "policy_stance": None, "raw_id": "r"},
                                     {"doc_id": "d2", "source_id": "cn-nbs", "agency": "NBS", "country": "CHN", "doc_type": "release", "title": "speech", "body": "x", "published_at": t, "retrieved_at": t, "url": "u", "scheduled": False, "release_series_id": None, "policy_stance": None, "raw_id": "r"}])
    assert aggregate.build_release_calendar() == 1
    rows = io.read_table("release_calendar")
    assert rows[0]["release_series_id"] == "cn_cpi" and rows[0]["actual_date"] == t
```
(`config.FEATURES` must be remapped in `tests/conftest.py`'s `store`: add `monkeypatch.setattr(config, "FEATURES", tmp_path / "data" / "features")`.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_features.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.features'`

- [ ] **Step 3: Implement aggregate.py and the events_all view**

`src/news_db/features/__init__.py`: empty file.

In `store/schema.py` `init_store()` add after the `coarse_v` view:
```python
    con.execute("""CREATE OR REPLACE VIEW events_all AS
        SELECT source_event_id AS event_id, 'coded' AS origin, scheme, event_date AS d, actor_country, action_country AS target_country,
               event_code, event_label, sector, sub_topic, NULL AS direction, 'coded' AS event_type, tone, NULL AS policy_stance, magnitude_value, magnitude_unit
        FROM events_coded
        UNION ALL
        SELECT event_id, 'extracted', 'fine', published_at, actor_country, target_country, NULL, NULL, sector, sub_topic, direction, event_type, NULL, policy_stance, magnitude_value, magnitude_unit
        FROM events_extracted WHERE sector IS NOT NULL""")
```

```python
import datetime as dt
from news_db import config, resource
import datetime as dt
from news_db import config, resource
from news_db.store import io


def period_end(freq: str, col: str) -> str:
    return f"CAST(date_trunc('week', {col}) + INTERVAL 6 DAY AS DATE)" if freq == "weekly" else f"CAST(last_day({col}) AS DATE)"


EVENTS_SQL = """
WITH ev AS (SELECT {period} AS period_end, * FROM events_all WHERE d IS NOT NULL AND d >= $since AND d <= $until),
arts AS (SELECT {period_a} AS period_end, COUNT(*) AS n_articles_relevant FROM articles_v
         WHERE relevant_score >= 0.5 AND published_at >= $since AND published_at <= $until GROUP BY 1)
SELECT e.period_end, '{freq}' AS freq, e.sector, e.sub_topic, e.actor_country,
       COUNT(*) FILTER (WHERE origin = 'extracted') AS n_extracted,
       COUNT(*) FILTER (WHERE origin = 'coded') AS n_coded,
       COUNT(*) FILTER (WHERE direction = 'bullish') AS n_bullish,
       COUNT(*) FILTER (WHERE direction = 'bearish') AS n_bearish,
       COUNT(*) FILTER (WHERE direction = 'tightening') AS n_tightening,
       COUNT(*) FILTER (WHERE direction = 'easing') AS n_easing,
       COUNT(*) FILTER (WHERE direction = 'restrictive') AS n_restrictive,
       COUNT(*) FILTER (WHERE direction = 'expansive') AS n_expansive,
       COUNT(*) FILTER (WHERE policy_stance = 'hawkish') AS n_stance_hawkish,
       COUNT(*) FILTER (WHERE policy_stance = 'dovish') AS n_stance_dovish,
       COUNT(*) FILTER (WHERE policy_stance = 'easing') AS n_stance_easing,
       COUNT(*) FILTER (WHERE policy_stance = 'tightening') AS n_stance_tightening,
       COUNT(*) FILTER (WHERE policy_stance = 'restrictive') AS n_stance_restrictive,
       COUNT(*) FILTER (WHERE policy_stance = 'expansive') AS n_stance_expansive,
       AVG(tone) AS avg_tone, COALESCE(a.n_articles_relevant, 0) AS n_articles_relevant
FROM ev e LEFT JOIN arts a ON a.period_end = e.period_end
GROUP BY 1, 2, 3, 4, 5, a.n_articles_relevant
ORDER BY 1, 3, 4, 5"""
SERIES_SQL = """
SELECT {period} AS period_end, series_id, arg_max(value, obs_date) AS value, COUNT(*) AS n_obs
FROM series WHERE obs_date >= $since AND obs_date <= $until AND freq IN ({freqs})
GROUP BY 1, 2 ORDER BY 1, 2"""
SERIES_FREQS = {"weekly": "'daily', 'weekly'", "monthly": "'daily', 'weekly', 'monthly'"}


def _bounds(since, until):
    s = io.to_utc(since) or io.to_utc("1996-01-01")
    u = io.to_utc(until) or io.now_utc()
    return s.replace(tzinfo=dt.timezone.utc), u.replace(tzinfo=dt.timezone.utc)


def _copy(con, sql: str, params: dict, path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO '{path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)", params)
    return con.execute(f"SELECT count(*) FROM read_parquet('{path.as_posix()}')").fetchone()[0]


def build(freq: str, since: str | None = None, until: str | None = None) -> dict:
    con = resource.duck_connect()
    try:
        s, u = _bounds(since, until)
        params = {"since": s, "until": u}
        n_events = _copy(con, EVENTS_SQL.format(period=period_end(freq, "d"), period_a=period_end(freq, "published_at"), freq=freq),
                         params, config.FEATURES / f"features_{freq}.parquet")
        n_series = _copy(con, SERIES_SQL.format(period=period_end(freq, "obs_date"), freqs=SERIES_FREQS[freq]),
                         params, config.FEATURES / f"series_{freq}.parquet")
        return {"events": n_events, "series": n_series}
    finally:
        con.close()


def build_release_calendar() -> int:
    con = resource.duck_connect()
    try:
        cur = con.execute("""SELECT release_series_id, agency, country, published_at AS scheduled_date, published_at AS actual_date, title AS name
                             FROM official_docs WHERE scheduled AND release_series_id IS NOT NULL""")
        rows = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
    finally:
        con.close()
    return io.write_table("release_calendar", rows)
```
`COPY (...) TO` streams through DuckDB under the 4 GB `memory_limit` with spilling, so neither the event aggregate nor the series aggregate is ever held in Python memory.

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_features.py -v`
Expected: 2 passed (`$freq` cannot be a prepared parameter inside `COPY (...)

- [ ] **Step 5: Commit**

```bash
git add src/news_db/features src/news_db/store/schema.py tests/test_features.py tests/conftest.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: weekly/monthly feature aggregation and release calendar

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 17: Update runner, CLI wiring and cron lines

**Files:**
- Create: `src/news_db/update/__init__.py`, `src/news_db/update/runner.py`
- Modify: `src/news_db/cli.py`
- Test: `tests/test_update.py`

**Interfaces:**
- Consumes: `registry.load_registry`, `ingest.base.run_source`, `extract.normalize.run`, `extract.rules.run`, `extract.embed.run`, `extract.coarse.run`, `extract.fine.submit/run/collect`, `features.aggregate.build`, `config.CLAUDE_BIN`
- Produces: `runner.select_sources(mode: str) -> list[str]`; `runner.update(mode: str, since: str | None = None, until: str | None = None, skip_extract: bool = False) -> dict` (`{"sources": [...run results...], "normalize": ..., "rules": n, "embed": n|"skipped", "coarse": n|"skipped", "fine_submitted": n, "fine_groups": n, "fine_collected": n, "features": ...}` — the three `fine_*` keys are `"skipped"` when the `claude` CLI is not on PATH); `runner.cron_lines(root: Path) -> str`.

- [ ] **Step 1: Write the failing test**

`tests/test_update.py`:
```python
from news_db import resource
from news_db.ingest import base
from news_db.update import runner


def test_select_sources():
    weekly, monthly = set(runner.select_sources("weekly")), set(runner.select_sources("monthly"))
    assert {"guardian", "nyt", "cn-pboc", "us-fed", "cn-nbs", "peoples-daily", "scfi"} <= weekly
    assert {"ccnews-panel", "gdelt2-agg", "icews", "pink-sheet", "fred-fx", "acled"} <= monthly
    assert not ({"ccnews-panel", "icews", "gdelt2-agg"} & weekly)


def test_update_runs_pipeline_in_order(store, monkeypatch):
    calls = []
    monkeypatch.setattr(runner.shutil, "which", lambda name: "/usr/bin/claude")
    def _boom(**kw):
        raise resource.ResourceError("vram")
    monkeypatch.setattr(base, "run_source", lambda sid, since=None, until=None: calls.append(f"ingest:{sid}") or {"status": "success", "records": 1})
    monkeypatch.setattr(runner.normalize, "run", lambda **kw: calls.append("normalize") or {"articles": 1})
    monkeypatch.setattr(runner.rules, "run", lambda **kw: calls.append("rules") or 1)
    monkeypatch.setattr(runner.embed, "run", _boom)
    monkeypatch.setattr(runner.coarse, "run", lambda **kw: calls.append("coarse") or 1)
    monkeypatch.setattr(runner.fine, "submit", lambda **kw: calls.append("submit") or 0)
    monkeypatch.setattr(runner.fine, "run", lambda **kw: calls.append("run") or 0)
    monkeypatch.setattr(runner.fine, "collect", lambda **kw: calls.append("collect") or 0)
    monkeypatch.setattr(runner.aggregate, "build", lambda freq, since=None, until=None: calls.append(f"features:{freq}") or {"events": 1, "series": 1})
    monkeypatch.setattr(runner, "select_sources", lambda mode: ["guardian"])
    monkeypatch.setattr(runner.registry, "missing_env", lambda src: None)   # guardian's API key is not set in tests
    out = runner.update("weekly")
    assert calls == ["ingest:guardian", "normalize", "rules", "coarse", "submit", "run", "collect", "features:weekly"]
    assert out["embed"] == "skipped" and out["fine_submitted"] == 0 and out["fine_groups"] == 0 and out["fine_collected"] == 0


def test_update_skips_fine_without_claude_cli(store, monkeypatch):
    calls = []
    monkeypatch.setattr(runner.shutil, "which", lambda name: None)
    monkeypatch.setattr(base, "run_source", lambda sid, since=None, until=None: {"status": "success", "records": 0})
    monkeypatch.setattr(runner.normalize, "run", lambda **kw: {"articles": 0})
    monkeypatch.setattr(runner.rules, "run", lambda **kw: 0)
    monkeypatch.setattr(runner.embed, "run", lambda **kw: 0)
    monkeypatch.setattr(runner.coarse, "run", lambda **kw: 0)
    monkeypatch.setattr(runner.fine, "submit", lambda **kw: calls.append("submit") or 0)
    monkeypatch.setattr(runner.aggregate, "build", lambda freq, since=None, until=None: {"events": 0, "series": 0})
    monkeypatch.setattr(runner, "select_sources", lambda mode: [])
    out = runner.update("weekly")
    assert calls == [] and out["fine_submitted"] == out["fine_groups"] == out["fine_collected"] == "skipped"


def test_cron_lines():
    lines = runner.cron_lines("/opt/news_db")
    assert "0 2 * * 0" in lines and "--weekly" in lines and "0 3 1 * *" in lines and "--monthly" in lines
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_update.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.update'`

- [ ] **Step 3: Implement runner.py**

`src/news_db/update/__init__.py`: empty file.

```python
import logging
import shutil
from news_db import config, registry, resource
from news_db.ingest import base
from news_db.extract import coarse, embed, fine, normalize, rules
from news_db.features import aggregate

log = logging.getLogger("news_db.update")
MONTHLY_TRANSPORTS = {"ccnews", "bigquery", "bulk_file"}


def select_sources(mode: str) -> list[str]:
    out = []
    for s in registry.load_registry().values():
        if mode == "monthly":
            if s.transport in MONTHLY_TRANSPORTS or (s.cadence == "monthly") or s.id == "acled":
                out.append(s.id)
        elif s.transport in {"api", "site_archive"} and s.cadence in {"daily", "weekly"}:
            out.append(s.id)
    return out


def _stage(name, fn, out, **kw):
    try:
        out[name] = fn(**kw)
    except resource.ResourceError as e:
        log.warning("stage %s skipped: %s", name, e)
        out[name] = "skipped"


def update(mode: str, since: str | None = None, until: str | None = None, skip_extract: bool = False) -> dict:
    resource.check(need_ram_gb=1.0)
    out: dict = {"sources": []}
    reg = registry.load_registry()
    for sid in select_sources(mode):
        if env := registry.missing_env(reg[sid]):
            log.warning("skip %s: missing %s", sid, env)
            continue
        out["sources"].append(base.run_source(sid, since=since, until=until))
    if not skip_extract:
        _stage("normalize", normalize.run, out)
        _stage("rules", rules.run, out)
        _stage("embed", embed.run, out)
        _stage("coarse", coarse.run, out)
        if shutil.which(config.CLAUDE_BIN):
            _stage("fine_submitted", fine.submit, out)
            _stage("fine_groups", fine.run, out)
            _stage("fine_collected", fine.collect, out)
        else:
            log.warning("fine extraction skipped: %s CLI not found on PATH", config.CLAUDE_BIN)
            out["fine_submitted"] = out["fine_groups"] = out["fine_collected"] = "skipped"
    _stage("features", aggregate.build, out, freq="weekly" if mode == "weekly" else "monthly")
    if mode == "monthly":
        aggregate.build_release_calendar()
    return out


def cron_lines(root: str) -> str:
    py = f"cd {root} && uv run --extra ml --extra gcp news_db"
    return f"0 2 * * 0 {py} update --weekly >> {root}/data/runs/weekly.log 2>&1\n0 3 1 * * {py} update --monthly >> {root}/data/runs/monthly.log 2>&1\n"
```

- [ ] **Step 4: Wire the CLI commands**

In `cli.py` add inside `build_parser()` before `return p`:
```python
    up = sub.add_parser("update", help="incremental update")
    g = up.add_mutually_exclusive_group(required=True)
    g.add_argument("--weekly", action="store_true")
    g.add_argument("--monthly", action="store_true")
    up.add_argument("--since", default=None)
    up.add_argument("--until", default=None)
    up.add_argument("--skip-extract", action="store_true")
    up.set_defaults(func=_update)
    ex = sub.add_parser("extract", help="run one extraction stage")
    ex.add_argument("--stage", required=True, choices=["normalize", "rules", "embed", "coarse", "fine-submit", "fine-run", "fine-collect", "fine"])
    ex.set_defaults(func=_extract)
    fe = sub.add_parser("features", help="rebuild feature tables")
    fe.add_argument("--freq", default="monthly", choices=["weekly", "monthly"])
    fe.add_argument("--since", default=None)
    fe.add_argument("--until", default=None)
    fe.set_defaults(func=_features)
    cr = sub.add_parser("cron", help="print crontab lines")
    cr.add_argument("--root", default=str(Path.cwd()))
    cr.set_defaults(func=_cron)
```
and handlers:
```python
def _update(args) -> int:
    import json
    from news_db.update import runner
    mode = "weekly" if args.weekly else "monthly"
    print(json.dumps(runner.update(mode, since=args.since, until=args.until, skip_extract=args.skip_extract), default=str, ensure_ascii=False))
    return 0


def _extract(args) -> int:
    from news_db.extract import coarse, embed, fine, normalize, rules
    stage = args.stage
    fn = {"normalize": normalize.run, "rules": rules.run, "embed": embed.run, "coarse": coarse.run,
          "fine-submit": fine.submit, "fine-run": fine.run, "fine-collect": fine.collect,
          "fine": lambda: print("submitted", fine.submit()) or print("groups", fine.run()) or fine.collect()}[stage]
    print(fn())
    return 0


def _features(args) -> int:
    from news_db.features import aggregate
    print(aggregate.build(args.freq, since=args.since, until=args.until))
    print(aggregate.build_release_calendar())
    return 0


def _cron(args) -> int:
    from news_db.update import runner
    print(runner.cron_lines(args.root), end="")
    return 0
```
Add `from pathlib import Path` to the imports at the top of `cli.py`.

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_update.py -v`
Expected: 4 passed

- [ ] **Step 6: Commit**

```bash
git add src/news_db/update src/news_db/cli.py tests/test_update.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: update runner, cli commands and cron lines

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 18: Validation checks, report and fixture capture

**Files:**
- Create: `src/news_db/validate/__init__.py`, `src/news_db/validate/checks.py`
- Modify: `src/news_db/cli.py` (add `validate`, `report`, `fixture`)
- Test: `tests/test_validate.py`

**Interfaces:**
- Produces: `checks.KNOWN_EVENTS: list[dict]`; `checks.check_known_events(window_days: int = 7) -> list[dict]`; `checks.check_continuity(min_prev: int = 100, drop: float = 0.5) -> list[dict]`; `checks.check_pit(sample: int = 50) -> dict` (`{"checked": n, "violations": n}`); `checks.check_fixtures() -> list[dict]`; `checks.report() -> dict`; `checks.run_all() -> dict` and `checks.ok(result: dict) -> bool`; `checks.save_fixture(source_id: str, client=None) -> dict`.

- [ ] **Step 1: Write the failing test**

`tests/test_validate.py`:
```python
import datetime as dt
import json
from news_db.store import io
from news_db.validate import checks


def _ev(sector, sub, actor, d, target=None, direction=None):
    return {"event_id": f"e{sector}{sub}{actor}{d}", "article_id": None, "doc_id": None, "published_at": d, "sector": sector, "sub_topic": sub,
            "event_type": "decision", "actor_country": actor, "actor_entity": None, "target_country": target, "target_entity": None,
            "instrument": None, "direction": direction, "magnitude_value": None, "magnitude_unit": None, "status": None, "effective_date": None,
            "policy_stance": "none", "confidence": 0.9, "extractor_version": "0.1.0", "prompt_version": "p1"}


def test_known_events_window(store):
    d = dt.datetime(2018, 3, 25, tzinfo=dt.timezone.utc)
    io.write_table("events_extracted", [_ev("trade_policy", "tariffs", "USA", d + dt.timedelta(days=i), target="CHN") for i in range(3)])
    io.write_table("events_extracted", [_ev("energy", "opec_quota", "SAU", dt.datetime(2014, 11, 30, tzinfo=dt.timezone.utc))])
    res = {r["name"]: r for r in checks.check_known_events()}
    assert res["US tariffs"]["ok"] is True and res["US tariffs"]["found"] == 3
    assert res["OPEC holds output"]["ok"] is False and res["OPEC holds output"]["found"] == 1


def test_continuity_flags_drop(store):
    rows = []
    for m, n in [(1, 150), (2, 160), (3, 40)]:
        for i in range(n):
            rows.append({"article_id": f"a{m}-{i}", "source_id": "g", "url": f"u{m}-{i}", "title": "t", "lead": None, "body": "b", "keywords": None, "lang": "en",
                         "published_at": dt.datetime(2024, m, 2, tzinfo=dt.timezone.utc), "retrieved_at": dt.datetime(2024, m, 3, tzinfo=dt.timezone.utc), "raw_id": "r"})
    io.write_table("articles", rows)
    flags = checks.check_continuity()
    assert [(f["mo"], f["n"], f["prev"]) for f in flags] == [(dt.date(2024, 3, 1), 40, 160)]


def test_pit_and_fixtures(store, tmp_path, monkeypatch):
    io.write_table("articles", [{"article_id": "a1", "source_id": "g", "url": "u", "title": "t", "lead": None, "body": "b", "keywords": None, "lang": "en",
                                 "published_at": dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc), "retrieved_at": dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc), "raw_id": "r"}])
    assert checks.check_pit() == {"checked": 1, "violations": 1}
    fx = tmp_path / "fx" / "demo"
    fx.mkdir(parents=True)
    (fx / "list.html").write_text("<ul class='list'><li><a href='/x/1'>A</a><span>2024-01-02</span></li></ul>")
    (fx / "detail.html").write_text("<h1>A</h1><div class='content'><p>" + "正文" * 60 + "</p></div>")
    (fx / "items.json").write_text(json.dumps({"params": {"item_selector": "ul.list li", "link_selector": "a", "title_selector": "a", "date_selector": "span", "body_selector": "div.content"}, "items": [{"url": "https://h/x/1", "title": "A", "date_text": "2024-01-02"}]}))
    monkeypatch.setattr(checks, "FIXTURES", tmp_path / "fx")
    out = checks.check_fixtures()
    assert out == [{"source_id": "demo", "ok": True, "items": 1, "body_len": 120}]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_validate.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.validate'`

- [ ] **Step 3: Implement checks.py**

`src/news_db/validate/__init__.py`: empty file.

```python
import datetime as dt
import json
import logging
from pathlib import Path
from news_db import registry, resource
from news_db.ingest import site_archive as sa
from news_db.ingest.http import PoliteClient
from news_db.store import io

log = logging.getLogger("news_db.validate")
FIXTURES = Path(__file__).parent / "fixtures"
KNOWN_EVENTS = [
    {"name": "Lehman collapse", "date": "2008-09-15", "where": "sector = 'macro' AND sub_topic IN ('credit', 'gdp', 'stimulus')", "min": 2},
    {"name": "Tohoku earthquake", "date": "2011-03-11", "where": "actor_country = 'JPN'", "min": 20},
    {"name": "OPEC holds output", "date": "2014-11-27", "where": "sector = 'energy' AND sub_topic = 'opec_quota'", "min": 2},
    {"name": "CNY devaluation", "date": "2015-08-11", "where": "sector = 'fx'", "min": 2},
    {"name": "US tariffs", "date": "2018-03-22", "where": "sector = 'trade_policy' AND sub_topic = 'tariffs' AND (actor_country = 'USA' OR target_country = 'CHN')", "min": 3},
    {"name": "COVID outbreak", "date": "2020-01-20", "where": "actor_country = 'CHN' AND sector IN ('geopolitics', 'energy')", "min": 10},
    {"name": "Suez blockage", "date": "2021-03-23", "where": "sub_topic = 'canal_blockage'", "min": 2},
    {"name": "Russia invades Ukraine", "date": "2022-02-24", "where": "sector = 'geopolitics' AND sub_topic = 'conflict' AND (actor_country = 'RUS' OR target_country = 'RUS' OR target_country = 'UKR')", "min": 3},
]


def check_known_events(window_days: int = 7) -> list[dict]:
    con = resource.duck_connect()
    out = []
    try:
        for ev in KNOWN_EVENTS:
            n = con.execute(f"SELECT count(*) FROM events_all WHERE {ev['where']} AND d BETWEEN DATE '{ev['date']}' - INTERVAL {window_days} DAY AND DATE '{ev['date']}' + INTERVAL {window_days} DAY").fetchone()[0]
            out.append({**ev, "found": int(n), "ok": int(n) >= ev["min"]})
    finally:
        con.close()
    return out


def check_continuity(min_prev: int = 100, drop: float = 0.5) -> list[dict]:
    con = resource.duck_connect()
    try:
        cur = con.execute("""
            WITH m AS (SELECT source_id, CAST(date_trunc('month', published_at) AS DATE) AS mo, COUNT(*) AS n FROM articles GROUP BY 1, 2),
                 l AS (SELECT *, lag(n) OVER (PARTITION BY source_id ORDER BY mo) AS prev FROM m)
            SELECT source_id, mo, n, prev FROM l WHERE prev >= ? AND n < prev * ? ORDER BY 1, 2""", [min_prev, drop])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        con.close()


def check_pit(sample: int = 50) -> dict:
    con = resource.duck_connect()
    try:
        total = con.execute("SELECT count(*) FROM articles").fetchone()[0]
        n = min(sample, total)
        bad = con.execute(f"SELECT count(*) FROM (SELECT * FROM articles USING SAMPLE reservoir({n} ROWS)) WHERE published_at > retrieved_at").fetchone()[0]
        return {"checked": n, "violations": int(bad)}
    finally:
        con.close()


def check_fixtures() -> list[dict]:
    out = []
    for d in sorted(FIXTURES.iterdir()) if FIXTURES.exists() else []:
        if not (d / "items.json").exists():
            continue
        meta = json.loads((d / "items.json").read_text(encoding="utf-8"))
        items = sa.extract_items((d / "list.html").read_text(encoding="utf-8"), meta.get("base_url", "https://fixture/"), meta["params"])
        title, body = sa.extract_body((d / "detail.html").read_text(encoding="utf-8"), items[0]["url"] if items else "", meta["params"])
        out.append({"source_id": d.name, "ok": len(items) == len(meta["items"]) and len(body) > 50, "items": len(items), "body_len": len(body)})
    return out


def report() -> dict:
    con = resource.duck_connect()
    try:
        def q(sql):
            return con.execute(sql).fetchone()[0]

        raw_n, art_n = q("SELECT count(*) FROM raw"), q("SELECT count(*) FROM articles")
        return {"raw": raw_n, "articles": art_n, "dedupe_ratio": round(1 - art_n / raw_n, 3) if raw_n else None,
                "official_docs": q("SELECT count(*) FROM official_docs"), "events_coded": q("SELECT count(*) FROM events_coded"),
                "events_extracted": q("SELECT count(*) FROM events_extracted"), "series_rows": q("SELECT count(*) FROM series"),
                "relevant_ratio": q("SELECT COALESCE(AVG(CASE WHEN relevant_score >= 0.5 THEN 1 ELSE 0 END), 0) FROM articles_v"),
                "langs": dict(con.execute("SELECT lang, count(*) FROM articles GROUP BY 1 ORDER BY 2 DESC LIMIT 10").fetchall()),
                "batches": q("SELECT count(*) FROM batches"), "fine_pending": q("SELECT count(*) FROM fine_runs WHERE status = 'pending'"),
                "fine_errored": q("SELECT count(*) FROM fine_runs WHERE status = 'errored'"),
                "fine_prompt_tokens": q("SELECT COALESCE(SUM(prompt_tokens), 0) FROM batches"), "fine_completion_tokens": q("SELECT COALESCE(SUM(completion_tokens), 0) FROM batches"),
                "failed_runs": q("SELECT count(*) FROM ingest_runs WHERE status = 'failed'"),
                "free_ram_gb": round(resource.free_ram_gb(), 1), "free_vram_gb": round(resource.free_vram_gb(), 1)}
    finally:
        con.close()


def run_all() -> dict:
    return {"known_events": check_known_events(), "continuity": check_continuity(), "pit": check_pit(),
            "fixtures": check_fixtures(), "report": report()}


def ok(result: dict) -> bool:
    return all(e["ok"] for e in result["known_events"]) and result["pit"]["violations"] == 0 and all(f["ok"] for f in result["fixtures"])


def save_fixture(source_id: str, client=None) -> dict:
    src = registry.load_registry()[source_id]
    c = client or PoliteClient(rate=1.0)
    p = src.params
    if any("{date" in u for u in p["list_urls"]):
        url = p["list_urls"][0].format(date=dt.date.fromisoformat(src.start_date))
    else:
        url = p["list_urls"][0]
    r = c.get(url)
    r.raise_for_status()
    items = sa.extract_items(r.text, url, p)
    body = ""
    det_text = ""
    if items:
        det = c.get(items[0]["url"])
        det_text = det.text
        _, body = sa.extract_body(det_text, items[0]["url"], p)
    d = FIXTURES / source_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "list.html").write_text(r.text, encoding="utf-8")
    (d / "detail.html").write_text(det_text, encoding="utf-8")
    (d / "items.json").write_text(json.dumps({"base_url": url, "params": p, "items": items[:50]}, ensure_ascii=False), encoding="utf-8")
    return {"source_id": source_id, "items": len(items), "first": items[0] if items else None, "body_len": len(body)}
```

- [ ] **Step 4: Add CLI commands**

In `build_parser()`:
```python
    va = sub.add_parser("validate", help="run all checks")
    va.set_defaults(func=_validate)
    rp = sub.add_parser("report", help="table counts and quality stats")
    rp.set_defaults(func=_report)
    fx = sub.add_parser("fixture", help="save a list/detail sample for a site_archive source")
    fx.add_argument("--source", required=True)
    fx.set_defaults(func=_fixture)
```
Handlers:
```python
def _validate(args) -> int:
    import json
    from news_db.validate import checks
    res = checks.run_all()
    print(json.dumps(res, default=str, ensure_ascii=False, indent=1))
    return 0 if checks.ok(res) else 2


def _report(args) -> int:
    import json
    from news_db.validate import checks
    print(json.dumps(checks.report(), default=str, ensure_ascii=False, indent=1))
    return 0


def _fixture(args) -> int:
    import json
    from news_db.validate import checks
    print(json.dumps(checks.save_fixture(args.source), default=str, ensure_ascii=False))
    return 0
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_validate.py -v`
Expected: 3 passed

- [ ] **Step 6: Commit**

```bash
git add src/news_db/validate src/news_db/cli.py tests/test_validate.py
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: validation checks, quality report and fixture capture

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 19: Evaluation set and quality thresholds (spec §7.5)

**Files:**
- Create: `src/news_db/extract/evaluate.py`, `tests/labels/README.md`
- Modify: `src/news_db/cli.py` (add `sample` and `evaluate`)
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Produces: `evaluate.sample(n_articles: int = 300, n_docs: int = 100, seed: int = 0, out: Path = ROOT / "tests/labels/labels.csv") -> Path`; `evaluate.run(labels_path: Path) -> dict` with keys `sector, sub_topic, event_type` (`{"precision", "recall", "f1", "n"}` micro-averaged), `direction_acc`, `policy_stance_acc`, `pass` (bool), `checked_at`.

- [ ] **Step 1: Write the failing test**

`tests/test_evaluate.py`:
```python
import csv
import datetime as dt
import pytest
from news_db.store import io
from news_db.extract import evaluate


def _art(i, lang="en"):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    return {"article_id": f"a{i}", "source_id": "g", "url": f"u{i}", "title": f"T{i}", "lead": None, "body": "b", "keywords": None, "lang": lang,
            "published_at": t, "retrieved_at": t, "raw_id": f"r{i}"}


def test_sample_stratifies_and_writes_csv(store, tmp_path):
    io.write_table("articles", [_art(i, "en" if i % 2 else "zh") for i in range(40)])
    io.write_table("article_scores", [{"article_id": f"a{i}", "rule_score": 0.6, "rule_hits": {}, "sub_topic_emb": None, "max_sim": None, "relevant_score": 0.6, "stage": "embedded", "updated_at": dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)} for i in range(40)])
    out = evaluate.sample(n_articles=10, n_docs=0, out=tmp_path / "labels.csv")
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 10 and {r["lang"] for r in rows} == {"en", "zh"}
    assert {"key", "kind", "article_id", "label_sector", "label_sub_topic", "label_event_type", "label_direction", "label_policy_stance"} <= set(rows[0])


def test_run_computes_metrics(store, tmp_path):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    io.write_table("articles", [_art(i) for i in range(4)])
    io.write_table("coarse", [{"article_id": f"a{i}", "is_event": True, "sector": "energy" if i < 3 else "macro", "sub_topic": "opec_quota", "direction": "bullish",
                               "is_opinion": False, "confidence": 0.9, "needs_review": False, "extractor_version": "0.1.0", "prompt_version": "p1", "created_at": t} for i in range(4)])
    io.write_table("events_extracted", [{"event_id": f"e{i}", "article_id": f"a{i}", "doc_id": None, "published_at": t, "sector": "energy", "sub_topic": "opec_quota", "event_type": "decision",
                                         "actor_country": "SAU", "actor_entity": None, "target_country": None, "target_entity": None, "instrument": "crude", "direction": "bullish",
                                         "magnitude_value": None, "magnitude_unit": None, "status": None, "effective_date": None, "policy_stance": "none", "confidence": 0.9,
                                         "extractor_version": "0.1.0", "prompt_version": "p1"} for i in range(3)])
    labels = tmp_path / "labels.csv"
    with open(labels, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["key", "kind", "article_id", "label_sector", "label_sub_topic", "label_event_type", "label_direction", "label_policy_stance"])
        w.writeheader()
        for i in range(4):
            w.writerow({"key": f"art-a{i}", "kind": "article", "article_id": f"a{i}", "label_sector": "energy", "label_sub_topic": "opec_quota", "label_event_type": "decision", "label_direction": "bullish", "label_policy_stance": ""})
    m = evaluate.run(labels)
    assert m["sector"] == {"precision": 0.75, "recall": 0.75, "f1": 0.75, "n": 4}
    assert m["event_type"] == {"precision": 1.0, "recall": 0.75, "f1": pytest.approx(0.857, abs=0.01), "n": 4}
    assert m["direction_acc"] == 1.0
    assert m["pass"] is False   # sector f1 0.75 is below the 0.85 threshold
    evaluate.THRESHOLDS["sector"] = 0.7
    assert evaluate.run(labels)["pass"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'news_db.extract.evaluate'`

- [ ] **Step 3: Implement evaluate.py**

```python
import csv
from pathlib import Path
from news_db import config, resource
from news_db.store import io

FIELDS = ["key", "kind", "article_id", "doc_id", "lang", "title", "lead", "body", "published_at",
          "label_sector", "label_sub_topic", "label_event_type", "label_direction", "label_policy_stance", "reviewer_note"]
THRESHOLDS = {"sector": 0.85, "sub_topic": 0.75, "event_type": 0.70, "direction_acc": 0.80, "policy_stance_acc": 0.80}


def sample(n_articles: int = 300, n_docs: int = 100, seed: int = 0, out: Path = None) -> Path:
    out = Path(out or config.ROOT / "tests" / "labels" / "labels.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    con = resource.duck_connect()
    try:
        arts = con.execute(f"""SELECT 'art-' || article_id AS key, 'article' AS kind, article_id, CAST(NULL AS VARCHAR) AS doc_id, lang, title, lead, body, published_at
                               FROM articles_v WHERE relevant_score >= 0.3 ORDER BY md5(article_id || '{seed}') LIMIT {int(n_articles)}""").fetchall()
        docs = con.execute(f"""SELECT 'doc-' || doc_id, 'official', CAST(NULL AS VARCHAR), doc_id, lang, title, CAST(NULL AS VARCHAR), body, published_at
                               FROM official_docs ORDER BY md5(doc_id || '{seed}') LIMIT {int(n_docs)}""").fetchall() if n_docs else []
    finally:
        con.close()
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for r in arts + docs:
            w.writerow([str(x)[:4000] if x is not None else "" for x in r] + [""] * 6)
    return out


def _prf(pairs: list[tuple[str, str]]) -> dict:
    tp = sum(1 for p, y in pairs if p == y and p != "")
    fp = sum(1 for p, y in pairs if p != y and p != "")
    fn = sum(1 for p, y in pairs if p != y)   # a wrong non-empty prediction also misses the true label
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0, "n": len(pairs)}


def run(labels_path: Path) -> dict:
    rows = [r for r in csv.DictReader(open(labels_path, encoding="utf-8")) if r.get("label_sector")]
    con = resource.duck_connect()
    try:
        ids = sorted({r["article_id"] for r in rows if r["kind"] == "article"})
        if not ids:
            return {"sector": _prf([]), "sub_topic": _prf([]), "event_type": _prf([]), "direction_acc": 0.0, "policy_stance_acc": 0.0, "pass": False, "n_labels": 0}
        inlist = ",".join(f"'{i}'" for i in ids)
        coarse = {r[0]: r for r in con.execute(f"SELECT article_id, sector, sub_topic, direction FROM coarse_v WHERE article_id IN ({inlist})").fetchall()}
        fine = {r[0]: r for r in con.execute(f"SELECT article_id, sector, sub_topic, event_type, direction, policy_stance FROM events_extracted WHERE article_id IN ({inlist})").fetchall()}
        docs = {r[0]: r for r in con.execute("SELECT doc_id, policy_stance FROM events_extracted WHERE doc_id IS NOT NULL").fetchall()}
    finally:
        con.close()
    sec, sub, etyp, dirs, stances = [], [], [], [], []
    for r in rows:
        if r["kind"] == "article":
            c = coarse.get(r["article_id"]); f = fine.get(r["article_id"])
            sec.append(((f or c or (None,) * 4)[1] if f or c else "", r["label_sector"]))
            sub.append(((f or c or (None,) * 4)[2] if f or c else "", r["label_sub_topic"]))
            if r["label_event_type"]:
                etyp.append((f[3] if f else "", r["label_event_type"]))
            if r["label_direction"] and (f or c):
                dirs.append(((f[4] if f else c[3]) == r["label_direction"]))
        elif r["label_policy_stance"]:
            stances.append((docs.get(r["doc_id"], (None, None))[1] == r["label_policy_stance"]))
    m = {"sector": _prf(sec), "sub_topic": _prf(sub), "event_type": _prf(etyp),
         "direction_acc": round(sum(dirs) / len(dirs), 3) if dirs else 0.0,
         "policy_stance_acc": round(sum(stances) / len(stances), 3) if stances else 0.0, "n_labels": len(rows)}
    m["pass"] = (m["sector"]["f1"] >= THRESHOLDS["sector"] and m["sub_topic"]["f1"] >= THRESHOLDS["sub_topic"] and m["event_type"]["f1"] >= THRESHOLDS["event_type"]
                 and m["direction_acc"] >= THRESHOLDS["direction_acc"] and (not stances or m["policy_stance_acc"] >= THRESHOLDS["policy_stance_acc"]))
    return m
```

- [ ] **Step 4: Add CLI commands and the labelling procedure**

In `build_parser()`:
```python
    sm = sub.add_parser("sample", help="draw the evaluation sample")
    sm.add_argument("--n-articles", type=int, default=300)
    sm.add_argument("--n-docs", type=int, default=100)
    sm.add_argument("--seed", type=int, default=0)
    sm.add_argument("--out", default=None)
    sm.set_defaults(func=_sample)
    ev = sub.add_parser("evaluate", help="score labels against extractor output")
    ev.add_argument("--labels", default="tests/labels/labels.csv")
    ev.set_defaults(func=_evaluate)
```
Handlers:
```python
def _sample(args) -> int:
    from pathlib import Path
    from news_db.extract import evaluate
    print(evaluate.sample(args.n_articles, args.n_docs, args.seed, Path(args.out) if args.out else None))
    return 0


def _evaluate(args) -> int:
    import json
    from pathlib import Path
    from news_db.extract import evaluate
    m = evaluate.run(Path(args.labels))
    print(json.dumps(m, indent=1))
    return 0 if m["pass"] else 2
```

`tests/labels/README.md`:
```
# Evaluation labels

`labels.csv` is produced by `uv run news_db sample` and filled in by hand (or by Claude, then reviewed).

Procedure:
1. `uv run news_db sample --n-articles 300 --n-docs 100` after the panel has been normalised and scored.
2. Fill `label_sector`, `label_sub_topic`, `label_event_type` (announcement|decision|data_release|disruption|rumor|analysis, blank when the article reports no event),
   `label_direction` (bullish|bearish|tightening|easing|restrictive|expansive|neutral) and, for official docs, `label_policy_stance`
   (hawkish|dovish|easing|tightening|restrictive|expansive|neutral). Use the codes in `src/news_db/extract/taxonomy.yaml`.
   Claude drafts the labels; the user reviews a random 20% and corrects them before scoring.
3. `uv run news_db evaluate --labels tests/labels/labels.csv` — exit code 0 when all thresholds in `evaluate.THRESHOLDS` are met.

The five languages (en, zh, ja, de, es) must each have at least 60 labelled articles; if `sample` returns fewer for a language,
top up by hand-picking articles from that language before scoring.
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: 2 passed (`_prf` counts a wrong non-empty prediction as both FP and FN)

- [ ] **Step 6: Commit**

```bash
git add src/news_db/extract/evaluate.py src/news_db/cli.py tests/test_evaluate.py tests/labels/README.md
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "feat: evaluation sample and quality scoring

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 20: End-to-end smoke test on real data (manual, networked)

**Files:** none (verification only)

**Executed 2026-11-28** (keyless sources; Guardian/NYT/FRED skipped for missing API keys). Findings fixed inline:
- `us-fed` selectors were dead: the press listing pages changed. New scheme — per-year archive `newsevents/pressreleases/{year}-press.htm` (exists 2016–2026; older years live in the retired boarddocs layout and need a wayback transport), `item_selector "div.eventlist div.row"`, `date_selector "time"`, `title_selector "a, h3.title"`, `body_selector "div#article"`, `start_date 2016-01-01`. `site_archive.fetch` gained `{year}` list-url expansion (`expand_list_urls`) and `extract_body` prefers an explicit `title_selector` over the site `<h1>` (Fed banner h1 is generic). Result: 13/13 January-2024 Fed press releases ingested.
- `cn-pboc` is robots-blocked (their robots.txt allows only Baiduspider): registry carries `robots_blocked: true` and `run_source` finishes such sources with status `blocked` instead of a network failure.
- `resource.hf_env()` (called by `embed` and `coarse` before loading models): drops the machine's invalid `socks://` proxy vars and sets `HF_ENDPOINT=https://hf-mirror.com` unless already set — HF downloads previously crashed inside huggingface_hub's httpx.
- `report()`'s `relevant_ratio` needed `AVG(CASE WHEN …)` — DuckDB has no `AVG(BOOLEAN)`.
Live results: normalize 13 official docs → rules 0 articles (no articles in this window) → embed/coarse clean → fine 13/13 done in one group (glm-5.3-flash via the glm53 settings profile; 5,510 prompt + 4,550 completion tokens; real FOMC events with sector/sub_topic/direction/policy_stance) → features monthly `{'events': 3}` → validate (pit 0 violations) and report OK.

- [ ] **Step 1: Initialise and configure keys**

Run: `cp .env.example .env && $EDITOR .env` — fill `GUARDIAN_API_KEY`, `NYT_API_KEY`, `FRED_API_KEY` (free registration at api.guardian.com, developer.nytimes.com, fred.stlouisfed.org; sources whose key is missing are skipped with a warning). No model key: the fine stage runs the already-configured `claude` CLI (`claude --version` must print ≥ 2.1). Then `set -a; . ./.env; set +a && uv sync --extra ml --extra gcp --extra dev && uv run news_db init`.
Expected: `data/` populated with the nine table directories and `news_db.duckdb`.

- [ ] **Step 2: Ingest three small windows**

Run:
```bash
uv run news_db backfill --source guardian --since 2024-01-01 --until 2024-01-31
uv run news_db backfill --source cn-pboc --since 2024-01-01 --until 2024-01-31
uv run news_db backfill --source fred-fx --since 2024-01-01 --until 2024-01-31
uv run news_db backfill --source us-fed --since 2024-01-01 --until 2024-01-31
```
Expected: each prints `{'run_id': ..., 'status': 'success', 'records': N}` with N > 0 (Guardian ≈ 2,000–6,000 for one month with the tag filter; PBoC ≥ 20; FRED 6 series × ~22 rows; Fed ≥ 10). Any `failed` status: read `data/runs` / the printed error, fix the registry entry or selector, re-run that source.

- [ ] **Step 3: Extract**

Run: `uv run news_db extract --stage normalize && uv run news_db extract --stage rules && uv run news_db extract --stage embed && uv run news_db extract --stage coarse`
Expected: normalize prints `{'articles': N≥1, 'official_docs': N≥1, 'duplicates': ≥0}`; rules prints N; embed prints N with no `ResourceError` (if raised, free VRAM was < 3.5 GB — wait and re-run); coarse prints the number of articles with `relevant_score >= 0.5`. Check `nvidia-smi` showed ≤ 3.5 GB for the Python process.

- [ ] **Step 4: Fine extraction on a small batch**

Run: `uv run news_db extract --stage fine` (submits, runs the `claude -p` worker over the groups with 2 in flight, collects).
Expected: prints `submitted N` with N ≤ 500 (one month of panel), `groups ceil(N/25)` and a final count equal to N; each group takes roughly 1–2 minutes on GLM-5.3-Flash, so the whole step is 10–40 minutes. If the log says `stopping: plan quota exhausted, resets at …` the final count is smaller — re-run `uv run news_db extract --stage fine-run` after that time (it resumes the queued groups). Then `uv run python -c "from news_db.store import io; print(io.read_table('events_extracted')[:3])"` shows rows with `sector`, `direction`, `magnitude_value` populated and `policy_stance` on Fed docs; `uv run news_db report` shows `fine_prompt_tokens` / `fine_completion_tokens` for the plan spend.

- [ ] **Step 5: Features, validation, report**

Run: `uv run news_db features --freq monthly --since 2024-01-01 --until 2024-01-31 && uv run news_db validate; uv run news_db report`
Expected: features prints `{'events': N, 'series': N}`; `validate` prints JSON where `known_events` are all `ok: false` (the window is one month of 2024 — expected) and `pit.violations` is 0, exit code 2 because of the known-event checks; `report` shows `dedupe_ratio`, `relevant_ratio`, `free_ram_gb`. If `pit.violations` > 0, inspect the violating rows: the source's `published_at` parsing is producing future dates — fix `parse_date` or the fetcher for that source.

- [ ] **Step 6: Commit any registry/selector fixes**

```bash
git add -A src/news_db/sources/registry.yaml src/news_db/validate/fixtures
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "fix: registry selectors and api params from smoke test

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

### Task 21: Full backfill runbook (manual, long-running)

**Files:**
- Create: `scripts/backfill_all.sh`

- [ ] **Step 1: Write the script**

```bash
#!/usr/bin/env bash
# Ordered, single-job, memory-guarded backfill of every source, then extraction and features.
# Start:  nohup bash scripts/backfill_all.sh > data/runs/backfill.log 2>&1 &
# Watch:  tail -f data/runs/backfill.log ; free -g ; nvidia-smi
set -u
cd "$(dirname "$0")/.."
mkdir -p data/runs/logs
MIN_RAM_GB=${MIN_RAM_GB:-7}
[ -f .env ] && export $(grep -v '^#' .env | grep -v '^$' | xargs)
# HF model downloads: the local socks:// ALL_PROXY breaks httpx inside huggingface_hub; hf-mirror is direct.
unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

need_ram() {
  while [ "$(awk '/MemAvailable/ {printf "%.0f", $2/1048576}' /proc/meminfo)" -lt "$MIN_RAM_GB" ]; do
    echo "waiting for ${MIN_RAM_GB}GB free RAM ($(date))"; sleep 300
  done
}
step() { local name=$1; shift; need_ram; echo "=== $name $(date)"; nice -n 10 uv run --extra ml --extra gcp news_db "$@" > "data/runs/logs/$name.log" 2>&1 || echo "FAILED $name"; }

# 1. series (small)
for s in fred-fx fred-rates fred-commodities pink-sheet eia comtrade scfi; do step "bf-$s" backfill --source "$s"; done
# 2. coded events (bulk files)
for s in icews gta ucdp-ged vdem dpi reign epu gsdb gdelt1-events acled; do step "bf-$s" backfill --source "$s"; done
step bf-gdelt2 backfill --source gdelt2-agg
# 3. official texts
for s in cn-pboc cn-nbs cn-gacc cn-mof cn-ndrc cn-mofcom cn-mee us-fed us-treasury jp-boj eu-ecb; do step "bf-$s" backfill --source "$s"; done
step norm-1 extract --stage normalize; step rules-1 extract --stage rules
step feat-0 features --freq monthly            # features v0: coded events + series + official (no fine extraction yet)
# 4. narrative panel, pre-2016 via APIs/site archives (slow: NYT ~3 days, People's Daily ~6 days, Guardian 2-3 weeks)
step bf-nyt backfill --source nyt
step norm-2 extract --stage normalize; step rules-2 extract --stage rules
step bf-peoples-daily backfill --source peoples-daily
for s in el-pais zeit japan-times; do step "bf-$s" backfill --source "$s"; done
step norm-3 extract --stage normalize; step rules-3 extract --stage rules
step bf-guardian backfill --source guardian
# 5. CC-NEWS month by month: each month is 130-690 WARC files of ~1 GB (130-690 GB streamed, ~9 MB/s direct
#    => 4-21 h/month; only panel domains are kept on disk). An interrupted month resumes from
#    data/runs/ccnews_done.txt: rerun the same backfill command. Disjoint months may run in parallel processes.
y=2016; m=8
while [ "$y$m" -le "$(date +%Y%m)" ]; do
  last=$(date -d "$y-$m-01 +1 month -1 day" +%Y-%m-%d)
  step "bf-ccnews-$y-$m" backfill --source ccnews-panel --since "$y-$m-01" --until "$last"
  m=$((m+1)); [ "$m" -gt 12 ] && { m=1; y=$((y+1)); }
done
step norm-4 extract --stage normalize; step rules-4 extract --stage rules
# 6. GPU stages (one at a time; each refuses to start with < 3.5 GB free VRAM and < 6 GB free RAM)
step embed extract --stage embed
step coarse extract --stage coarse
# 7. Fine extraction on the GLM Coding Plan via the claude CLI (stops itself when the plan quota is spent; just re-run)
step fine-submit extract --stage fine-submit
step fine-run extract --stage fine-run
echo "fine extraction pass $(date); if 'fine_pending' in 'uv run news_db report' is > 0, re-run 'uv run news_db extract --stage fine-run' after the quota reset, then:"
step feat-1 features --freq monthly; step feat-w features --freq weekly
step validate validate; step report report
echo "DONE $(date)"
#!/usr/bin/env bash
# Ordered, single-job, memory-guarded backfill of every source, then extraction and features.
# Start:  nohup bash scripts/backfill_all.sh > data/runs/backfill.log 2>&1 &
# Watch:  tail -f data/runs/backfill.log ; free -g ; nvidia-smi
set -u
cd "$(dirname "$0")/.."
mkdir -p data/runs/logs
MIN_RAM_GB=${MIN_RAM_GB:-7}
export $(grep -v '^#' .env | grep -v '^$' | xargs)

need_ram() {
  while [ "$(awk '/MemAvailable/ {printf "%.0f", $2/1048576}' /proc/meminfo)" -lt "$MIN_RAM_GB" ]; do
    echo "waiting for ${MIN_RAM_GB}GB free RAM ($(date))"; sleep 300
  done
}
step() { local name=$1; shift; need_ram; echo "=== $name $(date)"; nice -n 10 uv run --extra ml --extra gcp news_db "$@" > "data/runs/logs/$name.log" 2>&1 || echo "FAILED $name"; }

# 1. series (small)
for s in fred-fx fred-rates fred-commodities pink-sheet eia comtrade scfi; do step "bf-$s" backfill --source "$s"; done
# 2. coded events (bulk files)
for s in icews gta ucdp-ged vdem dpi reign epu gsdb gdelt1-events acled; do step "bf-$s" backfill --source "$s"; done
step bf-gdelt2 backfill --source gdelt2-agg
# 3. official texts
for s in cn-pboc cn-nbs cn-gacc cn-mof cn-ndrc cn-mofcom cn-mee us-fed us-treasury jp-boj eu-ecb; do step "bf-$s" backfill --source "$s"; done
step norm-1 extract --stage normalize; step rules-1 extract --stage rules
step feat-0 features --freq monthly            # features v0: coded events + series + official (no fine extraction yet)
# 4. narrative panel, pre-2016 via APIs/site archives (slow: NYT ~3 days, People's Daily ~6 days, Guardian 2-3 weeks)
step bf-nyt backfill --source nyt
step norm-2 extract --stage normalize; step rules-2 extract --stage rules
step bf-peoples-daily backfill --source peoples-daily
for s in el-pais zeit japan-times; do step "bf-$s" backfill --source "$s"; done
step norm-3 extract --stage normalize; step rules-3 extract --stage rules
step bf-guardian backfill --source guardian
# 5. CC-NEWS month by month: each month is 130-690 WARC files of ~1 GB (130-690 GB streamed, ~9 MB/s direct
#    => 4-21 h/month; only panel domains are kept on disk). An interrupted month resumes from
#    data/runs/ccnews_done.txt: rerun the same backfill command. Disjoint months may run in parallel processes.
y=2016; m=8
while [ "$y$m" -le "$(date +%Y%m)" ]; do
  last=$(date -d "$y-$m-01 +1 month -1 day" +%Y-%m-%d)
  step "bf-ccnews-$y-$m" backfill --source ccnews-panel --since "$y-$m-01" --until "$last"
  m=$((m+1)); [ "$m" -gt 12 ] && { m=1; y=$((y+1)); }
done
step norm-4 extract --stage normalize; step rules-4 extract --stage rules
# 6. GPU stages (one at a time; each refuses to start with < 3.5 GB free VRAM and < 6 GB free RAM)
step embed extract --stage embed
step coarse extract --stage coarse
# 7. Fine extraction on the GLM Coding Plan via the claude CLI (stops itself when the plan quota is spent; just re-run)
step fine-submit extract --stage fine-submit
step fine-run extract --stage fine-run
echo "fine extraction pass $(date); if 'fine_pending' in 'uv run news_db report' is > 0, re-run 'uv run news_db extract --stage fine-run' after the quota reset, then:"
step feat-1 features --freq monthly; step feat-w features --freq weekly
step validate validate; step report report
echo "DONE $(date)"
```

- [ ] **Step 2: Launch and monitor**

Run: `chmod +x scripts/backfill_all.sh && nohup bash scripts/backfill_all.sh > data/runs/backfill.log 2>&1 &`
Monitor daily with `tail -n 40 data/runs/backfill.log`, `ls data/runs/logs | xargs -I{} sh -c 'echo {}; tail -n 2 data/runs/logs/{}'`, `free -g`, `nvidia-smi`.
Abort criteria: available RAM below 3 GB for more than 10 minutes (kill the current `uv run` process; the script moves on and the watermark lets you re-run the step), or `FAILED` lines in the log — inspect `data/runs/logs/<name>.log`, fix, and re-run just that `step` line.

- [ ] **Step 3: Finish fine extraction and build the feature tables**

Run (as soon as `fine-run` has passed once; repeat the first command after every quota reset until `report` shows `fine_pending: 0`): `uv run news_db extract --stage fine-run && uv run news_db extract --stage fine-collect && uv run news_db features --freq monthly && uv run news_db features --freq weekly && uv run news_db validate | head -80 && uv run news_db report`
Expected: known events all `ok: true`; `pit.violations` 0; `report()` shows `events_coded` in the tens of millions, `articles` in the millions, `relevant_ratio` between 0.03 and 0.15, `free_ram_gb` ≥ 6 after the run.

- [ ] **Step 4: Commit the runbook**

```bash
git add scripts/backfill_all.sh
git -c user.name=ming.cheng -c user.email=1451264383@qq.com commit -m "docs: ordered memory-guarded backfill runbook

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

## Spec coverage

| Spec section | Tasks |
|---|---|
| §4 architecture, modules, CLI | 1, 2, 6, 17, 18 |
| §5 data model, tables, invariants | 2 (`published_at`/`retrieved_at` on every table; `extractor_version`/`prompt_version` on `coarse` and `events_extracted` in 14, 15) |
| §6.1 A-layer datasets | 5 (gdelt1, icews, gta, ucdp, gsdb, wide_to_long for vdem/dpi/reign/epu), 7 (acled), 8 (gdelt2) |
| §6.2 B-layer panel | 7 (guardian, nyt), 9 (peoples-daily, el-pais, zeit, japan-times), 10 (ccnews-panel for 2016+) |
| §6.3 C-layer official texts | 9 (registry entries for 11 agencies, selector-driven) |
| §6.4 D-layer series | 5 (pink-sheet), 7 (fred, eia, comtrade), 9 (scfi) |
| §6.5 known constraints | 7 (NYT per-day windows, rate 0.15/s), 4 (daily quota), 8 (BigQuery dry run) |
| §7.1 five-step pipeline | 11, 12, 13, 14, 15 |
| §7.2 event schema | 2 (`events_extracted` table), 15 (`SCHEMA`, `parse_result`) |
| §7.3 taxonomy | 12 (`taxonomy.yaml`, `map_coded`) |
| §7.4 languages | 15 (worker model reads source language; lexicon multilingual in 12) |
| §7.5 evaluation | 19 |
| §7.6 cost | 15 (GLM Coding Plan quota via the `claude` CLI, ~1k tokens per item, no API bill; quota stops are resumable) |
| §8 update & cron | 17 |
| §8.4 features | 16 |
| §9 validation | 18 |
| §10 phasing | 21 (runbook order: features v0 available after step 3) |
| §11 risks | 8 (BigQuery sampling), 10 (WARC streaming memory), 13/14 (VRAM guard), 20 (selector verification) |
| §12 acceptance | 18 (`checks.ok`), 21 Step 3 |

