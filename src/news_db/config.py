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
# CloudFront direct beats the local proxy UNLESS the IP is rate-limited (503): NEWS_DB_DIRECT_HOSTS=""
# routes those hosts through the proxy instead
DIRECT_HOSTS = frozenset(h for h in os.environ.get("NEWS_DB_DIRECT_HOSTS", "data.commoncrawl.org").split(",") if h)
# the HF xet CDN (cas-bridge.xethub.hf.co, US) trickles at ~0.2 MB/s direct from China at peak hours but does
# ~7 MB/s through the local Clash exit; set NEWS_DB_HF_PROXY= to force direct
HF_PROXY = os.environ.get("NEWS_DB_HF_PROXY", "http://127.0.0.1:7897") or None
EMBED_MODEL = "BAAI/bge-m3"
COARSE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# the 6 GB card cannot classify every relevant article (≈1M): coarse (and therefore fine) only runs on the
# top-N most relevant articles of each ISO week (user decision 2026-12-12)
COARSE_TOP_PER_WEEK = int(os.environ.get("NEWS_DB_COARSE_TOP_PER_WEEK", "300"))
FINE_MODEL = os.environ.get("NEWS_DB_FINE_MODEL", "glm-5.3-flash")
FINE_GROUP = int(os.environ.get("NEWS_DB_FINE_GROUP", "25"))
FINE_WORKERS = int(os.environ.get("NEWS_DB_FINE_WORKERS", "1"))   # 2 parallel workers tripped the plan's concurrency limit (2026-12-12)
FINE_PACE = float(os.environ.get("NEWS_DB_FINE_PACE", "20"))        # seconds between group starts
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
