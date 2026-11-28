import os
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


def duck_connect(retries: int = 8) -> duckdb.DuckDBPyConnection:
    """Connect with retry: parallel month workers hold the file lock in short bursts."""
    import time
    config.DUCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            con = duckdb.connect(str(config.DUCK_FILE))
            break
        except duckdb.IOException:
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt + 1, 15))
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


def hf_env() -> None:
    """Prepare the environment for Hugging Face downloads: this machine's socks:// ALL_PROXY is
    invalid for httpx (used inside huggingface_hub) and hf-mirror.com is reachable directly."""
    for k in ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        os.environ.pop(k, None)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
