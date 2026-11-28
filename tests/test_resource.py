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
