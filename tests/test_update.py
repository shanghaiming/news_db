from news_db import registry, resource
from news_db.ingest import base
from news_db.store import io
from news_db.update import runner


def test_route_rows_passes_flush_sentinel():
    """ccnews yields io.FLUSH between batches; route_rows must not treat it as a row (real night-long failure)."""
    src = registry.Source(id="t", layer="A", transport="site_archive", cadence="weekly", start_date="2020-01-01",
                          target="raw", kind="news", params={})
    out = list(base.route_rows(src, iter([{"url": "http://a", "published_at": "2020-01-02"}, io.FLUSH])))
    assert out[1] is io.FLUSH and out[0]["source_id"] == "t"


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
