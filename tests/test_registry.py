from news_db import registry

REQUIRED = {"gdelt1-events", "gdelt2-agg", "icews", "gta", "guardian", "nyt", "peoples-daily", "ccnews-panel",
            "cn-pboc", "cn-nbs", "us-fed", "jp-boj", "eu-ecb", "pink-sheet", "fred-fx"}


def test_registry_loads_and_is_consistent():
    reg = registry.load_registry()
    assert REQUIRED <= set(reg)
    for s in reg.values():
        assert s.transport in {"bulk_file", "api", "site_archive", "ccnews", "bigquery", "hf_shards"}, s.id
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
