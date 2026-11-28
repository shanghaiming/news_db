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
