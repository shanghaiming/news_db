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
