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


def test_run_only_classifies_top_n_per_week(store, monkeypatch):
    t = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)
    monkeypatch.setattr(config, "COARSE_TOP_PER_WEEK", 2)
    arts, scores = [], []
    for i, (days, sc) in enumerate([(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6), (9, 0.55)]):   # 4 in one ISO week, 1 in the next
        pub = t + dt.timedelta(days=days)
        arts.append({"article_id": f"a{i}", "source_id": "g", "url": f"u{i}", "title": f"T{i}", "lead": None, "body": "x", "keywords": None,
                     "lang": "en", "published_at": pub, "retrieved_at": t, "raw_id": f"r{i}"})
        scores.append({"article_id": f"a{i}", "rule_score": sc, "rule_hits": {}, "sub_topic_emb": None, "max_sim": sc, "relevant_score": sc,
                       "stage": "embedded", "updated_at": t})
    io.write_table("articles", arts)
    io.write_table("article_scores", scores)

    class Ok:
        def generate(self, batch):
            return ['{"is_event": false, "sector": null, "sub_topic": null, "direction": "neutral", "is_opinion": false, "confidence": 0.9}'] * len(batch)

    assert coarse.run(model=Ok()) == 3   # two best of the first week + the only one of the second
    assert {r["article_id"] for r in io.read_table("coarse")} == {"a0", "a1", "a4"}
    assert coarse.run(model=Ok()) == 0
