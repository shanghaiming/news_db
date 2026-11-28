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
