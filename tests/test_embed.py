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
