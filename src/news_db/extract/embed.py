import hashlib
from pathlib import Path
import numpy as np
from news_db import config, resource
from news_db.extract import taxonomy
from news_db.store import io

PROTOTYPE_TEXTS = None
THRESHOLD = 0.5
MAX_CHARS = 1500


def _default_encode_fn():
    resource.hf_env()
    from sentence_transformers import SentenceTransformer
    import torch
    # fp16: 45.6 art/s vs 12.1 in fp32 on the RTX 3050, and half the VRAM (1.5 vs 3.0 GB peak) — measured 2026-12-12
    model = SentenceTransformer(config.EMBED_MODEL, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 512

    def encode(texts):
        return model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=False).astype("float32")
    return encode


def _encode_fn():
    return _default_encode_fn()


def _cache_key(prototypes: dict) -> str:
    return hashlib.sha1(repr(sorted((k, tuple(v)) for k, v in prototypes.items())).encode()).hexdigest()[:12]


def prototype_matrix(prototypes: dict[str, list[str]], cache_path: Path, encode) -> tuple[list[str], np.ndarray]:
    """Mean L2-normalised vector per sub-topic; cached under a key derived from the prototype texts."""
    cache_path = cache_path.with_name(f"{cache_path.stem}_{_cache_key(prototypes)}.npy")
    names = sorted(prototypes)
    if cache_path.exists():
        return names, np.load(cache_path)
    vecs = encode([s for n in names for s in prototypes[n]])
    rows, at = [], 0
    for n in names:
        rows.append(vecs[at:at + len(prototypes[n])].mean(axis=0))
        at += len(prototypes[n])
    mat = np.stack(rows)
    mat = (mat.T / np.linalg.norm(mat, axis=1)).T
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, mat.astype("float32"))
    return names, mat.astype("float32")


def score_chunk(texts, names, protos, encode) -> list[tuple[float, str]]:
    sims = encode(texts) @ protos.T
    idx = sims.argmax(axis=1)
    return [(float(sims[i, idx[i]]), names[idx[i]]) for i in range(len(texts))]


def _pending_sql() -> str:
    latest = io.latest("article_scores", "article_id")
    return f"""SELECT a.article_id, a.title, a.lead, a.body, s.rule_score, s.rule_hits
               FROM ({latest}) s JOIN articles a USING (article_id) WHERE s.stage = 'rules' ORDER BY a.article_id"""


def run(chunk: int = 2000) -> int:
    resource.check(need_ram_gb=2.0, need_vram_gb=2.5)
    protos = PROTOTYPE_TEXTS or taxonomy.load()["prototypes"]
    encode = _encode_fn()
    names, mat = prototype_matrix(protos, config.CACHE / "prototypes.npy", encode)
    n = 0
    con = resource.duck_connect()
    try:
        cur = con.execute(_pending_sql())
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                return n
            rows = [dict(zip(cols, r)) for r in rows]
            texts = [" ".join(x for x in (r["title"], r["lead"], (r["body"] or "")[:MAX_CHARS]) if x) for r in rows]
            scored = score_chunk(texts, names, mat, encode)
            now = io.now_utc()
            out = []
            for r, (sim, sub) in zip(rows, scored):
                rel = max(float(r["rule_score"] or 0.0), sim)
                out.append({"article_id": r["article_id"], "rule_score": r["rule_score"], "rule_hits": r["rule_hits"],
                            "sub_topic_emb": sub, "max_sim": sim, "relevant_score": rel,
                            "stage": "embedded" if rel >= THRESHOLD else "filtered", "updated_at": now})
            n += io.write_table("article_scores", out)
    finally:
        con.close()
