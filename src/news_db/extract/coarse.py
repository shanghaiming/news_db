import json
import os
import re
from news_db import config, resource
from news_db.extract import taxonomy
from news_db.store import io

BATCH = 2   # 4 and 8 OOMed on the shared 6 GB card (desktop takes ~1.8 GB); measured peak ~3.4 GB at 2
MAX_NEW_TOKENS = 160
CONFIDENCE_MIN = 0.6
DIRECTIONS = {"bullish", "bearish", "tightening", "easing", "restrictive", "expansive", "neutral"}
_EMPTY = {"is_event": False, "sector": None, "sub_topic": None, "direction": "neutral", "is_opinion": False, "confidence": 0.0}


def prompt_for(row: dict) -> list[dict]:
    text = " ".join(x for x in (row.get("title"), row.get("lead"), (row.get("body") or "")[:800]) if x)
    system = (
        "You classify news for a commodity and macro model. Read the article and return ONLY a JSON object with keys: "
        "is_event (boolean: a concrete market-relevant event or policy action is reported, not commentary), "
        "sector (one of the sectors below or null), sub_topic (one of the sub_topics listed under that sector or null), "
        "direction (bullish|bearish|tightening|easing|restrictive|expansive|neutral, for the affected commodity, currency or economy), "
        "is_opinion (boolean), confidence (0-1).\nSectors and sub_topics: "
        + json.dumps(taxonomy.load()["sectors"], ensure_ascii=False))
    return [{"role": "system", "content": system}, {"role": "user", "content": text[:2000]}]


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    conf = d.get("confidence")
    try:
        conf = float(conf) if conf is not None else 0.0
    except (TypeError, ValueError):
        conf = 0.0
    sectors = taxonomy.load()["sectors"]
    sector = d.get("sector") if d.get("sector") in sectors else None
    sub = d.get("sub_topic")
    if sub not in sectors.get(sector, ()):
        sub = None
    return {"is_event": str(d.get("is_event", False)).lower() == "true",
            "sector": sector, "sub_topic": sub,
            "direction": d.get("direction") if d.get("direction") in DIRECTIONS else "neutral",
            "is_opinion": str(d.get("is_opinion", False)).lower() == "true", "confidence": conf}


class CoarseModel:
    def __init__(self, model_name: str = config.COARSE_MODEL):
        resource.check(need_vram_gb=3.5)
        resource.hf_env()
        import torch
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation on a shared card
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        import transformers.modeling_utils as mu
        # transformers>=4.5x "caching allocator warmup" re-reserves the whole model footprint (4.8 GiB) at load
        # time; on this shared 6 GB card that alone OOMs, so skip it (the allocator fills as params load)
        mu.caching_allocator_warmup = lambda *a, **k: None
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"   # right padding corrupts batched generation (pad tokens land before the answer)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, device_map="cuda", max_memory={"cuda": "4GiB"})
        self.model.eval()
        self.torch = torch

    def generate(self, batch_messages: list[list[dict]]) -> list[str]:
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_messages]
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def close(self):
        del self.model
        self.torch.cuda.empty_cache()


def _pending_sql() -> str:
    """Relevant articles (latest score >= 0.5) ranked inside their ISO week: only the top COARSE_TOP_PER_WEEK
    of each week are classified. The rank is computed before already-classified rows are excluded, so the
    chosen set stays stable as runs resume and new articles arrive."""
    scores = io.latest("article_scores", "article_id")
    return f"""WITH picked AS (
                 SELECT article_id FROM (
                     SELECT a.article_id,
                            row_number() OVER (PARTITION BY yearweek(a.published_at)
                                               ORDER BY s.relevant_score DESC, a.article_id) AS rk
                     FROM ({scores}) s JOIN articles a ON a.article_id = s.article_id
                     WHERE s.relevant_score >= 0.5)
                 WHERE rk <= {config.COARSE_TOP_PER_WEEK})
               SELECT a.article_id, a.title, a.lead, a.body
               FROM picked p JOIN articles a ON a.article_id = p.article_id
               LEFT JOIN coarse_v c ON c.article_id = a.article_id
               WHERE c.article_id IS NULL ORDER BY a.article_id"""


def run(chunk: int = 200, model=None) -> int:
    own = model is None
    model = model or CoarseModel()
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
            for i in range(0, len(rows), BATCH):
                batch = rows[i:i + BATCH]
                outputs = model.generate([prompt_for(r) for r in batch])
                now, out = io.now_utc(), []
                for r, text in zip(batch, outputs):
                    p = parse_json(text)
                    review = p is None or p["confidence"] < CONFIDENCE_MIN
                    p = p or _EMPTY
                    out.append({"article_id": r["article_id"], **p, "needs_review": review,
                                "extractor_version": config.EXTRACTOR_VERSION, "prompt_version": config.PROMPT_VERSION, "created_at": now})
                n += io.write_table("coarse", out)
    finally:
        con.close()
        if own:
            model.close()
