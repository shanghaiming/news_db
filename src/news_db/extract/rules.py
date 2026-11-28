import re
from pathlib import Path
import yaml
from news_db import resource
from news_db.store import io

LEXICON_PATH = Path(__file__).parent / "lexicon.yaml"
THRESHOLD_HITS = 3.0   # this many lexicon hits saturate the score


def _term(t: str) -> str:
    t = t.strip()
    ascii_word = bool(re.match(r"[A-Za-z0-9]", t)) and bool(re.search(r"[A-Za-z]", t))
    if t.endswith("*"):
        body = re.escape(t[:-1]) + r"\w*"
    else:
        body = re.escape(t)
    return rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])" if ascii_word and not t.endswith("*") else (
        rf"(?<![A-Za-z0-9]){body}" if ascii_word else body)


def compile_lexicon(path: Path | None = None) -> dict[str, re.Pattern]:
    raw = yaml.safe_load((path or LEXICON_PATH).read_text(encoding="utf-8"))
    return {st: re.compile("|".join(_term(t) for t in sorted(terms, key=len, reverse=True)), re.IGNORECASE) for st, terms in raw.items()}


def score(text: str, lexicon: dict[str, re.Pattern] | None = None) -> tuple[float, dict]:
    lex = lexicon or compile_lexicon()
    hits = {st: len(p.findall(text or "")) for st, p in lex.items()}
    hits = {k: v for k, v in hits.items() if v}
    return min(1.0, sum(hits.values()) / THRESHOLD_HITS), hits


def _pending_sql() -> str:
    latest = io.latest("article_scores", "article_id")
    return (f"SELECT a.article_id, any_value(a.title) AS title, any_value(a.lead) AS lead, any_value(a.body) AS body "
            f"FROM articles a LEFT JOIN {latest} s ON s.article_id = a.article_id "
            f"WHERE s.article_id IS NULL GROUP BY a.article_id ORDER BY a.article_id")


def run(chunk: int = 5000) -> int:
    lex = compile_lexicon()
    n = 0
    con = resource.duck_connect()
    try:
        cur = con.execute(_pending_sql())
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                return n
            out = []
            for r in rows:
                r = dict(zip(cols, r))
                s, hits = score(" ".join(x for x in (r["title"], r["lead"], (r["body"] or "")[:2000]) if x), lex)
                out.append({"article_id": r["article_id"], "rule_score": s, "rule_hits": hits, "sub_topic_emb": None,
                            "max_sim": None, "relevant_score": s, "stage": "rules", "updated_at": io.now_utc()})
            n += io.write_table("article_scores", out)
    finally:
        con.close()
