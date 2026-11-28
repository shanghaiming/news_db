import hashlib
import json
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException
from news_db import registry, resource
from news_db.store import io

DetectorFactory.seed = 0
STRIP_PARAMS = {"fbclid", "gclid", "ref", "ref_src", "mc_cid", "mc_eid", "xtor"}
HAMMING_TOLERANCE = 3
_LANG_ALIAS = {"zh-cn": "zh", "zh-tw": "zh"}


def canonical_url(url: str) -> str:
    parts = urlsplit((url or "").strip())
    q = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False) if not k.startswith("utm_") and k not in STRIP_PARAMS]
    host = parts.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    path = re.sub(r"/+$", "", parts.path) or "/"
    return urlunsplit((parts.scheme.lower() or "http", host, path, urlencode(q), ""))


def simhash64(text: str) -> int:
    toks = re.findall(r"\w+", (text or "").lower())
    if not toks:
        return 0
    shingles = toks if len(toks) < 3 else [" ".join(toks[i:i + 3]) for i in range(len(toks) - 2)]
    v = [0] * 64
    for s in shingles:
        h = int(hashlib.md5(s.encode("utf-8")).hexdigest()[:16], 16)
        for i in range(64):
            v[i] += 1 if (h >> i) & 1 else -1
    return sum(1 << i for i in range(64) if v[i] > 0)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def detect_lang(text: str) -> str:
    if not text or len(text) < 20:
        return ""
    try:
        code = detect(text[:1000])
    except LangDetectException:
        return ""
    return _LANG_ALIAS.get(code, code)


_LANGS: dict[str, str] | None = None


def _source_lang(source_id: str) -> str:
    """Registry language for the source (ccnews rows carry the outlet id as source_id); empty when unknown."""
    global _LANGS
    if _LANGS is None:
        _LANGS = {s.id: s.lang for s in registry.load_registry().values()}
    return _LANGS.get(source_id, "")


def _pending_sql(source_id: str | None, kind: str) -> str:
    f = f"r.source_id = '{source_id}' AND " if source_id else ""
    return f"""
        SELECT r.* FROM raw r
        LEFT JOIN (SELECT DISTINCT raw_id FROM articles UNION SELECT DISTINCT raw_id FROM official_docs) d ON r.raw_id = d.raw_id
        WHERE d.raw_id IS NULL AND r.kind = '{kind}' AND {f}TRUE
        ORDER BY r.source_id, r.published_at, r.raw_id"""


def _iter_pending(source_id, kind, chunk):
    con = resource.duck_connect()
    try:
        cur = con.execute(_pending_sql(source_id, kind))
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(chunk)
            if not rows:
                return
            yield [dict(zip(cols, r)) for r in rows]
    finally:
        con.close()


def _extra(r: dict) -> dict:
    try:
        return json.loads(r.get("extra") or "{}")
    except json.JSONDecodeError:
        return {}


def _bands(h: int) -> list[int]:
    return [(h >> (16 * i)) & 0xFFFF for i in range(4)]   # distance <= 3 forces at least one identical 16-bit band


def _article_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """Every raw row becomes an article row; repeats (same canonical URL or simhash within tolerance, same source and
    day) get the first row's article_id so `latest()` collapses them and the anti-join stays idempotent."""
    out, dups = [], 0
    urls: dict[tuple, dict[str, str]] = {}
    bands: dict[tuple, list[tuple[int, str]]] = {}
    for r in rows:
        ex = _extra(r)
        curl = canonical_url(r["url"])
        day = (r["source_id"], (r["published_at"] or io.now_utc()).date())
        text = (r.get("title") or "") + " " + (r.get("text") or "")
        h = simhash64(text)
        seen = urls.setdefault(day, {})
        aid = seen.get(curl)
        if aid is None:
            for i, b in enumerate(_bands(h)):
                for h0, a0 in bands.get(day + (i, b), []):
                    if hamming(h, h0) <= HAMMING_TOLERANCE:
                        aid = a0
                        break
                if aid:
                    break
        dups += aid is not None
        if aid is None:
            aid = io.hid(r["source_id"], curl)
            seen[curl] = aid
            for i, b in enumerate(_bands(h)):
                bands.setdefault(day + (i, b), []).append((h, aid))
        out.append({"article_id": aid, "source_id": r["source_id"], "url": curl,
                    "title": r.get("title"), "lead": ex.get("lead"), "body": r.get("text"),
                    "keywords": ex.get("keywords") or [], "lang": _source_lang(r["source_id"]) or detect_lang(text),
                    "published_at": r["published_at"], "retrieved_at": r["retrieved_at"], "raw_id": r["raw_id"]})
    return out, dups


def _official_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ex = _extra(r)
        out.append({"doc_id": io.hid(r["source_id"], canonical_url(r["url"])), "source_id": r["source_id"],
                    "agency": ex.get("agency"), "country": ex.get("country"), "doc_type": ex.get("doc_type"),
                    "title": r.get("title"), "body": r.get("text"), "published_at": r["published_at"],
                    "retrieved_at": r["retrieved_at"], "url": r["url"], "scheduled": bool(ex.get("scheduled")),
                    "release_series_id": ex.get("release_series_id"), "policy_stance": None, "raw_id": r["raw_id"]})
    return out


def run(source_id: str | None = None, chunk: int = 5000) -> dict:
    n_art = n_doc = n_dup = 0
    for rows in _iter_pending(source_id, "article", chunk):
        out, d = _article_rows(rows)
        n_art += io.write_table("articles", out) - d
        n_dup += d
    for rows in _iter_pending(source_id, "official", chunk):
        n_doc += io.write_table("official_docs", _official_rows(rows))
    return {"articles": n_art, "official_docs": n_doc, "duplicates": n_dup}
