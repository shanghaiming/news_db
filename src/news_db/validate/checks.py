import datetime as dt
import json
import logging
from pathlib import Path
from news_db import registry, resource
from news_db.ingest import site_archive as sa
from news_db.ingest.http import PoliteClient
from news_db.store import io

log = logging.getLogger("news_db.validate")
FIXTURES = Path(__file__).parent / "fixtures"
KNOWN_EVENTS = [
    {"name": "Lehman collapse", "date": "2008-09-15", "where": "sector = 'macro' AND sub_topic IN ('credit', 'gdp', 'stimulus')", "min": 2},
    {"name": "Tohoku earthquake", "date": "2011-03-11", "where": "actor_country = 'JPN'", "min": 20},
    {"name": "OPEC holds output", "date": "2014-11-27", "where": "sector = 'energy' AND sub_topic = 'opec_quota'", "min": 2},
    {"name": "CNY devaluation", "date": "2015-08-11", "where": "sector = 'fx'", "min": 2},
    {"name": "US tariffs", "date": "2018-03-22", "where": "sector = 'trade_policy' AND sub_topic = 'tariffs' AND (actor_country = 'USA' OR target_country = 'CHN')", "min": 3},
    {"name": "COVID outbreak", "date": "2020-01-20", "where": "actor_country = 'CHN' AND sector IN ('geopolitics', 'energy')", "min": 10},
    {"name": "Suez blockage", "date": "2021-03-23", "where": "sub_topic = 'canal_blockage'", "min": 2},
    {"name": "Russia invades Ukraine", "date": "2022-02-24", "where": "sector = 'geopolitics' AND sub_topic = 'conflict' AND (actor_country = 'RUS' OR target_country = 'RUS' OR target_country = 'UKR')", "min": 3},
]


def check_known_events(window_days: int = 7) -> list[dict]:
    con = resource.duck_connect()
    out = []
    try:
        for ev in KNOWN_EVENTS:
            n = con.execute(f"SELECT count(*) FROM events_all WHERE {ev['where']} AND d BETWEEN DATE '{ev['date']}' - INTERVAL {window_days} DAY AND DATE '{ev['date']}' + INTERVAL {window_days} DAY").fetchone()[0]
            out.append({**ev, "found": int(n), "ok": int(n) >= ev["min"]})
    finally:
        con.close()
    return out


def check_continuity(min_prev: int = 100, drop: float = 0.5) -> list[dict]:
    con = resource.duck_connect()
    try:
        cur = con.execute("""
            WITH m AS (SELECT source_id, CAST(date_trunc('month', published_at) AS DATE) AS mo, COUNT(*) AS n FROM articles GROUP BY 1, 2),
                 l AS (SELECT *, lag(n) OVER (PARTITION BY source_id ORDER BY mo) AS prev FROM m)
            SELECT source_id, mo, n, prev FROM l WHERE prev >= ? AND n < prev * ? ORDER BY 1, 2""", [min_prev, drop])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        con.close()


def check_pit(sample: int = 50) -> dict:
    con = resource.duck_connect()
    try:
        total = con.execute("SELECT count(*) FROM articles").fetchone()[0]
        n = min(sample, total)
        bad = con.execute(f"SELECT count(*) FROM (SELECT * FROM articles USING SAMPLE reservoir({n} ROWS)) WHERE published_at > retrieved_at").fetchone()[0]
        return {"checked": n, "violations": int(bad)}
    finally:
        con.close()


def check_fixtures() -> list[dict]:
    out = []
    for d in sorted(FIXTURES.iterdir()) if FIXTURES.exists() else []:
        if not (d / "items.json").exists():
            continue
        meta = json.loads((d / "items.json").read_text(encoding="utf-8"))
        items = sa.extract_items((d / "list.html").read_text(encoding="utf-8"), meta.get("base_url", "https://fixture/"), meta["params"])
        title, body = sa.extract_body((d / "detail.html").read_text(encoding="utf-8"), items[0]["url"] if items else "", meta["params"])
        out.append({"source_id": d.name, "ok": len(items) == len(meta["items"]) and len(body) > 50, "items": len(items), "body_len": len(body)})
    return out


def report() -> dict:
    con = resource.duck_connect()
    try:
        def q(sql):
            return con.execute(sql).fetchone()[0]

        raw_n, art_n = q("SELECT count(*) FROM raw"), q("SELECT count(*) FROM articles")
        return {"raw": raw_n, "articles": art_n, "dedupe_ratio": round(1 - art_n / raw_n, 3) if raw_n else None,
                "official_docs": q("SELECT count(*) FROM official_docs"), "events_coded": q("SELECT count(*) FROM events_coded"),
                "events_extracted": q("SELECT count(*) FROM events_extracted"), "series_rows": q("SELECT count(*) FROM series"),
                "relevant_ratio": q("SELECT COALESCE(AVG(CASE WHEN relevant_score >= 0.5 THEN 1 ELSE 0 END), 0) FROM articles_v"),
                "langs": dict(con.execute("SELECT lang, count(*) FROM articles GROUP BY 1 ORDER BY 2 DESC LIMIT 10").fetchall()),
                "batches": q("SELECT count(*) FROM batches"), "fine_pending": q("SELECT count(*) FROM fine_runs WHERE status = 'pending'"),
                "fine_errored": q("SELECT count(*) FROM fine_runs WHERE status = 'errored'"),
                "fine_prompt_tokens": q("SELECT COALESCE(SUM(prompt_tokens), 0) FROM batches"), "fine_completion_tokens": q("SELECT COALESCE(SUM(completion_tokens), 0) FROM batches"),
                "failed_runs": q("SELECT count(*) FROM ingest_runs WHERE status = 'failed'"),
                "free_ram_gb": round(resource.free_ram_gb(), 1), "free_vram_gb": round(resource.free_vram_gb(), 1)}
    finally:
        con.close()


def run_all() -> dict:
    return {"known_events": check_known_events(), "continuity": check_continuity(), "pit": check_pit(),
            "fixtures": check_fixtures(), "report": report()}


def ok(result: dict) -> bool:
    return all(e["ok"] for e in result["known_events"]) and result["pit"]["violations"] == 0 and all(f["ok"] for f in result["fixtures"])


def save_fixture(source_id: str, client=None) -> dict:
    src = registry.load_registry()[source_id]
    c = client or PoliteClient(rate=1.0)
    p = src.params
    if any("{date" in u for u in p["list_urls"]):
        url = p["list_urls"][0].format(date=dt.date.fromisoformat(src.start_date))
    else:
        url = p["list_urls"][0]
    r = c.get(url)
    r.raise_for_status()
    items = sa.extract_items(r.text, url, p)
    body = ""
    det_text = ""
    if items:
        det = c.get(items[0]["url"])
        det_text = det.text
        _, body = sa.extract_body(det_text, items[0]["url"], p)
    d = FIXTURES / source_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "list.html").write_text(r.text, encoding="utf-8")
    (d / "detail.html").write_text(det_text, encoding="utf-8")
    (d / "items.json").write_text(json.dumps({"base_url": url, "params": p, "items": items[:50]}, ensure_ascii=False), encoding="utf-8")
    return {"source_id": source_id, "items": len(items), "first": items[0] if items else None, "body_len": len(body)}
