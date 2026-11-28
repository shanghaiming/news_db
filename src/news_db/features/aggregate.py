import datetime as dt
from news_db import config, resource
from news_db.store import io


def period_end(freq: str, col: str) -> str:
    return f"CAST(date_trunc('week', {col}) + INTERVAL 6 DAY AS DATE)" if freq == "weekly" else f"CAST(last_day({col}) AS DATE)"


EVENTS_SQL = """
WITH ev AS (SELECT {period} AS period_end, * FROM events_all WHERE d IS NOT NULL AND d >= $since AND d <= $until),
arts AS (SELECT {period_a} AS period_end, COUNT(*) AS n_articles_relevant FROM articles_v
         WHERE relevant_score >= 0.5 AND published_at >= $since AND published_at <= $until GROUP BY 1)
SELECT e.period_end, '{freq}' AS freq, e.sector, e.sub_topic, e.actor_country,
       COUNT(*) FILTER (WHERE origin = 'extracted') AS n_extracted,
       COUNT(*) FILTER (WHERE origin = 'coded') AS n_coded,
       COUNT(*) FILTER (WHERE direction = 'bullish') AS n_bullish,
       COUNT(*) FILTER (WHERE direction = 'bearish') AS n_bearish,
       COUNT(*) FILTER (WHERE direction = 'tightening') AS n_tightening,
       COUNT(*) FILTER (WHERE direction = 'easing') AS n_easing,
       COUNT(*) FILTER (WHERE direction = 'restrictive') AS n_restrictive,
       COUNT(*) FILTER (WHERE direction = 'expansive') AS n_expansive,
       COUNT(*) FILTER (WHERE policy_stance = 'hawkish') AS n_stance_hawkish,
       COUNT(*) FILTER (WHERE policy_stance = 'dovish') AS n_stance_dovish,
       COUNT(*) FILTER (WHERE policy_stance = 'easing') AS n_stance_easing,
       COUNT(*) FILTER (WHERE policy_stance = 'tightening') AS n_stance_tightening,
       COUNT(*) FILTER (WHERE policy_stance = 'restrictive') AS n_stance_restrictive,
       COUNT(*) FILTER (WHERE policy_stance = 'expansive') AS n_stance_expansive,
       AVG(tone) AS avg_tone, COALESCE(a.n_articles_relevant, 0) AS n_articles_relevant
FROM ev e LEFT JOIN arts a ON a.period_end = e.period_end
GROUP BY 1, 2, 3, 4, 5, a.n_articles_relevant
ORDER BY 1, 3, 4, 5"""
SERIES_SQL = """
SELECT {period} AS period_end, series_id, arg_max(value, obs_date) AS value, COUNT(*) AS n_obs
FROM series WHERE obs_date >= $since AND obs_date <= $until AND freq IN ({freqs})
GROUP BY 1, 2 ORDER BY 1, 2"""
SERIES_FREQS = {"weekly": "'daily', 'weekly'", "monthly": "'daily', 'weekly', 'monthly'"}


def _bounds(since, until):
    s = io.to_utc(since) or io.to_utc("1996-01-01")
    u = io.to_utc(until) or io.now_utc()
    return s.replace(tzinfo=dt.timezone.utc), u.replace(tzinfo=dt.timezone.utc)


def _copy(con, sql: str, params: dict, path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY ({sql}) TO '{path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)", params)
    return con.execute(f"SELECT count(*) FROM read_parquet('{path.as_posix()}')").fetchone()[0]


def build(freq: str, since: str | None = None, until: str | None = None) -> dict:
    con = resource.duck_connect()
    try:
        s, u = _bounds(since, until)
        params = {"since": s, "until": u}
        n_events = _copy(con, EVENTS_SQL.format(period=period_end(freq, "d"), period_a=period_end(freq, "published_at"), freq=freq),
                         params, config.FEATURES / f"features_{freq}.parquet")
        n_series = _copy(con, SERIES_SQL.format(period=period_end(freq, "obs_date"), freqs=SERIES_FREQS[freq]),
                         params, config.FEATURES / f"series_{freq}.parquet")
        return {"events": n_events, "series": n_series}
    finally:
        con.close()


def build_release_calendar() -> int:
    con = resource.duck_connect()
    try:
        cur = con.execute("""SELECT release_series_id, agency, country, published_at AS scheduled_date, published_at AS actual_date, title AS name
                             FROM official_docs WHERE scheduled AND release_series_id IS NOT NULL""")
        rows = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
    finally:
        con.close()
    return io.write_table("release_calendar", rows)
