from news_db.extract import taxonomy
from news_db.ingest import loaders
from news_db.store import io

PAGE = 50_000


def build_sql(countries: list[str], start: str, end: str) -> str:
    sd, ed = start.replace("-", ""), end.replace("-", "")
    return f"""
SELECT PARSE_DATE('%Y%m%d', CAST(SQLDATE AS STRING)) AS event_date,
       Actor1CountryCode AS actor_country, Actor2CountryCode AS action_country, EventCode AS event_code,
       AVG(GoldsteinScale) AS goldstein, AVG(AvgTone) AS tone, SUM(NumMentions) AS mentions, COUNT(*) AS n
FROM `gdelt-bq.gdeltv2.events_partitioned`
WHERE _PARTITIONTIME >= DATE '{start}' AND _PARTITIONTIME <= DATE '{end}'
  AND SQLDATE BETWEEN {sd} AND {ed}
  AND (Actor1CountryCode IN UNNEST(@countries) OR Actor2CountryCode IN UNNEST(@countries))
GROUP BY 1,2,3,4
""".strip()


def rows_to_coded(rows):
    for r in rows:
        sector, sub = taxonomy.map_coded("gdelt2", r["event_code"], None)
        yield loaders._coded(
            source_event_id="gdelt2:" + io.hid("gdelt2", r["event_date"], r["actor_country"], r["action_country"], r["event_code"]),
            scheme="gdelt2", event_date=r["event_date"].isoformat(), actor_country=loaders.cameo(r["actor_country"] or ""),
            action_country=loaders.cameo(r["action_country"] or ""), event_code=r["event_code"], event_label=None,
            sector=sector, sub_topic=sub, goldstein=float(r["goldstein"] or 0), tone=float(r["tone"] or 0), mentions=int(r["mentions"] or 0),
            magnitude_value=int(r["n"]), magnitude_unit="events", raw=None)


def fetch(source, since, until, client=None):
    if client is None:
        from google.cloud.bigquery import Client
        client = Client()
    sql = build_sql(source.params["countries"], since.isoformat(), until.isoformat())
    job = client.query(sql, job_config=_config(source.params["countries"]))
    rows = job.result(page_size=PAGE)   # server pages of PAGE rows; never materialised in full
    yield from rows_to_coded(rows)


def _config(countries):
    try:
        from google.cloud.bigquery import ArrayQueryParameter, QueryJobConfig
    except ImportError:   # library not installed (tests inject a fake client)
        return None
    return QueryJobConfig(query_parameters=[ArrayQueryParameter("countries", "STRING", countries)])
