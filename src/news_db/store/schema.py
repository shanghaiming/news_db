from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from news_db import config
from news_db.store import io

TS = pa.timestamp("us", tz="UTC")
S = pa.string()
F32 = pa.float32()
F64 = pa.float64()
I64 = pa.int64()


def _schema(fields):
    return pa.schema([pa.field(n, t, nullable=True) for n, t in fields])


TABLES = {
    "raw": _schema([("raw_id", S), ("source_id", S), ("kind", S), ("url", S), ("title", S), ("text", S),
                    ("published_at", TS), ("retrieved_at", TS), ("extra", S)]),
    "articles": _schema([("article_id", S), ("source_id", S), ("url", S), ("title", S), ("lead", S), ("body", S),
                         ("keywords", S), ("lang", S), ("published_at", TS), ("retrieved_at", TS), ("raw_id", S)]),
    "article_scores": _schema([("article_id", S), ("rule_score", F32), ("rule_hits", S), ("sub_topic_emb", S),
                               ("max_sim", F32), ("relevant_score", F32), ("stage", S), ("updated_at", TS)]),
    "coarse": _schema([("article_id", S), ("is_event", pa.bool_()), ("sector", S), ("sub_topic", S), ("direction", S),
                       ("is_opinion", pa.bool_()), ("confidence", F32), ("needs_review", pa.bool_()),
                       ("extractor_version", S), ("prompt_version", S), ("created_at", TS)]),
    "official_docs": _schema([("doc_id", S), ("source_id", S), ("agency", S), ("country", S), ("doc_type", S),
                              ("title", S), ("body", S), ("published_at", TS), ("retrieved_at", TS), ("url", S),
                              ("scheduled", pa.bool_()), ("release_series_id", S), ("policy_stance", S), ("raw_id", S)]),
    "events_coded": _schema([("source_event_id", S), ("scheme", S), ("event_date", TS), ("actor_country", S),
                             ("action_country", S), ("event_code", S), ("event_label", S), ("sector", S),
                             ("sub_topic", S), ("goldstein", F32), ("tone", F32), ("mentions", I64), ("magnitude_value", F64),
                             ("magnitude_unit", S), ("raw", S)]),
    "events_extracted": _schema([("event_id", S), ("article_id", S), ("doc_id", S), ("published_at", TS), ("sector", S),
                                 ("sub_topic", S), ("event_type", S), ("actor_country", S), ("actor_entity", S),
                                 ("target_country", S), ("target_entity", S), ("instrument", S), ("direction", S),
                                 ("magnitude_value", F64), ("magnitude_unit", S), ("status", S), ("effective_date", TS),
                                 ("policy_stance", S), ("confidence", F32), ("extractor_version", S), ("prompt_version", S)]),
    "series": _schema([("series_id", S), ("freq", S), ("obs_date", TS), ("value", F64), ("release_date", TS),
                       ("vintage", S), ("unit", S), ("source_id", S)]),
    "release_calendar": _schema([("release_series_id", S), ("agency", S), ("country", S), ("scheduled_date", TS),
                                 ("actual_date", TS), ("name", S)]),
}
DATE_COL = {"raw": "published_at", "articles": "published_at", "article_scores": "updated_at", "coarse": "created_at",
            "official_docs": "published_at", "events_coded": "event_date", "events_extracted": "published_at",
            "series": "obs_date", "release_calendar": "scheduled_date"}
DUCK_TABLES = {
    "watermarks": "CREATE TABLE IF NOT EXISTS watermarks (source_id VARCHAR PRIMARY KEY, last_success_at TIMESTAMP, last_published_at TIMESTAMP, cursor VARCHAR)",
    "ingest_runs": "CREATE TABLE IF NOT EXISTS ingest_runs (run_id VARCHAR, source_id VARCHAR, started_at TIMESTAMP, finished_at TIMESTAMP, status VARCHAR, records INTEGER, error VARCHAR)",
    "batches": "CREATE TABLE IF NOT EXISTS batches (batch_id VARCHAR PRIMARY KEY, n_requests INTEGER, created_at TIMESTAMP, status VARCHAR, model VARCHAR, prompt_tokens INTEGER, completion_tokens INTEGER, error VARCHAR)",
    "fine_runs": "CREATE TABLE IF NOT EXISTS fine_runs (custom_id VARCHAR PRIMARY KEY, item_type VARCHAR, item_id VARCHAR, batch_id VARCHAR, status VARCHAR, attempts INTEGER DEFAULT 0)",
}


def dir_layout(data_dir) -> dict[str, Path]:
    return {name: Path(data_dir) / name for name in TABLES}


def init_store() -> None:
    config.DATA.mkdir(parents=True, exist_ok=True)
    config.RUNS.mkdir(parents=True, exist_ok=True)
    for d in config.PARQUET_DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    for name, sch in TABLES.items():
        empty = config.PARQUET_DIRS[name] / "_empty.parquet"
        if not empty.exists():
            pq.write_table(sch.empty_table(), empty)
    con = resource_duck()
    for name in TABLES:
        pattern = (config.PARQUET_DIRS[name] / "**" / "*.parquet").as_posix()
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{pattern}', union_by_name=true, hive_partitioning=false)")
    con.execute("CREATE OR REPLACE VIEW articles_v AS SELECT a.*, s.rule_score, s.rule_hits, s.sub_topic_emb, s.max_sim, s.relevant_score, s.stage FROM articles a LEFT JOIN (" + io.latest("article_scores", "article_id") + ") s USING (article_id)")
    con.execute("CREATE OR REPLACE VIEW coarse_v AS SELECT * FROM (" + io.latest("coarse", "article_id") + ")")
    con.execute("""CREATE OR REPLACE VIEW events_all AS
        SELECT source_event_id AS event_id, 'coded' AS origin, scheme, event_date AS d, actor_country, action_country AS target_country,
               event_code, event_label, sector, sub_topic, NULL AS direction, 'coded' AS event_type, tone, NULL AS policy_stance, magnitude_value, magnitude_unit
        FROM events_coded
        UNION ALL
        SELECT event_id, 'extracted', 'fine', published_at, actor_country, target_country, NULL, NULL, sector, sub_topic, direction, event_type, NULL, policy_stance, magnitude_value, magnitude_unit
        FROM events_extracted WHERE sector IS NOT NULL""")
    for ddl in DUCK_TABLES.values():
        con.execute(ddl)
    con.close()


def resource_duck():
    from news_db import resource
    return resource.duck_connect()
