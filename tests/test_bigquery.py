import datetime as dt
import pytest
from news_db import registry
from news_db.ingest import bigquery


def test_build_sql_prunes_partitions_and_filters_countries():
    sql = bigquery.build_sql(["CH", "US"], "2015-02-01", "2015-02-28")
    assert "gdelt-bq.gdeltv2.events_partitioned" in sql
    assert "'2015-02-01'" in sql and "'2015-02-28'" in sql and "20150201" in sql and "20150228" in sql
    assert "Actor1CountryCode IN UNNEST(@countries) OR Actor2CountryCode IN UNNEST(@countries)" in sql
    assert "GROUP BY 1,2,3,4" in sql and "SQLDATE" in sql


def test_rows_to_coded_maps_cameo_and_counts():
    class R(dict):
        pass
    rows = [R(event_date=dt.date(2015, 3, 1), actor_country="CH", action_country="US", event_code="190", goldstein=-5.0, tone=-1.2, mentions=120, n=7)]
    out = list(bigquery.rows_to_coded(rows))
    assert len(out) == 1
    r = out[0]
    assert r["scheme"] == "gdelt2" and r["actor_country"] == "CHN" and r["action_country"] == "USA"
    assert r["event_date"] == "2015-03-01" and r["mentions"] == 120 and r["magnitude_value"] == 7 and r["magnitude_unit"] == "events"
    assert r["source_event_id"].startswith("gdelt2:")
    assert r["sector"] == "geopolitics" and r["sub_topic"] == "conflict"


def test_fetch_streams_chunks(monkeypatch):
    class FakeResult:
        def __init__(self, rows): self.rows = rows
        def result(self, page_size=None): return self
        def __iter__(self): return iter(self.rows)
    class FakeClient:
        def __init__(self): self.queries = []
        def query(self, sql, job_config=None): self.queries.append(sql); return FakeResult([
            dict(event_date=dt.date(2015, 2, 1), actor_country="JA", action_country=None, event_code="40", goldstein=0.0, tone=0.5, mentions=3, n=1)])
    src = registry.Source(id="gdelt2-agg", layer="A", transport="bigquery", cadence="monthly", start_date="2015-02-01",
                          target="events_coded", loader="gdelt2", params={"countries": ["JA", "CH"]})
    rows = list(bigquery.fetch(src, dt.date(2015, 2, 1), dt.date(2015, 2, 28), client=FakeClient()))
    assert len(rows) == 1 and rows[0]["actor_country"] == "JPN"
