import datetime as dt
import pyarrow.parquet as pq
from news_db import config
from news_db.store import io
from news_db.features import aggregate


def _rows():
    t1 = dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc)   # Tue
    t2 = dt.datetime(2024, 1, 7, tzinfo=dt.timezone.utc)   # Sun, same ISO week
    t3 = dt.datetime(2024, 2, 15, tzinfo=dt.timezone.utc)
    coded = [{"source_event_id": f"c{i}", "scheme": "gdelt2", "event_date": d, "actor_country": "RUS", "action_country": "UKR", "event_code": "190",
              "event_label": None, "sector": "geopolitics", "sub_topic": "conflict", "goldstein": -10.0, "tone": -3.0, "mentions": 10, "magnitude_value": None, "magnitude_unit": None, "raw": None}
             for i, d in enumerate([t1, t2, t2])]
    extracted = [{"event_id": f"e{i}", "article_id": f"a{i}", "doc_id": None, "published_at": d, "sector": "energy", "sub_topic": "opec_quota", "event_type": "decision",
                  "actor_country": "SAU", "actor_entity": "OPEC+", "target_country": None, "target_entity": None, "instrument": "crude", "direction": "bullish",
                  "magnitude_value": 1.2, "magnitude_unit": "mb/d", "status": "decided", "effective_date": None, "policy_stance": "none", "confidence": 0.9,
                  "extractor_version": "0.1.0", "prompt_version": "p1"} for i, d in enumerate([t1, t3])]
    series = [{"series_id": "fred.DEXCHUS", "freq": "daily", "obs_date": dt.datetime(2024, 1, 2, tzinfo=dt.timezone.utc), "value": 7.1, "release_date": None, "vintage": "v1", "unit": None, "source_id": "fred-fx"},
              {"series_id": "fred.DEXCHUS", "freq": "daily", "obs_date": dt.datetime(2024, 1, 5, tzinfo=dt.timezone.utc), "value": 7.2, "release_date": None, "vintage": "v1", "unit": None, "source_id": "fred-fx"}]
    return coded, extracted, series


def test_monthly_and_weekly_aggregates(store):
    coded, extracted, series = _rows()
    io.write_table("events_coded", coded); io.write_table("events_extracted", extracted); io.write_table("series", series)
    out = aggregate.build("monthly")
    assert out["events"] == 3   # jan geopolitics/conflict, jan energy/opec_quota, feb energy/opec_quota
    df = pq.read_table(config.FEATURES / "features_monthly.parquet").to_pylist()
    jan = [r for r in df if r["period_end"].year == 2024 and r["period_end"].month == 1]
    assert {(r["sector"], r["sub_topic"], r["actor_country"]) for r in jan} == {("geopolitics", "conflict", "RUS"), ("energy", "opec_quota", "SAU")}
    conf = next(r for r in jan if r["sector"] == "geopolitics")
    assert conf["n_coded"] == 3 and conf["n_extracted"] == 0 and conf["avg_tone"] == -3.0
    assert next(r for r in jan if r["sector"] == "energy")["n_bullish"] == 1
    s = pq.read_table(config.FEATURES / "series_monthly.parquet").to_pylist()
    assert [(r["series_id"], r["value"]) for r in s] == [("fred.DEXCHUS", 7.2)]
    aggregate.build("weekly")
    dfw = pq.read_table(config.FEATURES / "features_weekly.parquet").to_pylist()
    week = [r for r in dfw if r["period_end"] == dt.date(2024, 1, 7)]
    assert sum(r["n_coded"] + r["n_extracted"] for r in week) == 4   # 3 coded + 1 extracted in the week ending Sun 7 Jan
    assert all(r["period_end"].weekday() == 6 for r in dfw)


def test_release_calendar(store):
    t = dt.datetime(2024, 3, 5, tzinfo=dt.timezone.utc)
    io.write_table("official_docs", [{"doc_id": "d1", "source_id": "cn-nbs", "agency": "NBS", "country": "CHN", "doc_type": "release", "title": "CPI", "body": "x", "published_at": t, "retrieved_at": t, "url": "u", "scheduled": True, "release_series_id": "cn_cpi", "policy_stance": None, "raw_id": "r"},
                                     {"doc_id": "d2", "source_id": "cn-nbs", "agency": "NBS", "country": "CHN", "doc_type": "release", "title": "speech", "body": "x", "published_at": t, "retrieved_at": t, "url": "u", "scheduled": False, "release_series_id": None, "policy_stance": None, "raw_id": "r"}])
    assert aggregate.build_release_calendar() == 1
    rows = io.read_table("release_calendar")
    assert rows[0]["release_series_id"] == "cn_cpi" and rows[0]["actual_date"] == t
