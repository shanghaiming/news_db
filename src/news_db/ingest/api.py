import datetime as dt
import os
import re
from news_db import config
from news_db.ingest import loaders
from news_db.ingest.http import PoliteClient


def _key(source) -> str:
    return os.environ[source.env_key]


def _series(sid, freq, obs_date, value, source, unit=None):
    return {"series_id": sid, "freq": freq, "obs_date": obs_date, "value": value, "release_date": None,
            "vintage": "v1", "unit": unit, "source_id": source.id}


def _period(p: str) -> str:
    """ISO-ish observation date: '2024-01' (EIA monthly) and '2024' (Comtrade yearly) become the first day of the period."""
    return p + "-01" if re.fullmatch(r"\d{4}-\d{2}", p) else (p + "-01-01" if re.fullmatch(r"\d{4}", p) else p)


def _days(since, until):
    d = since
    while d <= until:
        yield d
        d += dt.timedelta(days=1)


def guardian(source, since, until, client=None):
    c = client or PoliteClient(rate=source.rate or config.RATE_LIMIT, daily_quota=source.daily_quota)
    try:
        d = since
        while d <= until:
            to = min(d + dt.timedelta(days=30), until)
            page = 1
            while True:
                r = c.get("https://content.guardianapis.com/search", params={
                    "api-key": _key(source), "from-date": d.isoformat(), "to-date": to.isoformat(),
                    "page-size": 200, "page": page, "show-fields": "bodyText,headline,trailText,lang",
                    "tag": source.params["tag"]})
                r.raise_for_status()
                resp = r.json()["response"]
                for it in resp.get("results", []):
                    f = it.get("fields") or {}
                    yield {"url": it["webUrl"], "title": f.get("headline") or it.get("webTitle") or "",
                           "text": f.get("bodyText") or f.get("trailText") or "", "published_at": it["webPublicationDate"],
                           "extra": {"lead": f.get("trailText"), "keywords": [t["id"] for t in it.get("tags", [])]}}
                if page >= int(resp.get("pages", 1)):
                    break
                page += 1
            d = to + dt.timedelta(days=1)
    finally:
        if client is None:
            c.close()


def nyt(source, since, until, client=None):
    c = client or PoliteClient(rate=source.rate or 0.15)
    try:
        for d in _days(since, until):
            for page in range(10):
                r = c.get("https://api.nytimes.com/svc/search/v2/articlesearch.json", params={
                    "api-key": _key(source), "begin_date": d.strftime("%Y%m%d"), "end_date": d.strftime("%Y%m%d"),
                    "fq": source.params["fq"], "page": page})
                r.raise_for_status()
                docs = r.json()["response"]["docs"]
                if not docs:
                    break
                for it in docs:
                    h = it.get("headline") or {}
                    yield {"url": it["web_url"], "title": h.get("main") or h.get("print_headline") or "",
                           "text": it.get("lead_paragraph") or it.get("abstract") or it.get("snippet") or "",
                           "published_at": it["pub_date"],
                           "extra": {"lead": it.get("abstract"), "keywords": [k["value"] for k in it.get("keywords", [])],
                                     "section": it.get("section_name"), "doc_type": it.get("type_of_material")}}
    finally:
        if client is None:
            c.close()


def fred(source, since, until, client=None):
    c = client or PoliteClient()
    try:
        for sid in source.params["series"]:
            r = c.get("https://api.stlouisfed.org/fred/series/observations", params={
                "series_id": sid, "api_key": _key(source), "file_type": "json",
                "observation_start": since.isoformat(), "observation_end": until.isoformat()})
            r.raise_for_status()
            for o in r.json()["observations"]:
                try:
                    v = float(o["value"])
                except ValueError:
                    continue
                yield _series(f"fred.{sid}", source.params["freq"], o["date"], v, source)
    finally:
        if client is None:
            c.close()


def eia(source, since, until, client=None):
    c = client or PoliteClient()
    try:
        for route in source.params["routes"]:
            freq = route.get("freq", source.params["freq"])
            fmt = "%Y-%m-%d" if freq == "weekly" else "%Y-%m"
            params = [("api_key", _key(source)), ("frequency", freq), ("data[0]", "value"),
                      ("start", since.strftime(fmt)), ("end", until.strftime(fmt))]
            params += [("facets[series][]", s) for s in route["series"]]   # v2 wants one facet param per value
            r = c.get(f"https://api.eia.gov/v2/{route['path']}/data", params=params)
            r.raise_for_status()
            for d in r.json()["response"]["data"]:
                if d.get("value") is None:
                    continue
                yield _series(f"eia.{re.sub(r'[^A-Za-z0-9]+', '_', route['path'])}.{d['series']}", freq,
                              _period(str(d["period"])), float(d["value"]), source, d.get("units"))
    finally:
        if client is None:
            c.close()


def comtrade(source, since, until, client=None):
    c = client or PoliteClient(rate=0.5)
    try:
        p = source.params
        for rep in p["reporters"]:
            for partner in p["partners"]:
                for year in range(since.year, until.year + 1):
                    r = c.get("https://comtradeapi.un.org/public/v1/preview/C/A/HS", params={
                        "reporterCode": rep, "period": year, "partnerCode": partner, "flowCode": "X,M"})
                    if r.status_code == 204:
                        continue
                    r.raise_for_status()
                    for d in r.json().get("data", []):
                        if d.get("primaryValue") is None:
                            continue
                        yield _series(f"comtrade.{rep}.{d['flowCode']}.{d['partnerCode']}", "yearly", f"{year}-01-01",
                                      float(d["primaryValue"]), source, "USD")
    finally:
        if client is None:
            c.close()


def acled(source, since, until, client=None):
    c = client or PoliteClient(rate=1.0)
    try:
        for year in range(since.year, until.year + 1):
            r = c.get("https://api.acleddata.com/acled/read", params={
                "key": _key(source), "email": os.environ["ACLED_EMAIL"], "year": year, "terms": "accept", "limit": 1000000})
            r.raise_for_status()
            for e in r.json().get("data", []):
                yield loaders._coded(source_event_id=f"acled:{e.get('event_id_cnty')}", scheme="acled", event_date=e.get("event_date"),
                                     actor_country=e.get("iso3") or loaders.name_iso(e.get("country", "")), action_country=None,
                                     event_code=e.get("event_type"), event_label=e.get("sub_event_type"), sector="geopolitics",
                                     sub_topic="conflict", magnitude_value=loaders._f(e.get("fatalities")), magnitude_unit="deaths",
                                     raw={"actors": [e.get("actor1"), e.get("actor2")], "location": e.get("location")})
    finally:
        if client is None:
            c.close()


FETCHERS = {"guardian": guardian, "nyt": nyt, "fred": fred, "eia": eia, "comtrade": comtrade, "acled": acled}


def fetch(source, since, until):
    return FETCHERS[source.api](source, since, until)
