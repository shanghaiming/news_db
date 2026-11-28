import csv
import io
import re
import zipfile
from pathlib import Path
import openpyxl
from news_db.extract import taxonomy
from news_db.ingest.http import PoliteClient  # noqa: F401  (kept for monkeypatch in tests)

CAMEO = {"US": "USA", "CH": "CHN", "JA": "JPN", "GM": "DEU", "UK": "GBR", "FR": "FRA", "IT": "ITA", "SP": "ESP",
         "NE": "NLD", "BE": "BEL", "PO": "POL", "AU": "AUT", "SZ": "CHE", "SW": "SWE", "NO": "NOR", "FI": "FIN",
         "DK": "DNK", "IE": "IRL", "EU": "EUU", "RS": "RUS"}
NAMES = {"China": "CHN", "United States": "USA", "USA": "USA", "US": "USA", "Japan": "JPN", "Germany": "DEU",
         "France": "FRA", "United Kingdom": "GBR", "UK": "GBR", "Italy": "ITA", "Spain": "ESP", "Netherlands": "NLD",
         "Belgium": "BEL", "Poland": "POL", "Austria": "AUT", "Switzerland": "CHE", "Sweden": "SWE", "Norway": "NOR",
         "Finland": "FIN", "Denmark": "DNK", "Ireland": "IRL", "Russia": "RUS", "European Union": "EUU"}


def cameo(code: str) -> str:
    return CAMEO.get(code, code)


def name_iso(name: str) -> str:
    return NAMES.get(name, name)


def _date(s: str) -> str:
    return s[:4] + "-" + s[4:6] + "-" + s[6:8]


def _open_text(path: Path, inner: str | None = None):
    if path.suffix == ".zip":
        z = zipfile.ZipFile(path)
        name = inner or z.namelist()[0]
        return io.TextIOWrapper(z.open(name), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _f(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _coded(**kw) -> dict:
    base = {"source_event_id": None, "scheme": None, "event_date": None, "actor_country": None, "action_country": None,
            "event_code": None, "event_label": None, "sector": None, "sub_topic": None, "goldstein": None, "tone": None,
            "mentions": None, "magnitude_value": None, "magnitude_unit": None, "raw": None}
    base.update(kw)
    return base


def gdelt1(path: Path, source):
    countries = set(source.params["countries"])
    with _open_text(path) as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 57:   # yearly/monthly archives carry 57 columns; the 15-min files add SOURCEURL as 58
                continue
            a, b = cameo(row[7]), cameo(row[17])
            if a not in countries and b not in countries:
                continue
            sector, sub = taxonomy.map_coded("gdelt1", row[26], None)
            yield _coded(source_event_id=f"gdelt1:{row[0]}", scheme="gdelt1", event_date=_date(row[1]), actor_country=a,
                         action_country=b, event_code=row[26], event_label=None, sector=sector, sub_topic=sub, goldstein=_f(row[28]),
                         mentions=int(_f(row[29], 0)), tone=_f(row[32]), raw={"url": row[57] if len(row) > 57 else None})


def icews(path: Path, source):
    countries = set(source.params["countries"])
    with _open_text(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            a, b = name_iso(row.get("Actor Country", "")), name_iso(row.get("Target Country", ""))
            if a not in countries and b not in countries:
                continue
            sector, sub = taxonomy.map_coded("icews", None, row.get("Event Type"))
            yield _coded(source_event_id=f"icews:{row['Event ID']}", scheme="icews", event_date=row["Event Date"],
                         actor_country=a, action_country=b, event_code=row.get("Event Type"), event_label=row.get("Event Text"),
                         sector=sector, sub_topic=sub, goldstein=_f(row.get("Intensity")), raw={"source": row.get("Story Source")})


def gta(path: Path, source):
    cols = source.params["columns"]
    with _open_text(path) as f:
        for row in csv.DictReader(f):
            d = row.get(cols["date"], "")
            if not d:
                continue
            sector, sub = taxonomy.map_coded("gta", row.get(cols["measure"]), row.get(cols["title"]))
            yield _coded(source_event_id=f"gta:{row.get(cols['id'])}", scheme="gta", event_date=d,
                         actor_country=name_iso(row.get(cols["implementer"], "")), action_country=name_iso(row.get(cols["affected"], "")),
                         event_code=row.get(cols["measure"]), event_label=row.get(cols["title"]), sector=sector,
                         sub_topic=sub, raw={"url": row.get(cols["url"]), "gta_sector": row.get(cols["sector"])})


def ucdp(path: Path, source):
    with _open_text(path) as f:
        for row in csv.DictReader(f):
            yield _coded(source_event_id=f"ucdp:{row.get('id')}", scheme="ucdp", event_date=row.get("date_start"),
                         actor_country=name_iso(row.get("country", "")), event_code=row.get("type_of_violence"),
                         event_label=f"{row.get('side_a')} vs {row.get('side_b')}", sector="geopolitics", sub_topic="conflict",
                         magnitude_value=_f(row.get("best")), magnitude_unit="deaths")


def gsdb(path: Path, source):
    wb = openpyxl.load_workbook(path, read_only=True)
    ws = wb.active
    rows = ws.iter_rows(values_only=True)
    header = [str(h).strip().lower() if h else "" for h in next(rows)]
    idx = {h: i for i, h in enumerate(header)}
    for r in rows:
        g = lambda k: r[idx[k]] if k in idx else None
        yield _coded(source_event_id=f"gsdb:{g('case_id')}", scheme="gsdb", event_date=str(g("year")),
                     actor_country=name_iso(str(g("sender") or "")), action_country=name_iso(str(g("target") or "")),
                     event_code=str(g("type")), event_label=str(g("sanction type") or ""), sector="trade_policy",
                     sub_topic="sanctions", raw={"success": g("success")})


def wide_to_long(path: Path, source):
    p = source.params
    id_cols, iso_col, prefix, freq = [c.lower() for c in p["id_cols"]], (p.get("iso_col") or "").lower(), p["prefix"], p["freq"]
    if path.suffix == ".xlsx":
        it = openpyxl.load_workbook(path, read_only=True).active.iter_rows(values_only=True)
        header = [str(h).strip() if h else "" for h in next(it)]
    else:
        header = next(csv.reader(_open_text(path)))
        it = csv.DictReader(_open_text(path), fieldnames=header)
        it = (r for r in it)
        next(it)   # DictReader replays the header line because we re-opened the file
    cols = {h.lower(): h for h in header}
    value_cols = [c.lower() for c in p["value_cols"]] if p.get("value_cols") else [h.lower() for h in header if h.lower() not in id_cols]
    for raw in it:
        r = {k.lower(): v for k, v in zip(header, raw)} if isinstance(raw, tuple) else {k.lower(): v for k, v in raw.items()}
        keys = {c: r.get(c) for c in id_cols}
        obs_date = _obs_date(keys)
        iso = keys.get(iso_col) if iso_col else None
        for col in value_cols:
            v = _f(r.get(col))
            if v is None or obs_date is None:
                continue
            tail = [str(iso)] if iso is not None else [str(keys[c]) for c in id_cols if c not in ("date", "year", "month")]
            sid = ".".join([prefix, re.sub(r"[^A-Za-z0-9]+", "_", col).strip("_")] + tail)
            yield {"series_id": sid, "freq": freq, "obs_date": obs_date, "value": v, "release_date": None,
                   "vintage": "v1", "unit": p.get("unit"), "source_id": source.id}


def _obs_date(keys: dict) -> str | None:
    if keys.get("date"):
        return str(keys["date"])
    y = keys.get("year")
    if not y:
        return None
    s = str(y)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    try:
        return f"{int(float(s))}-{int(float(keys.get('month') or 12)):02d}-01"
    except (TypeError, ValueError):
        return None   # notes rows and other non-date keys are skipped by the caller


def pink_sheet(path: Path, source):
    """World Bank CMO 'Monthly Prices' sheet: two header rows (name, unit), data keyed 1960M01."""
    p = source.params
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[p.get("sheet", "Monthly Prices")]
    rows = list(ws.iter_rows(values_only=True))

    def is_data(r):
        return bool(r and isinstance(r[0], str) and re.fullmatch(r"\d{4}M\d{2}", r[0].strip()))

    first = next(i for i, r in enumerate(rows) if is_data(r))
    names, units = rows[first - 2], rows[first - 1]
    for r in rows[first:]:
        if not is_data(r):
            continue
        obs = f"{r[0][:4]}-{r[0][5:7]}-01"
        for col, (name, unit, v) in enumerate(zip(names, units, r)):
            if col == 0 or not name:
                continue
            val = _f(v)
            if val is None:
                continue
            sid = f"{p['prefix']}.{re.sub(r'[^A-Za-z0-9]+', '_', str(name)).strip('_').lower()}"
            yield {"series_id": sid, "freq": p["freq"], "obs_date": obs, "value": val,
                   "release_date": None, "vintage": "v1", "unit": (str(unit).strip() if unit else None), "source_id": source.id}


LOADERS = {"gdelt1": gdelt1, "icews": icews, "gta": gta, "ucdp": ucdp, "gsdb": gsdb, "wide_to_long": wide_to_long, "pink_sheet": pink_sheet}
