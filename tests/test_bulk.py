import datetime as dt
import zipfile
import openpyxl
import pytest
from news_db import registry
from news_db.ingest import bulk_file, loaders


def _src(**kw):
    base = dict(id="t", layer="A", transport="bulk_file", cadence="yearly", start_date="1996-01-01",
                target="events_coded", loader="gdelt1", params={"countries": ["CHN", "USA"], "files": {}})
    base.update(kw)
    return registry.Source(**base)


def test_file_urls_yearly_and_daily():
    s = _src(params={"files": {"yearly": "http://x/{year}.zip", "yearly_until": 2012,
                               "daily": "http://x/{date:%Y%m%d}.zip"}})
    urls = bulk_file.file_urls(s, dt.date(2011, 12, 30), dt.date(2013, 1, 2))
    assert urls[:2] == ["http://x/2011.zip", "http://x/2012.zip"]
    assert urls[2:] == ["http://x/20130101.zip", "http://x/20130102.zip"]


def test_file_urls_resolves_page_spec():
    import httpx
    s = _src(params={"files": {"monthly": "page:https://host/landing"}, "page_pattern": "CMO-Monthly.xlsx",
                     "base_url": "http://x"})
    def handler(request):
        return httpx.Response(200, text='<a href="https://docs.host/v1/CMO-Monthly.xlsx">m</a><a href="/old/CMO-Monthly.xlsx">o</a>')
    c = bulk_file.PoliteClient(rate=1000.0, transport=httpx.MockTransport(handler), sleep=lambda s: None)
    assert bulk_file.file_urls(s, dt.date(2024, 1, 1), dt.date(2024, 3, 1), client=c) == ["https://docs.host/v1/CMO-Monthly.xlsx"]


def test_pink_sheet_loader(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Monthly Prices"
    ws.append(["World Bank Commodities"])
    ws.append([None])
    ws.append([None, "Crude oil, Brent", "Natural gas, US"])
    ws.append([None, "($/bbl)", "($/mmbtu)"])
    for y in (2019, 2020):
        for m in (11, 12):
            ws.append([f"{y}M{m:02d}", "63.4", "2.1" if m == 11 else "…"])
    f = tmp_path / "cmo.xlsx"
    wb.save(f)
    s = _src(target="series", loader="pink_sheet", params={"sheet": "Monthly Prices", "prefix": "pink", "freq": "monthly"})
    rows = list(loaders.pink_sheet(f, s))
    assert len(rows) == 6   # brent × 4 months + gas × 2 (the '…' cells are skipped)
    assert rows[0] == {"series_id": "pink.crude_oil_brent", "freq": "monthly", "obs_date": "2019-11-01", "value": 63.4,
                       "release_date": None, "vintage": "v1", "unit": "($/bbl)", "source_id": "t"}
    assert rows[4]["series_id"] == "pink.natural_gas_us" and rows[4]["value"] == 2.1 and rows[4]["unit"] == "($/mmbtu)"


def test_gdelt1_loader_filters_countries(tmp_path):
    row = ["1"] * 58
    row[1], row[7], row[17], row[26], row[28], row[32], row[57] = "19960305", "CH", "US", "190", "-10.0", "-2.5", "http://x/a"
    other = list(row); other[7], other[17] = "AF", "PK"
    p = tmp_path / "y.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("y.csv", "\n".join("\t".join(r) for r in [row, other]))
    rows = list(loaders.gdelt1(p, _src()))
    assert len(rows) == 1
    r = rows[0]
    assert r["actor_country"] == "CHN" and r["action_country"] == "USA" and r["event_code"] == "190"
    assert r["event_date"] == "1996-03-05"          # ISO string; io.write_table converts to datetime
    assert r["scheme"] == "gdelt1" and r["goldstein"] == -10.0 and r["tone"] == -2.5
    assert r["sector"] == "geopolitics" and r["sub_topic"] == "conflict"


def test_wide_to_long_xlsx(tmp_path):
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append(["date", "country_id", "country_name", "year", "v2x_polyarchy"])
    ws.append([None, 156, "China", 2020, 0.05]); ws.append([None, 840, "USA", 2020, 0.7])
    p = tmp_path / "d.xlsx"; wb.save(p)
    s = _src(loader="wide_to_long", target="series", params={"id_cols": ["country_id", "country_name", "year"],
                                                             "iso_col": "country_id", "prefix": "vdem", "freq": "yearly",
                                                             "value_cols": ["v2x_polyarchy"]})
    rows = list(loaders.wide_to_long(p, s))
    assert {(r["series_id"], r["value"]) for r in rows} == {("vdem.v2x_polyarchy.156", 0.05), ("vdem.v2x_polyarchy.840", 0.7)}
    assert rows[0]["obs_date"] == "2020-12-01" and rows[0]["freq"] == "yearly"


def test_fetch_writes_rows(tmp_path, monkeypatch):
    s = _src(params={"countries": ["CHN"], "files": {"yearly": "http://x/{year}.zip"}})
    z = tmp_path / "1996.zip"
    with zipfile.ZipFile(z, "w") as zz:
        row = ["1"] * 58; row[1], row[7] = "19960101", "CH"
        zz.writestr("1996.csv", "\t".join(row))
    monkeypatch.setattr(bulk_file, "RAW_DL", tmp_path / "dl")
    def fake_download(self, url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        return z.replace(dest) or dest
    monkeypatch.setattr(bulk_file.PoliteClient, "download", fake_download)
    rows = list(bulk_file.fetch(s, dt.date(1996, 1, 1), dt.date(1996, 12, 31)))
    assert len(rows) == 1 and rows[0]["scheme"] == "gdelt1"
