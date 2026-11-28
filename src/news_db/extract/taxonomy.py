from pathlib import Path
import yaml

PATH = Path(__file__).parent / "taxonomy.yaml"
_TX = None


def load(path: Path | None = None) -> dict:
    global _TX
    if _TX is None or path is not None:
        _TX = yaml.safe_load((path or PATH).read_text(encoding="utf-8"))
    return _TX


def sectors() -> list[str]:
    return list(load()["sectors"])


def sub_topics(sector: str) -> list[str]:
    return list(load()["sectors"][sector])


def all_sub_topics() -> dict[str, str]:
    return {st: sec for sec, sts in load()["sectors"].items() for st in sts}


def map_coded(scheme: str, code: str | None, label: str | None) -> tuple[str | None, str | None]:
    """Sector and sub-topic for a coded-event scheme; `code` is the CAMEO code for GDELT, the GTA measure
    or the ICEWS event-type label."""
    tx = load()
    if scheme in ("gsdb", "ties"):
        return "trade_policy", "sanctions"
    if scheme in ("ucdp", "acled"):
        return "geopolitics", "conflict"
    text = f"{code or ''} {label or ''}".lower()
    table = {"gta": "gta_labels", "icews": "icews_labels"}.get(scheme)
    if table:
        for key, val in tx["coded_map"][table].items():
            if key != "default" and key in text:
                return tuple(val)
        return tuple(tx["coded_map"][table]["default"])
    prefix = (code or "").strip()[:2]
    return tuple(tx["coded_map"]["gdelt"].get(prefix, ["geopolitics", "diplomacy"]))
