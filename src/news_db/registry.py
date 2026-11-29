import os
from dataclasses import dataclass, field
from pathlib import Path
import yaml

REGISTRY_PATH = Path(__file__).parent / "sources" / "registry.yaml"
TRANSPORTS = {"bulk_file", "api", "site_archive", "ccnews", "bigquery", "hf_shards"}


@dataclass
class Source:
    id: str
    layer: str
    transport: str
    cadence: str
    start_date: str
    end_date: str | None = None
    region: str = ""
    lang: str = ""
    kind: str = "article"
    target: str | None = None
    loader: str | None = None
    api: str | None = None
    env_key: str | None = None
    rate: float | None = None
    daily_quota: int | None = None
    params: dict = field(default_factory=dict)


def load_registry(path: Path | None = None) -> dict[str, Source]:
    data = yaml.safe_load((path or REGISTRY_PATH).read_text(encoding="utf-8"))
    out = {}
    for raw in data["sources"]:
        s = Source(**raw)
        if s.transport not in TRANSPORTS:
            raise ValueError(f"{s.id}: bad transport {s.transport}")
        out[s.id] = s
    return out


def missing_env(source: Source) -> str | None:
    if source.env_key and not os.environ.get(source.env_key):
        return source.env_key
    return None
