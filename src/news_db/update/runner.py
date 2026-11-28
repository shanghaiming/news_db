import logging
import shutil
from news_db import config, registry, resource
from news_db.ingest import base
from news_db.extract import coarse, embed, fine, normalize, rules
from news_db.features import aggregate

log = logging.getLogger("news_db.update")
MONTHLY_TRANSPORTS = {"ccnews", "bigquery", "bulk_file"}


def select_sources(mode: str) -> list[str]:
    out = []
    for s in registry.load_registry().values():
        if mode == "monthly":
            if s.transport in MONTHLY_TRANSPORTS or (s.cadence == "monthly") or s.id == "acled":
                out.append(s.id)
        elif s.transport in {"api", "site_archive"} and s.cadence in {"daily", "weekly"}:
            out.append(s.id)
    return out


def _stage(name, fn, out, **kw):
    try:
        out[name] = fn(**kw)
    except resource.ResourceError as e:
        log.warning("stage %s skipped: %s", name, e)
        out[name] = "skipped"


def update(mode: str, since: str | None = None, until: str | None = None, skip_extract: bool = False) -> dict:
    resource.check(need_ram_gb=1.0)
    out: dict = {"sources": []}
    reg = registry.load_registry()
    for sid in select_sources(mode):
        if env := registry.missing_env(reg[sid]):
            log.warning("skip %s: missing %s", sid, env)
            continue
        out["sources"].append(base.run_source(sid, since=since, until=until))
    if not skip_extract:
        _stage("normalize", normalize.run, out)
        _stage("rules", rules.run, out)
        _stage("embed", embed.run, out)
        _stage("coarse", coarse.run, out)
        if shutil.which(config.CLAUDE_BIN):
            _stage("fine_submitted", fine.submit, out)
            _stage("fine_groups", fine.run, out)
            _stage("fine_collected", fine.collect, out)
        else:
            log.warning("fine extraction skipped: %s CLI not found on PATH", config.CLAUDE_BIN)
            out["fine_submitted"] = out["fine_groups"] = out["fine_collected"] = "skipped"
    _stage("features", aggregate.build, out, freq="weekly" if mode == "weekly" else "monthly")
    if mode == "monthly":
        aggregate.build_release_calendar()
    return out


def cron_lines(root: str) -> str:
    py = f"cd {root} && uv run --extra ml --extra gcp news_db"
    return f"0 2 * * 0 {py} update --weekly >> {root}/data/runs/weekly.log 2>&1\n0 3 1 * * {py} update --monthly >> {root}/data/runs/monthly.log 2>&1\n"
