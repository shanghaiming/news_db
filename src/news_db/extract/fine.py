import datetime as dt
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path
import yaml
from news_db import config, resource
from news_db.extract import taxonomy
from news_db.store import io

log = logging.getLogger("news_db.extract.fine")

MAX_BODY_WORDS = 300
MAX_ATTEMPTS = 3
WORKER_TIMEOUT = 1200
SYSTEM_PATH = Path(__file__).parent / "prompts" / "fine_system.md"

ENUMS = {
    "event_type": {"announcement", "decision", "data_release", "disruption", "rumor", "analysis"},
    "direction": {"bullish", "bearish", "tightening", "easing", "restrictive", "expansive", "neutral"},
    "status": {"announced", "decided", "implemented", "rumor", "retracted"},
    "policy_stance": {"hawkish", "dovish", "easing", "tightening", "restrictive", "expansive", "neutral", "none"},
}
EVENT_KEYS = ["sector", "sub_topic", "event_type", "actor_country", "actor_entity", "target_country", "target_entity", "instrument",
              "direction", "magnitude_value", "magnitude_unit", "status", "effective_date", "confidence"]
SCHEMA = {
    "type": "object",
    "properties": {
        "key": {"type": "string"},
        "events": {"type": "array", "maxItems": 3, "items": {
            "type": "object",
            "properties": {
                "sector": {"type": ["string", "null"]}, "sub_topic": {"type": ["string", "null"]},
                "event_type": {"type": "string", "enum": sorted(ENUMS["event_type"])},
                "actor_country": {"type": ["string", "null"]}, "actor_entity": {"type": ["string", "null"]},
                "target_country": {"type": ["string", "null"]}, "target_entity": {"type": ["string", "null"]},
                "instrument": {"type": ["string", "null"]},
                "direction": {"type": "string", "enum": sorted(ENUMS["direction"])},
                "magnitude_value": {"type": ["number", "null"]}, "magnitude_unit": {"type": ["string", "null"]},
                "status": {"type": "string", "enum": sorted(ENUMS["status"])},
                "effective_date": {"type": ["string", "null"]}, "confidence": {"type": "number"}},
            "required": EVENT_KEYS, "additionalProperties": False}},
        "policy_stance": {"type": "string", "enum": sorted(ENUMS["policy_stance"])}},
    "required": ["key", "events", "policy_stance"], "additionalProperties": False,
}


class WorkerError(RuntimeError):
    pass


class RateLimited(RuntimeError):
    """A transient 429 (concurrency / rate limit): back off and retry — unlike QuotaExhausted it must not stop the run."""


_pace_lock, _last_start = threading.Lock(), 0.0


def _pace():
    """Keep group starts at least FINE_PACE seconds apart regardless of worker count."""
    global _last_start
    with _pace_lock:
        wait = _last_start + config.FINE_PACE - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_start = time.monotonic()


class QuotaExhausted(RuntimeError):
    def __init__(self, reset_at: str | None):
        super().__init__(f"plan quota exhausted, resets at {reset_at or 'unknown time'}")
        self.reset_at = reset_at


def system_prompt() -> str:
    tax = yaml.safe_dump(taxonomy.load()["sectors"], allow_unicode=True, sort_keys=False)
    return SYSTEM_PATH.read_text(encoding="utf-8") + "\n\nTaxonomy:\n" + tax


def user_prompt(item: dict) -> str:
    body = " ".join((item.get("body") or "").split()[:MAX_BODY_WORDS])
    parts = [f"Title: {item.get('title') or ''}", f"Date: {item.get('published_at')}", f"Lead: {item.get('lead') or ''}", f"Body: {body}"]
    if item["kind"] == "official":
        parts.insert(1, f"Document type: official ({item.get('doc_type') or 'release'})")
    return "\n".join(parts)


def group_prompt(items: list[dict]) -> str:
    lines = [json.dumps({"key": it["key"], "text": it.get("prompt") or user_prompt(it)}, ensure_ascii=False) for it in items]
    return ('Extract the events for every item below. Return ONLY a JSON array with exactly one object per item, in the same order, '
            'each of the form {"key": "<key>", "events": [...], "policy_stance": "..."} as the system prompt defines.\n\nItems:\n'
            + "\n".join(lines))


def _enum_ok(name: str, value) -> bool:
    return isinstance(value, str) and value.strip().lower() in ENUMS[name]


def _clean(e: dict) -> dict:
    out = {}
    for k in EVENT_KEYS:
        v = e.get(k)
        if k in ENUMS:
            v = v.strip().lower() if _enum_ok(k, v) else None
        elif k in ("sector", "sub_topic"):
            v = v.strip().lower() if isinstance(v, str) else None
        elif k == "confidence":
            try:
                v = float(v) if 0 <= float(v) <= 1 else None
            except (TypeError, ValueError):
                v = None
        elif k == "magnitude_value":
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = None
        elif k == "effective_date":
            v = v if isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) else None
        elif v is None or isinstance(v, (dict, list)):
            v = None
        elif not isinstance(v, str):
            v = str(v)[:200]
        elif len(v) > 200:
            v = v[:200]
        out[k] = v
    return out


def _dt(value) -> dt.datetime:
    if isinstance(value, dt.datetime):
        return value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)
    return dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))


_FENCE = "`" * 3


def parse_results(text: str) -> dict[str, dict]:
    s = re.sub(r"^" + _FENCE + r"[a-z]*\s*|\s*" + _FENCE + r"$", "", text.strip()).strip()
    start, end = s.find("["), s.rfind("]")
    if start < 0 or end <= start:
        return {}
    try:
        arr = json.loads(s[start:end + 1])
    except json.JSONDecodeError:
        return {}
    return {str(o["key"]): o for o in arr if isinstance(o, dict) and o.get("key") and isinstance(o.get("events"), list)} if isinstance(arr, list) else {}


def parse_result(data: str | dict, item: dict) -> list[dict]:
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            return []
    events = [e for e in (data.get("events") or []) if isinstance(e, dict)][:3]
    if not events and item["kind"] != "official":
        return []
    base = {"article_id": item["item_id"] if item["kind"] == "article" else None,
            "doc_id": item["item_id"] if item["kind"] == "official" else None,
            "published_at": _dt(item["published_at"]),
            "policy_stance": data.get("policy_stance").strip().lower() if _enum_ok("policy_stance", data.get("policy_stance")) else None,
            "extractor_version": config.EXTRACTOR_VERSION, "prompt_version": config.PROMPT_VERSION}
    rows = [{"event_id": f"{item['key']}:{i}", **_clean(e), **base} for i, e in enumerate(events if item["kind"] == "article" else events[:1])]
    if item["kind"] == "official":
        rows.append({"event_id": f"{item['key']}:policy" if events else f"{item['key']}:0", **{k: None for k in EVENT_KEYS}, **base})
    return rows


_PENDING_ARTICLES = """SELECT 'art-' || a.article_id AS key, 'article' AS kind, a.article_id AS item_id, a.title, a.lead, a.body,
                                  a.published_at, CAST(NULL AS VARCHAR) AS doc_type
                           FROM ({scores}) s
                           JOIN articles a ON a.article_id = s.article_id
                           JOIN coarse_v c ON c.article_id = a.article_id
                           LEFT JOIN (SELECT DISTINCT article_id FROM events_extracted) e ON e.article_id = a.article_id
                           LEFT JOIN fine_runs r ON r.custom_id = 'art-' || a.article_id
                           WHERE s.relevant_score >= 0.5 AND c.is_event AND NOT c.needs_review AND a.published_at IS NOT NULL
                             AND e.article_id IS NULL AND r.custom_id IS NULL"""

_PENDING_DOCS = """SELECT 'doc-' || d.doc_id AS key, 'official' AS kind, d.doc_id AS item_id, d.title,
                          CAST(NULL AS VARCHAR) AS lead, d.body, d.published_at, d.doc_type
                   FROM official_docs d
                   LEFT JOIN (SELECT DISTINCT doc_id FROM events_extracted WHERE doc_id IS NOT NULL) e ON e.doc_id = d.doc_id
                   LEFT JOIN fine_runs r ON r.custom_id = 'doc-' || d.doc_id
                   WHERE d.published_at IS NOT NULL AND e.doc_id IS NULL AND r.custom_id IS NULL"""


def _pending_sql() -> str:
    return _PENDING_ARTICLES.format(scores=io.latest("article_scores", "article_id")) + " UNION ALL " + _PENDING_DOCS + " ORDER BY published_at, key"


def _iter_pending(page: int = 500):
    con = resource.duck_connect()
    try:
        cur = con.execute(_pending_sql())
        cols = [d[0] for d in cur.description]
        while True:
            rows = cur.fetchmany(page)
            if not rows:
                return
            yield [dict(zip(cols, r)) for r in rows]
    finally:
        con.close()


def items_pending() -> list[dict]:
    return [r for page in _iter_pending() for r in page]


def _work_dir() -> Path:
    return config.RUNS / "fine"


def _line(item: dict) -> str:
    row = {"key": item["key"], "kind": item["kind"], "item_id": item["item_id"], "published_at": _dt(item["published_at"]).isoformat(), "prompt": user_prompt(item)}
    return json.dumps(row, ensure_ascii=False)


def _group_items(gid: str) -> list[dict]:
    with (_work_dir() / gid / "items.jsonl").open(encoding="utf-8") as f:
        return [{"title": None, "lead": None, "body": None, **r} for r in map(json.loads, f)]


def _drop_stuck() -> int:
    stuck = [r for r in io.query_duck("fine_runs", "status = 'pending'") if not (_work_dir() / r["batch_id"] / "items.jsonl").exists()]
    if stuck:
        con = resource.duck_connect()
        try:
            con.execute("BEGIN")
            for r in stuck:
                con.execute("DELETE FROM fine_runs WHERE custom_id = ?", [r["custom_id"]])
                con.execute("DELETE FROM batches WHERE batch_id = ?", [r["batch_id"]])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        finally:
            con.close()
    return len(stuck)


def submit(limit: int | None = None) -> int:
    _drop_stuck()
    groups, n = [], 0
    for page in _iter_pending():
        for i in range(0, len(page), config.FINE_GROUP):
            chunk = page[i:i + config.FINE_GROUP]
            gid = io.hid("fine", *[it["key"] for it in chunk])
            gdir = _work_dir() / gid
            gdir.mkdir(parents=True, exist_ok=True)
            (gdir / "items.jsonl").write_text("".join(_line(it) + "\n" for it in chunk), encoding="utf-8")
            groups.append((gid, [(it["key"], it["kind"], it["item_id"]) for it in chunk]))
            n += len(chunk)
            if limit is not None and n >= limit:
                break
        if limit is not None and n >= limit:
            break
    now = io.now_utc()
    for gid, chunk in groups:
        io.upsert_duck("batches", [{"batch_id": gid, "n_requests": len(chunk), "created_at": now, "status": "submitted", "model": config.FINE_MODEL,
                                    "prompt_tokens": None, "completion_tokens": None, "error": None}], pk="batch_id")
        io.upsert_duck("fine_runs", [{"custom_id": k, "item_type": kind, "item_id": iid, "batch_id": gid, "status": "pending", "attempts": 0} for k, kind, iid in chunk], pk="custom_id")
    return n


def _open_groups() -> dict[str, set[str]]:
    con = resource.duck_connect()
    try:
        rows = con.execute("SELECT r.batch_id, r.custom_id FROM fine_runs r JOIN batches b USING (batch_id) "
                           "WHERE r.status = 'pending' AND b.status = 'submitted' ORDER BY b.created_at, b.batch_id").fetchall()
    finally:
        con.close()
    out: dict[str, set[str]] = {}
    for gid, key in rows:
        out.setdefault(gid, set()).add(key)
    return out


def _result_json(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict) and d.get("type") == "result":
                return d
    return {}


def _call_claude(items: list[dict]) -> tuple[str, dict]:
    cmd = [config.CLAUDE_BIN, "-p", "--safe-mode", "--model", config.FINE_MODEL, "--output-format", "json",
           "--no-session-persistence", "--tools", "", "--system-prompt", system_prompt()]
    if config.CLAUDE_SETTINGS and Path(config.CLAUDE_SETTINGS).exists():
        cmd += ["--settings", config.CLAUDE_SETTINGS]
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION")}
    proc = subprocess.run(cmd, input=group_prompt(items), capture_output=True, text=True, timeout=WORKER_TIMEOUT, env=env, cwd=str(config.ROOT))
    out = _result_json(proc.stdout)
    if not out:
        raise WorkerError(f"no result object (exit {proc.returncode}): {proc.stderr[-300:]!r}")
    if out.get("is_error"):
        msg = f"{out.get('result', '')} {proc.stderr[-300:]}"
        if "Limit Exhausted" in msg or "insufficient" in msg.lower() or "使用上限" in msg:
            m = re.search(r"reset at ([\d\-: ]+)", msg)
            raise QuotaExhausted(m.group(1).strip() if m else None)
        if out.get("api_error_status") == 429:
            raise RateLimited(msg.strip()[:200])
        raise WorkerError(msg.strip()[:500])
    u = out.get("usage") or {}
    return str(out.get("result") or ""), {"prompt_tokens": u.get("input_tokens"), "completion_tokens": u.get("output_tokens")}


def _process_group(gid: str, keys: set[str]) -> None:
    items = [it for it in _group_items(gid) if it["key"] in keys]
    path = _work_dir() / gid / "result.json"
    try:
        _pace()
        for attempt in range(6):   # concurrency limits clear on their own; ride them out before giving the group up
            try:
                text, usage = _call_claude(items)
                break
            except RateLimited:
                if attempt == 5:
                    raise
                log.warning("group %s rate limited; backing off %ss", gid, 30 * (attempt + 1))
                time.sleep(30 * (attempt + 1))
    except QuotaExhausted as e:
        path.write_text(json.dumps({"error": str(e), "quota": True}), encoding="utf-8")
        raise
    except Exception as e:  # timeout, CLI error, unparsable output: counts as one attempt for the group's items
        path.write_text(json.dumps({"error": f"{type(e).__name__}: {e}"[:500]}), encoding="utf-8")
        raise
    path.write_text(json.dumps({"text": text, "usage": usage}), encoding="utf-8")


def run(max_groups: int | None = None, workers: int | None = None) -> int:
    if shutil.which(config.CLAUDE_BIN) is None:
        log.warning("%s CLI not found on PATH; fine extraction not run", config.CLAUDE_BIN)
        return 0
    open_groups = _open_groups()
    todo = list(open_groups)[:max_groups] if max_groups is not None else list(open_groups)
    done, stop = 0, False
    with ThreadPoolExecutor(max_workers=max(1, workers or config.FINE_WORKERS)) as ex:
        futures = {ex.submit(_process_group, g, open_groups[g]): g for g in todo}
        for fut in as_completed(futures):
            gid = futures[fut]
            try:
                fut.result()
                done += 1
            except QuotaExhausted as e:
                log.warning("stopping: %s; remaining groups stay queued for the next run", e)
                stop = True
            except CancelledError:
                continue
            except Exception:
                log.exception("group %s failed; its items stay pending", gid)
            collect(gid)
            if stop:
                for f in futures:
                    f.cancel()
    return done


def collect(group_id: str | None = None) -> int:
    n = 0
    where = "status = 'submitted'" + (f" AND batch_id = '{group_id}'" if group_id else "")
    for b in io.query_duck("batches", where):
        rpath = _work_dir() / b["batch_id"] / "result.json"
        if not rpath.exists():
            continue
        res = json.loads(rpath.read_text(encoding="utf-8"))
        answers = parse_results(res.get("text", ""))
        items = {it["key"]: it for it in _group_items(b["batch_id"])}
        runs = io.query_duck("fine_runs", f"status = 'pending' AND batch_id = '{b['batch_id']}'")
        rows, updates = [], []
        for r in runs:
            a = answers.get(r["custom_id"])
            if a is not None:
                rows.extend(parse_result(a, items[r["custom_id"]]))
                updates.append({**r, "status": "done"})
            elif not res.get("quota"):
                attempts = (r.get("attempts") or 0) + 1
                updates.append({**r, "attempts": attempts, "status": "errored" if attempts >= MAX_ATTEMPTS else "pending"})
        if rows:
            io.write_table("events_extracted", rows)
        if updates:
            io.upsert_duck("fine_runs", updates, pk="custom_id")
        usage = res.get("usage") or {}
        still_open = len(runs) > len(updates) or any(u["status"] == "pending" for u in updates)
        io.upsert_duck("batches", [{**b, "status": "submitted" if still_open else "ended",
                                    "prompt_tokens": (b.get("prompt_tokens") or 0) + (usage.get("prompt_tokens") or 0),
                                    "completion_tokens": (b.get("completion_tokens") or 0) + (usage.get("completion_tokens") or 0),
                                    "error": res.get("error")}], pk="batch_id")
        rpath.replace(_work_dir() / b["batch_id"] / "last_result.json")
        n += sum(u["status"] == "done" for u in updates)
    return n
