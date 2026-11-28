import csv
from pathlib import Path
from news_db import config, resource
from news_db.store import io

FIELDS = ["key", "kind", "article_id", "doc_id", "lang", "title", "lead", "body", "published_at",
          "label_sector", "label_sub_topic", "label_event_type", "label_direction", "label_policy_stance", "reviewer_note"]
THRESHOLDS = {"sector": 0.85, "sub_topic": 0.75, "event_type": 0.70, "direction_acc": 0.80, "policy_stance_acc": 0.80}


def sample(n_articles: int = 300, n_docs: int = 100, seed: int = 0, out: Path = None) -> Path:
    out = Path(out or config.ROOT / "tests" / "labels" / "labels.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    con = resource.duck_connect()
    try:
        arts = con.execute(f"""SELECT 'art-' || article_id AS key, 'article' AS kind, article_id, CAST(NULL AS VARCHAR) AS doc_id, lang, title, lead, body, published_at
                               FROM articles_v WHERE relevant_score >= 0.3 ORDER BY md5(article_id || '{seed}') LIMIT {int(n_articles)}""").fetchall()
        docs = con.execute(f"""SELECT 'doc-' || doc_id, 'official', CAST(NULL AS VARCHAR), doc_id, lang, title, CAST(NULL AS VARCHAR), body, published_at
                               FROM official_docs ORDER BY md5(doc_id || '{seed}') LIMIT {int(n_docs)}""").fetchall() if n_docs else []
    finally:
        con.close()
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for r in arts + docs:
            w.writerow([str(x)[:4000] if x is not None else "" for x in r] + [""] * 6)
    return out


def _prf(pairs: list[tuple[str, str]]) -> dict:
    tp = sum(1 for p, y in pairs if p == y and p != "")
    fp = sum(1 for p, y in pairs if p != y and p != "")
    fn = sum(1 for p, y in pairs if p != y)   # a wrong non-empty prediction also misses the true label
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0, "n": len(pairs)}


def run(labels_path: Path) -> dict:
    rows = [r for r in csv.DictReader(open(labels_path, encoding="utf-8")) if r.get("label_sector")]
    con = resource.duck_connect()
    try:
        ids = sorted({r["article_id"] for r in rows if r["kind"] == "article"})
        if not ids:
            return {"sector": _prf([]), "sub_topic": _prf([]), "event_type": _prf([]), "direction_acc": 0.0, "policy_stance_acc": 0.0, "pass": False, "n_labels": 0}
        inlist = ",".join(f"'{i}'" for i in ids)
        coarse = {r[0]: r for r in con.execute(f"SELECT article_id, sector, sub_topic, direction FROM coarse_v WHERE article_id IN ({inlist})").fetchall()}
        fine = {r[0]: r for r in con.execute(f"SELECT article_id, sector, sub_topic, event_type, direction, policy_stance FROM events_extracted WHERE article_id IN ({inlist})").fetchall()}
        docs = {r[0]: r for r in con.execute("SELECT doc_id, policy_stance FROM events_extracted WHERE doc_id IS NOT NULL").fetchall()}
    finally:
        con.close()
    sec, sub, etyp, dirs, stances = [], [], [], [], []
    for r in rows:
        if r["kind"] == "article":
            c = coarse.get(r["article_id"]); f = fine.get(r["article_id"])
            sec.append(((f or c or (None,) * 4)[1] if f or c else "", r["label_sector"]))
            sub.append(((f or c or (None,) * 4)[2] if f or c else "", r["label_sub_topic"]))
            if r["label_event_type"]:
                etyp.append((f[3] if f else "", r["label_event_type"]))
            if r["label_direction"] and (f or c):
                dirs.append(((f[4] if f else c[3]) == r["label_direction"]))
        elif r["label_policy_stance"]:
            stances.append((docs.get(r["doc_id"], (None, None))[1] == r["label_policy_stance"]))
    m = {"sector": _prf(sec), "sub_topic": _prf(sub), "event_type": _prf(etyp),
         "direction_acc": round(sum(dirs) / len(dirs), 3) if dirs else 0.0,
         "policy_stance_acc": round(sum(stances) / len(stances), 3) if stances else 0.0, "n_labels": len(rows)}
    m["pass"] = (m["sector"]["f1"] >= THRESHOLDS["sector"] and m["sub_topic"]["f1"] >= THRESHOLDS["sub_topic"] and m["event_type"]["f1"] >= THRESHOLDS["event_type"]
                 and m["direction_acc"] >= THRESHOLDS["direction_acc"] and (not stances or m["policy_stance_acc"] >= THRESHOLDS["policy_stance_acc"]))
    return m
