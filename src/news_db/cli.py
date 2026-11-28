import argparse
import logging
from pathlib import Path
from news_db import resource


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="news_db")
    sub = p.add_subparsers(dest="cmd", required=True)
    init = sub.add_parser("init", help="create data dirs, duckdb views and tables")
    init.set_defaults(func=_init)
    bf = sub.add_parser("backfill", help="run one or more sources over a date range")
    bf.add_argument("--source", action="append", required=True)
    bf.add_argument("--since", default=None)
    bf.add_argument("--until", default=None)
    bf.set_defaults(func=_backfill)
    up = sub.add_parser("update", help="incremental update")
    g = up.add_mutually_exclusive_group(required=True)
    g.add_argument("--weekly", action="store_true")
    g.add_argument("--monthly", action="store_true")
    up.add_argument("--since", default=None)
    up.add_argument("--until", default=None)
    up.add_argument("--skip-extract", action="store_true")
    up.set_defaults(func=_update)
    ex = sub.add_parser("extract", help="run one extraction stage")
    ex.add_argument("--stage", required=True, choices=["normalize", "rules", "embed", "coarse", "fine-submit", "fine-run", "fine-collect", "fine"])
    ex.set_defaults(func=_extract)
    fe = sub.add_parser("features", help="rebuild feature tables")
    fe.add_argument("--freq", default="monthly", choices=["weekly", "monthly"])
    fe.add_argument("--since", default=None)
    fe.add_argument("--until", default=None)
    fe.set_defaults(func=_features)
    cr = sub.add_parser("cron", help="print crontab lines")
    cr.add_argument("--root", default=str(Path.cwd()))
    cr.set_defaults(func=_cron)
    va = sub.add_parser("validate", help="run all checks")
    va.set_defaults(func=_validate)
    rp = sub.add_parser("report", help="table counts and quality stats")
    rp.set_defaults(func=_report)
    fx = sub.add_parser("fixture", help="save a list/detail sample for a site_archive source")
    fx.add_argument("--source", required=True)
    fx.set_defaults(func=_fixture)
    sm = sub.add_parser("sample", help="draw the evaluation sample")
    sm.add_argument("--n-articles", type=int, default=300)
    sm.add_argument("--n-docs", type=int, default=100)
    sm.add_argument("--seed", type=int, default=0)
    sm.add_argument("--out", default=None)
    sm.set_defaults(func=_sample)
    ev = sub.add_parser("evaluate", help="score labels against extractor output")
    ev.add_argument("--labels", default="tests/labels/labels.csv")
    ev.set_defaults(func=_evaluate)
    return p


def _init(args) -> int:
    from news_db.store.schema import init_store
    init_store()
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.cmd not in ("init", "cron", "report"):
        resource.apply_nice()
    try:
        return args.func(args)
    except resource.ResourceError as e:
        logging.getLogger("news_db").error(str(e))
        return 3


def _backfill(args) -> int:
    from news_db.ingest import base
    results = base.run_many(args.source, since=args.since, until=args.until)
    for r in results:
        print(r)
    return 0 if all(r["status"] == "success" for r in results) else 1


def _update(args) -> int:
    import json
    from news_db.update import runner
    mode = "weekly" if args.weekly else "monthly"
    print(json.dumps(runner.update(mode, since=args.since, until=args.until, skip_extract=args.skip_extract), default=str, ensure_ascii=False))
    return 0


def _extract(args) -> int:
    from news_db.extract import coarse, embed, fine, normalize, rules
    stage = args.stage
    fn = {"normalize": normalize.run, "rules": rules.run, "embed": embed.run, "coarse": coarse.run,
          "fine-submit": fine.submit, "fine-run": fine.run, "fine-collect": fine.collect,
          "fine": lambda: print("submitted", fine.submit()) or print("groups", fine.run()) or fine.collect()}[stage]
    print(fn())
    return 0


def _features(args) -> int:
    from news_db.features import aggregate
    print(aggregate.build(args.freq, since=args.since, until=args.until))
    print(aggregate.build_release_calendar())
    return 0


def _cron(args) -> int:
    from news_db.update import runner
    print(runner.cron_lines(args.root), end="")
    return 0


def _validate(args) -> int:
    import json
    from news_db.validate import checks
    res = checks.run_all()
    print(json.dumps(res, default=str, ensure_ascii=False, indent=1))
    return 0 if checks.ok(res) else 2


def _report(args) -> int:
    import json
    from news_db.validate import checks
    print(json.dumps(checks.report(), default=str, ensure_ascii=False, indent=1))
    return 0


def _fixture(args) -> int:
    import json
    from news_db.validate import checks
    print(json.dumps(checks.save_fixture(args.source), default=str, ensure_ascii=False))
    return 0


def _sample(args) -> int:
    from pathlib import Path
    from news_db.extract import evaluate
    print(evaluate.sample(args.n_articles, args.n_docs, args.seed, Path(args.out) if args.out else None))
    return 0


def _evaluate(args) -> int:
    import json
    from pathlib import Path
    from news_db.extract import evaluate
    m = evaluate.run(Path(args.labels))
    print(json.dumps(m, indent=1))
    return 0 if m["pass"] else 2
