import argparse
import logging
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
