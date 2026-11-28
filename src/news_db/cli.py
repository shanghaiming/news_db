import argparse
import logging
from news_db import resource


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="news_db")
    sub = p.add_subparsers(dest="cmd", required=True)
    init = sub.add_parser("init", help="create data dirs, duckdb views and tables")
    init.set_defaults(func=_init)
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
