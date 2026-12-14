"""ShipCast command line.

    uv run python -m shipcast.cli serve --port 8000
    uv run python -m shipcast.cli init-db
    uv run python -m shipcast.cli package-folder [--dest ../Commit2Cast] [--move]
"""

from __future__ import annotations

import argparse
import os
import sys

from shipcast import db


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is not installed. Run: uv add uvicorn", file=sys.stderr)
        return 1
    from shipcast.config import load_dotenv

    loaded = load_dotenv(args.env_file)
    if loaded:
        print(f"Loaded {len(loaded)} setting(s) from .env (values hidden)")
    if args.db:
        os.environ["SHIPCAST_DB_PATH"] = args.db  # read by the app factory (also under --reload)
    path = db.init_db(args.db)
    print(f"ShipCast dashboard: http://{args.host}:{args.port}/   (db: {path})")
    uvicorn.run("shipcast.app:app", host=args.host, port=args.port, reload=args.reload,
                log_level=args.log_level)
    return 0


def _init_db(args: argparse.Namespace) -> int:
    print(f"Initialised {db.init_db(args.db)}")
    return 0


def _package(args: argparse.Namespace) -> int:
    from shipcast.packaging import package_folder

    try:
        report = package_folder(
            args.dest, include_db=args.include_db, include_media=args.include_media,
            move=args.move, overwrite=args.overwrite, verify=args.verify,
        )
    except (FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Copied {len(report.copied)} files to {report.destination}")
    for line in report.verify_log:
        print(line)
    if report.moved:
        print("Originals removed (move).")
    if report.verified is False:
        print("Verification FAILED", file=sys.stderr)
        return 1
    print(f"\nNext:\n  cd {report.destination}\n  uv sync\n"
          "  uv run python -m shipcast.cli serve --port 8000")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shipcast", description="ShipCast publisher CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the review API + dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    serve.add_argument("--db", help="SQLite path (default data/shipcast.db or $SHIPCAST_DB_PATH)")
    serve.add_argument("--log-level", default="info")
    serve.add_argument("--env-file", help="path to .env (default <project>/.env)")
    serve.set_defaults(func=_serve)

    pkg = sub.add_parser("package-folder",
                         help="copy the project into a dedicated Commit2Cast folder and verify it")
    pkg.add_argument("--dest", help="target folder (default ./Commit2Cast)")
    pkg.add_argument("--include-db", action="store_true", help="also copy SQLite *.db files")
    pkg.add_argument("--include-media", action="store_true", help="also copy media_staging/ files")
    pkg.add_argument("--move", action="store_true",
                     help="remove the originals after a successful verification")
    pkg.add_argument("--overwrite", action="store_true", help="replace a previous package")
    pkg.add_argument("--verify", choices=("none", "imports", "tests"), default="tests")
    pkg.set_defaults(func=_package)

    init = sub.add_parser("init-db", help="create or migrate the SQLite schema")
    init.add_argument("--db")
    init.set_defaults(func=_init_db)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
