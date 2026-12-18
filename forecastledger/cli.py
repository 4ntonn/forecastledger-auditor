"""Command-line interface.

Exit codes are part of the contract:
  0  audit finished, ledger is clean
  1  audit finished, issues were found (the report lists them)
  2  the input could not be audited at all, or bad usage
Invalid input never produces a traceback.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .models import StructuralError
from .parsing import DEFAULT_MAX_ROWS, detect_format, parse_text
from .report import build_report, render_json, render_markdown, render_text
from .scoring import DEFAULT_BUCKETS, DEFAULT_EPSILON

RENDERERS = {"text": render_text, "json": render_json, "markdown": render_markdown}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forecastledger",
        description="Audit a forecast ledger for leakage, duplicates and "
                    "conflicts, then score raw vs clean records.",
    )
    parser.add_argument("--version", action="version",
                        version=f"forecastledger-auditor {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="audit a CSV or JSON forecast ledger")
    audit.add_argument("file", help="ledger file (.csv or .json), or - for stdin")
    audit.add_argument("--format", choices=sorted(RENDERERS), default="text",
                       help="report format (default: text)")
    audit.add_argument("--input-format", choices=("csv", "json"), default=None,
                       help="force the input format instead of detecting it")
    audit.add_argument("--out", default=None,
                       help="write the report to this file instead of stdout")
    audit.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON,
                       help="log-loss clipping bound (default: 1e-15)")
    audit.add_argument("--buckets", type=int, default=DEFAULT_BUCKETS,
                       help="calibration buckets, 2-20 (default: 10)")
    audit.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS,
                       help="refuse ledgers with more rows than this")
    return parser


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not (0.0 < args.epsilon < 0.5):
        return _fail("--epsilon must be between 0 and 0.5 (exclusive)")
    if not (2 <= args.buckets <= 20):
        return _fail("--buckets must be between 2 and 20")
    if args.max_rows < 1:
        return _fail("--max-rows must be at least 1")

    if args.file == "-":
        source = "<stdin>"
        try:
            text = sys.stdin.buffer.read().decode("utf-8-sig")
        except UnicodeDecodeError:
            return _fail("stdin is not valid UTF-8 text")
    else:
        source = args.file
        path = Path(args.file)
        if args.out and Path(args.out).resolve() == path.resolve():
            return _fail("--out must not overwrite the input ledger")
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return _fail(f"no such file: {args.file}")
        except IsADirectoryError:
            return _fail(f"{args.file} is a directory, not a ledger file")
        except OSError as exc:
            return _fail(f"cannot read {args.file}: {exc.strerror or exc}")
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            return _fail(f"{args.file} is not valid UTF-8 text")

    fmt = args.input_format or detect_format(source, text)
    try:
        result = parse_text(text, fmt, max_rows=args.max_rows)
    except StructuralError as exc:
        return _fail(str(exc))

    report = build_report(result, source, fmt, args.epsilon, args.buckets)
    rendered = RENDERERS[args.format](report)
    if args.out:
        try:
            Path(args.out).write_text(rendered, encoding="utf-8")
        except OSError as exc:
            return _fail(f"cannot write {args.out}: {exc.strerror or exc}")
    else:
        try:
            sys.stdout.write(rendered)
            sys.stdout.flush()
        except BrokenPipeError:
            return 1
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
