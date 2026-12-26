"""Build the technical report from measured results.

Usage::

    python scripts/build_report.py [--check]

``--check`` rebuilds and compares without writing, so CI fails if the committed
report has drifted from the results files it claims to summarise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Python puts this script's own directory on sys.path, not the repository root,
# so `python scripts/build_report.py` cannot import the package without this.
# The documented command stays the simple one rather than `python -m`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pharmatrix.reporting.report import Sources, build_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--model", type=Path, default=Path("frontend/public/model"))
    parser.add_argument("--output", type=Path, default=Path("docs/technical_report.md"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare against the committed report instead of writing it",
    )
    args = parser.parse_args()

    report = build_report(Sources.load(args.reports, args.model))

    if args.check:
        if not args.output.exists():
            print(f"{args.output} does not exist; run without --check", file=sys.stderr)
            return 1
        if args.output.read_text() != report:
            print(
                f"{args.output} is out of date with the results files.\n"
                "Run: python scripts/build_report.py",
                file=sys.stderr,
            )
            return 1
        print(f"{args.output} is up to date")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(f"wrote {args.output} ({len(report.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
