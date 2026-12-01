from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from duel_agent.harness import run_harness  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Dual Weilding production-code harness.")
    parser.add_argument("workspace", nargs="?", default=".", help="Repository folder to check")
    parser.add_argument("--quick", action="store_true", help="Check syntax and project files without running the full test suite")
    args = parser.parse_args()
    try:
        report = run_harness(args.workspace, full=not args.quick)
    except (OSError, ValueError) as exc:
        print(f"Harness error: {exc}", file=sys.stderr)
        return 2
    print(report.to_markdown())
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
