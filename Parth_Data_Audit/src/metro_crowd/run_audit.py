"""Executable CLI entrypoint for running the read-only MP042 data quality audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from metro_crowd.data_audit import run_full_audit


def main() -> None:
    """Parse arguments, run read-only audit, and print structured JSON output."""
    parser = argparse.ArgumentParser(
        description="Run read-only data profiling and seven-issue audit for MP042."
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=Path("params.yaml"),
        help="Path to params.yaml configuration file.",
    )
    args = parser.parse_args()

    results = run_full_audit(args.params)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
