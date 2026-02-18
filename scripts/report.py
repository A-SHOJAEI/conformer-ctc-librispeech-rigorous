#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from asr.config import load_config
from asr.reporting import render_report_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate markdown report from results JSON")
    parser.add_argument("--config", required=True, type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    results_path = artifacts_dir / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing results JSON: {results_path}")

    with results_path.open("r", encoding="utf-8") as f:
        results = json.load(f)

    report_path = artifacts_dir / "report.md"
    report_path.write_text(render_report_markdown(results), encoding="utf-8")

    print(f"Regenerated report: {report_path}")


if __name__ == "__main__":
    main()
