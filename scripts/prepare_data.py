#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from asr.config import ensure_dir, load_config
from asr.data import prepare_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare dataset and tokenizer")
    parser.add_argument("--config", required=True, type=str, help="Path to YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    manifests = prepare_data(cfg)

    paths_cfg = cfg["paths"]
    artifacts_dir = ensure_dir(paths_cfg["artifacts_dir"])
    manifest_index = {split: str(path) for split, path in manifests.items()}

    out_path = Path(artifacts_dir) / "manifest_index.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest_index, f, indent=2)

    print(f"Prepared data. Manifest index written to: {out_path}")


if __name__ == "__main__":
    main()
