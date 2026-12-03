#!/usr/bin/env python3
"""Prepare train/eval/test JSONL splits from the support-ticket CSV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_yaml_config
from src.data.dataset import prepare_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "train.yaml"),
        help="Path to train.yaml",
    )
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    data = cfg["data"]
    paths = prepare_splits(
        csv_path=ROOT / data["raw_csv"],
        processed_dir=ROOT / data["processed_dir"],
        val_ratio=float(data.get("val_ratio", 0.15)),
        test_ratio=float(data.get("test_ratio", 0.15)),
        seed=int(data.get("seed", 42)),
    )
    counts = {name: sum(1 for _ in path.open(encoding="utf-8")) for name, path in paths.items()}
    print(json.dumps({"paths": {k: str(v) for k, v in paths.items()}, "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
