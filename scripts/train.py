#!/usr/bin/env python3
"""LoRA fine-tune TinyLlama on support-ticket replies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train.lora import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "train.yaml"),
        help="Path to train.yaml",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Short CPU-friendly run (few steps) to verify the pipeline",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="cpu or cuda (default: auto)",
    )
    args = parser.parse_args()
    summary = run_training(config_path=args.config, smoke=args.smoke, device=args.device)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
