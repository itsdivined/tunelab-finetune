"""Load YAML training config and environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]


class AppSettings(BaseModel):
    model_id: str = Field(
        default_factory=lambda: os.getenv(
            "TUNELAB_MODEL_ID", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        )
    )
    data_dir: Path = Field(
        default_factory=lambda: ROOT / os.getenv("TUNELAB_DATA_DIR", "data")
    )
    adapter_dir: Path = Field(
        default_factory=lambda: ROOT
        / os.getenv("TUNELAB_ADAPTER_DIR", "adapters/lora-support")
    )
    results_dir: Path = Field(
        default_factory=lambda: ROOT / os.getenv("TUNELAB_RESULTS_DIR", "results")
    )
    sample_dir: Path = Field(
        default_factory=lambda: ROOT
        / os.getenv("TUNELAB_SAMPLE_DIR", "results/sample")
    )
    inference_mode: str = Field(
        default_factory=lambda: os.getenv("TUNELAB_INFERENCE_MODE", "sample")
    )
    device: str = Field(default_factory=lambda: os.getenv("TUNELAB_DEVICE", "cpu"))


def load_yaml_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else ROOT / "configs" / "train.yaml"
    with cfg_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_settings() -> AppSettings:
    return AppSettings()
