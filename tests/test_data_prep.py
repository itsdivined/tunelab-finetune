"""Tests for support-ticket data preparation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data.dataset import build_prompt, prepare_splits, rows_to_jsonl


def test_build_prompt_contains_fields():
    prompt = build_prompt("billing", "high", "Double charge", "Please refund.")
    assert "Category: billing" in prompt
    assert "Priority: high" in prompt
    assert "Subject: Double charge" in prompt
    assert "Customer message: Please refund." in prompt
    assert "<|assistant|>" in prompt


def test_prepare_splits(tmp_path: Path):
    csv_path = tmp_path / "tickets.csv"
    rows = []
    for i in range(20):
        rows.append(
            {
                "ticket_id": f"T-{i}",
                "category": "billing" if i % 2 == 0 else "technical",
                "priority": "high",
                "subject": f"Subject {i}",
                "customer_message": f"Message {i}",
                "ideal_reply": f"Reply {i}",
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    processed = tmp_path / "processed"
    paths = prepare_splits(csv_path, processed, val_ratio=0.2, test_ratio=0.2, seed=0)
    assert paths["train"].exists()
    assert paths["eval"].exists()
    assert paths["test"].exists()

    train_n = sum(1 for _ in paths["train"].open(encoding="utf-8"))
    eval_n = sum(1 for _ in paths["eval"].open(encoding="utf-8"))
    test_n = sum(1 for _ in paths["test"].open(encoding="utf-8"))
    assert train_n + eval_n + test_n == 20
    assert train_n > 0 and eval_n > 0 and test_n > 0

    first = json.loads(paths["train"].read_text(encoding="utf-8").splitlines()[0])
    assert "prompt" in first and "completion" in first and "text" in first
    assert first["text"].startswith(first["prompt"])
    assert first["text"].endswith(first["completion"])


def test_rows_to_jsonl(tmp_path: Path):
    out = tmp_path / "out.jsonl"
    rows_to_jsonl([{"a": 1}, {"a": 2}], out)
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["a"] == 1
