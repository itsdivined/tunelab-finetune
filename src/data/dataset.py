"""Support-ticket dataset prep for causal LM instruction fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

SYSTEM_PROMPT = (
    "You are a professional customer-support agent. "
    "Write a clear, empathetic, actionable reply to the customer."
)


def build_prompt(category: str, priority: str, subject: str, message: str) -> str:
    """Format a ticket into an instruction prompt."""
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n"
        f"<|user|>\n"
        f"Category: {category}\n"
        f"Priority: {priority}\n"
        f"Subject: {subject}\n"
        f"Customer message: {message}\n"
        f"<|assistant|>\n"
    )


def build_example(row: dict[str, Any]) -> dict[str, str]:
    prompt = build_prompt(
        category=str(row["category"]),
        priority=str(row["priority"]),
        subject=str(row["subject"]),
        message=str(row["customer_message"]),
    )
    reply = str(row["ideal_reply"]).strip()
    return {
        "ticket_id": str(row["ticket_id"]),
        "category": str(row["category"]),
        "priority": str(row["priority"]),
        "subject": str(row["subject"]),
        "customer_message": str(row["customer_message"]),
        "prompt": prompt,
        "completion": reply,
        "text": prompt + reply,
    }


def prepare_splits(
    csv_path: str | Path,
    processed_dir: str | Path,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Path]:
    """Read CSV, create train/val/test JSONL splits, return paths."""
    csv_path = Path(csv_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    required = {
        "ticket_id",
        "category",
        "priority",
        "subject",
        "customer_message",
        "ideal_reply",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    examples = [build_example(row) for row in df.to_dict(orient="records")]
    train_val, test = train_test_split(
        examples, test_size=test_ratio, random_state=seed
    )
    relative_val = val_ratio / (1.0 - test_ratio)
    train, val = train_test_split(
        train_val, test_size=relative_val, random_state=seed
    )

    paths = {
        "train": processed_dir / "train.jsonl",
        "eval": processed_dir / "eval.jsonl",
        "test": processed_dir / "test.jsonl",
    }
    rows_to_jsonl(train, paths["train"])
    rows_to_jsonl(val, paths["eval"])
    rows_to_jsonl(test, paths["test"])
    return paths


def rows_to_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
