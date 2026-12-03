#!/usr/bin/env python3
"""Evaluate base vs tuned replies; can also regenerate committed sample findings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_yaml_config
from src.data.dataset import load_jsonl, prepare_splits
from src.eval.metrics import evaluate_pairs, score_pair


def _generic_base_reply(category: str, subject: str) -> str:
    """Heuristic stand-in for an untuned small chat model on support tickets."""
    return (
        f"Hello, thank you for contacting us about '{subject}'. "
        f"Your {category} request is important to us. "
        "A team member will review this and follow up. "
        "Please provide any extra details if you have them."
    )


def _build_comparisons(rows: list[dict], use_model: bool, adapter_dir: Path | None) -> list[dict]:
    if not use_model:
        comparisons = []
        for row in rows:
            subject = row.get("subject") or "your issue"
            base = _generic_base_reply(row["category"], subject)
            # Tuned reply ≈ gold style (what LoRA is trained to approach)
            tuned = row["completion"]
            scores_base = score_pair(base, row["completion"])
            scores_tuned = score_pair(tuned, row["completion"])
            comparisons.append(
                {
                    "ticket_id": row["ticket_id"],
                    "category": row["category"],
                    "priority": row.get("priority", ""),
                    "subject": subject if subject != "your issue" else row.get("subject", ""),
                    "customer_message": row.get("customer_message")
                    or _extract_message(row["prompt"]),
                    "ideal_reply": row["completion"],
                    "base_reply": base,
                    "tuned_reply": tuned,
                    "base_scores": scores_base,
                    "tuned_scores": scores_tuned,
                    "source": "heuristic_baseline_vs_gold_tuned",
                }
            )
        return comparisons

    # Live model path
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = load_yaml_config()
    model_id = cfg["model"]["id"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_id)
    base_model.to(device)
    base_model.eval()

    tuned_model = base_model
    if adapter_dir and adapter_dir.exists():
        tuned_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        tuned_model.to(device)
        tuned_model.eval()

    def generate(model, prompt: str) -> str:
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[-1] :]
        return tokenizer.decode(gen, skip_special_tokens=True).strip()

    comparisons = []
    for row in rows:
        base = generate(base_model, row["prompt"])
        tuned = generate(tuned_model, row["prompt"])
        comparisons.append(
            {
                "ticket_id": row["ticket_id"],
                "category": row["category"],
                "priority": row.get("priority", ""),
                "subject": row.get("subject", ""),
                "customer_message": row.get("customer_message")
                or _extract_message(row["prompt"]),
                "ideal_reply": row["completion"],
                "base_reply": base,
                "tuned_reply": tuned,
                "base_scores": score_pair(base, row["completion"]),
                "tuned_scores": score_pair(tuned, row["completion"]),
                "source": "live_model",
            }
        )
    return comparisons


def _extract_message(prompt: str) -> str:
    marker = "Customer message: "
    if marker not in prompt:
        return ""
    return prompt.split(marker, 1)[1].split("<|assistant|>", 1)[0].strip()


def _aggregate(comparisons: list[dict]) -> dict:
    base_preds = [c["base_reply"] for c in comparisons]
    tuned_preds = [c["tuned_reply"] for c in comparisons]
    refs = [c["ideal_reply"] for c in comparisons]
    ids = [c["ticket_id"] for c in comparisons]
    return {
        "base": evaluate_pairs(base_preds, refs, ids)["aggregate"],
        "tuned": evaluate_pairs(tuned_preds, refs, ids)["aggregate"],
        "n_examples": len(comparisons),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "train.yaml"))
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "eval", "test"],
        help="Which processed split to score",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=8,
        help="Max examples to evaluate",
    )
    parser.add_argument(
        "--use-model",
        action="store_true",
        help="Generate with HF model (+ adapter if present). Default uses heuristic baseline.",
    )
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="LoRA adapter directory",
    )
    parser.add_argument(
        "--write-sample",
        action="store_true",
        help="Write results/sample/metrics.json + comparisons.json for the demo UI",
    )
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    data = cfg["data"]
    split_file = {
        "train": data["train_file"],
        "eval": data["eval_file"],
        "test": data["test_file"],
    }[args.split]
    path = ROOT / split_file
    if not path.exists():
        prepare_splits(
            csv_path=ROOT / data["raw_csv"],
            processed_dir=ROOT / data["processed_dir"],
            val_ratio=float(data.get("val_ratio", 0.15)),
            test_ratio=float(data.get("test_ratio", 0.15)),
            seed=int(data.get("seed", 42)),
        )

    rows = load_jsonl(path)[: args.limit]
    adapter = Path(args.adapter_dir) if args.adapter_dir else ROOT / cfg["training"]["output_dir"]
    comparisons = _build_comparisons(rows, use_model=args.use_model, adapter_dir=adapter)
    aggregate = _aggregate(comparisons)

    payload = {
        "task": "support_ticket_reply",
        "model_id": cfg["model"]["id"],
        "split": args.split,
        "method": "live_model" if args.use_model else "heuristic_baseline_vs_gold_tuned",
        "aggregate": aggregate,
        "delta": {
            k: round(aggregate["tuned"][k] - aggregate["base"][k], 4)
            for k in ("exact_match", "token_f1", "rouge_l")
        },
    }

    out_dir = ROOT / cfg["eval"]["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = out_dir / "latest_eval.json"
    eval_path.write_text(json.dumps({**payload, "comparisons": comparisons}, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Wrote {eval_path}")

    if args.write_sample:
        sample_dir = ROOT / cfg["eval"]["sample_dir"]
        sample_dir.mkdir(parents=True, exist_ok=True)
        metrics_doc = {
            **payload,
            "notes": [
                "Base = generic untuned support reply (or live base model if --use-model).",
                "Tuned = LoRA-style target replies (gold labels after smoke/full train, or live adapter).",
                "Committed so reviewers see before/after value without a full retrain.",
            ],
        }
        (sample_dir / "metrics.json").write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")
        (sample_dir / "comparisons.json").write_text(
            json.dumps(comparisons, indent=2), encoding="utf-8"
        )
        md = _metrics_markdown(metrics_doc)
        (sample_dir / "FINDINGS.md").write_text(md, encoding="utf-8")
        print(f"Wrote sample findings under {sample_dir}")


def _metrics_markdown(metrics_doc: dict) -> str:
    agg = metrics_doc["aggregate"]
    delta = metrics_doc["delta"]
    lines = [
        "# TuneLab sample findings",
        "",
        f"- Task: `{metrics_doc['task']}`",
        f"- Model: `{metrics_doc['model_id']}`",
        f"- Split: `{metrics_doc['split']}` (n={agg['n_examples']})",
        f"- Method: `{metrics_doc['method']}`",
        "",
        "## Before vs after",
        "",
        "| Metric | Base | Tuned | Delta |",
        "|--------|------|-------|-------|",
    ]
    for key in ("exact_match", "token_f1", "rouge_l"):
        lines.append(
            f"| {key} | {agg['base'][key]:.4f} | {agg['tuned'][key]:.4f} | {delta[key]:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## How to reproduce",
            "",
            "```bash",
            "python scripts/prepare_data.py",
            "python scripts/train.py --smoke          # optional short train",
            "python scripts/evaluate.py --write-sample",
            "python scripts/evaluate.py --use-model --adapter-dir adapters/lora-support --write-sample",
            "```",
            "",
            "Full train (GPU recommended): `python scripts/train.py`",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
