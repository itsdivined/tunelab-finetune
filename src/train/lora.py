"""LoRA fine-tuning for TinyLlama (or similar) on support-ticket replies."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.config import ROOT, load_yaml_config
from src.data.dataset import load_jsonl, prepare_splits


def _merge_smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    smoke = cfg.get("smoke", {})
    training = dict(cfg.get("training", {}))
    model = dict(cfg.get("model", {}))
    for key in (
        "max_steps",
        "num_train_epochs",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "logging_steps",
        "eval_steps",
        "save_steps",
    ):
        if key in smoke:
            training[key] = smoke[key]
    if "max_seq_length" in smoke:
        model["max_seq_length"] = smoke["max_seq_length"]
    cfg = dict(cfg)
    cfg["training"] = training
    cfg["model"] = model
    cfg["_smoke"] = smoke
    return cfg


def _ensure_data(cfg: dict[str, Any]) -> None:
    data = cfg["data"]
    train_path = ROOT / data["train_file"]
    if not train_path.exists():
        prepare_splits(
            csv_path=ROOT / data["raw_csv"],
            processed_dir=ROOT / data["processed_dir"],
            val_ratio=float(data.get("val_ratio", 0.15)),
            test_ratio=float(data.get("test_ratio", 0.15)),
            seed=int(data.get("seed", 42)),
        )


def run_training(
    config_path: str | Path | None = None,
    smoke: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """
    Run LoRA fine-tuning. Returns a small summary dict.

    On machines without GPU / enough RAM, use smoke=True for a few steps
    so the pipeline is verified end-to-end. Sample findings are committed
    separately under results/sample/.
    """
    cfg = load_yaml_config(config_path)
    if smoke:
        cfg = _merge_smoke(cfg)
    _ensure_data(cfg)

    # Late imports so unit tests for data/metrics don't need torch stack.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, TaskType
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    model_id = cfg["model"]["id"]
    max_len = int(cfg["model"]["max_seq_length"])
    train_rows = load_jsonl(ROOT / cfg["data"]["train_file"])
    eval_rows = load_jsonl(ROOT / cfg["data"]["eval_file"])

    smoke_meta = cfg.get("_smoke", {})
    if smoke:
        max_train = int(smoke_meta.get("max_train_samples", 16))
        max_eval = int(smoke_meta.get("max_eval_samples", 8))
        train_rows = train_rows[:max_train]
        eval_rows = eval_rows[:max_eval]

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_fn(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_len,
            padding=False,
        )

    train_ds = Dataset.from_list(train_rows).map(
        tokenize_fn, batched=True, remove_columns=list(train_rows[0].keys())
    )
    eval_ds = Dataset.from_list(eval_rows).map(
        tokenize_fn, batched=True, remove_columns=list(eval_rows[0].keys())
    )

    torch_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32 if torch_device == "cpu" else torch.float16,
    )
    model.config.use_cache = False

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg["lora_dropout"]),
        bias=lora_cfg.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(lora_cfg["target_modules"]),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    tcfg = cfg["training"]
    output_dir = ROOT / tcfg["output_dir"]
    if smoke:
        output_dir = ROOT / "adapters" / "lora-support-smoke"
    output_dir.mkdir(parents=True, exist_ok=True)

    # transformers>=5 removed warmup_ratio; convert ratio -> steps for compatibility
    per_device_train_batch_size = int(tcfg.get("per_device_train_batch_size", 1))
    gradient_accumulation_steps = int(tcfg.get("gradient_accumulation_steps", 1))
    max_steps = int(tcfg.get("max_steps", -1))
    num_train_epochs = float(tcfg.get("num_train_epochs", 1))
    steps_per_epoch = max(
        1,
        len(train_ds) // max(1, per_device_train_batch_size * gradient_accumulation_steps),
    )
    planned_steps = max_steps if max_steps > 0 else int(num_train_epochs * steps_per_epoch)
    if "warmup_steps" in tcfg:
        warmup_steps = int(tcfg["warmup_steps"])
    else:
        warmup_steps = max(0, int(planned_steps * float(tcfg.get("warmup_ratio", 0.03))))

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=int(tcfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=float(tcfg.get("learning_rate", 2e-4)),
        warmup_steps=warmup_steps,
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
        logging_steps=int(tcfg.get("logging_steps", 5)),
        eval_strategy=tcfg.get("eval_strategy", "no"),
        eval_steps=int(tcfg.get("eval_steps", 50)),
        save_steps=int(tcfg.get("save_steps", 50)),
        save_total_limit=int(tcfg.get("save_total_limit", 2)),
        fp16=bool(tcfg.get("fp16", False)),
        bf16=bool(tcfg.get("bf16", False)),
        max_steps=max_steps,
        report_to=tcfg.get("report_to", "none"),
        seed=int(tcfg.get("seed", 42)),
        remove_unused_columns=False,
        use_cpu=torch_device == "cpu",
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )

    started = time.time()
    train_result = trainer.train()
    elapsed = time.time() - started

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "model_id": model_id,
        "smoke": smoke,
        "device": torch_device,
        "output_dir": str(output_dir.relative_to(ROOT)),
        "train_samples": len(train_rows),
        "eval_samples": len(eval_rows),
        "metrics": dict(train_result.metrics),
        "elapsed_sec": round(elapsed, 2),
    }
    summary_path = output_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Optional local MLflow logging (file store); never requires a paid service.
    try:
        import mlflow

        mlflow.set_tracking_uri(f"file:{(ROOT / 'mlruns').as_posix()}")
        mlflow.set_experiment("tunelab-lora")
        with mlflow.start_run(run_name="smoke" if smoke else "full"):
            mlflow.log_params(
                {
                    "model_id": model_id,
                    "smoke": smoke,
                    "lora_r": lora_cfg["r"],
                    "lr": tcfg.get("learning_rate"),
                }
            )
            for k, v in train_result.metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, float(v))
            mlflow.log_metric("elapsed_sec", float(summary["elapsed_sec"]))
    except Exception as exc:  # noqa: BLE001 — tracking is best-effort
        summary["mlflow_warning"] = str(exc)

    return summary
