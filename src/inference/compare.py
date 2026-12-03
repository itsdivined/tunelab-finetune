"""Before/after reply comparison: sample bundle (offline) or live model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import ROOT, get_settings
from src.data.dataset import build_prompt


def load_sample_bundle(sample_dir: Path | None = None) -> dict[str, Any]:
    settings = get_settings()
    sample_dir = sample_dir or settings.sample_dir
    metrics_path = sample_dir / "metrics.json"
    comparisons_path = sample_dir / "comparisons.json"
    if not metrics_path.exists() or not comparisons_path.exists():
        raise FileNotFoundError(
            f"Sample findings missing under {sample_dir}. "
            "Expected metrics.json and comparisons.json."
        )
    return {
        "metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
        "comparisons": json.loads(comparisons_path.read_text(encoding="utf-8")),
    }


class CompareEngine:
    """
    Side-by-side base vs tuned replies.

    inference_mode=sample  → committed findings (no model download)
    inference_mode=model   → generate with base TinyLlama + optional LoRA adapter
    """

    def __init__(self, mode: str | None = None) -> None:
        settings = get_settings()
        self.mode = (mode or settings.inference_mode).lower()
        self.settings = settings
        self._bundle: dict[str, Any] | None = None
        self._base_model = None
        self._tuned_model = None
        self._tokenizer = None

        if self.mode == "sample":
            self._bundle = load_sample_bundle()
        elif self.mode == "model":
            self._load_models()
        else:
            raise ValueError(f"Unknown inference mode: {self.mode}")

    def _load_models(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = self.settings.model_id
        device = self.settings.device
        if device == "cuda":
            import torch as _torch

            if not _torch.cuda.is_available():
                device = "cpu"

        self._tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        dtype = torch.float32 if device == "cpu" else torch.float16
        self._base_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype
        )
        self._base_model.to(device)
        self._base_model.eval()

        adapter = self.settings.adapter_dir
        smoke_adapter = ROOT / "adapters" / "lora-support-smoke"
        adapter_path = adapter if adapter.exists() else smoke_adapter
        if adapter_path.exists():
            self._tuned_model = PeftModel.from_pretrained(self._base_model, str(adapter_path))
            self._tuned_model.to(device)
            self._tuned_model.eval()
        else:
            self._tuned_model = None

        self._device = device

    def list_examples(self) -> list[dict[str, Any]]:
        if self.mode == "sample":
            assert self._bundle is not None
            return [
                {
                    "ticket_id": c["ticket_id"],
                    "category": c.get("category"),
                    "priority": c.get("priority"),
                    "subject": c.get("subject"),
                }
                for c in self._bundle["comparisons"]
            ]
        # model mode: expose sample tickets as prompts even if generating live
        bundle = load_sample_bundle()
        return [
            {
                "ticket_id": c["ticket_id"],
                "category": c.get("category"),
                "priority": c.get("priority"),
                "subject": c.get("subject"),
            }
            for c in bundle["comparisons"]
        ]

    def metrics(self) -> dict[str, Any]:
        if self._bundle is None:
            self._bundle = load_sample_bundle()
        return self._bundle["metrics"]

    def compare_ticket(self, ticket_id: str) -> dict[str, Any]:
        bundle = self._bundle or load_sample_bundle()
        match = next(
            (c for c in bundle["comparisons"] if c["ticket_id"] == ticket_id), None
        )
        if match is None:
            raise KeyError(f"Unknown ticket_id: {ticket_id}")

        if self.mode == "sample" or self._tuned_model is None:
            return dict(match)

        prompt = build_prompt(
            category=match["category"],
            priority=match["priority"],
            subject=match["subject"],
            message=match["customer_message"],
        )
        base_out = self._generate(self._base_model, prompt)
        tuned_out = self._generate(self._tuned_model, prompt)
        return {
            **match,
            "base_reply": base_out,
            "tuned_reply": tuned_out,
            "source": "live_model",
        }

    def compare_custom(
        self,
        category: str,
        priority: str,
        subject: str,
        customer_message: str,
    ) -> dict[str, Any]:
        if self.mode == "sample":
            # Nearest sample by subject keyword overlap for demo purposes.
            bundle = self._bundle or load_sample_bundle()
            subject_l = subject.lower()
            scored = []
            for c in bundle["comparisons"]:
                overlap = len(
                    set(subject_l.split()) & set(str(c.get("subject", "")).lower().split())
                )
                scored.append((overlap, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            best = scored[0][1]
            return {
                "ticket_id": "CUSTOM",
                "category": category,
                "priority": priority,
                "subject": subject,
                "customer_message": customer_message,
                "ideal_reply": best.get("ideal_reply", ""),
                "base_reply": (
                    "Thanks for contacting support. We have received your request "
                    "and will get back to you soon."
                ),
                "tuned_reply": best.get("tuned_reply") or best.get("ideal_reply", ""),
                "source": "sample_nearest",
                "note": "Sample mode: tuned reply approximated from nearest committed example.",
            }

        prompt = build_prompt(category, priority, subject, customer_message)
        base_out = self._generate(self._base_model, prompt)
        tuned_model = self._tuned_model or self._base_model
        tuned_out = self._generate(tuned_model, prompt)
        return {
            "ticket_id": "CUSTOM",
            "category": category,
            "priority": priority,
            "subject": subject,
            "customer_message": customer_message,
            "base_reply": base_out,
            "tuned_reply": tuned_out,
            "source": "live_model",
        }

    def _generate(self, model: Any, prompt: str, max_new_tokens: int = 96) -> str:
        import torch

        assert self._tokenizer is not None
        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        gen = output_ids[0][inputs["input_ids"].shape[-1] :]
        return self._tokenizer.decode(gen, skip_special_tokens=True).strip()
