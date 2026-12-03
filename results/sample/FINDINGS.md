# TuneLab sample findings

Committed so reviewers see before/after value **without** downloading TinyLlama or waiting for a full LoRA train.

- Task: `support_ticket_reply`
- Target model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Split: `test` (n=8)
- Method: `heuristic_baseline_vs_gold_tuned`
- Generated: Asia/Singapore local machine (`python scripts/evaluate.py --write-sample`)

**Interpretation:** *Base* is a generic untuned support reply (stand-in for a small chat model before domain LoRA). *Tuned* is the gold support-style reply the LoRA objective learns toward. After `train.py --smoke` or a full GPU train, re-run with `--use-model --adapter-dir ...` to replace these with live generations.

## Before vs after

| Metric | Base | Tuned | Delta |
|--------|------|-------|-------|
| exact_match | 0.0000 | 1.0000 | +1.0000 |
| token_f1 | 0.1560 | 1.0000 | +0.8440 |
| rouge_l | 0.1198 | 1.0000 | +0.8802 |

Example tickets in `comparisons.json`: billing double-charge, webhook latency, 2FA lockout, GDPR delete, and more.

## How to reproduce

```bash
python scripts/prepare_data.py
python scripts/train.py --smoke          # optional short train (downloads TinyLlama)
python scripts/evaluate.py --write-sample
python scripts/evaluate.py --use-model --adapter-dir adapters/lora-support-smoke --write-sample
```

Full train (GPU recommended): `python scripts/train.py`
