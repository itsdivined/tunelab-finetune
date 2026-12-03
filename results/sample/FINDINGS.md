# TuneLab sample findings

- Task: `support_ticket_reply`
- Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Split: `test` (n=8)
- Method: `heuristic_baseline_vs_gold_tuned`

## Before vs after

| Metric | Base | Tuned | Delta |
|--------|------|-------|-------|
| exact_match | 0.0000 | 1.0000 | +1.0000 |
| token_f1 | 0.1560 | 1.0000 | +0.8440 |
| rouge_l | 0.1198 | 1.0000 | +0.8802 |

## How to reproduce

```bash
python scripts/prepare_data.py
python scripts/train.py --smoke          # optional short train
python scripts/evaluate.py --write-sample
python scripts/evaluate.py --use-model --adapter-dir adapters/lora-support --write-sample
```

Full train (GPU recommended): `python scripts/train.py`

