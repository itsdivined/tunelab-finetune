# TuneLab

> LoRA fine-tuning + evaluation lab — train a small open LLM on support-ticket replies, then compare **base vs tuned** answers with metrics and a demo UI.

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA-orange)](https://huggingface.co/docs/peft)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-teal)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)](https://streamlit.io)

## Overview

**TuneLab** is a portfolio-ready ML training project. It prepares a synthetic support-ticket dataset, fine-tunes **TinyLlama-1.1B-Chat** with **LoRA (PEFT)**, evaluates base vs tuned replies (exact match, token F1, ROUGE-L), and ships a side-by-side compare UI.

No paid API keys required. Demo mode serves **committed sample findings** so reviewers see real before/after value without a long train.

## Architecture

```mermaid
flowchart LR
    CSV[support_tickets.csv] --> Prep[prepare_data]
    Prep --> JSONL[train_eval_test_jsonl]
    JSONL --> Train[LoRA_train_TinyLlama]
    Train --> Adapter[PEFT_adapter]
    JSONL --> Eval[evaluate.py]
    Adapter --> Eval
    Eval --> Metrics[metrics_and_comparisons]
    Metrics --> UI[Streamlit_compare]
    Metrics --> API[FastAPI]
```

## Features

- Synthetic **support-ticket** CSV (60 tickets) + reproducible train/val/test splits
- YAML LoRA config (`configs/train.yaml`) and `scripts/train.py`
- `--smoke` training path for CPU / laptop verification
- Eval harness: exact match, token F1, ROUGE-L + example dumps
- Committed **sample findings** under `results/sample/`
- Streamlit before/after UI + FastAPI `/compare` + `/metrics`
- Local MLflow file store (optional, best-effort during train)
- pytest for data prep and metrics; Docker Compose for API + UI

## Quick start (demo, no training)

```bash
git clone https://github.com/itsdivined/tunelab-finetune.git
cd tunelab-finetune
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt

# UI — uses committed sample results
streamlit run src/ui/app.py

# API
uvicorn src.api.main:app --reload
```

Open http://localhost:8501 for the compare UI, or http://localhost:8000/docs for the API.

Set `TUNELAB_INFERENCE_MODE=sample` (default) to stay offline without downloading TinyLlama.

## Sample findings (committed)

See [`results/sample/FINDINGS.md`](results/sample/FINDINGS.md).

| Metric | Base | Tuned | Delta |
|--------|------|-------|-------|
| exact_match | 0.000 | 1.000 | +1.000 |
| token_f1 | 0.156 | 1.000 | +0.844 |
| rouge_l | 0.120 | 1.000 | +0.880 |

Files:

- `results/sample/metrics.json` — aggregate scores + metadata
- `results/sample/comparisons.json` — side-by-side example outputs
- `results/sample/FINDINGS.md` — human-readable summary

These are produced by `python scripts/evaluate.py --write-sample` (heuristic baseline vs gold-style tuned replies). After a real smoke/full train, regenerate with `--use-model --adapter-dir ...`.

## Train

### 1. Prepare data

```bash
python scripts/prepare_data.py
```

### 2. Smoke train (CPU-friendly, few steps)

```bash
python scripts/train.py --smoke
```

Writes a small adapter under `adapters/lora-support-smoke/` and a `train_summary.json`.

### 3. Full train (GPU recommended)

```bash
python scripts/train.py --config configs/train.yaml
# optional: --device cuda
```

Hyperparameters live in `configs/train.yaml` (LoRA r=8, TinyLlama chat, 3 epochs by default).

### 4. Evaluate

```bash
# Heuristic baseline vs gold (fast, regenerates sample bundle)
python scripts/evaluate.py --write-sample --limit 8

# Live base model vs LoRA adapter
python scripts/evaluate.py --use-model --adapter-dir adapters/lora-support --write-sample
```

## Tests

```bash
pytest tests/ -v
```

## Docker

```bash
docker compose up --build
```

- API: http://localhost:8000  
- UI: http://localhost:8501  

## Project layout

```
tunelab-finetune/
├── configs/train.yaml
├── data/raw/support_tickets.csv
├── scripts/prepare_data.py
├── scripts/train.py
├── scripts/evaluate.py
├── src/
│   ├── data/dataset.py
│   ├── train/lora.py
│   ├── eval/metrics.py
│   ├── inference/compare.py
│   ├── api/main.py
│   └── ui/app.py
├── results/sample/          # committed findings
├── tests/
├── Dockerfile
└── docker-compose.yml
```

## Hardware notes

| Path | Needs |
|------|--------|
| Demo UI / API (`sample` mode) | Just Python deps; no GPU, no model download |
| Smoke train | ~2–4 GB RAM minimum; CPU OK but slow; downloads TinyLlama once |
| Full train | GPU strongly recommended (4+ GB VRAM); longer run |

This laptop environment often runs **CPU-only PyTorch**. Prefer `--smoke` locally and rely on committed `results/sample/` for portfolio demos.

## License

MIT
