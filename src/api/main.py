"""FastAPI inference + metrics endpoints for TuneLab."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import __version__
from src.inference.compare import CompareEngine

app = FastAPI(
    title="TuneLab API",
    description="LoRA fine-tune lab — compare base vs tuned support-ticket replies",
    version=__version__,
)


class CustomCompareRequest(BaseModel):
    category: str = Field(examples=["billing"])
    priority: str = Field(examples=["high"])
    subject: str = Field(examples=["Charged twice"])
    customer_message: str = Field(examples=["I was billed twice this month."])


@lru_cache(maxsize=1)
def get_engine() -> CompareEngine:
    return CompareEngine()


@app.get("/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "version": __version__,
        "inference_mode": engine.mode,
    }


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    return get_engine().metrics()


@app.get("/examples")
def examples() -> dict[str, Any]:
    return {"examples": get_engine().list_examples()}


@app.get("/compare/{ticket_id}")
def compare_ticket(ticket_id: str) -> dict[str, Any]:
    try:
        return get_engine().compare_ticket(ticket_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/compare")
def compare_custom(body: CustomCompareRequest) -> dict[str, Any]:
    return get_engine().compare_custom(
        category=body.category,
        priority=body.priority,
        subject=body.subject,
        customer_message=body.customer_message,
    )
