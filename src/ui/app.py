"""Streamlit before/after compare UI for TuneLab."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.compare import CompareEngine

st.set_page_config(
    page_title="TuneLab — Fine-Tune Lab",
    page_icon="T",
    layout="wide",
)


@st.cache_resource
def get_engine() -> CompareEngine:
    return CompareEngine()


def main() -> None:
    st.title("TuneLab")
    st.caption(
        "LoRA fine-tuning lab — compare base vs tuned support-ticket replies. "
        "Default demo uses committed sample findings (no GPU required)."
    )

    engine = get_engine()
    metrics = engine.metrics()
    agg = metrics.get("aggregate", {})
    delta = metrics.get("delta", {})

    st.subheader("Sample results (committed)")
    c1, c2, c3 = st.columns(3)
    for col, key, label in (
        (c1, "exact_match", "Exact match"),
        (c2, "token_f1", "Token F1"),
        (c3, "rouge_l", "ROUGE-L"),
    ):
        base = agg.get("base", {}).get(key, 0)
        tuned = agg.get("tuned", {}).get(key, 0)
        d = delta.get(key, tuned - base)
        col.metric(label, f"{tuned:.3f}", f"{d:+.3f} vs base ({base:.3f})")

    with st.expander("Run metadata"):
        st.json(
            {
                "model_id": metrics.get("model_id"),
                "method": metrics.get("method"),
                "split": metrics.get("split"),
                "notes": metrics.get("notes"),
                "inference_mode": engine.mode,
            }
        )

    st.divider()
    tab_examples, tab_custom = st.tabs(["Sample tickets", "Custom ticket"])

    examples = engine.list_examples()
    labels = {
        e["ticket_id"]: f"{e['ticket_id']} · {e.get('category')} · {e.get('subject')}"
        for e in examples
    }

    with tab_examples:
        ticket_id = st.selectbox(
            "Ticket",
            options=list(labels.keys()),
            format_func=lambda tid: labels[tid],
        )
        if st.button("Compare", type="primary", key="compare_sample"):
            result = engine.compare_ticket(ticket_id)
            _render_compare(result)

    with tab_custom:
        col_a, col_b = st.columns(2)
        with col_a:
            category = st.selectbox(
                "Category",
                ["billing", "technical", "account", "product"],
            )
            priority = st.selectbox("Priority", ["low", "medium", "high"])
        with col_b:
            subject = st.text_input("Subject", "Cannot access dashboard")
        message = st.text_area(
            "Customer message",
            "I keep getting an error when opening the dashboard after login.",
            height=120,
        )
        if st.button("Compare custom", type="primary", key="compare_custom"):
            result = engine.compare_custom(category, priority, subject, message)
            _render_compare(result)


def _render_compare(result: dict) -> None:
    st.markdown(f"**Ticket:** `{result.get('ticket_id')}` · **Category:** {result.get('category')}")
    st.info(result.get("customer_message", ""))
    left, right = st.columns(2)
    with left:
        st.markdown("### Base (before)")
        st.write(result.get("base_reply", ""))
        if "base_scores" in result:
            st.caption(
                f"F1={result['base_scores']['token_f1']:.3f} · "
                f"ROUGE-L={result['base_scores']['rouge_l']:.3f}"
            )
    with right:
        st.markdown("### Tuned (after LoRA)")
        st.write(result.get("tuned_reply", ""))
        if "tuned_scores" in result:
            st.caption(
                f"F1={result['tuned_scores']['token_f1']:.3f} · "
                f"ROUGE-L={result['tuned_scores']['rouge_l']:.3f}"
            )
    if result.get("ideal_reply"):
        with st.expander("Ideal / reference reply"):
            st.write(result["ideal_reply"])
    if result.get("note"):
        st.caption(result["note"])


if __name__ == "__main__":
    main()
