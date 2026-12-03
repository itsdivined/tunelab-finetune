"""Tests for evaluation metrics."""

from __future__ import annotations

import pytest

from src.eval.metrics import exact_match, evaluate_pairs, rouge_l, token_f1


def test_exact_match_normalized():
    assert exact_match("Hello World", "hello   world") == 1.0
    assert exact_match("Hello", "Goodbye") == 0.0


def test_token_f1_overlap():
    score = token_f1("refund the duplicate charge today", "refund the duplicate payment")
    assert 0.0 < score < 1.0
    assert token_f1("alpha beta", "alpha beta") == 1.0
    assert token_f1("", "something") == 0.0


def test_rouge_l_identical():
    text = "I've opened a billing review and will refund the extra payment."
    assert rouge_l(text, text) == 1.0


def test_rouge_l_partial():
    score = rouge_l(
        "I'll refund the payment within two days",
        "I've refunded the payment within three days",
    )
    assert score > 0.4


def test_evaluate_pairs_aggregate():
    result = evaluate_pairs(
        predictions=["hello world", "foo"],
        references=["hello world", "bar"],
        ids=["a", "b"],
    )
    assert result["aggregate"]["exact_match"] == 0.5
    assert len(result["examples"]) == 2
    assert result["examples"][0]["id"] == "a"


def test_evaluate_pairs_length_mismatch():
    with pytest.raises(ValueError):
        evaluate_pairs(["a"], ["a", "b"])
