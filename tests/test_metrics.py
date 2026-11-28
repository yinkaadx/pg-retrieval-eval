import pytest

from pg_retrieval_eval.metrics import (
    first_relevant_rank,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
    summarise,
)


def test_recall_at_k_single_relevant():
    ranked = ["a", "b", "c"]
    assert recall_at_k(ranked, ["b"], 1) == 0.0
    assert recall_at_k(ranked, ["b"], 2) == 1.0


def test_recall_at_k_multiple_relevant():
    ranked = ["a", "x", "b", "y"]
    assert recall_at_k(ranked, ["a", "b"], 1) == 0.5
    assert recall_at_k(ranked, ["a", "b"], 3) == 1.0
    assert recall_at_k(ranked, {"a", "z"}, 10) == 0.5


def test_recall_short_list_and_errors():
    assert recall_at_k([], ["a"], 5) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], [], 1)
    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], 0)


def test_hit_at_k():
    assert hit_at_k(["a", "b"], ["b", "c"], 1) == 0.0
    assert hit_at_k(["a", "b"], ["b", "c"], 2) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], ["a"]) == 1.0
    assert reciprocal_rank(["a", "b", "c"], ["c"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b", "c"], ["z"]) == 0.0
    assert reciprocal_rank(["a", "b", "c"], ["b", "c"]) == 0.5
    assert reciprocal_rank(["a", "b", "c"], ["c"], cutoff=2) == 0.0
    assert first_relevant_rank(["a", "b"], ["b"]) == 2
    assert first_relevant_rank(["a", "b"], ["q"]) is None


def test_summarise_means_over_gold_and_missing_runs_count_as_zero():
    gold = {"q1": ["a"], "q2": ["b", "c"], "q3": ["d"]}
    runs = {"q1": ["a", "x"], "q2": ["x", "c", "b"]}  # q3 has no run
    m = summarise(runs, gold, ks=(1, 3), mrr_cutoff=10)
    assert m["recall@1"] == pytest.approx((1 + 0 + 0) / 3)
    assert m["recall@3"] == pytest.approx((1 + 1 + 0) / 3)
    assert m["hit@1"] == pytest.approx(1 / 3)
    assert m["mrr@10"] == pytest.approx((1 + 0.5 + 0) / 3)


def test_summarise_empty_gold():
    with pytest.raises(ValueError):
        summarise({}, {})
