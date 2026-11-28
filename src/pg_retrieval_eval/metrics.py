"""Retrieval metrics on ranked lists of document ids."""

from __future__ import annotations

from statistics import mean
from typing import Iterable, Mapping, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Share of the relevant documents that appear in the top k."""
    if k < 1:
        raise ValueError("k must be at least 1")
    rel = set(relevant)
    if not rel:
        raise ValueError("a gold question needs at least one relevant document")
    return len(rel.intersection(retrieved[:k])) / len(rel)


def hit_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if any relevant document is in the top k, else 0.0."""
    if k < 1:
        raise ValueError("k must be at least 1")
    rel = set(relevant)
    return 1.0 if any(d in rel for d in retrieved[:k]) else 0.0


def first_relevant_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> int | None:
    rel = set(relevant)
    for i, d in enumerate(retrieved, start=1):
        if d in rel:
            return i
    return None


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str], cutoff: int | None = None) -> float:
    """1 / rank of the first relevant document, 0.0 if none within the cutoff."""
    ranked = retrieved[:cutoff] if cutoff else retrieved
    rank = first_relevant_rank(ranked, relevant)
    return 1.0 / rank if rank else 0.0


def summarise(
    runs: Mapping[str, Sequence[str]],
    gold: Mapping[str, Iterable[str]],
    ks: Sequence[int] = (1, 3, 5, 10),
    mrr_cutoff: int = 10,
) -> dict[str, float]:
    """Mean metrics over every gold question. A question with no run counts as all zeros."""
    if not gold:
        raise ValueError("gold set is empty")
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = mean(recall_at_k(runs.get(q, []), rel, k) for q, rel in gold.items())
        out[f"hit@{k}"] = mean(hit_at_k(runs.get(q, []), rel, k) for q, rel in gold.items())
    out[f"mrr@{mrr_cutoff}"] = mean(
        reciprocal_rank(runs.get(q, []), rel, mrr_cutoff) for q, rel in gold.items()
    )
    return out
