"""Runs every retrieval method on the gold set and writes a JSON report."""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Callable

import psycopg

from . import __version__
from .db import server_versions
from .embeddings import Embedder
from .ingest import count_rows
from .metrics import first_relevant_rank, summarise
from .retrieve import Hit, explain_vector_query, fts_search, vector_search

KS = (1, 3, 5, 10)
MRR_CUTOFF = 10


def load_gold(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("gold set has duplicate question ids")
    return rows


def _run_method(search: Callable[[str], list[Hit]], gold: list[dict]) -> dict:
    runs: dict[str, list[str]] = {}
    per_question = []
    latencies = []
    for row in gold:
        t0 = time.perf_counter()
        hits = search(row["question"])
        latencies.append((time.perf_counter() - t0) * 1000)
        docs = [h.doc_id for h in hits]
        runs[row["id"]] = docs
        per_question.append(
            {
                "id": row["id"],
                "question": row["question"],
                "relevant": row["relevant"],
                "retrieved": docs,
                "first_relevant_rank": first_relevant_rank(docs, row["relevant"]),
            }
        )
    gold_map = {r["id"]: r["relevant"] for r in gold}
    metrics = summarise(runs, gold_map, KS, MRR_CUTOFF)
    metrics = {k: round(v, 4) for k, v in metrics.items()}
    metrics["median_latency_ms"] = round(median(latencies), 2)
    return {"metrics": metrics, "per_question": per_question}


def evaluate(
    conn: psycopg.Connection,
    embedder: Embedder,
    gold: list[dict],
    corpus_docs: int,
    out_path: Path | None = None,
) -> dict:
    k = max(KS)
    if not gold:
        raise ValueError("gold set is empty")
    # Warm up the model and the connection so the first question's latency is fair.
    vector_search(conn, embedder, gold[0]["question"], k)

    plan = explain_vector_query(conn, embedder, gold[0]["question"], k)
    methods = {
        "pgvector_hnsw_cosine": _run_method(lambda q: vector_search(conn, embedder, q, k), gold),
        "fts_or_ts_rank_cd": _run_method(lambda q: fts_search(conn, q, k, mode="or"), gold),
        "fts_and_websearch": _run_method(lambda q: fts_search(conn, q, k, mode="and"), gold),
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "environment": {
            **server_versions(conn),
            "python": platform.python_version(),
            "embedder": embedder.name,
            "dim": embedder.dim,
        },
        "data": {
            "corpus_documents": corpus_docs,
            "chunks_in_table": count_rows(conn),
            "gold_questions": len(gold),
            "relevant_labels": sum(len(r["relevant"]) for r in gold),
        },
        "settings": {"ks": list(KS), "mrr_cutoff": MRR_CUTOFF, "hnsw_ef_search": 100},
        "vector_index_used": "chunks_embedding_hnsw" in plan,
        "vector_query_plan": plan.splitlines(),
        "methods": methods,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def format_table(report: dict) -> str:
    cols = [f"recall@{k}" for k in KS] + [f"mrr@{MRR_CUTOFF}", "median_latency_ms"]
    header = "| method | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    lines = [header, sep]
    for name, res in report["methods"].items():
        m = res["metrics"]
        lines.append(f"| {name} | " + " | ".join(str(m[c]) for c in cols) + " |")
    return "\n".join(lines)
