"""Top k retrieval. Every method returns document ids, best first, no repeats.

Chunks are ranked in SQL, then collapsed to documents: a document takes the
rank of its best chunk. More chunks than k are fetched so that k distinct
documents come back even when one document has several matching chunks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import psycopg

from .embeddings import Embedder

CHUNK_FANOUT = 4


@dataclass(frozen=True)
class Hit:
    doc_id: str
    chunk_id: int
    score: float


def _collapse(rows: list[tuple[str, int, float]], k: int) -> list[Hit]:
    seen: set[str] = set()
    hits: list[Hit] = []
    for doc_id, chunk_id, score in rows:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        hits.append(Hit(doc_id, int(chunk_id), float(score)))
        if len(hits) == k:
            break
    return hits


VECTOR_SQL = """
    SELECT doc_id, id, 1 - (embedding <=> %(q)s) AS score
    FROM chunks
    ORDER BY embedding <=> %(q)s
    LIMIT %(n)s
"""


def vector_search(
    conn: psycopg.Connection,
    embedder: Embedder,
    query: str,
    k: int = 10,
    ef_search: int = 100,
    force_index: bool = True,
) -> list[Hit]:
    """Cosine similarity search through the HNSW index.

    On a small table the planner may prefer a sequential scan; ``force_index``
    turns that off for the query so the HNSW index is what is measured.
    """
    q = np.asarray(embedder.embed_query(query), dtype=np.float32)
    with conn.transaction():
        conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
        if force_index:
            conn.execute("SET LOCAL enable_seqscan = off")
        rows = conn.execute(VECTOR_SQL, {"q": q, "n": k * CHUNK_FANOUT}).fetchall()
    return _collapse(rows, k)


def explain_vector_query(conn: psycopg.Connection, embedder: Embedder, query: str, k: int = 10) -> str:
    q = np.asarray(embedder.embed_query(query), dtype=np.float32)
    with conn.transaction():
        conn.execute("SET LOCAL enable_seqscan = off")
        rows = conn.execute("EXPLAIN " + VECTOR_SQL, {"q": q, "n": k * CHUNK_FANOUT}).fetchall()
    return "\n".join(r[0] for r in rows)


# Plain PostgreSQL full text search. ``and`` requires every query term
# (websearch_to_tsquery); ``or`` accepts any term and lets ts_rank_cd order
# the results, which is the fairer keyword baseline for natural questions.
FTS_SQL = {
    "and": "websearch_to_tsquery('english', %(text)s)",
    "or": "to_tsquery('english', NULLIF(replace(plainto_tsquery('english', %(text)s)::text, ' & ', ' | '), ''))",
}


def fts_search(conn: psycopg.Connection, query: str, k: int = 10, mode: str = "or") -> list[Hit]:
    if mode not in FTS_SQL:
        raise ValueError("mode must be 'and' or 'or'")
    sql = f"""
        WITH q AS (SELECT {FTS_SQL[mode]} AS query)
        SELECT c.doc_id, c.id, ts_rank_cd(c.tsv, q.query) AS score
        FROM chunks c, q
        WHERE q.query IS NOT NULL AND c.tsv @@ q.query
        ORDER BY score DESC, c.id
        LIMIT %(n)s
    """
    rows = conn.execute(sql, {"text": query, "n": k * CHUNK_FANOUT}).fetchall()
    return _collapse(rows, k)
