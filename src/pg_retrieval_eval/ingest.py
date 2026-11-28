"""Idempotent ingestion keyed on a content hash.

Running ingestion again on the same corpus inserts nothing and embeds nothing.
A changed document gets its new chunks inserted and its stale chunks removed.
The UNIQUE constraint on content_hash makes duplicates impossible even if two
runs overlap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import psycopg

from .chunking import Chunk, chunk_document
from .embeddings import Embedder


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass
class IngestStats:
    documents: int = 0
    chunks_seen: int = 0
    inserted: int = 0
    unchanged: int = 0
    deleted_stale: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


def load_corpus(path: Path) -> list[Document]:
    docs: list[Document] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                docs.append(Document(id=row["id"], title=row["title"], text=row["text"]))
    ids = [d.id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("corpus has duplicate document ids")
    return docs


def embedding_text(chunk: Chunk) -> str:
    """The exact text that is embedded: title first, then the chunk."""
    return f"{chunk.title}. {chunk.content}"


def ingest(
    conn: psycopg.Connection,
    embedder: Embedder,
    documents: Iterable[Document],
    max_words: int = 60,
    overlap_sentences: int = 1,
    prune: bool = True,
) -> IngestStats:
    stats = IngestStats()
    docs = list(documents)
    with conn.transaction():
        for doc in docs:
            stats.documents += 1
            chunks = chunk_document(doc.id, doc.title, doc.text, max_words, overlap_sentences)
            stats.chunks_seen += len(chunks)
            wanted = {c.content_hash: c for c in chunks}

            existing = {
                r[0]
                for r in conn.execute(
                    "SELECT content_hash FROM chunks WHERE doc_id = %s", (doc.id,)
                ).fetchall()
            }
            new = [c for h, c in wanted.items() if h not in existing]
            stats.unchanged += len(wanted) - len(new)

            if new:
                vectors = embedder.embed_documents([embedding_text(c) for c in new])
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO chunks
                            (doc_id, chunk_index, title, content, content_hash, embedder, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (content_hash) DO NOTHING
                        """,
                        [
                            (c.doc_id, c.chunk_index, c.title, c.content, c.content_hash,
                             embedder.name, np.asarray(v, dtype=np.float32))
                            for c, v in zip(new, vectors)
                        ],
                    )
                    # rowcount after executemany is the total across all rows.
                    stats.inserted += max(cur.rowcount, 0)

            stale = existing - set(wanted)
            if stale:
                cur = conn.execute(
                    "DELETE FROM chunks WHERE doc_id = %s AND content_hash = ANY(%s)",
                    (doc.id, list(stale)),
                )
                stats.deleted_stale += cur.rowcount

        if prune:
            cur = conn.execute(
                "DELETE FROM chunks WHERE NOT (doc_id = ANY(%s))", ([d.id for d in docs],)
            )
            stats.deleted_stale += cur.rowcount
    return stats


def count_rows(conn: psycopg.Connection) -> int:
    return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
