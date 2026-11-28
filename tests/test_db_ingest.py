"""Integration tests on the real database. They skip when PostgreSQL is not reachable."""

import numpy as np
import pytest

from pg_retrieval_eval.db import init_schema
from pg_retrieval_eval.embeddings import HashingEmbedder
from pg_retrieval_eval.ingest import Document, count_rows, ingest

pytestmark = pytest.mark.db


class CountingEmbedder(HashingEmbedder):
    def __init__(self, dim=384):
        super().__init__(dim)
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += len(texts)
        return super().embed_documents(texts)


def test_reingest_never_duplicates(db, corpus):
    emb = CountingEmbedder()
    init_schema(db, emb.name, emb.dim)

    first = ingest(db, emb, corpus)
    rows_after_first = count_rows(db)
    embedded_first = emb.calls
    assert first.inserted == rows_after_first == first.chunks_seen > len(corpus)

    second = ingest(db, emb, corpus)
    assert second.inserted == 0
    assert second.unchanged == first.chunks_seen
    assert second.deleted_stale == 0
    assert count_rows(db) == rows_after_first
    assert emb.calls == embedded_first  # nothing was embedded again


def test_unique_constraint_blocks_duplicate_hash(db):
    psycopg = pytest.importorskip("psycopg")
    emb = HashingEmbedder()
    init_schema(db, emb.name, emb.dim)
    ingest(db, emb, [Document("d1", "Title", "Some text here.")])
    row = db.execute(
        "SELECT doc_id, chunk_index, title, content, content_hash, embedder, embedding FROM chunks"
    ).fetchone()
    with pytest.raises(psycopg.errors.UniqueViolation):
        db.execute(
            "INSERT INTO chunks (doc_id, chunk_index, title, content, content_hash, embedder, embedding)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s)",
            row,
        )
    assert count_rows(db) == 1


def test_changed_document_replaces_stale_chunks(db):
    emb = HashingEmbedder()
    init_schema(db, emb.name, emb.dim)
    ingest(db, emb, [Document("d1", "T", "Old wording."), Document("d2", "T", "Keep me.")])
    stats = ingest(db, emb, [Document("d1", "T", "New wording."), Document("d2", "T", "Keep me.")])
    assert (stats.inserted, stats.unchanged, stats.deleted_stale) == (1, 1, 1)
    contents = sorted(r[0] for r in db.execute("SELECT content FROM chunks").fetchall())
    assert contents == ["Keep me.", "New wording."]

    # A document removed from the corpus is pruned.
    stats = ingest(db, emb, [Document("d2", "T", "Keep me.")])
    assert stats.deleted_stale == 1
    assert count_rows(db) == 1


def test_mixing_embedders_is_refused(db):
    init_schema(db, "hashing:384", 384)
    with pytest.raises(RuntimeError):
        init_schema(db, "local:other-model", 384)


def test_hnsw_and_gin_indexes_exist(db):
    emb = HashingEmbedder()
    init_schema(db, emb.name, emb.dim)
    defs = dict(
        db.execute(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks'"
            " AND schemaname = current_schema()"
        ).fetchall()
    )
    assert "USING hnsw (embedding vector_cosine_ops)" in defs["chunks_embedding_hnsw"]
    assert "USING gin (tsv)" in defs["chunks_tsv_gin"]
    stored = db.execute("SELECT embedding FROM chunks LIMIT 1").fetchone()
    assert stored is None or isinstance(stored[0], np.ndarray)
