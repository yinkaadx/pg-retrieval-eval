import os
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TEST_SCHEMA = "pgre_test"
# In CI the integration job sets PGRE_REQUIRE_DB=1 so a missing database or
# model fails the build instead of skipping quietly.
REQUIRE = os.environ.get("PGRE_REQUIRE_DB") == "1"


def _skip_or_fail(reason: str):
    if REQUIRE:
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="session")
def database_url() -> str:
    from pg_retrieval_eval.config import DEFAULT_DATABASE_URL

    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


@pytest.fixture()
def db(database_url):
    """A connection in a throwaway schema. Skips cleanly when the database is not up."""
    psycopg = pytest.importorskip("psycopg")
    from pg_retrieval_eval.db import connect, reset

    try:
        conn = connect(database_url, schema=TEST_SCHEMA, connect_timeout=3)
    except psycopg.OperationalError as exc:
        _skip_or_fail(f"PostgreSQL with pgvector is not reachable: {exc.__class__.__name__}")
    reset(conn)
    yield conn
    conn.execute(f"DROP SCHEMA IF EXISTS {TEST_SCHEMA} CASCADE")
    conn.close()


@pytest.fixture(scope="session")
def local_embedder():
    """The real local model. Skips cleanly when it cannot be loaded (for example, offline)."""
    pytest.importorskip("sentence_transformers")
    from pg_retrieval_eval.embeddings import LocalEmbedder

    try:
        return LocalEmbedder()
    except Exception as exc:  # network or cache problems
        _skip_or_fail(f"local embedding model could not load: {exc.__class__.__name__}")


@pytest.fixture(scope="session")
def corpus():
    from pg_retrieval_eval.ingest import load_corpus

    return load_corpus(DATA_DIR / "corpus.jsonl")


@pytest.fixture(scope="session")
def gold():
    from pg_retrieval_eval.evaluate import load_gold

    return load_gold(DATA_DIR / "gold.jsonl")
