"""Connection and schema. One table holds chunks, their embeddings and a tsvector."""

from __future__ import annotations

import re

import psycopg
from pgvector.psycopg import register_vector

_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


def connect(database_url: str, schema: str | None = None, connect_timeout: int = 5) -> psycopg.Connection:
    """Open a connection, make sure the vector extension exists, and register the type.

    ``schema`` puts every table in a separate schema; the tests use this so they
    never touch the main tables.
    """
    conn = psycopg.connect(database_url, connect_timeout=connect_timeout, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    if schema:
        if not _IDENT.match(schema):
            raise ValueError(f"invalid schema name {schema!r}")
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        conn.execute(f"SET search_path TO {schema}, public")
    register_vector(conn)
    return conn


def schema_sql(dim: int) -> list[str]:
    if not 1 <= dim <= 2000:
        raise ValueError("HNSW indexes on the vector type support 1 to 2000 dimensions")
    return [
        """
        CREATE TABLE IF NOT EXISTS pgre_meta (
            key   text PRIMARY KEY,
            value text NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id            bigserial PRIMARY KEY,
            doc_id        text        NOT NULL,
            chunk_index   integer     NOT NULL,
            title         text        NOT NULL,
            content       text        NOT NULL,
            content_hash  char(64)    NOT NULL,
            embedder      text        NOT NULL,
            embedding     vector({dim}) NOT NULL,
            tsv           tsvector GENERATED ALWAYS AS
                          (to_tsvector('english', title || ' ' || content)) STORED,
            created_at    timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT chunks_content_hash_key UNIQUE (content_hash)
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
            ON chunks USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """,
        "CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv)",
        "CREATE INDEX IF NOT EXISTS chunks_doc_id ON chunks (doc_id)",
    ]


def init_schema(conn: psycopg.Connection, embedder_name: str, dim: int) -> None:
    """Create the tables once and refuse to mix embedders in one table."""
    for stmt in schema_sql(dim):
        conn.execute(stmt)
    row = conn.execute("SELECT value FROM pgre_meta WHERE key = 'embedder'").fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO pgre_meta (key, value) VALUES ('embedder', %s), ('dim', %s)",
            (embedder_name, str(dim)),
        )
    elif row[0] != embedder_name:
        raise RuntimeError(
            f"chunks were built with {row[0]!r} but the current embedder is {embedder_name!r}; "
            "run `pgre reset` first"
        )


def reset(conn: psycopg.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute("DROP TABLE IF EXISTS pgre_meta")


def server_versions(conn: psycopg.Connection) -> dict[str, str]:
    pg = conn.execute("SHOW server_version").fetchone()[0]
    vec = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    return {"postgres": pg, "pgvector": vec[0] if vec else "not installed"}
