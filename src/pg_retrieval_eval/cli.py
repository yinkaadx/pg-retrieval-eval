"""pgre: ingest a corpus into PostgreSQL with pgvector and measure retrieval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_settings
from .db import connect, init_schema, reset
from .embeddings import get_embedder
from .evaluate import evaluate, format_table, load_gold
from .ingest import count_rows, ingest, load_corpus
from .retrieve import fts_search, vector_search


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pgre", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="chunk, embed and upsert the corpus")
    p_eval = sub.add_parser("eval", help="run the gold set and write results/report.json")
    p_eval.add_argument("--out", default=None, help="report path")
    p_all = sub.add_parser("all", help="ingest then eval")
    p_all.add_argument("--out", default=None, help="report path")
    p_search = sub.add_parser("search", help="ask one question")
    p_search.add_argument("question")
    p_search.add_argument("-k", type=int, default=5)
    p_search.add_argument("--method", choices=["vector", "fts"], default="vector")
    sub.add_parser("reset", help="drop the tables")
    args = parser.parse_args(argv)

    s = load_settings()
    conn = connect(s.database_url)

    if args.cmd == "reset":
        reset(conn)
        print("tables dropped")
        return 0

    embedder = get_embedder(s)
    init_schema(conn, embedder.name, embedder.dim)
    docs = load_corpus(s.data_dir / "corpus.jsonl")

    if args.cmd in ("ingest", "all"):
        stats = ingest(conn, embedder, docs, s.chunk_max_words, s.chunk_overlap_sentences)
        print("ingest", json.dumps(stats.as_dict()), "rows_in_table", count_rows(conn))

    if args.cmd in ("eval", "all"):
        out = s.results_dir / "report.json" if args.out is None else Path(args.out)
        report = evaluate(conn, embedder, load_gold(s.data_dir / "gold.jsonl"), len(docs), out)
        print(format_table(report))
        print(f"vector_index_used={report['vector_index_used']} report={out}")

    if args.cmd == "search":
        hits = (
            vector_search(conn, embedder, args.question, args.k)
            if args.method == "vector"
            else fts_search(conn, args.question, args.k)
        )
        titles = dict(
            conn.execute("SELECT DISTINCT ON (doc_id) doc_id, title FROM chunks").fetchall()
        )
        for i, h in enumerate(hits, 1):
            print(f"{i}. {h.doc_id}  {h.score:.3f}  {titles.get(h.doc_id, '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
