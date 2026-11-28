# pg-retrieval-eval

Semantic search inside PostgreSQL, measured. This project chunks a set of documents, turns each chunk into an embedding, stores it in PostgreSQL with the pgvector extension behind an HNSW index, and then checks how well it finds the right document for 40 labelled questions. The same questions are run against plain PostgreSQL full text search, so the two approaches can be compared on equal terms.

Author: Yinka Aderibigbe. License: MIT.

## The corpus is synthetic

The 62 documents in `data/corpus.jsonl` are payroll policy FAQs for a fictional employer, Alderbank Works. I wrote them for this project. They describe no real company and no real policy. The 40 questions in `data/gold.jsonl` were written to sound like an employee asking in their own words, and each one is labelled with the id of the document (or documents) that answers it. Five questions have two correct documents.

## Run it in 3 commands

You need Docker and Python 3.11 or newer.

```bash
docker compose up -d
pip install -e ".[dev]"
pgre all
```

`pgre all` creates the table, ingests the corpus, runs the evaluation, prints a results table and writes `results/report.json`. The first run downloads the embedding model (about 90 MB). Then run the tests with `pytest`.

On Linux, `pip install torch --index-url https://download.pytorch.org/whl/cpu` before the second command avoids a large GPU download.

Other commands: `pgre search "Do I get paid more for night shifts?"`, `pgre search "night shift" --method fts`, `pgre ingest`, `pgre reset`.

## Results

Measured on 28 November 2026 on a CPU machine, using the compose database in this repository (PostgreSQL 16.16, pgvector 0.8.7), embedding model `all-MiniLM-L6-v2` (384 dimensions). 62 documents became 94 chunks; 40 questions; 45 relevant labels. The full output, with the ranked list for every question, is in [`results/report.json`](results/report.json).

| Method | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | median latency (ms) |
|---|---|---|---|---|---|---|
| pgvector, HNSW, cosine | 0.7375 | 0.9250 | 0.9625 | 1.0000 | 0.8717 | 9.75 |
| Full text search, any term, ranked by ts_rank_cd | 0.4625 | 0.7875 | 0.8500 | 0.8750 | 0.6737 | 0.67 |
| Full text search, every term required (websearch_to_tsquery) | 0.0625 | 0.0625 | 0.0625 | 0.0625 | 0.0750 | 0.24 |

What the numbers say:

1. Embedding search put a correct document first for 31 of 40 questions, and in the top five for all 40.
2. Keyword search with any term allowed is a fair baseline and did reasonably well, but for 4 questions the correct document was not in its top 10 at all, because the asker used different words from the document (for example "annual leave" against a document about "holiday", or "grandmother" against "grandparent").
3. Keyword search that requires every word fails on natural questions, because almost no document contains every word of a full sentence. It is included to show how much the way a keyword query is built matters.
4. The vector latency includes turning the question into an embedding on the CPU. Timed apart on the same machine, embedding the question took a median of about 9.3 ms and the HNSW query in PostgreSQL about 1.3 ms.

The same recall and MRR values came out of a second run on a separate PostgreSQL 16.15 install with pgvector 0.8.7 built from source. Latency will differ on other machines, and recall can move a little with another model or pgvector version, because HNSW is an approximate index.

## How it works

1. **Chunking** (`chunking.py`). Text is split into sentences and grouped into chunks of at most 60 words, with one sentence of overlap between neighbouring chunks.
2. **Embedding** (`embeddings.py`). One small interface with three providers, picked by `EMBED_PROVIDER`:
   `local` (default) runs `sentence-transformers/all-MiniLM-L6-v2` on your machine, with no key and no cost;
   `openai` calls the OpenAI embeddings API with `dimensions=384`, reading the key from `OPENAI_API_KEY` in the environment;
   `hashing` is a fast deterministic stand in used by the tests.
3. **Storage** (`db.py`). One `chunks` table with a `vector(384)` column, an HNSW index using cosine distance (`m = 16`, `ef_construction = 64`), and a generated `tsvector` column with a GIN index for full text search.
4. **Idempotent ingestion** (`ingest.py`). Every chunk gets a SHA 256 content hash, and `content_hash` has a UNIQUE constraint. Running ingestion again embeds nothing and inserts nothing. If a document changes, its new chunks are added and its old chunks removed. If a document leaves the corpus, its chunks are removed. The table also records which embedder built it and refuses to mix two.
5. **Retrieval** (`retrieve.py`). Top k search returns distinct documents, each ranked by its best chunk. The vector query turns off sequential scans for the query, so the HNSW index is what gets measured; the report stores the query plan to prove it.
6. **Evaluation** (`metrics.py`, `evaluate.py`). recall@k is the share of a question's correct documents found in the top k, averaged over questions. MRR@10 is the average of 1 divided by the rank of the first correct document (0 when none is in the top 10). Hit rate at k is in the report too.

## Tests

```bash
pytest                 # everything; database tests skip cleanly if PostgreSQL is not up
pytest -m "not db"     # pure unit tests, no database needed
```

The suite covers the chunker, the metric functions, the embedding providers (the OpenAI call is tested against a fake server, never a real key), the corpus and gold set, idempotent ingestion, the UNIQUE constraint, stale chunk removal, the indexes, retrieval of expected documents for gold questions, and report writing.

Continuous integration (`.github/workflows/ci.yml`) runs the unit tests on Python 3.11 and 3.12, then an integration job against a `pgvector/pgvector:0.8.7-pg16` service container where a skipped database test counts as a failure, and uploads the evaluation report.

## Configuration

Settings come from environment variables, or from a `.env` file copied from `.env.example`. `DATABASE_URL` defaults to the compose database. `PGRE_PORT` changes the host port if 5432 is taken. The compose password is a local development default; set `POSTGRES_PASSWORD` to change it.

## Project layout

```
data/            corpus.jsonl (62 documents), gold.jsonl (40 questions)
src/pg_retrieval_eval/
                 chunking, embeddings, db, ingest, retrieve, metrics, evaluate, cli
tests/           unit and integration tests
results/         report.json from the measured run
```
