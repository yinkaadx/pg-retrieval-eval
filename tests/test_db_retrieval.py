"""Retrieval on the real corpus. Skips when the database or the model is not available."""

import pytest

from pg_retrieval_eval.db import init_schema
from pg_retrieval_eval.embeddings import HashingEmbedder
from pg_retrieval_eval.evaluate import evaluate
from pg_retrieval_eval.ingest import ingest
from pg_retrieval_eval.retrieve import explain_vector_query, fts_search, vector_search

pytestmark = pytest.mark.db

# Gold questions whose wording shares few keywords with the answer document.
SEMANTIC_CASES = {
    "q-008": "pay-010",  # "wages early because my car broke down" -> salary advances
    "q-025": "pay-031",  # "roll unused vacation days over" -> carrying holiday
    "q-030": "pay-039",  # "jury duty" -> jury service
    "q-039": "pay-059",  # "proof of income for my mortgage" -> salary confirmation letters
}


@pytest.mark.model
def test_vector_search_finds_expected_documents(db, local_embedder, corpus, gold):
    init_schema(db, local_embedder.name, local_embedder.dim)
    ingest(db, local_embedder, corpus)
    questions = {g["id"]: g["question"] for g in gold}
    for qid, expected in SEMANTIC_CASES.items():
        top3 = [h.doc_id for h in vector_search(db, local_embedder, questions[qid], k=3)]
        assert expected in top3, (qid, top3)


@pytest.mark.model
def test_vector_query_uses_hnsw_index(db, local_embedder, corpus):
    init_schema(db, local_embedder.name, local_embedder.dim)
    ingest(db, local_embedder, corpus)
    plan = explain_vector_query(db, local_embedder, "When is payday?")
    assert "chunks_embedding_hnsw" in plan, plan


def test_fts_search_finds_keyword_matches(db, corpus):
    emb = HashingEmbedder()  # FTS does not use embeddings, so no model is needed
    init_schema(db, emb.name, emb.dim)
    ingest(db, emb, corpus)
    hits = fts_search(db, "night shift allowance", k=3, mode="or")
    assert hits and hits[0].doc_id == "pay-016"
    hits = fts_search(db, "jury service summons", k=3, mode="and")
    assert [h.doc_id for h in hits] == ["pay-039"]
    assert fts_search(db, "the and of", k=3) == []  # stop words only


def test_results_are_distinct_documents(db, corpus):
    emb = HashingEmbedder()
    init_schema(db, emb.name, emb.dim)
    ingest(db, emb, corpus)
    for hits in (vector_search(db, emb, "holiday pay", k=10), fts_search(db, "holiday pay", k=10)):
        ids = [h.doc_id for h in hits]
        assert len(ids) == len(set(ids)) == 10


def test_evaluate_writes_report(db, corpus, gold, tmp_path):
    emb = HashingEmbedder()
    init_schema(db, emb.name, emb.dim)
    ingest(db, emb, corpus)
    out = tmp_path / "report.json"
    report = evaluate(db, emb, gold, len(corpus), out)
    assert out.exists()
    assert set(report["methods"]) == {"pgvector_hnsw_cosine", "fts_or_ts_rank_cd", "fts_and_websearch"}
    for res in report["methods"].values():
        m = res["metrics"]
        assert 0.0 <= m["recall@1"] <= m["recall@5"] <= m["recall@10"] <= 1.0
        assert 0.0 <= m["mrr@10"] <= 1.0
        assert len(res["per_question"]) == len(gold)
