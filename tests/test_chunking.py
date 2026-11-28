import pytest

from pg_retrieval_eval.chunking import chunk_document, chunk_text, content_hash, split_sentences


def test_split_sentences_basic():
    assert split_sentences("One. Two!  Three?\nFour.") == ["One.", "Two!", "Three?", "Four."]


def test_split_keeps_decimal_numbers_together():
    assert split_sentences("Rate is 0.45 per km. Next.") == ["Rate is 0.45 per km.", "Next."]


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n ") == []


def test_short_text_is_one_chunk():
    assert chunk_text("A short note. Another line.", max_words=50) == ["A short note. Another line."]


def test_word_budget_respected_and_overlap_applied():
    text = " ".join(f"Sentence number {i} has five." for i in range(10))  # 5 words each
    chunks = chunk_text(text, max_words=12, overlap_sentences=1)
    assert all(len(c.split()) <= 12 for c in chunks)
    # Each chunk after the first starts with the last sentence of the previous one.
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.startswith(split_sentences(prev)[-1])
    # Every sentence appears somewhere.
    joined = " ".join(chunks)
    assert all(f"number {i} " in joined for i in range(10))


def test_no_overlap():
    text = "A b c. D e f. G h i. J k l."
    assert chunk_text(text, max_words=6, overlap_sentences=0) == ["A b c. D e f.", "G h i. J k l."]


def test_overlap_never_stalls():
    # Overlap larger than a chunk must still make progress and terminate.
    text = "A b c d e. F g h i j. K l m n o."
    chunks = chunk_text(text, max_words=5, overlap_sentences=3)
    assert chunks == ["A b c d e.", "F g h i j.", "K l m n o."]


def test_long_sentence_split_on_words():
    text = " ".join(["word"] * 25) + "."
    chunks = chunk_text(text, max_words=10, overlap_sentences=0)
    assert [len(c.split()) for c in chunks] == [10, 10, 5]


def test_invalid_arguments():
    with pytest.raises(ValueError):
        chunk_text("x.", max_words=0)
    with pytest.raises(ValueError):
        chunk_text("x.", overlap_sentences=-1)


def test_chunk_document_indexes_and_hash_stable():
    a = chunk_document("d1", " Title  ", "One two. Three four.", max_words=2, overlap_sentences=0)
    b = chunk_document("d1", "Title", "One two. Three four.", max_words=2, overlap_sentences=0)
    assert [c.chunk_index for c in a] == [0, 1]
    assert a[0].title == "Title"
    assert [c.content_hash for c in a] == [c.content_hash for c in b]
    assert len(a[0].content_hash) == 64


def test_hash_depends_on_doc_and_content():
    base = content_hash("d1", "T", "text")
    assert base != content_hash("d2", "T", "text")
    assert base != content_hash("d1", "T", "text!")
    assert base != content_hash("d1", "T2", "text")
