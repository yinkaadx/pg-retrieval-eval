"""Sentence aware chunking with a word budget and sentence overlap."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_index: int
    title: str
    content: str

    @property
    def content_hash(self) -> str:
        return content_hash(self.doc_id, self.title, self.content)


def content_hash(doc_id: str, title: str, content: str) -> str:
    """Stable SHA 256 key for a chunk. The same input always gives the same key."""
    payload = "\x1f".join((doc_id, title, content)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalise(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    text = normalise(text)
    if not text:
        return []
    return [s for s in _SENTENCE_END.split(text) if s]


def _split_long_sentence(sentence: str, max_words: int) -> list[str]:
    words = sentence.split(" ")
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def chunk_text(text: str, max_words: int = 60, overlap_sentences: int = 1) -> list[str]:
    """Group whole sentences into chunks of at most ``max_words`` words.

    Consecutive chunks share ``overlap_sentences`` sentences so that an answer
    that spans a boundary is still found. A single sentence longer than the
    budget is split on word boundaries.
    """
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must not be negative")

    sentences: list[str] = []
    for s in split_sentences(text):
        if len(s.split(" ")) > max_words:
            sentences.extend(_split_long_sentence(s, max_words))
        else:
            sentences.append(s)
    if not sentences:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(sentences):
        end = start
        words = 0
        while end < len(sentences):
            n = len(sentences[end].split(" "))
            if end > start and words + n > max_words:
                break
            words += n
            end += 1
        chunks.append(" ".join(sentences[start:end]))
        if end >= len(sentences):
            break
        # Step forward, keeping the overlap but always making progress.
        start = max(start + 1, end - overlap_sentences)
    return chunks


def chunk_document(
    doc_id: str, title: str, text: str, max_words: int = 60, overlap_sentences: int = 1
) -> list[Chunk]:
    return [
        Chunk(doc_id=doc_id, chunk_index=i, title=normalise(title), content=c)
        for i, c in enumerate(chunk_text(text, max_words, overlap_sentences))
    ]
