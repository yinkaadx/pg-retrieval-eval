"""Settings read from environment variables only. No secret is ever stored in code."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_DATABASE_URL = "postgresql://retrieval:retrieval@localhost:5432/retrieval"
DEFAULT_LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class Settings:
    database_url: str
    embed_provider: str
    embed_model: str | None
    embed_dim: int
    chunk_max_words: int
    chunk_overlap_sentences: int
    data_dir: Path
    results_dir: Path


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Read KEY=VALUE lines from .env. Variables already set in the shell win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        database_url=os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL),
        embed_provider=os.environ.get("EMBED_PROVIDER", "local").strip().lower(),
        embed_model=os.environ.get("EMBED_MODEL") or None,
        embed_dim=int(os.environ.get("EMBED_DIM", "384")),
        chunk_max_words=int(os.environ.get("CHUNK_MAX_WORDS", "60")),
        chunk_overlap_sentences=int(os.environ.get("CHUNK_OVERLAP_SENTENCES", "1")),
        data_dir=Path(os.environ.get("DATA_DIR", DEFAULT_DATA_DIR)),
        results_dir=Path(os.environ.get("RESULTS_DIR", DEFAULT_RESULTS_DIR)),
    )
