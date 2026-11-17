"""Locate, build, and measure one index per embedding configuration."""

import json
from collections.abc import Callable
from pathlib import Path

from clef_rag.config import RagError
from clef_rag.harness.config import EmbeddingConfig, HarnessConfig
from clef_rag.index import Index
from clef_rag.ingest import ingest
from clef_rag.models import LocalModels


def index_dir_for(config: HarnessConfig, embedding: EmbeddingConfig) -> Path:
    """Full-size embeddings use the shared index; truncated ones get a variant beside it."""
    if embedding.dimensions is None:
        return config.index_dir
    return config.index_dir / "variants" / embedding.slug


def needs_ingest(config: HarnessConfig, embedding: EmbeddingConfig) -> bool:
    directory = index_dir_for(config, embedding)
    try:
        with Index(directory) as index:
            manifest = index.manifest
    except RagError:
        return True
    return (
        manifest["embedding_model"] != embedding.model
        or manifest.get("embedding_dimensions") != embedding.dimensions
    )


def base_snapshot(config: HarnessConfig) -> Path | None:
    """Return the catalog snapshot of the base index so variants never refetch it."""
    pointer = config.index_dir / "current.json"
    if not pointer.is_file():
        return None
    generation = json.loads(pointer.read_text())["generation"]
    manifest = json.loads((config.index_dir / generation / "manifest.json").read_text())
    snapshot = Path(manifest["catalog_snapshot"])
    return snapshot if snapshot.is_file() else None


def build_index(
    config: HarnessConfig, embedding: EmbeddingConfig, progress: Callable[[str], None]
) -> dict:
    """Ingest the corpus for an embedding configuration and return the manifest.

    Variants reuse the base index's extraction and full-size embedding caches, so only
    Chroma insertion is repeated when the base index already exists.
    """
    directory = index_dir_for(config, embedding)
    return ingest(
        config.data_dir,
        directory,
        LocalModels(),
        html_file=base_snapshot(config) if directory != config.index_dir else None,
        progress=progress,
        dimensions=embedding.dimensions,
        cache_dir=config.index_dir,
    )


TRANSIENT_SUFFIXES: tuple[str, ...] = (".snapshot", "-journal", "-wal", "-shm")


def index_size_bytes(index: Index) -> int:
    """Measure the persistent Chroma files, excluding transient copies and journals."""
    return sum(
        p.stat().st_size
        for p in (index.root / "chroma").rglob("*")
        if p.is_file() and not p.name.endswith(TRANSIENT_SUFFIXES)
    )
