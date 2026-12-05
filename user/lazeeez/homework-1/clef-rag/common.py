"""Shared paths and corpus loading for the CLEF RAG experiments.

Everything here reads the starter's index; nothing under homework_1/ is modified.
Run scripts from homework_1/clef-rag/ with its environment, e.g.:

    cd homework_1/clef-rag
    uv run --no-sync python ../../user/lazeeez/homework-1/clef-rag/experiments.py
"""

import json
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
CLEF = REPO / "homework_1" / "clef-rag"
INDEX = CLEF / "index"
RESULTS = HERE / "results"
EVAL = HERE / "eval"
PILOT = CLEF / "eval" / "questions.json"
CHAT_MODEL = "gemma3:4b"  # Allowed model that fits a 6 GB GPU; see README.


def open_index(index_dir: Path = INDEX):
    from clef_rag.index import Index

    return Index(index_dir)


def load_corpus(index, cache_dir: Path | None = None):
    """Return every indexed passage in the starter's retrieval order, plus its vector.

    The order matches Retriever.search over the whole catalog, which matters because
    BM25 ties are broken by position. The cache lives in the (git-ignored) index folder.
    """
    from clef_rag.catalog import list_documents

    cache_dir = cache_dir or index.directory / "experiment-cache"
    generation = index.manifest["generation"]
    cache = cache_dir / f"corpus-{generation}.npz"
    meta_cache = cache_dir / f"corpus-{generation}.json"
    if cache.exists() and meta_cache.exists():
        meta = json.loads(meta_cache.read_text())
        vectors = np.load(cache)["vectors"]
        return meta["ids"], meta["texts"], meta["metadatas"], vectors

    catalog_ids = [d["id"] for d in list_documents(index.db)]
    documents = index.documents(catalog_ids)
    ids = [d.metadata["chunk_id"] for d in documents]
    texts = [d.page_content for d in documents]
    metadatas = [d.metadata for d in documents]

    vectors_by_id = {}
    for start in range(0, len(ids), 2000):
        batch = index.collection.get(ids=ids[start : start + 2000], include=["embeddings"])
        vectors_by_id.update(zip(batch["ids"], batch["embeddings"], strict=True))
    vectors = np.asarray([vectors_by_id[i] for i in ids], dtype=np.float32)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, vectors=vectors)
    meta_cache.write_text(json.dumps({"ids": ids, "texts": texts, "metadatas": metadatas}))
    return ids, texts, metadatas, vectors


def query_embedder(index, models):
    """The starter's cached query embedding (adds EmbeddingGemma's search prefix)."""
    from clef_rag.index import cached_embeddings

    embeddings = cached_embeddings(index.directory, models)
    return lambda text: np.asarray(embeddings.embed_query(text), dtype=np.float32)


def load_questions(path: Path, split: str | None = None):
    cases = json.loads(path.read_text())
    return [c for c in cases if split is None or c.get("split") == split]


def paired_randomization(a, b, *, trials: int = 10000, seed: int = 0):
    """Two-sided paired sign-flip test on per-question differences (b - a)."""
    diffs = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    observed = abs(diffs.mean())
    rng = random.Random(seed)
    hits = 0
    for _ in range(trials):
        flipped = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        hits += abs(flipped) >= observed - 1e-12
    return {"mean_difference": float(diffs.mean()), "p_value": (hits + 1) / (trials + 1)}
