"""LangChain hybrid retrieval over Chroma and a BM25 retriever."""

import hashlib
import random
import re
import threading
from dataclasses import asdict, dataclass

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langsmith import tracing_context

from clef_rag.catalog import list_documents
from clef_rag.config import RagError


def lexical_tokens(text):
    return re.findall(r"\w+", text.casefold())


def source_record(document):
    return {
        **document.metadata,
        "id": document.metadata["chunk_id"],
        "text": document.page_content.split("\n", 1)[1],
    }


def overlaps(left, right):
    if left["id"] == right["id"]:
        return True
    if left["document_id"] != right["document_id"] or left["page"] != right["page"]:
        return False
    intersection = max(
        0,
        min(left["end_char"], right["end_char"])
        - max(left["start_char"], right["start_char"]),
    )
    smaller = min(
        left["end_char"] - left["start_char"], right["end_char"] - right["start_char"]
    )
    return intersection > 0.5 * smaller


@dataclass(frozen=True)
class RetrieverSettings:
    """Tunable retrieval parameters; the defaults reproduce the shipped retriever.

    Args:
        candidates: Passages each of the semantic and BM25 retrievers contribute.
        semantic_weight: Ensemble weight of the semantic retriever; BM25 gets the rest.
        rrf_c: Reciprocal-rank-fusion smoothing constant.
        prepend_intro: Put the opening passage of the leading paper first.
        top_k: Passages returned by search.
        shuffle: Replace the ranking with a seeded random sample of the corpus. Used
            only as a negative control for the evaluation.
    """

    candidates: int = 20
    semantic_weight: float = 0.5
    rrf_c: int = 60
    prepend_intro: bool = True
    top_k: int = 6
    shuffle: bool = False

    def __post_init__(self) -> None:
        if self.candidates < 1 or self.top_k < 1 or self.rrf_c < 0:
            raise RagError("Retriever candidates and top_k must be positive.")
        if not 0 <= self.semantic_weight <= 1:
            raise RagError("semantic_weight must be between 0 and 1.")

    def as_dict(self) -> dict:
        return asdict(self)


class Retriever:
    """Hybrid retriever with per-instance caches that are safe to share across threads."""

    def __init__(self, index, models, settings=None):
        self.index, self.models = index, models
        self.settings = settings or RetrieverSettings()
        self.lock = threading.Lock()
        self.store = None
        self.catalogs = {}
        self.chunks = {}
        self.vectorizers = {}

    def search(
        self,
        question,
        *,
        track=None,
        author=None,
        paper_ids=None,
        top_k=None,
        candidates=None,
    ):
        """Return deduplicated passages; top_k=0 returns every fused candidate."""
        top_k = self.settings.top_k if top_k is None else top_k
        candidates = candidates or self.settings.candidates
        store, catalog, chunks = self._load(track, author, paper_ids)
        if paper_ids:
            unavailable = [
                d["id"] for d in catalog if d["status"] not in ("indexed", "partial")
            ]
            if unavailable:
                raise RagError(
                    "Full text is unavailable for "
                    + ", ".join(unavailable)
                    + ". Catalog metadata remains available."
                )
            if len(paper_ids) > self.settings.top_k:
                raise RagError(f"Compare at most {self.settings.top_k} papers at once.")
        if not chunks:
            return []
        if self.settings.shuffle:
            ranked = self._shuffled(question, chunks, candidates)
        elif paper_ids and len(paper_ids) > 1:
            groups = [
                self._rank(
                    question,
                    store,
                    [d for d in chunks if d.metadata["document_id"] == paper_id],
                    candidates,
                )
                for paper_id in paper_ids
            ]
            ranked = [
                group[i]
                for i in range(candidates)
                for group in groups
                if len(group) > i
            ]
        else:
            ranked = self._rank(question, store, chunks, candidates)
        introductions = []
        if self.settings.prepend_intro:
            leading_ids = paper_ids or (
                [ranked[0].metadata["document_id"]] if ranked else []
            )
            for document_id in leading_ids:
                candidates_in_paper = [
                    d for d in chunks if d.metadata["document_id"] == document_id
                ]
                if candidates_in_paper:
                    introductions.append(
                        min(
                            candidates_in_paper,
                            key=lambda d: (
                                d.metadata["page"],
                                d.metadata["start_char"],
                            ),
                        )
                    )
        selected = []
        for document in introductions + ranked:
            item = source_record(document)
            if not any(overlaps(item, previous) for previous in selected):
                item["source_id"] = f"S{len(selected) + 1}"
                item["rank"] = len(selected) + 1
                selected.append(item)
            if len(selected) == top_k:
                break
        return selected

    def _load(self, track, author, paper_ids):
        key = (track, author, tuple(paper_ids or ()))
        self.index.check_embedding(self.models)
        with self.lock:
            if self.store is None:
                self.store = self.index.vectorstore(self.models)
            if key not in self.catalogs:
                catalog = list_documents(
                    self.index.db, track=track, author=author, paper_ids=paper_ids
                )
                if not catalog:
                    raise RagError("No documents match the selected filters.")
                self.catalogs[key] = catalog
                self.chunks[key] = self.index.documents([d["id"] for d in catalog])
            return self.store, self.catalogs[key], self.chunks[key]

    def _bm25(self, documents, k):
        key = tuple(d.id for d in documents)
        with self.lock:
            if key not in self.vectorizers:
                # Tokenizing the corpus dominates BM25 cost, so build it once per
                # document set and share it between threads and candidate depths.
                self.vectorizers[key] = BM25Retriever.from_documents(
                    documents, preprocess_func=lexical_tokens
                ).vectorizer
            vectorizer = self.vectorizers[key]
        return BM25Retriever(
            vectorizer=vectorizer, docs=documents, k=k, preprocess_func=lexical_tokens
        )

    def _rank(self, question, store, documents, candidates):
        if not documents:
            return []
        ids = sorted({d.metadata["document_id"] for d in documents})
        k = min(candidates, len(documents))
        semantic = store.as_retriever(
            search_kwargs={"k": k, "filter": {"document_id": {"$in": ids}}}
        )
        lexical = self._bm25(documents, k)
        weight = self.settings.semantic_weight
        ensemble = EnsembleRetriever(
            retrievers=[semantic, lexical],
            weights=[weight, 1 - weight],
            c=self.settings.rrf_c,
            id_key="chunk_id",
        )
        try:
            with tracing_context(enabled=False):
                return ensemble.invoke(question)
        except Exception as exc:
            raise RagError(f"LangChain retrieval failed: {exc}") from exc

    def _shuffled(self, question, documents, candidates):
        seed = int.from_bytes(hashlib.sha256(question.encode()).digest()[:8], "big")
        return random.Random(seed).sample(
            documents, min(len(documents), 2 * candidates)
        )
