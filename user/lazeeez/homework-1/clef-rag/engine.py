"""A configurable copy of the starter's hybrid retriever, built once for fast experiments.

With the default Config it reproduces clef_rag.retrieve.Retriever.search exactly
(checked by `parity.py`): Chroma dense top-20 + BM25 top-20, weighted reciprocal-rank
fusion (c=60), the leading paper's opening passage prepended, overlap removal, top 6.
Each Config field changes one of those choices.
"""

from dataclasses import asdict, dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from clef_rag.retrieve import lexical_tokens, overlaps, source_record


@dataclass(frozen=True)
class Config:
    name: str = "baseline"
    dense: str = "chroma"  # "chroma" (approximate HNSW, as shipped) or "exact"
    dim: int = 768  # Matryoshka truncation of EmbeddingGemma vectors (exact search only)
    k_dense: int = 20
    k_lexical: int = 20
    w_dense: float = 0.5
    w_lexical: float = 0.5
    rrf_c: int = 60
    # "always" (shipped): put the leading paper's opening passage first.
    # "named": only for papers the user named (--paper or "paperN"), e.g. comparisons.
    # "never": rank purely by relevance.
    prepend_intro: str = "always"
    top_k: int = 6

    def describe(self):
        return asdict(self)


class Engine:
    def __init__(self, index, corpus, embed_query):
        self.index = index
        self.ids, self.texts, self.metadatas, vectors = corpus
        self.embed_query = embed_query
        self.position = {chunk_id: i for i, chunk_id in enumerate(self.ids)}
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.documents = np.array([m["document_id"] for m in self.metadatas])
        self._bm25_full = BM25Okapi([lexical_tokens(t) for t in self.texts])
        self._query_cache = {}
        self._truncated = {}

    # --- candidate generation -------------------------------------------------
    def _query_vector(self, question):
        if question not in self._query_cache:
            self._query_cache[question] = self.embed_query(question)
        return self._query_cache[question]

    def _dense(self, question, rows, config):
        vector = self._query_vector(question)
        k = min(config.k_dense, len(rows))
        if config.dense == "chroma":
            if config.dim != 768:
                raise ValueError("Truncated dimensions require exact search.")
            papers = sorted(set(self.documents[rows]))
            result = self.index.collection.query(
                query_embeddings=[vector.tolist()], n_results=k,
                where={"document_id": {"$in": papers}}, include=[],
            )
            return [self.position[i] for i in result["ids"][0]]
        if config.dim not in self._truncated:
            truncated = self.vectors[:, : config.dim]
            self._truncated[config.dim] = truncated / np.linalg.norm(truncated, axis=1, keepdims=True)
        matrix = self._truncated[config.dim][rows]
        query = vector[: config.dim] / np.linalg.norm(vector[: config.dim])
        scores = matrix @ query
        order = np.argsort(-scores, kind="stable")[:k]
        return [int(rows[i]) for i in order]

    def _lexical(self, question, rows, config):
        # The starter rebuilds BM25 over the filtered passages, so IDF depends on the filter.
        if len(rows) == len(self.ids):
            bm25 = self._bm25_full
        else:
            bm25 = BM25Okapi([lexical_tokens(self.texts[i]) for i in rows])
        scores = bm25.get_scores(lexical_tokens(question))
        order = np.argsort(scores)[::-1][: min(config.k_lexical, len(rows))]  # same as rank_bm25
        return [int(rows[i]) for i in order]

    def _rank(self, question, rows, config):
        if len(rows) == 0:
            return []
        lists = [self._dense(question, rows, config), self._lexical(question, rows, config)]
        weights = [config.w_dense, config.w_lexical]
        scores = {}
        for ranked, weight in zip(lists, weights, strict=True):
            for rank, row in enumerate(ranked, start=1):
                scores[row] = scores.get(row, 0.0) + weight / (rank + config.rrf_c)
        unique = list(dict.fromkeys(row for ranked in lists for row in ranked))
        return sorted(unique, key=lambda row: scores[row], reverse=True)

    # --- the starter's search contract -----------------------------------------
    def search(self, question, config=Config(), *, track=None, paper_ids=None):
        rows = np.arange(len(self.ids))
        if track:
            tracks = np.array([m["track"].casefold() for m in self.metadatas])
            rows = rows[np.char.find(tracks, track.casefold()) >= 0]
        if paper_ids:
            rows = rows[np.isin(self.documents[rows], paper_ids)]
        if paper_ids and len(paper_ids) > 1:
            groups = [self._rank(question, rows[self.documents[rows] == p], config) for p in paper_ids]
            ranked = [g[i] for i in range(20) for g in groups if len(g) > i]
        else:
            ranked = self._rank(question, rows, config)

        introductions = []
        if config.prepend_intro not in ("always", "named", "never"):
            raise ValueError(f"Unknown prepend_intro: {config.prepend_intro}")
        if config.prepend_intro == "always" or (config.prepend_intro == "named" and paper_ids):
            leading = paper_ids or ([self.documents[ranked[0]]] if ranked else [])
            for paper in leading:
                members = rows[self.documents[rows] == paper]
                if len(members):
                    introductions.append(min(
                        members, key=lambda r: (self.metadatas[r]["page"], self.metadatas[r]["start_char"])
                    ))

        selected = []
        for row in introductions + ranked:
            item = source_record(_Doc(self.texts[row], self.metadatas[row]))
            if not any(overlaps(item, previous) for previous in selected):
                item["source_id"] = f"S{len(selected) + 1}"
                item["rank"] = len(selected) + 1
                selected.append(item)
            if len(selected) == config.top_k:
                break
        return selected


class _Doc:
    """Minimal stand-in for a LangChain Document, as source_record expects."""

    def __init__(self, page_content, metadata):
        self.page_content, self.metadata = page_content, metadata
