"""Improved retrieval for the shared clef_rag package, without modifying it.

Changes relative to clef_rag.retrieve.Retriever (each measured in experiments/):

1. Exact dense search (E0). Chroma's HNSW index missed most of the true top-20
   neighbours for some questions and was not stable across restarts. At ~21k
   vectors an exact cosine scan over all stored vectors costs well under 1 ms.
2. Introductions last (E1). The opening passage of the leading or named paper is
   still included as context, but in reserved slots after the ranked evidence
   instead of at rank 1.
3. Pointwise LLM reranking (E6). gemma3:12b scores the top fused candidates 0-3;
   ties keep the fused order and failed calls score 0, so ranking degrades to the
   fused order rather than failing.
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from clef_rag.catalog import list_documents
from clef_rag.config import RagError
from clef_rag.models import LocalModels
from clef_rag.retrieve import Retriever, lexical_tokens, overlaps, source_record
from rank_bm25 import BM25Okapi

RERANK_MODEL = "gemma3:12b"  # gemma3:4b was measured and rejected (E6)
RERANK_SYSTEM = (
    "You judge passages for a search engine over CLEF 2026 working-notes papers. "
    "Score how useful the passage is for answering the question: "
    "3 = directly states the answer; 2 = partially answers or gives key supporting detail; "
    "1 = same topic but does not answer; 0 = unrelated. Judge only the passage text."
)
RERANK_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer", "minimum": 0, "maximum": 3}},
    "required": ["score"],
}

_VECTORS = {}  # index identity -> (chunk_id -> row, normalized matrix)
_BM25 = {}  # hash of chunk ids -> BM25Okapi, for repeated searches over one scope


def llm_scorer(model=RERANK_MODEL, workers=4):
    """Return a scorer that rates each passage 0-3 with an allowed Gemma model."""
    chat_models = LocalModels(model)

    def one(question, passage):
        try:
            result = chat_models.chat(
                RERANK_SYSTEM,
                f"Question: {question}\n\nPassage:\n"
                f"Paper: {passage['title']}\n{passage['text']}",
                schema=RERANK_SCHEMA,
                max_tokens=20,
            )
            return int(result["score"])
        except (RagError, KeyError, TypeError, ValueError):
            return 0

    def score(question, passages):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda p: one(question, p), passages))

    return score


class ImprovedRetriever(Retriever):
    def __init__(self, index, models, *, rerank=True, rerank_n=10, scorer=None, depth=20):
        super().__init__(index, models)
        self.depth = depth
        self.rerank_n = rerank_n if rerank else 0
        self._scorer = scorer
        self.last_rerank = None  # diagnostics: scores and seconds of the last rerank

    # -- exact dense search -------------------------------------------------
    def _vectors(self):
        key = (str(self.index.directory), self.index.manifest["generation"])
        if key not in _VECTORS:
            got = self.index.collection.get(include=["embeddings"])
            matrix = np.asarray(got["embeddings"], dtype=np.float32)
            matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
            _VECTORS[key] = ({cid: i for i, cid in enumerate(got["ids"])}, matrix)
        return _VECTORS[key]

    def _dense(self, question, store, documents):
        rows, matrix = self._vectors()
        query = np.asarray(store.embeddings.embed_query(question), dtype=np.float32)
        query /= np.linalg.norm(query)
        positions = np.array([rows[d.metadata["chunk_id"]] for d in documents])
        scores = matrix[positions] @ query
        return [documents[i] for i in np.argsort(-scores, kind="stable")[: self.depth]]

    def _lexical(self, question, documents):
        key = hashlib.sha256("\n".join(d.metadata["chunk_id"] for d in documents).encode()).hexdigest()
        if key not in _BM25:
            if len(_BM25) > 32:
                _BM25.clear()
            _BM25[key] = BM25Okapi([lexical_tokens(d.page_content) for d in documents])
        scores = _BM25[key].get_scores(lexical_tokens(question))
        return [documents[i] for i in np.argsort(-scores, kind="stable")[: self.depth]]

    def _rank(self, question, store, documents):
        if not documents:
            return []
        # Weighted reciprocal rank fusion, as LangChain's EnsembleRetriever (weights 0.5, c=60).
        fused, by_id = {}, {}
        for ranked in (self._dense(question, store, documents), self._lexical(question, documents)):
            for rank, doc in enumerate(ranked, 1):
                cid = doc.metadata["chunk_id"]
                by_id[cid] = doc
                fused[cid] = fused.get(cid, 0.0) + 0.5 / (rank + 60)
        ordered = [by_id[cid] for cid in sorted(fused, key=lambda c: -fused[c])]
        return self._rerank(question, ordered)

    # -- LLM reranking --------------------------------------------------------
    def _rerank(self, question, ordered):
        if not self.rerank_n:
            return ordered
        heads, rest = [], []
        for doc in ordered:  # rerank distinct passages, not overlapping windows
            record = source_record(doc)
            if len(heads) < self.rerank_n and not any(overlaps(record, r) for _, r in heads):
                heads.append((doc, record))
            else:
                rest.append(doc)
        if self._scorer is None:
            self._scorer = llm_scorer()
        scores = self._scorer(question, [r for _, r in heads])
        order = sorted(range(len(heads)), key=lambda i: (-scores[i], i))
        self.last_rerank = [(heads[i][1]["document_id"], heads[i][1]["page"], scores[i]) for i in order]
        return [heads[i][0] for i in order] + rest

    # -- selection with introductions last -----------------------------------
    def search(self, question, *, track=None, author=None, paper_ids=None, top_k=6):
        store = self.index.vectorstore(self.models)  # also verifies the embedding digest
        catalog = list_documents(self.index.db, track=track, author=author, paper_ids=paper_ids)
        if not catalog:
            raise RagError("No documents match the selected filters.")
        if paper_ids:
            unavailable = [d["id"] for d in catalog if d["status"] not in ("indexed", "partial")]
            if unavailable:
                raise RagError(
                    "Full text is unavailable for " + ", ".join(unavailable)
                    + ". Catalog metadata remains available."
                )
            if len(paper_ids) > top_k:
                raise RagError(f"Compare at most {top_k} papers at once.")
        chunks = self.index.documents([d["id"] for d in catalog])
        if not chunks:
            return []
        if paper_ids and len(paper_ids) > 1:
            groups = [
                self._rank(question, store, [d for d in chunks if d.metadata["document_id"] == pid])
                for pid in paper_ids
            ]
            longest = max(map(len, groups))
            ranked = [g[i] for i in range(longest) for g in groups if len(g) > i]
        else:
            ranked = self._rank(question, store, chunks)
        leading_ids = paper_ids or ([ranked[0].metadata["document_id"]] if ranked else [])
        introductions = []
        for document_id in leading_ids:
            candidates = [d for d in chunks if d.metadata["document_id"] == document_id]
            if candidates:
                introductions.append(
                    min(candidates, key=lambda d: (d.metadata["page"], d.metadata["start_char"]))
                )

        selected = []

        def add(document, limit):
            item = source_record(document)
            if len(selected) < limit and not any(overlaps(item, p) for p in selected):
                selected.append(item)

        reserved = min(len(introductions), top_k)
        for document in ranked:  # ranked evidence first, leaving room for introductions
            add(document, top_k - reserved)
        for document in introductions:  # skipped when the ranking already includes it
            add(document, top_k)
        for document in ranked:  # fill any slots an already-present introduction freed
            add(document, top_k)
        for rank, item in enumerate(selected, 1):
            item["source_id"], item["rank"] = f"S{rank}", rank
        return selected
