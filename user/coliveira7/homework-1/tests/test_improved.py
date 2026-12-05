import clef_rag.answer
import clef_rag.cli
import clef_rag.evaluate
import numpy as np
import pytest
from clef_rag.config import CHAT_MODELS, RagError
from clef_rag.index import Index
from test_rag import FakeModels, corpus  # noqa: F401  (shared temporary-index fixture)

import clef_rag_improved.retrieve as improved
from clef_rag_improved import ImprovedRetriever, install, llm_scorer


def test_exact_dense_matches_brute_force_cosine(corpus):  # noqa: F811
    _, directory, _, models, _ = corpus
    with Index(directory) as index:
        retriever = ImprovedRetriever(index, models, rerank=False)
        store = index.vectorstore(models)
        docs = index.documents()
        got = retriever._dense("sparse retrieval", store, docs)
        stored = index.collection.get(ids=[d.metadata["chunk_id"] for d in docs], include=["embeddings"])
        vec = dict(zip(stored["ids"], np.asarray(stored["embeddings"])))
        q = np.asarray(models.embed_query("sparse retrieval"))
        cos = {cid: float(v @ q / np.linalg.norm(v) / np.linalg.norm(q)) for cid, v in vec.items()}
        assert [cos[d.metadata["chunk_id"]] for d in got] == sorted(cos.values(), reverse=True)[: len(got)]
        assert got[0].metadata["document_id"] == "paper1"


def test_filters_comparisons_and_errors_are_preserved(corpus):  # noqa: F811
    _, directory, _, models, _ = corpus
    with Index(directory) as index:
        retriever = ImprovedRetriever(index, models, rerank=False)
        hits = retriever.search("sparse retrieval", paper_ids=["paper1"])
        assert hits and all(h["document_id"] == "paper1" for h in hits)
        hits = retriever.search("compare retrieval and classification", paper_ids=["paper1", "paper2"])
        assert {h["document_id"] for h in hits} == {"paper1", "paper2"}
        assert [h["rank"] for h in hits] == list(range(1, len(hits) + 1))
        with pytest.raises(RagError, match="unavailable"):
            retriever.search("method", paper_ids=["paper3"])
        models.identity = "changed"
        with pytest.raises(RagError, match="model changed"):
            retriever.search("retrieval")


def test_introduction_is_included_after_ranked_evidence(corpus, monkeypatch):  # noqa: F811
    _, directory, _, models, _ = corpus
    with Index(directory) as index:
        retriever = ImprovedRetriever(index, models, rerank=False)
        docs = index.documents(["paper1"])
        by_position = sorted(docs, key=lambda d: (d.metadata["page"], d.metadata["start_char"]))
        intro = by_position[0]
        # Rank later, non-overlapping passages first so the introduction is not among them.
        later = [d for d in reversed(by_position) if d.metadata["page"] == 2] + by_position[1:]
        monkeypatch.setattr(retriever, "_rank", lambda *_: later)
        hits = retriever.search("anything", paper_ids=["paper1"], top_k=4)
        assert hits[-1]["id"] == intro.metadata["chunk_id"]
        assert hits[0]["id"] == later[0].metadata["chunk_id"]
        assert len(hits) == 4


def test_rerank_orders_by_score_and_ties_keep_fused_order(corpus):  # noqa: F811
    _, directory, _, models, _ = corpus
    with Index(directory) as index:
        calls = []

        def scorer(question, passages):
            calls.append(len(passages))
            return [1, 3, 1, 3][: len(passages)] + [0] * max(0, len(passages) - 4)

        retriever = ImprovedRetriever(index, models, rerank_n=4, scorer=scorer)
        fused = ImprovedRetriever(index, models, rerank=False)
        store = index.vectorstore(models)
        docs = index.documents()
        base = fused._rank("sparse retrieval", store, docs)
        out = retriever._rank("sparse retrieval", store, docs)
        assert calls == [4]
        heads = [d.metadata["chunk_id"] for d in out[:4]]
        scored = [(doc, pid, page, s) for doc, (pid, page, s) in zip(heads, retriever.last_rerank)]
        assert [s for *_, s in scored] == [3, 3, 1, 1]
        assert sorted(d.metadata["chunk_id"] for d in out) == sorted(d.metadata["chunk_id"] for d in base)
        # Within equal scores, the earlier fused position comes first.
        position = {d.metadata["chunk_id"]: i for i, d in enumerate(base)}
        assert position[heads[0]] < position[heads[1]] and position[heads[2]] < position[heads[3]]


def test_failed_llm_scores_fall_back_to_fused_order(monkeypatch):
    class Unreachable:
        def __init__(self, model):
            assert model in CHAT_MODELS

        def chat(self, *_a, **_k):
            raise RagError("Cannot reach local Ollama")

    monkeypatch.setattr(improved, "LocalModels", Unreachable)
    score = llm_scorer()
    assert score("q", [{"title": "t", "text": "x"}] * 3) == [0, 0, 0]


def test_rerank_model_is_allowed_and_install_rebinds_retriever(monkeypatch):
    assert improved.RERANK_MODEL in CHAT_MODELS and improved.RERANK_MODEL != "gemma3:4b"
    for module in (clef_rag.answer, clef_rag.cli, clef_rag.evaluate):
        monkeypatch.setattr(module, "Retriever", module.Retriever)  # restored after the test
    install(rerank=False)
    for module in (clef_rag.answer, clef_rag.cli, clef_rag.evaluate):
        built = module.Retriever(index=None, models=FakeModels())
        assert isinstance(built, ImprovedRetriever) and built.rerank_n == 0
