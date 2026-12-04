"""Controlled retrieval & answer comparison on custom (past-page-1) and pilot CLEF questions."""

import json
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SRC = ROOT / "homework_1" / "clef-rag" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

if not os.environ.get("SSL_CERT_FILE"):
    try:
        import certifi

        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass

if sys.platform == "win32" and "fcntl" not in sys.modules:
    shim = types.ModuleType("fcntl")
    shim.LOCK_EX = 2
    shim.LOCK_NB = 4
    shim.LOCK_UN = 8
    shim.flock = lambda *_args, **_kwargs: None
    sys.modules["fcntl"] = shim

from langchain_classic.retrievers import EnsembleRetriever  # noqa: E402
from langchain_community.retrievers import BM25Retriever  # noqa: E402
from langsmith import tracing_context  # noqa: E402

from clef_rag.answer import generate_answer  # noqa: E402
from clef_rag.catalog import list_documents, resolve_papers  # noqa: E402
from clef_rag.config import RagError  # noqa: E402
from clef_rag.index import Index  # noqa: E402
from clef_rag.metrics import (  # noqa: E402
    aggregate_retrieval_metrics,
    page_run,
    retrieval_metrics,
)
from clef_rag.models import LocalModels  # noqa: E402
from clef_rag.retrieve import Retriever, lexical_tokens, overlaps, source_record  # noqa: E402

VARIANTS = [
    {"name": "baseline", "intro_last": False, "weights": (0.5, 0.5)},
    {"name": "intro_last", "intro_last": True, "weights": (0.5, 0.5)},
    {"name": "intro_last_bm25_0.7", "intro_last": True, "weights": (0.3, 0.7)},
    {"name": "intro_last_dense_0.7", "intro_last": True, "weights": (0.7, 0.3)},
]
CUTOFFS = (1, 3, 6)


class ConfigurableRetriever(Retriever):
    """Starter hybrid retriever parameterized by intro placement and dense/BM25 weights."""

    def __init__(self, index, models, *, intro_last=False, weights=(0.5, 0.5), cache=None):
        super().__init__(index, models)
        self.intro_last = intro_last
        self.weights = tuple(weights)
        self._cache = {} if cache is None else cache
        self._store = self._cache.setdefault("_store", index.vectorstore(models))

    def _corpus_for_filter(self, *, track=None, author=None, paper_ids=None):
        key = (track, author, tuple(paper_ids) if paper_ids else None)
        if key not in self._cache:
            catalog = list_documents(
                self.index.db, track=track, author=author, paper_ids=paper_ids
            )
            if not catalog:
                raise RagError("No documents match the selected filters.")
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
            chunks = self.index.documents([d["id"] for d in catalog])
            self._cache[key] = chunks
        return self._cache[key]

    def _bm25_for_docs(self, cache_key, documents):
        if cache_key not in self._cache:
            self._cache[cache_key] = BM25Retriever.from_documents(
                documents, k=min(20, len(documents)), preprocess_func=lexical_tokens
            )
        return self._cache[cache_key]

    def search(self, question, *, track=None, author=None, paper_ids=None, top_k=6):
        if paper_ids and len(paper_ids) > top_k:
            raise RagError(f"Compare at most {top_k} papers at once.")
        chunks = self._corpus_for_filter(track=track, author=author, paper_ids=paper_ids)
        if not chunks:
            return []
        if paper_ids and len(paper_ids) > 1:
            groups = [
                self._rank(
                    question,
                    self._store,
                    [d for d in chunks if d.metadata["document_id"] == paper_id],
                    bm25_key=("bm25", track, author, (paper_id,)),
                )
                for paper_id in paper_ids
            ]
            ranked = [group[i] for i in range(20) for group in groups if len(group) > i]
        else:
            ranked = self._rank(
                question,
                self._store,
                chunks,
                bm25_key=("bm25", track, author, tuple(paper_ids) if paper_ids else None),
            )
        leading_ids = paper_ids or (
            [ranked[0].metadata["document_id"]] if ranked else []
        )
        introductions = []
        for document_id in leading_ids:
            candidates = [d for d in chunks if d.metadata["document_id"] == document_id]
            if candidates:
                introductions.append(
                    min(
                        candidates,
                        key=lambda d: (d.metadata["page"], d.metadata["start_char"]),
                    )
                )

        selected = []

        def add_if_new(document):
            item = source_record(document)
            if not any(overlaps(item, previous) for previous in selected):
                item["source_id"] = f"S{len(selected) + 1}"
                item["rank"] = len(selected) + 1
                selected.append(item)
                return True
            return False

        if self.intro_last and not paper_ids and introductions:
            target_ranked = max(0, top_k - len(introductions))
            deferred = []
            for document in ranked:
                if len(selected) < target_ranked:
                    add_if_new(document)
                else:
                    deferred.append(document)
            for document in introductions + deferred:
                if len(selected) == top_k:
                    break
                add_if_new(document)
        else:
            for document in introductions + ranked:
                add_if_new(document)
                if len(selected) == top_k:
                    break
        return selected

    def _rank(self, question, store, documents, bm25_key=None):
        if not documents:
            return []
        ids = sorted({d.metadata["document_id"] for d in documents})
        semantic = store.as_retriever(
            search_kwargs={
                "k": min(20, len(documents)),
                "filter": {"document_id": {"$in": ids}},
            }
        )
        lexical = (
            self._bm25_for_docs(bm25_key, documents)
            if bm25_key is not None
            else BM25Retriever.from_documents(
                documents, k=min(20, len(documents)), preprocess_func=lexical_tokens
            )
        )
        ensemble = EnsembleRetriever(
            retrievers=[semantic, lexical],
            weights=list(self.weights),
            c=60,
            id_key="chunk_id",
        )
        try:
            with tracing_context(enabled=False):
                return ensemble.invoke(question)
        except Exception as exc:
            raise RagError(f"LangChain retrieval failed: {exc}") from exc


def evaluate_set(retriever, index, cases):
    rows = []
    for case in cases:
        ids = resolve_papers(index.db, case.get("papers", [])) or None
        sources = retriever.search(
            case["question"], paper_ids=ids, track=case.get("track")
        )
        metrics = retrieval_metrics(sources, case["gold_sources"], CUTOFFS)
        passed = all(
            any(
                s["document_id"] == gold["paper"] and s["page"] in gold["pages"]
                for s in sources
            )
            for gold in case["gold_sources"]
        )
        rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "gold_sources": case["gold_sources"],
                "retrieved_pages": [json.loads(k) for k in page_run(sources)],
                "retrieval_pass": passed,
                "retrieval_metrics": metrics,
                "sources": sources,
            }
        )
    return {
        "summary": {
            "count": len(rows),
            "retrieval_passed": sum(r["retrieval_pass"] for r in rows),
            "retrieval_metrics": aggregate_retrieval_metrics(rows),
        },
        "cases": [
            {k: v for k, v in r.items() if k != "sources"}
            for r in rows
        ],
        "_sources_by_id": {r["id"]: r["sources"] for r in rows},
    }


def main():
    index_dir = ROOT / "homework_1" / "clef-rag" / "index"
    custom_path = HERE / "custom_questions.json"
    pilot_path = ROOT / "homework_1" / "clef-rag" / "eval" / "questions.json"

    custom_cases = json.loads(custom_path.read_text(encoding="utf-8"))
    pilot_cases = [
        c for c in json.loads(pilot_path.read_text(encoding="utf-8")) if c.get("gold_sources")
    ]

    models = LocalModels(chat_model="gemma3:4b")
    shared_cache = {}
    output = {
        "chat_model": models.chat_model,
        "variants": {},
        "answer_comparison": [],
    }

    with Index(index_dir) as index:
        for cfg in VARIANTS:
            retriever = ConfigurableRetriever(
                index,
                models,
                intro_last=cfg["intro_last"],
                weights=cfg["weights"],
                cache=shared_cache,
            )
            custom_res = evaluate_set(retriever, index, custom_cases)
            pilot_res = evaluate_set(retriever, index, pilot_cases)
            output["variants"][cfg["name"]] = {
                "config": cfg,
                "custom": {
                    "summary": custom_res["summary"],
                    "cases": custom_res["cases"],
                },
                "pilot": {
                    "summary": pilot_res["summary"],
                    "cases": pilot_res["cases"],
                },
                "_custom_sources": custom_res["_sources_by_id"],
            }

        best_name = max(
            (v["name"] for v in VARIANTS if v["name"] != "baseline"),
            key=lambda name: (
                round(output["variants"][name]["custom"]["summary"]["retrieval_metrics"]["6"]["mrr"], 9),
                1 if name == "intro_last" else 0,
            ),
        )
        output["best_improved_variant"] = best_name

        for case in custom_cases[:2]:
            qid = case["id"]
            base_sources = output["variants"]["baseline"]["_custom_sources"][qid]
            best_sources = output["variants"][best_name]["_custom_sources"][qid]
            base_ans = generate_answer(case["question"], base_sources, models)
            best_ans = generate_answer(case["question"], best_sources, models)
            output["answer_comparison"].append(
                {
                    "id": qid,
                    "question": case["question"],
                    "expected_answer": case["expected_answer"],
                    "baseline_retrieved_pages": [json.loads(k) for k in page_run(base_sources)],
                    "baseline_answer": base_ans,
                    "improved_variant": best_name,
                    "improved_retrieved_pages": [json.loads(k) for k in page_run(best_sources)],
                    "improved_answer": best_ans,
                }
            )

    for v in output["variants"].values():
        v.pop("_custom_sources", None)

    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Retrieval Comparison Summary ===")
    print(f"{'Variant':<22} | {'Custom MRR@6':>12} | {'Custom nDCG@6':>13} | {'Custom Hit@1':>12} | {'Pilot Pass':>10} | {'Pilot MRR@6':>11}")
    print("-" * 92)
    for cfg in VARIANTS:
        name = cfg["name"]
        c_sum = output["variants"][name]["custom"]["summary"]
        p_sum = output["variants"][name]["pilot"]["summary"]
        cm6 = c_sum["retrieval_metrics"]["6"]
        cm1 = c_sum["retrieval_metrics"]["1"]
        pm6 = p_sum["retrieval_metrics"]["6"]
        print(
            f"{name:<22} | {cm6['mrr']:>12.4f} | {cm6['ndcg']:>13.4f} | {cm1['hit_rate']:>12.4f} | "
            f"{p_sum['retrieval_passed']:>4}/{p_sum['count']:<5} | {pm6['mrr']:>11.4f}"
        )
    print(f"\nBest improved variant (by custom MRR@6): {best_name}")
    print(f"Saved full output to {out_path}")


if __name__ == "__main__":
    main()
