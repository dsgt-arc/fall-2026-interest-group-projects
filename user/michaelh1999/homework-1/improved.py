"""The starter clef-rag CLI with the improved retriever swapped in.

Accepts the same commands and options as `clef-rag`, for example:

    uv run --project ../../../homework_1/clef-rag python improved.py \
        ask "Which GPU did Team SAGASU use?" --model gemma3:4b \
        --index-dir ../../../homework_1/clef-rag/index

Changes relative to the starter retriever (selected on the open-dev split):
- The opening passage of the best-matching paper is placed after the top-ranked
  passage instead of before it, unless the user named the paper(s). Prepending
  it pushed answers found deeper in a paper out of rank 1.
- Reciprocal rank fusion weights BM25 0.7 and dense retrieval 0.3; the questions
  are fact lookups with distinctive terms (model names, numbers, team names).
"""

import sys

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langsmith import tracing_context

from clef_rag import retrieve
from clef_rag.catalog import list_documents
from clef_rag.cli import main
from clef_rag.config import RagError

DENSE_WEIGHT, SPARSE_WEIGHT = 0.3, 0.7
CANDIDATES = 20


class ImprovedRetriever(retrieve.Retriever):
    def search(self, question, *, track=None, author=None, paper_ids=None, top_k=6):
        store = self.index.vectorstore(self.models)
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
            if len(paper_ids) > top_k:
                raise RagError(f"Compare at most {top_k} papers at once.")
        chunks = self.index.documents([d["id"] for d in catalog])
        if not chunks:
            return []
        if paper_ids and len(paper_ids) > 1:
            groups = [
                self._rank(
                    question,
                    store,
                    [d for d in chunks if d.metadata["document_id"] == paper_id],
                )
                for paper_id in paper_ids
            ]
            ranked = [
                group[i] for i in range(CANDIDATES) for group in groups if len(group) > i
            ]
        else:
            ranked = self._rank(question, store, chunks)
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
        order = (
            introductions + ranked
            if paper_ids
            else ranked[:1] + introductions + ranked[1:]
        )
        selected = []
        for document in order:
            item = retrieve.source_record(document)
            if not any(retrieve.overlaps(item, previous) for previous in selected):
                item["source_id"] = f"S{len(selected) + 1}"
                item["rank"] = len(selected) + 1
                selected.append(item)
            if len(selected) == top_k:
                break
        return selected

    def _rank(self, question, store, documents):
        if not documents:
            return []
        ids = sorted({d.metadata["document_id"] for d in documents})
        depth = min(CANDIDATES, len(documents))
        semantic = store.as_retriever(
            search_kwargs={"k": depth, "filter": {"document_id": {"$in": ids}}}
        )
        lexical = BM25Retriever.from_documents(
            documents, k=depth, preprocess_func=retrieve.lexical_tokens
        )
        ensemble = EnsembleRetriever(
            retrievers=[semantic, lexical],
            weights=[DENSE_WEIGHT, SPARSE_WEIGHT],
            c=60,
            id_key="chunk_id",
        )
        try:
            with tracing_context(enabled=False):
                return ensemble.invoke(question)
        except Exception as exc:
            raise RagError(f"LangChain retrieval failed: {exc}") from exc


def install():
    """Rebind the class name so answer.py, cli.py and evaluate.py all use it."""
    import clef_rag.answer
    import clef_rag.cli
    import clef_rag.evaluate

    for module in (retrieve, clef_rag.answer, clef_rag.cli, clef_rag.evaluate):
        module.Retriever = ImprovedRetriever


if __name__ == "__main__":
    install()
    sys.exit(main())
