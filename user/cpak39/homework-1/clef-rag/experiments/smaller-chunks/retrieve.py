from itertools import zip_longest
import re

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


class Retriever:
    def __init__(self, index, models):
        self.index, self.models = index, models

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
        ids = [document["id"] for document in catalog]
        if paper_ids:
            groups = [
                self._rank(question, store, [paper_id], top_k)
                for paper_id in paper_ids
                if paper_id in ids
            ]
            ranked = [
                doc for group in zip_longest(*groups) for doc in group if doc is not None
            ]
        else:
            ranked = self._rank(question, store, ids if track or author else None, top_k)
        selected = []
        for document in ranked:
            item = source_record(document)
            if not any(overlaps(item, previous) for previous in selected):
                item["source_id"] = f"S{len(selected) + 1}"
                item["rank"] = len(selected) + 1
                selected.append(item)
            if len(selected) == top_k:
                break
        return selected

    def _rank(self, question, store, ids, top_k):
        where = {"document_id": {"$in": ids}} if ids else None
        try:
            with tracing_context(enabled=False):
                return store.similarity_search(question, k=max(12, top_k), filter=where)
        except Exception as exc:
            raise RagError(f"LangChain retrieval failed: {exc}") from exc
