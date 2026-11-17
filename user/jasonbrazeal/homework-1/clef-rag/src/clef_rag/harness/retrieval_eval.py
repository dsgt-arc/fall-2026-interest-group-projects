"""Score one system's retrieval against gold pages, with depth and paper diagnostics."""

import time
from statistics import fmean, median

from clef_rag.harness.config import PRIMARY_K
from clef_rag.harness.questions import RetrievalQuestion
from clef_rag.metrics import AGGREGATE_NAMES, MEASURES, retrieval_metrics
from clef_rag.retrieve import Retriever

PASSAGE_FIELDS: tuple[str, ...] = (
    "rank",
    "source_id",
    "document_id",
    "page",
    "chunk_id",
    "start_char",
    "end_char",
    "title",
    "track",
    "text",
)


def unique_pages(sources: list[dict]) -> list[tuple[str, int]]:
    return list(dict.fromkeys((s["document_id"], s["page"]) for s in sources))


def paper_recall(sources: list[dict], gold_sources: list[dict], k: int) -> float:
    """Fraction of gold papers that appear among the first k unique retrieved pages."""
    gold = {g["paper"] for g in gold_sources}
    found = {paper for paper, _ in unique_pages(sources)[:k]}
    return len(gold & found) / len(gold)


def passages(sources: list[dict]) -> list[dict]:
    return [{key: s.get(key) for key in PASSAGE_FIELDS} for s in sources]


def score_question(
    retriever: Retriever,
    question: RetrievalQuestion,
    cutoffs: tuple[int, ...],
    depths: tuple[int, ...],
    deep_candidates: int,
) -> dict:
    """Retrieve for one question over the whole corpus and score the ranking.

    The primary ranking is exactly what the system would hand to the generator. A
    second, deeper ranking from the same settings with deep_candidates per retriever
    measures recall at depth: whether a gold page was found at all, even if it was
    ranked out of the top k.
    """
    started = time.perf_counter()
    sources = retriever.search(question.question)
    latency = time.perf_counter() - started
    started = time.perf_counter()
    deep = retriever.search(question.question, top_k=0, candidates=deep_candidates)
    deep_latency = time.perf_counter() - started
    gold = question.gold_sources
    deep_recall = retrieval_metrics(deep, gold, depths)
    return {
        "id": question.id,
        "track": question.track,
        "category": question.category,
        "split": question.split,
        "question": question.question,
        "gold_sources": gold,
        "retrieved": passages(sources),
        "retrieved_pages": [list(p) for p in unique_pages(sources)],
        "deep_pages": [list(p) for p in unique_pages(deep)[: max(depths)]],
        "metrics": retrieval_metrics(sources, gold, cutoffs),
        "recall_at_depth": {k: v["recall"] for k, v in deep_recall.items()},
        "paper_recall": {
            **{str(k): paper_recall(sources, gold, k) for k in cutoffs},
            **{str(k): paper_recall(deep, gold, k) for k in depths},
        },
        "latency_seconds": round(latency, 4),
        "deep_latency_seconds": round(deep_latency, 4),
    }


def ndcg(row: dict) -> float:
    return row["metrics"][str(PRIMARY_K)]["ndcg"]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def latency_probe(
    retriever: Retriever, questions: list[RetrievalQuestion], n: int
) -> list[float]:
    """Time the primary search for up to n questions one at a time, with warm caches.

    Per-question timings from the parallel stage include thread contention, so the
    cost comparison between systems uses this sequential probe instead.
    """
    timings = []
    for question in questions[:n]:
        started = time.perf_counter()
        retriever.search(question.question)
        timings.append(time.perf_counter() - started)
    return timings


def aggregate(rows: list[dict], probe: list[float]) -> dict | None:
    """Macro-average every metric over scored rows, overall and per category.

    Args:
        rows: Per-question retrieval rows; rows with an error are counted, not scored.
        probe: Sequential primary-search latencies from latency_probe.
    """
    scored = [row for row in rows if "metrics" in row]
    if not scored:
        return None

    def summarize(group: list[dict]) -> dict:
        cutoffs = list(group[0]["metrics"])
        return {
            "n": len(group),
            "at_k": {
                k: {
                    AGGREGATE_NAMES.get(name, name): fmean(
                        r["metrics"][k][name] for r in group
                    )
                    for name in MEASURES
                }
                for k in cutoffs
            },
            "recall_at_depth": {
                k: fmean(r["recall_at_depth"][k] for r in group)
                for k in group[0]["recall_at_depth"]
            },
            "paper_recall": {
                k: fmean(r["paper_recall"][k] for r in group)
                for k in group[0]["paper_recall"]
            },
        }

    under_load = [row["latency_seconds"] for row in scored]
    categories = sorted({row["category"] for row in scored})
    return {
        **summarize(scored),
        "primary": {"metric": f"ndcg@{PRIMARY_K}", "value": fmean(map(ndcg, scored))},
        "by_category": {
            c: summarize([r for r in scored if r["category"] == c]) for c in categories
        },
        "latency_seconds": {
            "method": "sequential primary search, warm caches",
            "n": len(probe),
            "mean": fmean(probe) if probe else None,
            "p50": median(probe) if probe else None,
            "p95": percentile(probe, 0.95) if probe else None,
            "p50_under_load": median(under_load),
        },
        "errors": len(rows) - len(scored),
    }
