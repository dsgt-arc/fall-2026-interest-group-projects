"""Generate answers with the fixed generator, judge them, and aggregate the axes."""

import random
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

import clef_rag.answer
from clef_rag.answer import generate_answer
from clef_rag.config import RagError
from clef_rag.harness.cache import JsonCache, digest, file_digest
from clef_rag.harness.capacity import BudgetedModels
from clef_rag.harness.config import SystemConfig
from clef_rag.harness.judge import RATINGS, groundedness, judge_answer
from clef_rag.harness.questions import GenerationQuestion
from clef_rag.harness.retrieval_eval import passages

CAPACITY_ERROR: str = "Context size has been exceeded"
CAPACITY_ATTEMPTS: int = 6
CAPACITY_BACKOFF_SECONDS: float = 5.0


def with_capacity_retry[T](call: Callable[[], T]) -> T:
    """Retry a model call that failed only because the server's shared KV cache was full.

    BudgetedModels normally prevents this; the retry covers other clients using the
    same server. Any other error propagates immediately.
    """
    for attempt in range(1, CAPACITY_ATTEMPTS + 1):
        try:
            return call()
        except RagError as exc:
            if CAPACITY_ERROR not in str(exc) or attempt == CAPACITY_ATTEMPTS:
                raise
            # Jitter keeps workers that failed together from retrying in lockstep.
            time.sleep(CAPACITY_BACKOFF_SECONDS * attempt * random.uniform(0.5, 1.5))
    raise AssertionError("unreachable")


INFRASTRUCTURE_MARKERS: tuple[str, ...] = (
    "Error code: 5",
    "Connection error",
    "timed out",
    CAPACITY_ERROR,
)


def is_infrastructure_error(exc: RagError) -> bool:
    """Distinguish server or network failures from the answer chain giving up."""
    return any(marker in str(exc) for marker in INFRASTRUCTURE_MARKERS)


def generator_prompt_hash() -> str:
    """Identify the generation chain; any prompt or logic change in answer.py changes it."""
    return file_digest(Path(clef_rag.answer.__file__))


def generation_key(
    question: GenerationQuestion, system: SystemConfig, generator: str, prompt_hash: str
) -> str:
    return digest(
        {
            "question_id": question.id,
            "question": question.question,
            "system": system.fingerprint(),
            "generator": generator,
            "prompt": prompt_hash,
        }
    )


def judgment_key(
    generation: dict, question: GenerationQuestion, judge: str, prompt_hash: str
) -> str:
    return digest(
        {
            "generation": generation["key"],
            "claims": generation["claims"],
            "reference_answer": question.reference_answer,
            "judge": judge,
            "prompt": prompt_hash,
        }
    )


def generate(
    question: GenerationQuestion,
    sources: list[dict],
    key: str,
    models: BudgetedModels,
    cache: JsonCache,
) -> dict:
    """Return the generation for a question, reusing the cache when retrieval matches.

    A cached generation is reused only when it was produced from the same retrieved
    passages, so a changed index or corpus regenerates instead of silently reusing.
    """
    chunk_ids = [s["chunk_id"] for s in sources]
    cached = cache.get(key)
    if cached and cached["retrieved_chunk_ids"] == chunk_ids:
        return {**cached, "cached": True}
    started = time.perf_counter()
    try:
        result = with_capacity_retry(
            lambda: generate_answer(question.question, sources, models)
        )
    except RagError as exc:
        if is_infrastructure_error(exc):
            raise
        # The answer chain itself gave up (invalid structure, output limit, rejected
        # citations); to a user that is a non-answer, so it is scored as one.
        result = {"supported": False, "answer": "", "sources": [], "failure": str(exc)}
    record = {
        "key": key,
        "retrieved_chunk_ids": chunk_ids,
        "supported": result["supported"],
        "answer": result["answer"],
        "claims": result.get("claims", []),
        "cited_sources": [s["source_id"] for s in result["sources"]],
        "failure": result.get("failure"),
        "seconds": round(time.perf_counter() - started, 3),
        "created_at": datetime.now(UTC).isoformat(),
    }
    cache.put(key, record)
    return {**record, "cached": False}


def judge(
    question: GenerationQuestion,
    sources: list[dict],
    generation: dict,
    judge_model: str,
    prompt_hash: str,
    models: BudgetedModels,
    cache: JsonCache,
) -> dict:
    key = judgment_key(generation, question, judge_model, prompt_hash)
    cached = cache.get(key)
    if cached:
        return {**cached, "cached": True}
    started = time.perf_counter()
    verdict = with_capacity_retry(
        lambda: judge_answer(models, question, generation["claims"], sources)
    )
    record = {
        "key": key,
        "verdict": verdict,
        "seconds": round(time.perf_counter() - started, 3),
        "created_at": datetime.now(UTC).isoformat(),
    }
    cache.put(key, record)
    return {**record, "cached": False}


def base_row(question: GenerationQuestion, sources: list[dict]) -> dict:
    return {
        "id": question.id,
        "track": question.track,
        "category": question.category,
        "split": question.split,
        "answerable": question.answerable,
        "question": question.question,
        "reference_answer": question.reference_answer,
        "reference_status": question.reference_status,
        "retrieved": passages(sources),
    }


def scores(row: dict) -> dict:
    """Derive per-question scores from the generation and the judge verdict.

    Abstention is its own axis: correctness, completeness, and relevance are scored
    only for answers that were produced. answer_score folds abstention into a single
    paired-comparison value for answerable questions (an abstention scores 0).
    """
    generation, verdict = row["generation"], (row.get("judge") or {}).get("verdict")
    answered = generation["supported"] and (verdict is None or verdict["answered"])
    result: dict = {
        "answered": answered,
        "judged": verdict is not None,
        "words": len(generation["answer"].split()) if generation["supported"] else 0,
    }
    if verdict is not None:
        result.update(groundedness(generation["claims"], verdict))
        result.update(
            {axis: RATINGS[axis][verdict[axis]] for axis in RATINGS}
            | {f"{axis}_label": verdict[axis] for axis in RATINGS}
            | {"unsolicited_content": verdict["unsolicited_content"]}
        )
    if row["answerable"]:
        if not answered:
            result["answer_score"] = 0.0
        elif verdict is not None:
            result["answer_score"] = result["correctness"]
    return result


def mean_of(rows: list[dict], key: str) -> float | None:
    values = [r["scores"][key] for r in rows if r["scores"].get(key) is not None]
    return fmean(values) if values else None


def aggregate(rows: list[dict]) -> dict | None:
    """Aggregate generation metrics over rows that completed without errors."""
    ok = [r for r in rows if "scores" in r]
    if not ok:
        return None
    answerable = [r for r in ok if r["answerable"]]
    unanswerable = [r for r in ok if not r["answerable"]]
    answered = [r for r in ok if r["scores"]["answered"]]
    judged = [r for r in answered if r["scores"]["judged"]]
    judged_answerable = [r for r in judged if r["answerable"]]
    quadrants = Counter(
        (
            "grounded" if r["scores"]["citation_recall"] == 1 else "ungrounded",
            "correct"
            if r["scores"]["correctness_label"] == "correct"
            else "not_correct",
        )
        for r in judged_answerable
    )
    fresh_generations = [
        r["generation"]["seconds"] for r in ok if not r["generation"]["cached"]
    ]
    fresh_judgments = [
        r["judge"]["seconds"] for r in ok if r.get("judge") and not r["judge"]["cached"]
    ]
    return {
        "n": len(ok),
        "errors": len(rows) - len(ok),
        "judge_errors": sum("judge_error" in r for r in ok),
        "chain_failures": sum(bool(r["generation"].get("failure")) for r in ok),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "primary": {
            "answer_score": mean_of(answerable, "answer_score"),
            "citation_recall": mean_of(judged, "citation_recall"),
        },
        "abstention": {
            "answer_rate_answerable": fmean(r["scores"]["answered"] for r in answerable)
            if answerable
            else None,
            "abstention_rate_unanswerable": fmean(
                not r["scores"]["answered"] for r in unanswerable
            )
            if unanswerable
            else None,
        },
        "groundedness": {
            "n": len(judged),
            "citation_precision": mean_of(judged, "citation_precision"),
            "citation_recall": mean_of(judged, "citation_recall"),
        },
        "correctness": {
            "n": len(judged_answerable),
            "mean": mean_of(judged_answerable, "correctness"),
            "labels": dict(
                Counter(r["scores"]["correctness_label"] for r in judged_answerable)
            ),
        },
        "completeness": {
            "mean": mean_of(judged_answerable, "completeness"),
            "labels": dict(
                Counter(r["scores"]["completeness_label"] for r in judged_answerable)
            ),
        },
        "relevance": {
            "mean": mean_of(judged_answerable, "relevance"),
            "labels": dict(
                Counter(r["scores"]["relevance_label"] for r in judged_answerable)
            ),
        },
        "conciseness": {
            "mean_words": fmean(r["scores"]["words"] for r in answered)
            if answered
            else None,
            "unsolicited_rate": fmean(
                r["scores"]["unsolicited_content"] for r in judged
            )
            if judged
            else None,
        },
        "diagnostic": {f"{g}_{c}": n for (g, c), n in sorted(quadrants.items())},
        "reference_status": dict(Counter(r["reference_status"] for r in ok)),
        "cache": {
            "generations_reused": sum(r["generation"]["cached"] for r in ok),
            "judgments_reused": sum(
                bool(r.get("judge") and r["judge"]["cached"]) for r in ok
            ),
        },
        "seconds": {
            "generation_mean": fmean(fresh_generations) if fresh_generations else None,
            "judge_mean": fmean(fresh_judgments) if fresh_judgments else None,
        },
    }
