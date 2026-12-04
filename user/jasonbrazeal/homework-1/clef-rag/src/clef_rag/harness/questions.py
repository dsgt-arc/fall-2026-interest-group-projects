"""Canonical evaluation questions and the retrieval and generation views over them."""

import json
from dataclasses import dataclass
from pathlib import Path

from clef_rag.metrics import page_qrels

CATEGORIES: tuple[str, ...] = ("single-paper", "synthesis", "unanswerable")
SPLITS: tuple[str, ...] = ("dev", "test")
MIN_GOLD_PAGE: int = 2


@dataclass(frozen=True)
class RetrievalQuestion:
    id: str
    track: str
    category: str
    split: str
    question: str
    gold_sources: list[dict]


@dataclass(frozen=True)
class GenerationQuestion:
    id: str
    track: str
    category: str
    split: str
    question: str
    answerable: bool
    reference_answer: str
    reference_status: str
    gold_sources: list[dict]
    evidence: list[dict]
    rationale: str | None


def build_views(canonical: list[dict]) -> tuple[list[dict], list[dict]]:
    """Project the canonical question list into the retrieval and generation views.

    Args:
        canonical: Every question with its splits, gold pages, and reference answer.
            A null retrieval_split or generation_split excludes it from that view.

    Returns:
        The retrieval view and the generation view, in canonical order.
    """
    retrieval, generation = [], []
    for item in canonical:
        if item["retrieval_split"]:
            retrieval.append(
                {
                    "id": item["id"],
                    "track": item["track"],
                    "category": item["category"],
                    "split": item["retrieval_split"],
                    "question": item["question"],
                    "gold_sources": item["gold_sources"],
                }
            )
        if item["generation_split"]:
            answerable = item["category"] != "unanswerable"
            generation.append(
                {
                    "id": item["id"],
                    "track": item["track"],
                    "category": item["category"],
                    "split": item["generation_split"],
                    "question": item["question"],
                    "answerable": answerable,
                    "reference_answer": item["reference_answer"],
                    "reference_status": item["reference_status"],
                    "grounding": {
                        "gold_sources": item["gold_sources"],
                        "evidence": item["evidence"],
                    }
                    if answerable
                    else None,
                    "rationale": item.get("rationale"),
                }
            )
    validate_views(
        [RetrievalQuestion(**r) for r in retrieval],
        [generation_question(g) for g in generation],
    )
    return retrieval, generation


def check_common(item: dict) -> None:
    if item["category"] not in CATEGORIES:
        raise ValueError(f"{item['id']}: unknown category {item['category']!r}")
    if item["split"] not in SPLITS:
        raise ValueError(f"{item['id']}: unknown split {item['split']!r}")
    if not item["question"].strip():
        raise ValueError(f"{item['id']}: empty question")


def check_gold(question_id: str, gold_sources: list[dict]) -> None:
    page_qrels(gold_sources)
    for source in gold_sources:
        if min(source["pages"]) < MIN_GOLD_PAGE:
            raise ValueError(
                f"{question_id}: gold pages must start at page {MIN_GOLD_PAGE}"
            )


def generation_question(item: dict) -> GenerationQuestion:
    grounding = item.get("grounding") or {}
    return GenerationQuestion(
        id=item["id"],
        track=item["track"],
        category=item["category"],
        split=item["split"],
        question=item["question"],
        answerable=item["answerable"],
        reference_answer=item["reference_answer"],
        reference_status=item["reference_status"],
        gold_sources=grounding.get("gold_sources", []),
        evidence=grounding.get("evidence", []),
        rationale=item.get("rationale"),
    )


def load_retrieval(path: Path) -> list[RetrievalQuestion]:
    items = json.loads(path.read_text())
    for item in items:
        if "papers" in item or "track_filter" in item:
            raise ValueError(f"{item['id']}: the retrieval view must not filter papers")
        check_common(item)
    return [RetrievalQuestion(**item) for item in items]


def load_generation(path: Path) -> list[GenerationQuestion]:
    items = json.loads(path.read_text())
    for item in items:
        check_common(item)
    return [generation_question(item) for item in items]


def validate_views(
    retrieval: list[RetrievalQuestion], generation: list[GenerationQuestion]
) -> None:
    """Check each view and that both describe the same underlying questions.

    Raises:
        ValueError: If IDs repeat, gold pages are invalid, an answerable generation
            question is missing from the retrieval view, an unanswerable one appears in
            it, or a shared ID has different question text.
    """
    by_id = {}
    for question in retrieval:
        if question.id in by_id:
            raise ValueError(f"Duplicate retrieval question ID {question.id}")
        if question.category == "unanswerable":
            raise ValueError(
                f"{question.id}: unanswerable questions have no gold pages"
            )
        check_gold(question.id, question.gold_sources)
        by_id[question.id] = question
    seen = set()
    for question in generation:
        if question.id in seen:
            raise ValueError(f"Duplicate generation question ID {question.id}")
        seen.add(question.id)
        if question.answerable != (question.category != "unanswerable"):
            raise ValueError(f"{question.id}: answerable flag disagrees with category")
        if not question.reference_answer.strip():
            raise ValueError(f"{question.id}: missing reference answer")
        shared = by_id.get(question.id)
        if question.answerable:
            if shared is None:
                raise ValueError(
                    f"{question.id}: answerable generation questions must also be retrieval questions"
                )
            if shared.question != question.question or shared.split != question.split:
                raise ValueError(
                    f"{question.id}: views disagree on question text or split"
                )
        elif shared is not None:
            raise ValueError(
                f"{question.id}: unanswerable questions are generation-only"
            )


def select[T: (RetrievalQuestion, GenerationQuestion)](
    questions: list[T], split: str, limit: int | None
) -> list[T]:
    """Filter to a split ('all' keeps both) and optionally take an evenly spaced sample.

    The sample keeps canonical order, so a limited smoke run still spans every track.
    """
    chosen = [q for q in questions if split == "all" or q.split == split]
    if limit is None or limit >= len(chosen):
        return chosen
    return [chosen[i * len(chosen) // limit] for i in range(limit)]
