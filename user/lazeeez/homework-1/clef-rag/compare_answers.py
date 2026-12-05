"""Ask my own CLEF questions to the original and the improved system; save both answers.

Both runs use the starter's full answer pipeline (clef_rag.answer.ask: routing, evidence
check, cited claims, citation review) with gemma3:4b. The only difference is the
retriever: the improved run swaps in Engine with the frozen FINAL config at runtime.

    uv run --no-sync python ../../user/lazeeez/homework-1/clef-rag/compare_answers.py
"""

import json
import time

import clef_rag.answer as answer
from common import CHAT_MODEL, RESULTS, load_corpus, open_index, query_embedder
from engine import Engine
from experiments import FINAL

QUESTIONS = [
    "What does the JOKER lab ask participants to do with humor translation?",
    "How is quantum annealing used in the QuantumCLEF tasks?",
    "How does LongEval measure whether retrieval effectiveness changes over time?",
    "What kinds of items are matched in the TalentCLEF job title and skill tasks?",
    "Which signals do eRisk systems use to detect early signs of depression from user posts?",
    "What features or models do PAN systems use to detect AI-generated text?",
    "How are person-place relations evaluated in the HIPE task?",
]


class ImprovedRetriever:
    """Drop-in for clef_rag.retrieve.Retriever that uses the frozen final configuration."""

    engine = None

    def __init__(self, index, models):
        if ImprovedRetriever.engine is None:
            ImprovedRetriever.engine = Engine(index, load_corpus(index), query_embedder(index, models))

    def search(self, question, *, track=None, author=None, paper_ids=None, top_k=6):
        if author:
            raise ValueError("The improved retriever does not implement author filters.")
        return self.engine.search(question, FINAL, track=track, paper_ids=paper_ids)


def run(index, models, question):
    started = time.perf_counter()
    try:
        result = answer.ask(index, models, question)
    except Exception as exc:  # noqa: BLE001 - record failures for review
        return {"error": str(exc), "seconds": round(time.perf_counter() - started, 1)}
    return {
        "answer": result["answer"],
        "supported": result.get("supported"),
        "cited": [[s["document_id"], s["page"], s["title"]] for s in result.get("sources", [])],
        "retrieved": [[s["document_id"], s["page"]] for s in result.get("retrieved_sources", [])],
        "seconds": round(time.perf_counter() - started, 1),
    }


def main():
    from clef_rag.models import LocalModels

    original_retriever = answer.Retriever
    models = LocalModels(CHAT_MODEL)
    rows = []
    with open_index() as index:
        for question in QUESTIONS:
            answer.Retriever = original_retriever
            original = run(index, models, question)
            answer.Retriever = ImprovedRetriever
            improved = run(index, models, question)
            answer.Retriever = original_retriever
            rows.append({"question": question, "original": original, "improved": improved})
            for name, r in (("original", original), ("improved", improved)):
                print(f"\n[{name}] {question}\n{r.get('answer') or 'ERROR: ' + r.get('error', '')}")
                print("  cited:", [(p, pg) for p, pg, _ in r.get("cited", [])])
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "own_questions.json").write_text(
        json.dumps({"chat_model": CHAT_MODEL, "final_config": FINAL.describe(), "rows": rows},
                   indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
