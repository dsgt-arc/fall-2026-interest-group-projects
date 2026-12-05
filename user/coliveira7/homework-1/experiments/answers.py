"""Step D: generate answers with the shipped and improved retrievers, blinded for grading.

Both systems use the unchanged clef_rag.answer.ask (gemma3:12b answer + citation review);
only the retriever differs. Writes:
  index/experiments/answers/raw.json      full outputs (local, git-ignored)
  results/answers_blinded.md              A/B sheet for grading, system hidden
  index/experiments/answers/key.json      which of A/B is which (opened after grading)
"""

import json
import random
import time

import clef_rag.answer
from clef_rag.config import RagError
from clef_rag.index import Index
from clef_rag.models import LocalModels
from clef_rag.retrieve import Retriever
from harness import HW, PROJECT

from clef_rag_improved import ImprovedRetriever

OUT = PROJECT / "index/experiments/answers"
OUT.mkdir(parents=True, exist_ok=True)


def pick():
    rng = random.Random(2026)
    new = json.loads((HW / "eval/questions_unfiltered.json").read_text())
    pilot = json.loads((PROJECT / "eval/questions.json").read_text())
    gaic = [q for q in new if q["id"] in {f"u{i}" for i in range(36, 44)}]  # Touché GAIC questions
    other = [q for q in new if q not in gaic]
    named = [q for q in pilot if q["category"] == "paper"]
    chosen = rng.sample(gaic, 4) + rng.sample(other, 5) + rng.sample(named, 3)
    return [{"id": q["id"], "question": q["question"], "papers": q.get("papers"),
             "expected": q["expected_answer"], "gold": q["gold_sources"],
             "set": "pilot" if q in named else q["split"]} for q in chosen]


def run(index, models, case, system):
    clef_rag.answer.Retriever = Retriever if system == "shipped" else (
        lambda i, m: ImprovedRetriever(i, m, rerank=True))
    t = time.perf_counter()
    try:
        result = clef_rag.answer.ask(index, models, case["question"], paper_refs=case["papers"])
    except RagError as exc:  # e.g. the shared router rejecting the question; same for both systems
        result = {"answer": f"ERROR: {exc}", "supported": False, "sources": [], "retrieved_sources": []}
    retrieved = result.get("retrieved_sources", [])
    return {
        "answer": result.get("answer"),
        "supported": result.get("supported"),
        "cited": [{"source_id": s["source_id"], "paper": s["document_id"], "page": s["page"], "text": s["text"]}
                  for s in result.get("sources", [])],  # passages the answer actually cites
        "retrieved_pages": [(s["document_id"], s["page"]) for s in retrieved],
        "seconds": round(time.perf_counter() - t, 1),
    }


def main():
    cases = pick()
    models = LocalModels("gemma3:12b")
    rng = random.Random(7)
    raw, key, sheet = [], {}, ["# Step D — blinded answer sheet\n",
                               ("Grade each answer against the expected answer and its cited passages: "
                               "**correct** (all key facts, no false claims), **partial** (some key facts, "
                               "or a minor error), **wrong** (main fact missing or false claims), "
                               "**abstained** (declined/withheld).\n")]
    with Index(PROJECT / "index") as index:
        for case in cases:
            outputs = {s: run(index, models, case, s) for s in ("shipped", "improved")}
            raw.append({**case, **outputs})
            labels = ["shipped", "improved"]
            rng.shuffle(labels)
            key[case["id"]] = {"A": labels[0], "B": labels[1]}
            sheet.append(f"\n## {case['id']} ({case['set']})\n\n**Q:** {case['question']}\n\n"
                         f"**Expected:** {case['expected']}  \n**Gold:** {case['gold']}\n")
            for letter, system in zip("AB", labels):
                o = outputs[system]
                cites = "; ".join(f"{c['source_id']}={c['paper']} p{c['page']}" for c in o["cited"]) or "none"
                sheet.append(f"\n**{letter}:** {o['answer']}\n\n_cited: {cites}_\n")
            print(case["id"], {s: outputs[s]["seconds"] for s in outputs}, flush=True)
    (OUT / "raw.json").write_text(json.dumps(raw, indent=1, ensure_ascii=False) + "\n")
    (OUT / "key.json").write_text(json.dumps(key, indent=1) + "\n")
    (HW / "results/answers_blinded.md").write_text("\n".join(sheet))


if __name__ == "__main__":
    main()
