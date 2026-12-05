"""Step D follow-up: improved retriever with 3 passages vs 6 passages, blinded.

Reuses the 6-passage improved answers from answers.py (raw.json) and generates
3-passage answers for the same questions. Writes results/answers_blinded_k3.md and
index/experiments/answers/{raw-k3,key-k3}.json.
"""

import json
import random

import clef_rag.answer
from answers import OUT
from clef_rag.index import Index
from clef_rag.models import LocalModels
from harness import HW, PROJECT

from clef_rag_improved import ImprovedRetriever


class ThreePassages(ImprovedRetriever):
    def search(self, question, **kwargs):
        kwargs["top_k"] = 3
        return super().search(question, **kwargs)


def main():
    previous = json.loads((OUT / "raw.json").read_text())
    models = LocalModels("gemma3:12b")
    rng = random.Random(11)
    raw, key, sheet = [], {}, ["# Step D follow-up — blinded: 3 vs 6 passages (improved retriever)\n",
                               "Same rubric as answers_blinded.md.\n"]
    with Index(PROJECT / "index") as index:
        for case in previous:
            # Install the 3-passage retriever for this question only.
            original = clef_rag.answer.Retriever
            run_case = {k: case[k] for k in ("id", "question", "papers")}
            clef_rag.answer.Retriever = lambda i, m: ThreePassages(i, m, rerank=True)
            try:
                k3 = _ask(index, models, run_case)
            finally:
                clef_rag.answer.Retriever = original
            raw.append({**case, "improved_k3": k3})
            labels = ["improved", "improved_k3"]
            rng.shuffle(labels)
            key[case["id"]] = {"A": labels[0], "B": labels[1]}
            sheet.append(f"\n## {case['id']} ({case['set']})\n\n**Q:** {case['question']}\n\n"
                         f"**Expected:** {case['expected']}  \n**Gold:** {case['gold']}\n")
            for letter, system in zip("AB", labels):
                o = case["improved"] if system == "improved" else k3
                cites = "; ".join(f"{c['source_id']}={c['paper']} p{c['page']}" for c in o["cited"]) or "none"
                sheet.append(f"\n**{letter}:** {o['answer']}\n\n_cited: {cites}_\n")
            print(case["id"], {"k6": case["improved"]["seconds"], "k3": k3["seconds"]}, flush=True)
    (OUT / "raw-k3.json").write_text(json.dumps(raw, indent=1, ensure_ascii=False) + "\n")
    (OUT / "key-k3.json").write_text(json.dumps(key, indent=1) + "\n")
    (HW / "results/answers_blinded_k3.md").write_text("\n".join(sheet))


def _ask(index, models, case):
    """Like answers.run, but keeps whatever retriever is currently installed."""
    import time

    from clef_rag.config import RagError

    t = time.perf_counter()
    try:
        result = clef_rag.answer.ask(index, models, case["question"], paper_refs=case["papers"])
    except RagError as exc:
        result = {"answer": f"ERROR: {exc}", "supported": False, "sources": [], "retrieved_sources": []}
    return {
        "answer": result.get("answer"),
        "supported": result.get("supported"),
        "cited": [{"source_id": s["source_id"], "paper": s["document_id"], "page": s["page"], "text": s["text"]}
                  for s in result.get("sources", [])],
        "retrieved_pages": [(s["document_id"], s["page"]) for s in result.get("retrieved_sources", [])],
        "seconds": round(time.perf_counter() - t, 1),
    }


if __name__ == "__main__":
    main()
