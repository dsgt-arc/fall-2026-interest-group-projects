"""Check that Engine(Config()) returns exactly what the starter's Retriever returns.

Every experiment is measured with Engine, so this check is what makes its baseline
numbers the starter's numbers. Compares chunk IDs in order for pilot questions (with
their paper/track filters) and a sample of held-out questions (open corpus).

    uv run --no-sync python ../../user/lazeeez/homework-1/clef-rag/parity.py --heldout 40
"""

import argparse
import json

from common import EVAL, PILOT, RESULTS, load_corpus, load_questions, open_index, query_embedder
from engine import Config, Engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout", type=int, default=40)
    args = parser.parse_args()

    from clef_rag.catalog import resolve_papers
    from clef_rag.models import LocalModels
    from clef_rag.retrieve import Retriever

    models = LocalModels()  # chat model is unused here; retrieval needs only embeddings
    cases = [c for c in json.loads(PILOT.read_text()) if c.get("gold_sources")]
    heldout = EVAL / "heldout.json"
    if heldout.exists():
        cases += load_questions(heldout)[: args.heldout]

    with open_index() as index:
        engine = Engine(index, load_corpus(index), query_embedder(index, models))
        starter = Retriever(index, models)
        rows, matches = [], 0
        for case in cases:
            ids = resolve_papers(index.db, case.get("papers", [])) or None
            expected = starter.search(case["question"], paper_ids=ids, track=case.get("track"))
            actual = engine.search(case["question"], Config(), paper_ids=ids, track=case.get("track"))
            same = [s["id"] for s in expected] == [s["id"] for s in actual]
            matches += same
            rows.append({"id": case["id"], "match": same})
            print(f"{'OK ' if same else 'DIFF'} {case['id']}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = {"questions": len(rows), "identical_rankings": matches, "rows": rows}
    (RESULTS / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{matches}/{len(rows)} identical rankings")


if __name__ == "__main__":
    main()
