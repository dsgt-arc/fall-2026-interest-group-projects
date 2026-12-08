"""Ask the same open questions to the starter and improved systems and save both answers."""

import json
import sys
import time
from pathlib import Path

import improved
from clef_rag import answer, retrieve
from clef_rag.index import Index
from clef_rag.models import LocalModels

HERE = Path(__file__).resolve().parent
INDEX = HERE.parents[2] / "homework_1" / "clef-rag" / "index"
IDS = sys.argv[1:] or ["open-4", "open-12", "open-22", "open-26", "open-30"]

cases = {c["id"]: c for c in json.loads((HERE / "eval" / "open_questions.json").read_text())}
starter = retrieve.Retriever
rows = []
with Index(INDEX) as index:
    models = LocalModels("gemma3:4b")
    for case_id in IDS:
        case = cases[case_id]
        row = {"id": case_id, "question": case["question"], "expected": case["expected_answer"],
               "gold": case["gold_sources"]}
        for name, cls in (("baseline", starter), ("improved", improved.ImprovedRetriever)):
            answer.Retriever = cls
            started = time.perf_counter()
            try:
                result = answer.ask(index, models, case["question"])
                row[name] = {
                    "answer": result["answer"],
                    "cited": [[s["document_id"], s["page"]] for s in result["sources"]],
                }
            except Exception as exc:  # noqa: BLE001 - record and continue
                row[name] = {"error": str(exc)}
            row[name]["seconds"] = round(time.perf_counter() - started, 1)
            print(f"{case_id} {name}: {row[name]}", flush=True)
        rows.append(row)
(HERE / "results" / "answer-comparison.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
