"""End-to-end answer evaluation: same questions, same answer chain, two indexes.

For every question, the starter's full ``clef_rag.answer.ask`` pipeline
(routing, retrieval, support check, cited answer, citation review) runs once
per index. The generated answer is then graded against the question's
reference answer by the allowed local model (gemma3:12b) acting as a judge.
The judge sees only the question, the reference answer and one system answer,
never which index produced it.

Grades: correct = 1, partial = 0.5, incorrect = 0, abstained = 0 (the system
said it lacked evidence). We also record whether any cited passage comes from
the gold paper / gold page.

    uv run --project homework_1/clef-rag python user/matif31/homework-1/answer_eval.py \
        --questions user/matif31/homework-1/eval/hard_questions.json --split test --limit 60 \
        --index baseline=homework_1/clef-rag/index/baseline \
        --index improved=homework_1/clef-rag/index/full \
        --output user/matif31/homework-1/results/answers_test.json
"""

import argparse
import json
import logging
import time
from pathlib import Path
from statistics import fmean

import numpy as np
from clef_rag.answer import ask
from clef_rag.index import Index
from clef_rag.models import LocalModels

JUDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": ["correct", "partial", "incorrect"]},
    },
    "required": ["reason", "verdict"],
}
JUDGE_SYSTEM = (
    "You grade answers from a question-answering system about scientific papers. Compare the system answer "
    "with the reference answer. verdict=correct if the system answer states the key fact(s) of the reference "
    "answer (paraphrases, extra correct detail and different number formatting are fine); partial if it states "
    "some but not all key facts, or is vaguer but compatible; incorrect if it contradicts the reference, answers a "
    "different question, or misses the key fact. Judge only against the reference answer. First give a short "
    "reason, then the verdict, in the required JSON."
)
SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "abstained": 0.0, "error": 0.0}


def judge(models, case, answer):
    result = models.chat(
        JUDGE_SYSTEM,
        json.dumps(
            {
                "question": case["question"],
                "reference_answer": case["expected_answer"],
                "system_answer": answer,
            },
            ensure_ascii=False,
        ),
        schema=JUDGE_SCHEMA,
        max_tokens=250,
    )
    return result["verdict"], result["reason"]


def run(cases, runs, output):
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    models = LocalModels("gemma3:12b")
    report = {"judge_model": "gemma3:12b", "judge_digest": models.digest("gemma3:12b"), "runs": {}}
    for name, directory in runs:
        rows = []
        with Index(Path(directory)) as index:
            for number, case in enumerate(cases, 1):
                started = time.perf_counter()
                row = {"id": case["id"], "question": case["question"],
                       "expected_answer": case.get("expected_answer")}
                try:
                    result = ask(index, models, case["question"],
                                 paper_refs=case.get("papers"), track=case.get("track"))
                    row["answer"] = result["answer"]
                    row["supported"] = result.get("supported")
                    row["cited"] = [[s["document_id"], s["page"]] for s in result.get("sources", [])]
                    gold = case.get("gold_sources", [])
                    row["cited_gold_paper"] = any(
                        c[0] == g["paper"] for c in row["cited"] for g in gold
                    )
                    row["cited_gold_page"] = any(
                        c[0] == g["paper"] and c[1] in g["pages"] for c in row["cited"] for g in gold
                    )
                    if result.get("supported") is not True:
                        row["verdict"], row["judge_reason"] = "abstained", ""
                    else:
                        row["verdict"], row["judge_reason"] = judge(models, case, result["answer"])
                except Exception as exc:  # noqa: BLE001 - record and continue
                    row["verdict"], row["error"] = "error", str(exc)
                row["score"] = SCORES[row["verdict"]]
                row["seconds"] = round(time.perf_counter() - started, 2)
                rows.append(row)
                print(f"[{name} {number}/{len(cases)}] {row['verdict']}: {case['question'][:80]}", flush=True)
                report["runs"][name] = {"index_dir": str(directory), "results": rows}
                output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        report["runs"][name]["summary"] = {
            "questions": len(rows),
            "answer_score": fmean(r["score"] for r in rows),
            **{f"{v}": sum(r["verdict"] == v for r in rows) for v in SCORES},
            "cited_gold_paper": fmean(r.get("cited_gold_paper", False) for r in rows),
            "cited_gold_page": fmean(r.get("cited_gold_page", False) for r in rows),
            "median_seconds": float(np.median([r["seconds"] for r in rows])),
        }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def paired(report, base, cand, key, seed=0, iterations=20000):
    b = {r["id"]: float(r.get(key) or 0) for r in report["runs"][base]["results"]}
    c = {r["id"]: float(r.get(key) or 0) for r in report["runs"][cand]["results"]}
    ids = sorted(set(b) & set(c))
    diff = np.array([c[i] - b[i] for i in ids])
    rng = np.random.default_rng(seed)
    null = (rng.choice((-1.0, 1.0), size=(iterations, diff.size)) * diff).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(diff.mean()) - 1e-12) + 1) / (iterations + 1)
    return diff.mean(), p, int(np.sum(diff > 0)), int(np.sum(diff < 0))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--index", action="append", required=True, help="name=index_dir")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cases = [c for c in json.loads(args.questions.read_text()) if c.get("expected_answer")]
    if args.split != "all":
        cases = [c for c in cases if c.get("split") == args.split]
    cases = cases[: args.limit] if args.limit else cases
    runs = [item.split("=", 1) for item in args.index]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run(cases, runs, args.output)
    names = [name for name, _ in runs]
    for name in names:
        print(name, json.dumps(report["runs"][name]["summary"]))
    if len(names) == 2:
        for key in ("score", "cited_gold_paper", "cited_gold_page"):
            delta, p, better, worse = paired(report, names[0], names[1], key)
            print(f"{key}: Δ={delta:+.3f} p={p:.4f} better={better} worse={worse}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
