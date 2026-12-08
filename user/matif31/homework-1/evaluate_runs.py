"""Retrieval evaluation of several indexes on the same page-labelled questions.

Uses the starter's retriever (clef_rag.retrieve.Retriever, unchanged: Chroma +
BM25, reciprocal-rank fusion, six passages, opening-context slot) and the
starter's ir-measures metric code (clef_rag.metrics.retrieval_metrics), so the
numbers mean exactly what they mean in the starter's eval/README.md. The only
thing that differs between runs is the index, i.e. the ingestion pipeline.

Questions are run without paper or track filters (open-corpus search).

    uv run --project homework_1/clef-rag python user/matif31/homework-1/evaluate_runs.py \
        --questions user/matif31/homework-1/eval/hard_questions.json --split dev \
        --index baseline=homework_1/clef-rag/index/baseline \
        --index full=homework_1/clef-rag/index/full \
        --output-dir user/matif31/homework-1/results/dev
"""

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from clef_rag.index import Index
from clef_rag.metrics import retrieval_metrics
from clef_rag.models import LocalModels
from clef_rag.retrieve import Retriever

CUTOFFS = (1, 3, 6)


def score(case, sources):
    gold = case["gold_sources"]
    gold_papers = {g["paper"] for g in gold}
    papers = [s["document_id"] for s in sources]
    first_paper = next((i for i, p in enumerate(papers, 1) if p in gold_papers), None)
    return {
        "metrics": retrieval_metrics(sources, gold, CUTOFFS),
        "paper_hit": first_paper is not None,
        "paper_rr": 1 / first_paper if first_paper else 0.0,
    }


def run_index(name, directory, cases, output):
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    rows = []
    with Index(Path(directory)) as index:
        retriever = Retriever(index, LocalModels())
        manifest = index.manifest
        for case in cases:
            started = time.perf_counter()
            row = {"id": case["id"], "split": case.get("split"), "question": case["question"]}
            try:
                ids = None
                if case.get("papers"):
                    from clef_rag.catalog import resolve_papers

                    ids = resolve_papers(index.db, case["papers"])
                sources = retriever.search(
                    case["question"], paper_ids=ids, track=case.get("track")
                )
                row["retrieved"] = [
                    [s["document_id"], s["page"], s.get("section")] for s in sources
                ]
                row.update(score(case, sources))
            except Exception as exc:  # noqa: BLE001 - record and continue
                row["error"] = str(exc)
            row["seconds"] = round(time.perf_counter() - started, 3)
            rows.append(row)
    scored = [r for r in rows if "metrics" in r]
    summary = {
        "questions": len(rows),
        "scored": len(scored),
        "errors": len(rows) - len(scored),
        "paper_hit@6": fmean(r["paper_hit"] for r in scored) if scored else None,
        "paper_mrr@6": fmean(r["paper_rr"] for r in scored) if scored else None,
        "mean_seconds": fmean(r["seconds"] for r in rows) if rows else None,
    }
    for k in CUTOFFS:
        for metric in ("precision", "recall", "hit", "reciprocal_rank", "ndcg"):
            summary[f"{metric}@{k}"] = (
                fmean(r["metrics"][str(k)][metric] for r in scored) if scored else None
            )
    report = {
        "run": name,
        "index_dir": str(directory),
        "manifest": {
            key: manifest.get(key)
            for key in ("chunks", "variant", "chunk_bytes", "overlap_bytes", "embedding_digest",
                        "created_at")
        },
        "summary": summary,
        "results": rows,
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return name, summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--index", action="append", required=True, help="name=index_dir")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    cases = json.loads(args.questions.read_text())
    cases = [c for c in cases if c.get("gold_sources")]
    if args.split != "all":
        cases = [c for c in cases if c.get("split") == args.split]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = [item.split("=", 1) for item in args.index]
    with ProcessPoolExecutor(max_workers=len(runs)) as pool:
        futures = [
            pool.submit(run_index, name, directory, cases, args.output_dir / f"{name}.json")
            for name, directory in runs
        ]
        summaries = dict(future.result() for future in futures)
    columns = ("hit@1", "hit@6", "reciprocal_rank@6", "ndcg@6", "paper_hit@6", "paper_mrr@6")
    print(f"{len(cases)} questions ({args.split})")
    print("| run | " + " | ".join(columns) + " |")
    print("|---" * (len(columns) + 1) + "|")
    for name, summary in summaries.items():
        print(f"| {name} | " + " | ".join(f"{summary[c]:.3f}" for c in columns) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
