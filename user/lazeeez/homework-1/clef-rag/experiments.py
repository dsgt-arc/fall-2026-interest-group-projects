"""Score retrieval configurations with the starter's own metrics (clef_rag.metrics).

Dev: every single-change config against the baseline, to decide what to keep.
Test: only the baseline and the frozen final config, run once at the end.
Pilot: the starter's 12 scored questions with their filters, as a regression check.

    uv run --no-sync python ../../user/lazeeez/homework-1/clef-rag/experiments.py --split dev
    uv run --no-sync python ../../user/lazeeez/homework-1/clef-rag/experiments.py --split test
    uv run --no-sync python ../../user/lazeeez/homework-1/clef-rag/experiments.py --split pilot
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from common import (
    EVAL, INDEX, PILOT, RESULTS, load_corpus, load_questions, open_index, paired_randomization, query_embedder,
)
from engine import Config, Engine

BASE = Config()
EXACT = replace(BASE, name="exact dense search", dense="exact")
# One change at a time against the shipped baseline (dev split only).
SINGLE_CHANGES = [
    BASE,
    EXACT,
    replace(BASE, name="no opening-passage prepend", prepend_intro="never"),
    replace(EXACT, name="exact, dim 512", dim=512),
    replace(EXACT, name="exact, dim 256", dim=256),
    replace(EXACT, name="exact, dim 128", dim=128),
    replace(BASE, name="candidates 50", k_dense=50, k_lexical=50),
    replace(BASE, name="candidates 100", k_dense=100, k_lexical=100),
    replace(BASE, name="weights dense 0.7 / bm25 0.3", w_dense=0.7, w_lexical=0.3),
    replace(BASE, name="weights dense 0.3 / bm25 0.7", w_dense=0.3, w_lexical=0.7),
    replace(BASE, name="dense only", w_lexical=0.0, k_lexical=1),
    replace(BASE, name="bm25 only", w_dense=0.0, k_dense=1),
]
# Round 2 (dev only): combine the single changes that helped. "named" equals "never" on
# open-corpus questions; it keeps the opening passages when a user names papers.
NAMED = replace(EXACT, prepend_intro="named")
COMBINATIONS = [
    BASE,
    replace(NAMED, name="exact + intro only when named"),
    replace(NAMED, name="  + weights 0.3/0.7", w_dense=0.3, w_lexical=0.7),
    replace(NAMED, name="  + weights 0.4/0.6", w_dense=0.4, w_lexical=0.6),
    replace(NAMED, name="  + weights 0.2/0.8", w_dense=0.2, w_lexical=0.8),
    replace(NAMED, name="  + weights 0.3/0.7, dim 512", w_dense=0.3, w_lexical=0.7, dim=512),
    replace(NAMED, name="  + weights 0.3/0.7, cand 10", w_dense=0.3, w_lexical=0.7, k_dense=10, k_lexical=10),
    replace(NAMED, name="  + weights 0.3/0.7, cand 40", w_dense=0.3, w_lexical=0.7, k_dense=40, k_lexical=40),
    replace(NAMED, name="  bm25 only", w_dense=0.0, k_dense=1),
    replace(NAMED, name="  exact dense only", w_lexical=0.0, k_lexical=1),
]
# Frozen after reading dev results only (2026-12-06); see README. Not tuned on test.
FINAL = replace(NAMED, name="final", w_dense=0.3, w_lexical=0.7)

CUTOFFS = (1, 3, 6)
HEADLINE = ("mrr@6", "ndcg@6", "hit@6", "paper_hit@6")


def score(engine, cases, config, *, use_filters):
    from clef_rag.catalog import resolve_papers
    from clef_rag.metrics import retrieval_metrics

    rows = []
    for case in cases:
        ids = resolve_papers(engine.index.db, case.get("papers", [])) or None if use_filters else None
        track = case.get("track") if use_filters else None
        sources = engine.search(case["question"], config, paper_ids=ids, track=track)
        metrics = retrieval_metrics(sources, case["gold_sources"], CUTOFFS)
        gold_papers = {g["paper"] for g in case["gold_sources"]}
        rows.append({
            "id": case["id"],
            "pages": [[s["document_id"], s["page"]] for s in sources],
            "mrr@6": metrics["6"]["reciprocal_rank"],
            "ndcg@6": metrics["6"]["ndcg"],
            "hit@6": metrics["6"]["hit"],
            "hit@1": metrics["1"]["hit"],
            "recall@6": metrics["6"]["recall"],
            "paper_hit@6": float(any(s["document_id"] in gold_papers for s in sources)),
        })
    return rows


def summarize(rows):
    return {k: fmean(r[k] for r in rows) for k in ("hit@1", "mrr@6", "ndcg@6", "hit@6", "recall@6", "paper_hit@6")}


def run(engine, cases, configs, *, use_filters):
    report, baseline_rows = {}, None
    for config in configs:
        started = time.perf_counter()
        rows = score(engine, cases, config, use_filters=use_filters)
        entry = {"config": config.describe(), "summary": summarize(rows),
                 "seconds": round(time.perf_counter() - started, 1), "per_question": rows}
        if baseline_rows is None:
            baseline_rows = rows
        else:
            entry["vs_baseline"] = {
                k: paired_randomization([r[k] for r in baseline_rows], [r[k] for r in rows]) for k in HEADLINE
            }
        report[config.name] = entry
        s = entry["summary"]
        p = entry.get("vs_baseline", {}).get("mrr@6", {}).get("p_value")
        print(f"{config.name:32s} Hit@1 {s['hit@1']:.3f}  MRR@6 {s['mrr@6']:.3f}  nDCG@6 {s['ndcg@6']:.3f}  "
              f"Hit@6 {s['hit@6']:.3f}  paper {s['paper_hit@6']:.3f}" + (f"  p(MRR)={p:.4f}" if p else ""))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "pilot"], required=True)
    parser.add_argument("--index-dir", type=Path, default=INDEX, help="e.g. a re-chunked variant index")
    parser.add_argument("--label", default="", help="suffix for the results file")
    parser.add_argument("--round", choices=["single", "combined"], default="single", help="dev config set")
    args = parser.parse_args()

    from clef_rag.models import LocalModels

    if args.split == "pilot":
        cases = [c for c in json.loads(PILOT.read_text()) if c.get("gold_sources")]
    else:
        cases = load_questions(EVAL / "heldout.json", args.split)
    if args.split == "dev":
        configs = SINGLE_CHANGES if args.round == "single" else COMBINATIONS
    else:
        if FINAL is None:
            raise SystemExit("Freeze FINAL from dev results before running test or pilot.")
        configs = [BASE, FINAL]

    with open_index(args.index_dir) as index:
        engine = Engine(index, load_corpus(index), query_embedder(index, LocalModels()))
        print(f"{len(cases)} {args.split} questions; index {index.manifest['generation']} "
              f"({index.manifest['chunks']} passages, {index.manifest['chunk_bytes']}-byte chunks)")
        report = run(engine, cases, configs, use_filters=args.split == "pilot")
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / f"{args.split}{('-' + args.label) if args.label else ''}.json"
    output.write_text(json.dumps({"questions": len(cases), "configs": report}, indent=2) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
