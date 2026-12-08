"""Print macro-averaged retrieval metrics per system and question split."""

import json
from pathlib import Path
from statistics import fmean

RESULTS = Path(__file__).resolve().parent / "results"
SPLITS = json.loads((RESULTS.parent / "eval" / "open_questions.json").read_text())
SPLIT = {case["id"]: case["split"] for case in SPLITS}

print("| System | Questions | n | P@1 | MRR@6 | nDCG@6 | Recall@6 | Hit@6 |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for qset, splits in (("pilot", [None]), ("open", ["dev", "test"])):
    for split in splits:
        for system in ("baseline", "improved"):
            report = json.loads((RESULTS / f"{system}-{qset}-retrieval.json").read_text())
            rows = [
                r
                for r in report["results"]
                if "retrieval_metrics" in r and (split is None or SPLIT[r["id"]] == split)
            ]

            def mean(k, name):
                return fmean(r["retrieval_metrics"][k][name] for r in rows)

            label = "pilot" if split is None else f"open-{split}"
            print(
                f"| {system} | {label} | {len(rows)} | {mean('1', 'precision'):.3f} | "
                f"{mean('6', 'reciprocal_rank'):.3f} | {mean('6', 'ndcg'):.3f} | "
                f"{mean('6', 'recall'):.3f} | {mean('6', 'hit'):.3f} |"
            )
