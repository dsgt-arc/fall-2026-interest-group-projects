"""Paired significance tests between two evaluate_runs.py reports.

For each metric, the per-question difference (candidate - baseline) is tested
with a two-sided paired randomization (sign-flip) test, and a 95% bootstrap
confidence interval is reported for the mean difference. Questions are paired
by id; only questions scored in both runs are used.

    uv run --project homework_1/clef-rag python user/matif31/homework-1/compare_runs.py \
        user/matif31/homework-1/results/test/baseline.json \
        user/matif31/homework-1/results/test/full.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = {
    "Hit@1": lambda r: r["metrics"]["1"]["hit"],
    "Hit@6": lambda r: r["metrics"]["6"]["hit"],
    "MRR@6": lambda r: r["metrics"]["6"]["reciprocal_rank"],
    "nDCG@6": lambda r: r["metrics"]["6"]["ndcg"],
    "Paper hit@6": lambda r: float(r["paper_hit"]),
    "Paper MRR@6": lambda r: r["paper_rr"],
}


def paired_test(diff, rng, iterations=20000):
    observed = diff.mean()
    signs = rng.choice((-1.0, 1.0), size=(iterations, diff.size))
    null = (signs * diff).mean(axis=1)
    p = (np.sum(np.abs(null) >= abs(observed) - 1e-12) + 1) / (iterations + 1)
    boots = rng.choice(diff, size=(iterations, diff.size), replace=True).mean(axis=1)
    return observed, p, np.percentile(boots, [2.5, 97.5])


def compare(baseline_path, candidate_path, seed=0):
    base = {r["id"]: r for r in json.loads(Path(baseline_path).read_text())["results"] if "metrics" in r}
    cand = {r["id"]: r for r in json.loads(Path(candidate_path).read_text())["results"] if "metrics" in r}
    ids = sorted(set(base) & set(cand))
    rng = np.random.default_rng(seed)
    rows = []
    for name, get in METRICS.items():
        b = np.array([get(base[i]) for i in ids])
        c = np.array([get(cand[i]) for i in ids])
        delta, p, (low, high) = paired_test(c - b, rng)
        rows.append(
            {
                "metric": name,
                "baseline": float(b.mean()),
                "candidate": float(c.mean()),
                "delta": float(delta),
                "ci95": [float(low), float(high)],
                "p": float(p),
                "better": int(np.sum(c > b)),
                "worse": int(np.sum(c < b)),
                "same": int(np.sum(c == b)),
            }
        )
    return ids, rows


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--json", type=Path, help="Also write the comparison as JSON")
    args = parser.parse_args(argv)
    ids, rows = compare(args.baseline, args.candidate)
    print(f"{args.candidate.stem} vs {args.baseline.stem} on {len(ids)} paired questions")
    print("| Metric | Baseline | Candidate | Δ | 95% CI | p | better/worse/same |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['metric']} | {r['baseline']:.3f} | {r['candidate']:.3f} | {r['delta']:+.3f} | "
            f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['p']:.4f} | "
            f"{r['better']}/{r['worse']}/{r['same']} |"
        )
    if args.json:
        args.json.write_text(
            json.dumps({"baseline": str(args.baseline), "candidate": str(args.candidate),
                        "questions": len(ids), "comparison": rows}, indent=2) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
