"""Summarize final `clef-rag evaluate` reports into results/final_summary.{json,md}."""

import json
import sys
from pathlib import Path

import numpy as np

HW = Path(__file__).resolve().parent.parent
SYSTEMS = ("shipped", "norerank", "improved")
KEYS = ("ndcg", "reciprocal_rank", "hit")


def rows(path):
    report = json.loads(path.read_text())
    out = {}
    for r in report["results"]:
        if "retrieval_metrics" not in r:
            continue
        m = {k: r["retrieval_metrics"]["6"][k] for k in KEYS}
        gold = {paper for paper, _page in r["gold_pages"]}  # stored as [paper, page] pairs
        m["paper_hit"] = float(any(s["document_id"] in gold for s in r["retrieved_sources"][:6]))
        m["seconds"] = r["elapsed_seconds"]
        out[r["id"]] = m
    return out, report["summary"]["errors"]


def compare(base, other, ids, seed=0):
    d = np.array([other[i]["ndcg"] - base[i]["ndcg"] for i in ids])
    w, l = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    means = d[np.random.default_rng(seed).integers(0, len(d), (5000, len(d)))].mean(axis=1)
    return {"wins": w, "ties": len(d) - w - l, "losses": l, "delta_ndcg": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}


def main(out_dir):
    out_dir = Path(out_dir)
    split = {q["id"]: q["split"] for q in json.loads((HW / "eval/questions_unfiltered.json").read_text())}
    summary, md = {}, [("| Question set | System | n | nDCG@6 | MRR@6 | Page Hit@6 | Paper Hit@6 | "
                       "W/T/L vs shipped | ΔnDCG [95% CI] | Median s/question | Errors |"),
                       "|---|---|---|---|---|---|---|---|---|---|---|"]
    for qset in ("new", "pilot"):
        data = {s: rows(out_dir / f"{qset}-{s}.json") for s in SYSTEMS}
        subsets = {"pilot (provided)": None} if qset == "pilot" else {"dev": "dev", "test (held out)": "test"}
        for label, which in subsets.items():
            ids = sorted(i for i in data["shipped"][0] if which is None or split.get(i) == which)
            for s in SYSTEMS:
                r, errors = data[s]
                entry = {k: float(np.mean([r[i][k] for i in ids])) for k in (*KEYS, "paper_hit")}
                entry["median_seconds"] = float(np.median([r[i]["seconds"] for i in ids]))
                entry["n"], entry["errors"] = len(ids), errors
                if s != "shipped":
                    entry["vs_shipped"] = compare(data["shipped"][0], r, ids)
                summary.setdefault(label, {})[s] = entry
                c = entry.get("vs_shipped")
                cmp = (f"{c['wins']}/{c['ties']}/{c['losses']} | {c['delta_ndcg']:+.3f} "
                       f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]") if c else "— | —"
                md.append(f"| {label} | {s} | {len(ids)} | {entry['ndcg']:.3f} | {entry['reciprocal_rank']:.3f} | "
                          f"{entry['hit']:.2f} | {entry['paper_hit']:.2f} | {cmp} | {entry['median_seconds']:.1f} | {errors} |")
    (HW / "results").mkdir(exist_ok=True)
    (HW / "results/final_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (HW / "results/final_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1])
