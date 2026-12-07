import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

N_BOOTSTRAP = 10000
rng = np.random.default_rng(42)


def load(variant, benchmark):
    path = RESULTS / f"{variant}-retrieval-{benchmark}.json"
    return {
        r["id"]: r
        for r in json.loads(path.read_text())["results"]
    }


def paper_recall(r):
    gold = {p[0] for p in r["gold_pages"]}
    retrieved = {
        s["document_id"]
        for s in r["retrieved_sources"]
    }
    return len(gold & retrieved) / len(gold)


def paper_precision(r):
    gold = {p[0] for p in r["gold_pages"]}
    retrieved = {
        s["document_id"]
        for s in r["retrieved_sources"]
    }
    return len(gold & retrieved) / len(retrieved) if retrieved else 0.0


def distinct_papers(r):
    return len({
        s["document_id"]
        for s in r["retrieved_sources"]
    })


def bootstrap(b, d):
    delta = np.asarray(d) - np.asarray(b)
    n = len(delta)

    indices = rng.integers(
        0, n, size=(N_BOOTSTRAP, n)
    )

    samples = delta[indices].mean(axis=1)
    lower, upper = np.percentile(samples, [2.5, 97.5])

    return delta.mean(), lower, upper


metrics = {
    "Paper Recall@6": paper_recall,
    "Paper Precision@6": paper_precision,
    "Page Recall@3": lambda r:
        r["retrieval_metrics"]["3"]["recall"],
    "Page Recall@6": lambda r:
        r["retrieval_metrics"]["6"]["recall"],
    "MAP@6": lambda r:
        r["retrieval_metrics"]["6"]["average_precision"],
    "nDCG@6": lambda r:
        r["retrieval_metrics"]["6"]["ndcg"],
    "Distinct papers": distinct_papers
}

report = {}

for benchmark in ["custom", "expanded"]:

    baseline = load("baseline", benchmark)
    diversity = load("diversity", benchmark)

    assert baseline.keys() == diversity.keys()

    ids = list(baseline)

    print(f"\n{benchmark.upper()} (n={len(ids)})")
    print("-" * 80)
    print(f"{'Metric':<20} {'Baseline':>9} "
          f"{'Diverse':>9} {'Change':>9} "
          f"{'95% CI':>22}")

    report[benchmark] = {}

    differences = [
        paper_recall(diversity[q]) - paper_recall(baseline[q])
        for q in ids
    ]

    print("Paper recall improved:",
          sum(v > 1e-9 for v in differences))
    print("Paper recall unchanged:",
          sum(abs(v) <= 1e-9 for v in differences))
    print("Paper recall worsened:",
          sum(v < -1e-9 for v in differences))


    for name, fn in metrics.items():

        b = [fn(baseline[q]) for q in ids]
        d = [fn(diversity[q]) for q in ids]

        change, lower, upper = bootstrap(b, d)

        print(
            f"{name:<20} "
            f"{np.mean(b):9.4f} "
            f"{np.mean(d):9.4f} "
            f"{change:+9.4f} "
            f"[{lower:+.4f}, {upper:+.4f}]"
        )

        report[benchmark][name] = {
            "baseline": float(np.mean(b)),
            "diversified": float(np.mean(d)),
            "difference": float(change),
            "ci95": [float(lower), float(upper)]
        }

output = RESULTS / "statistical-analysis.json"
output.write_text(json.dumps(report, indent=2))

print(f"\nSaved: {output}")


# Final supplementary analysis

from math import comb
from collections import Counter


def precision_ceiling(r):
    gold = {p[0] for p in r["gold_pages"]}
    retrieved = {
        s["document_id"]
        for s in r["retrieved_sources"]
    }

    if not retrieved:
        return 0.0

    return min(len(gold), len(retrieved)) / len(retrieved)


def normalized_precision(r):
    ceiling = precision_ceiling(r)
    return paper_precision(r) / ceiling if ceiling else 0.0


def sign_test(changes):
    up = sum(v > 1e-9 for v in changes)
    down = sum(v < -1e-9 for v in changes)
    tied = len(changes) - up - down
    n = up + down

    p = min(
        1.0,
        2 * sum(
            comb(n, k)
            for k in range(min(up, down) + 1)
        ) / 2**n
    ) if n else 1.0

    return {
        "improved": up,
        "worsened": down,
        "tied": tied,
        "p_value": p
    }


b = load("baseline", "expanded")
d = load("diversity", "expanded")

extra = {}

print("\nPRECISION CEILING ANALYSIS")

gold_counts = Counter(
    len({p[0] for p in r["gold_pages"]})
    for r in b.values()
)

print("Gold papers per question:", dict(gold_counts))
extra["gold_paper_counts"] = dict(gold_counts)

for name, rows in [
    ("baseline", b),
    ("diversified", d)
]:
    observed = float(np.mean([
        paper_precision(r) for r in rows.values()
    ]))

    ceiling = float(np.mean([
        precision_ceiling(r) for r in rows.values()
    ]))

    normalized = float(np.mean([
        normalized_precision(r) for r in rows.values()
    ]))

    extra[name] = {
        "observed_precision": observed,
        "mean_precision_ceiling": ceiling,
        "mean_normalized_precision": normalized,
        "ratio_of_means": observed / ceiling
    }

    print(name)
    print("  Observed precision:", round(observed, 4))
    print("  Precision ceiling:", round(ceiling, 4))
    print("  Mean normalized precision:", round(normalized, 4))
    print("  Ratio of means:", round(observed / ceiling, 4))


print("\nEXACT SIGN TESTS")

extra["sign_tests"] = {}

for name, fn in {
    "Paper Recall@6": paper_recall,
    "Page Recall@3": lambda r:
        r["retrieval_metrics"]["3"]["recall"],
    "Page Recall@6": lambda r:
        r["retrieval_metrics"]["6"]["recall"]
}.items():

    result = sign_test([
        fn(d[q]) - fn(b[q]) for q in b
    ])

    extra["sign_tests"][name] = result
    print(name, result)


print("\nRECALL HEADROOM")

baseline_recall = float(np.mean([
    paper_recall(r) for r in b.values()
]))

diversity_recall = float(np.mean([
    paper_recall(r) for r in d.values()
]))

headroom = 1 - baseline_recall
gain = diversity_recall - baseline_recall

print("Baseline recall:", baseline_recall)
print("Available headroom:", headroom)
print("Observed gain:", gain)
print("Fraction of headroom recovered:", gain / headroom)

extra["recall_headroom"] = {
    "baseline_recall": baseline_recall,
    "available_headroom": headroom,
    "observed_gain": gain,
    "fraction_recovered": gain / headroom
}


print("\nPAIRED GENERATION OUTCOMES")

def load_rag(variant):
    return {
        r["id"]: r
        for r in json.loads(
            (RESULTS / f"{variant}-rag-expanded.json").read_text()
        )["results"]
    }

br = load_rag("baseline")
dr = load_rag("diversity")

generation_changes = [
    int(dr[q].get("supported") is True)
    - int(br[q].get("supported") is True)
    for q in br
]

extra["generation_sign_test"] = sign_test(generation_changes)

print(extra["generation_sign_test"])

activation_probability = comb(12, 3) / comb(20, 3)

extra["random_error_placement_probability"] = (
    activation_probability
)

print("Random error placement probability:",
      activation_probability)

report["supplementary_analysis"] = extra

output.write_text(json.dumps(report, indent=2))

print("\nUpdated:", output)
