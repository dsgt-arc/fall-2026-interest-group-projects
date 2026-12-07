import json
import re
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

COLORS = ["#4C78A8", "#F58518"]


def load(variant, mode, benchmark):
    path = RESULTS / f"{variant}-{mode}-{benchmark}.json"
    return json.loads(path.read_text())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: figures/{name}")


def paired_bars(labels, baseline, diversity, ylabel, title, name,
                ylim=None):
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(x - width / 2, baseline, width,
           label="Baseline", color=COLORS[0])
    ax.bar(x + width / 2, diversity, width,
           label="Diversified", color=COLORS[1])

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    if ylim:
        ax.set_ylim(ylim)

    save(fig, name)


# Load expanded retrieval results

base = load("baseline", "retrieval", "expanded")
div = load("diversity", "retrieval", "expanded")

bm = base["summary"]["retrieval_metrics"]
dm = div["summary"]["retrieval_metrics"]


# Figure 1: Retrieval performance

metrics = [
    "precision", "recall", "hit_rate",
    "mrr", "map", "ndcg"
]

paired_bars(
    ["Precision", "Recall", "Hit Rate", "MRR", "MAP", "nDCG"],
    [bm["6"][m] for m in metrics],
    [dm["6"][m] for m in metrics],
    "Score",
    "Expanded Benchmark: Retrieval Performance at K=6",
    "retrieval_performance.png",
    (0, 1)
)


# Figure 2: Recall by cutoff

paired_bars(
    ["Recall@1", "Recall@3", "Recall@6"],
    [bm[k]["recall"] for k in ["1", "3", "6"]],
    [dm[k]["recall"] for k in ["1", "3", "6"]],
    "Recall",
    "Expanded Benchmark: Recall by Retrieval Cutoff",
    "recall_by_cutoff.png",
    (0, 1)
)


# Question-level analysis

div_rows = {r["id"]: r for r in div["results"]}

pattern = r"\b(compare|contrast|differ|differences|across|versus)\b"

rows = []

for b in base["results"]:
    d = div_rows[b["id"]]

    br = b["retrieval_metrics"]["6"]["recall"]
    dr = d["retrieval_metrics"]["6"]["recall"]

    rows.append({
        "id": b["id"],
        "category": b["category"],
        "active": bool(re.search(
            pattern, b["question"].casefold()
        )),
        "change": dr - br,
        "base_papers": len({
            s["document_id"] for s in b["retrieved_sources"]
        }),
        "div_papers": len({
            s["document_id"] for s in d["retrieved_sources"]
        })
    })


# Figure 3: Document diversity

groups = {
    "All": rows,
    "Synthesis": [
        r for r in rows if r["category"] == "synthesis"
    ],
    "Focused": [
        r for r in rows if r["category"] == "paper"
    ],
    "Activated": [
        r for r in rows if r["active"]
    ],
    "Not activated": [
        r for r in rows if not r["active"]
    ],
    "Activated\nsynthesis": [
        r for r in rows
        if r["active"] and r["category"] == "synthesis"
    ]
}

paired_bars(
    list(groups),
    [mean(r["base_papers"] for r in g)
     for g in groups.values()],
    [mean(r["div_papers"] for r in g)
     for g in groups.values()],
    "Mean distinct papers",
    "Document Diversity Across Question Groups",
    "document_diversity.png",
    (0, 4)
)


# Figure 4: Question-level recall changes

fig, ax = plt.subplots(figsize=(12, 5))

changes = [r["change"] for r in rows]

colors = [
    "#59A14F" if v > 0 else
    "#E15759" if v < 0 else
    "#BAB0AC"
    for v in changes
]

ax.bar(range(len(rows)), changes, color=colors)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(range(len(rows)))
ax.set_xticklabels([r["id"].split("-")[-1] for r in rows])
ax.set_xlabel("Question ID")
ax.set_ylabel("Change in Recall@6")
ax.set_title("Question-Level Effects of Evidence Diversification")
ax.set_ylim(-0.65, 0.65)
ax.grid(axis="y", alpha=0.2)

save(fig, "question_level_recall.png")


# Figure 5: Downstream generation performance

labels = [
    "Pilot\nBaseline",
    "Pilot\nDiversified",
    "Expanded\nBaseline",
    "Expanded\nDiversified"
]

supported = []
other = []
errors = []

for benchmark in ["custom", "expanded"]:
    for variant in ["baseline", "diversity"]:
        s = load(variant, "rag", benchmark)["summary"]

        n = s["cases_run"]
        e = s["errors"]
        a = s["answerable_questions_supported"]

        supported.append(100 * a / n)
        errors.append(100 * e / n)
        other.append(100 * (n - a - e) / n)

x = np.arange(len(labels))

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(x, supported, label="Marked supported", color="#59A14F")
ax.bar(x, other, bottom=supported,
       label="Other successful cases", color="#BAB0AC")
ax.bar(x, errors,
       bottom=np.array(supported) + np.array(other),
       label="Generation errors", color="#E15759")

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Percentage of attempted questions")
ax.set_ylim(0, 115)
ax.set_title("Downstream RAG Generation Outcomes")
ax.legend(loc="upper center", ncol=3, fontsize=9)

save(fig, "generation_performance.png")

print("\nAll figures generated successfully.")
