"""Paired comparisons against the baseline and the generated summary.md."""

from dataclasses import asdict

from clef_rag.harness.config import PRIMARY_K, HarnessConfig
from clef_rag.harness.stats import PairedComparison, compare

TOP_DELTAS: int = 10
CONTROL_COLLAPSE_RATIO: float = 0.25
SIGNIFICANCE: float = 0.05


def per_question(rows: list[dict], metric: str) -> dict[str, float]:
    """Extract one primary metric per question from a stage's rows."""
    values = {}
    for row in rows:
        if metric == "ndcg" and "metrics" in row:
            values[row["id"]] = row["metrics"][str(PRIMARY_K)]["ndcg"]
        elif metric in ("answer_score", "citation_recall"):
            value = row.get("scores", {}).get(metric)
            if value is not None:
                values[row["id"]] = value
    return values


PRIMARY_METRICS: dict[str, tuple[str, str]] = {
    "ndcg": ("retrieval", f"nDCG@{PRIMARY_K}"),
    "answer_score": ("generation", "Answer score"),
    "citation_recall": ("generation", "Citation recall"),
}


def comparisons(
    config: HarnessConfig, results: dict[str, dict]
) -> dict[str, dict[str, PairedComparison]]:
    """Compare every system with the baseline on each primary metric.

    Args:
        config: Harness configuration, for the baseline name and permutation settings.
        results: Per-system dict with 'retrieval' and 'generation' row lists.
    """
    baseline = results.get(config.baseline)
    if baseline is None:
        return {}
    output = {}
    for name, result in results.items():
        if name == config.baseline:
            continue
        output[name] = {}
        for metric, (stage, _) in PRIMARY_METRICS.items():
            comparison = compare(
                per_question(baseline[stage], metric),
                per_question(result[stage], metric),
                config.permutations,
                config.seed,
            )
            if comparison is not None:
                output[name][metric] = comparison
    return output


def comparison_json(comparison: PairedComparison) -> dict:
    return {**asdict(comparison), "deltas": comparison.deltas}


def fmt(value: float | None, digits: int = 3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.0f}%"


def pointer(lines: dict[str, dict[str, int]], system: str, question_id: str) -> str:
    line = lines.get(system, {}).get(question_id)
    return f"`responses/{system}.jsonl:{line}`" if line else "–"


def render_summary(
    config: HarnessConfig,
    meta: dict,
    metrics: dict[str, dict],
    compared: dict[str, dict[str, PairedComparison]],
    lines: dict[str, dict[str, int]],
) -> str:
    """Render summary.md: tables per stage, baseline comparisons, and per-question deltas.

    Args:
        config: Harness configuration.
        meta: Run metadata as written to meta.json.
        metrics: Per-system metrics as written to metrics/<system>.json.
        compared: Output of comparisons().
        lines: For each system, the 1-based line of each question in its responses file.
    """
    k = PRIMARY_K
    out = [
        f"# Evaluation summary: {meta['run_id']}",
        "",
        f"- Config: `{meta['config_path']}`; split `{meta['options']['split']}`"
        + (f"; limit {meta['options']['limit']}" if meta["options"]["limit"] else ""),
        f"- Git: `{meta['git']['sha']}`"
        + (" (uncommitted changes)" if meta["git"]["dirty"] else ""),
        f"- Generator `{config.generator}` and judge `{config.judge}`, both fixed across systems",
        f"- Started {meta['started_at']}, ended {meta['ended_at']}",
        (
            f"- Questions: {meta['questions']['retrieval']['selected']} retrieval, "
            f"{meta['questions']['generation']['selected']} generation"
        ),
    ]
    statuses = meta["questions"]["generation"].get("reference_status", {})
    if statuses.get("drafted"):
        out.append(
            f"- **Reference answers:** {statuses['drafted']} of "
            f"{sum(statuses.values())} are drafted and not yet human-verified, so "
            "correctness numbers are provisional."
        )
    out += [
        (
            "- **Judge validation:** compare a hand-labeled sample with the judge "
            "(`eval/judge_agreement.py`) before trusting generation numbers."
        ),
        "",
        (
            f"Primary metrics, fixed in advance: retrieval nDCG@{k}; generation answer score "
            "(correctness with abstention scored 0, answerable questions) and citation recall "
            "(answered questions). Each p-value comes from a two-sided paired sign-flip "
            f"permutation test ({config.permutations:,} permutations) over per-question "
            f"deltas against `{config.baseline}`. Every number comes from "
            "`metrics/<system>.json`, which is derived from `responses/<system>.jsonl`."
        ),
        "",
        "## Retrieval",
        "",
        f"| System | n | nDCG@{k} | Recall@{k} | MRR@{k} | Hit@{k} | P@{k} | "
        + " | ".join(f"Recall@{d}" for d in config.depths)
        + f" | Paper recall@{k} | p50 latency (s) | Index (MB) | Ingest (s) |",
        "|---" * (11 + len(config.depths)) + "|",
    ]
    for name, system in metrics.items():
        r = system.get("retrieval")
        if not r:
            continue
        at = r["at_k"][str(k)]
        index = system["index"]
        out.append(
            f"| {name} | {r['n']} | {fmt(at['ndcg'])} | {fmt(at['recall'])} | "
            f"{fmt(at['mrr'])} | {fmt(at['hit_rate'])} | {fmt(at['precision'])} | "
            + " | ".join(fmt(r["recall_at_depth"][str(d)]) for d in config.depths)
            + f" | {fmt(r['paper_recall'][str(k)])} | {fmt(r['latency_seconds']['p50'], 2)}"
            f" | {index['size_bytes'] / 1e6:.0f} | {fmt(index['ingest_seconds'], 0)} |"
        )
    categories = sorted(
        {
            c
            for s in metrics.values()
            for c in ((s.get("retrieval") or {}).get("by_category") or {})
        }
    )
    out += [
        "",
        f"nDCG@{k} by question category:",
        "",
        "| System | " + " | ".join(categories) + " |",
        "|---" * (len(categories) + 1) + "|",
    ]
    for name, system in metrics.items():
        by = (system.get("retrieval") or {}).get("by_category") or {}
        out.append(
            f"| {name} | "
            + " | ".join(
                f"{fmt(by[c]['at_k'][str(k)]['ndcg'])} (n={by[c]['n']})"
                if c in by
                else "–"
                for c in categories
            )
            + " |"
        )
    out += comparison_table(compared, "ndcg", f"nDCG@{k}")
    controls = [s for s in config.systems if s.is_control and s.name in compared]
    if controls:
        out += ["", "### Negative control", ""]
        for control in controls:
            c = compared[control.name].get("ndcg")
            if c is None:
                continue
            collapsed = (
                c.system_mean <= CONTROL_COLLAPSE_RATIO * c.baseline_mean
                and c.p_value < SIGNIFICANCE
            )
            out.append(
                f"- `{control.name}` (shuffled ranking): nDCG@{k} {fmt(c.system_mean)} vs "
                f"baseline {fmt(c.baseline_mean)}, p = {fmt(c.p_value, 4)}. "
                + (
                    "The metric collapses, as a valid instrument requires."
                    if collapsed
                    else "**The metric did not collapse; it is measuring something other "
                    "than ranking quality.**"
                )
            )
    generated = {n: s["generation"] for n, s in metrics.items() if s.get("generation")}
    if generated:
        out += [
            "",
            "## Generation",
            "",
            (
                "| System | n | Answer score | Answer rate (answerable) | Abstention (unanswerable) "
                "| Correctness | Completeness | Relevance | Citation precision | Citation recall "
                "| Mean words | Unsolicited | Chain failures | Errors (gen/judge) |"
            ),
            "|---" * 14 + "|",
        ]
        for name, g in generated.items():
            out.append(
                f"| {name} | {g['n']} | {fmt(g['primary']['answer_score'])} | "
                f"{pct(g['abstention']['answer_rate_answerable'])} | "
                f"{pct(g['abstention']['abstention_rate_unanswerable'])} | "
                f"{fmt(g['correctness']['mean'])} | {fmt(g['completeness']['mean'])} | "
                f"{fmt(g['relevance']['mean'])} | "
                f"{fmt(g['groundedness']['citation_precision'])} | "
                f"{fmt(g['groundedness']['citation_recall'])} | "
                f"{fmt(g['conciseness']['mean_words'], 0)} | "
                f"{pct(g['conciseness']['unsolicited_rate'])} | {g['chain_failures']} | "
                f"{g['errors']}/{g['judge_errors']} |"
            )
        out += [
            "",
            (
                "Answered answerable questions by groundedness (all claims supported) and "
                "correctness. Grounded but wrong points at retrieval or the corpus, correct but "
                "ungrounded means answering from memory, and neither means hallucination."
            ),
            "",
            (
                "| System | Grounded, correct | Grounded, not correct | Ungrounded, correct "
                "| Ungrounded, not correct |"
            ),
            "|---|---|---|---|---|",
        ]
        for name, g in generated.items():
            d = g["diagnostic"]
            out.append(
                f"| {name} | {d.get('grounded_correct', 0)} | {d.get('grounded_not_correct', 0)}"
                f" | {d.get('ungrounded_correct', 0)} | {d.get('ungrounded_not_correct', 0)} |"
            )
        out += comparison_table(compared, "answer_score", "answer score")
        out += comparison_table(compared, "citation_recall", "citation recall")
    if compared:
        out += ["", "## Per-question deltas", ""]
        out.append(
            f"The {TOP_DELTAS} largest gains and losses per system and primary metric. "
            "Complete deltas are in `metrics/<system>.json` under `comparison`."
        )
        for name, by_metric in compared.items():
            for metric, c in by_metric.items():
                changed = sorted(
                    (item for item in c.deltas.items() if item[1]),
                    key=lambda item: item[1],
                )
                if not changed:
                    continue
                label = PRIMARY_METRICS[metric][1]
                out += [
                    "",
                    f"### {name}: {label} ({c.improved} better, {c.worse} worse, {c.tied} tied)",
                    "",
                    f"| Question | {config.baseline} | {name} | Δ | Records |",
                    "|---|---|---|---|---|",
                ]
                gains = [item for item in changed[::-1][:TOP_DELTAS] if item[1] > 0]
                losses = [item for item in changed[:TOP_DELTAS] if item[1] < 0]
                for question_id, delta in gains + losses:
                    base, new = c.values[question_id]
                    out.append(
                        f"| {question_id} | {fmt(base)} | {fmt(new)} | {delta:+.3f} | "
                        f"{pointer(lines, config.baseline, question_id)}, "
                        f"{pointer(lines, name, question_id)} |"
                    )
    return "\n".join(out) + "\n"


def comparison_table(
    compared: dict[str, dict[str, PairedComparison]], metric: str, label: str
) -> list[str]:
    rows = [(name, by[metric]) for name, by in compared.items() if metric in by]
    if not rows:
        return []
    out = [
        "",
        f"Paired comparison with the baseline on {label}:",
        "",
        "| System | n | Baseline | System | Δ | Better / worse / tied | p |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in rows:
        out.append(
            f"| {name} | {c.n} | {fmt(c.baseline_mean)} | {fmt(c.system_mean)} | "
            f"{c.mean_delta:+.3f} | {c.improved} / {c.worse} / {c.tied} | {fmt(c.p_value, 4)} |"
        )
    return out
