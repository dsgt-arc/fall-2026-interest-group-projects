"""Paired comparisons between systems that answered the same questions."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairedComparison:
    n: int
    baseline_mean: float
    system_mean: float
    mean_delta: float
    improved: int
    worse: int
    tied: int
    p_value: float
    values: dict[str, tuple[float, float]]

    @property
    def deltas(self) -> dict[str, float]:
        return {q: system - baseline for q, (baseline, system) in self.values.items()}


def paired_permutation_test(deltas: list[float], permutations: int, seed: int) -> float:
    """Two-sided p-value for a zero mean delta under random sign flips.

    Under the null hypothesis the two systems are exchangeable on every question, so each
    per-question delta is equally likely to have either sign. The +1 correction keeps the
    estimate valid for a finite number of permutations.
    """
    values = np.asarray(deltas, dtype=float)
    if not values.size or not values.any():
        return 1.0
    observed = abs(values.mean())
    signs = np.random.default_rng(seed).choice(
        (-1.0, 1.0), size=(permutations, values.size)
    )
    permuted = np.abs((signs * values).mean(axis=1))
    # A small tolerance keeps floating-point ties from being counted as less extreme.
    extreme = int((permuted >= observed - 1e-12).sum())
    return (extreme + 1) / (permutations + 1)


def compare(
    baseline: dict[str, float],
    system: dict[str, float],
    permutations: int,
    seed: int,
) -> PairedComparison | None:
    """Compare per-question values on the questions both systems scored."""
    common = sorted(set(baseline) & set(system))
    if not common:
        return None
    deltas = {q: system[q] - baseline[q] for q in common}
    values = list(deltas.values())
    return PairedComparison(
        n=len(common),
        baseline_mean=float(np.mean([baseline[q] for q in common])),
        system_mean=float(np.mean([system[q] for q in common])),
        mean_delta=float(np.mean(values)),
        improved=sum(v > 0 for v in values),
        worse=sum(v < 0 for v in values),
        tied=sum(v == 0 for v in values),
        p_value=paired_permutation_test(values, permutations, seed),
        values={q: (baseline[q], system[q]) for q in common},
    )


def cohen_kappa(left: list[str], right: list[str]) -> float | None:
    """Cohen's kappa for two raters' categorical labels on the same items.

    Returns:
        Kappa in [-1, 1], 1.0 when both raters use a single identical label throughout,
        or None for no items.
    """
    if len(left) != len(right):
        raise ValueError("Both raters must label the same items.")
    if not left:
        return None
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / n
    labels = set(left) | set(right)
    expected = sum(
        (left.count(label) / n) * (right.count(label) / n) for label in labels
    )
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)
