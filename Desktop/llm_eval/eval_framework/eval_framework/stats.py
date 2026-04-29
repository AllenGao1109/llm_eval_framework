"""
Statistical Analysis
====================
Bootstrap confidence intervals and paired significance tests.

Why this matters (interview talking point):
- Reporting "Model A scored 0.82 vs Model B scored 0.79" is meaningless
  without confidence intervals. The difference might not be significant.
- Bootstrap CI doesn't assume normality — works for any metric.
- Paired bootstrap test accounts for sample-level correlation between models.
"""

import numpy as np
from typing import Optional


def compute_bootstrap_ci(
    scores: list[float],
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Compute bootstrap confidence interval for the mean score.

    Returns:
        {
            "mean": float,
            "ci_lower": float,
            "ci_upper": float,
            "std": float,
            "n": int,
        }
    """
    rng = np.random.RandomState(seed)
    scores = np.array(scores)
    n = len(scores)

    # Bootstrap resampling
    boot_means = np.array([
        rng.choice(scores, size=n, replace=True).mean()
        for _ in range(n_bootstrap)
    ])

    alpha = 1 - confidence
    ci_lower = np.percentile(boot_means, 100 * alpha / 2)
    ci_upper = np.percentile(boot_means, 100 * (1 - alpha / 2))

    return {
        "mean": float(scores.mean()),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "std": float(scores.std()),
        "n": n,
    }


def paired_bootstrap_test(
    scores_a: list[float],
    scores_b: list[float],
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Paired bootstrap significance test.

    Tests H0: mean(A) == mean(B) using paired resampling.
    This is more powerful than unpaired tests because it accounts
    for per-sample correlation (both models see the same prompts).

    Returns:
        {
            "mean_a": float,
            "mean_b": float,
            "diff": float,          # mean(A) - mean(B)
            "p_value": float,       # Two-sided p-value
            "significant": bool,    # At alpha=0.05
            "ci_lower": float,      # 95% CI on the difference
            "ci_upper": float,
            "effect_size": float,   # Cohen's d
        }
    """
    assert len(scores_a) == len(scores_b), "Score arrays must have same length (paired test)"

    rng = np.random.RandomState(seed)
    a = np.array(scores_a)
    b = np.array(scores_b)
    n = len(a)

    observed_diff = a.mean() - b.mean()

    # Paired bootstrap: resample indices, compute difference of means
    boot_diffs = np.array([
        (lambda idx: a[idx].mean() - b[idx].mean())(
            rng.choice(n, size=n, replace=True)
        )
        for _ in range(n_bootstrap)
    ])

    # Two-sided p-value: proportion of bootstrap diffs on the other side of 0
    if observed_diff >= 0:
        p_value = 2 * np.mean(boot_diffs <= 0)
    else:
        p_value = 2 * np.mean(boot_diffs >= 0)
    p_value = min(p_value, 1.0)

    # 95% CI on the difference
    ci_lower = float(np.percentile(boot_diffs, 2.5))
    ci_upper = float(np.percentile(boot_diffs, 97.5))

    # Cohen's d (effect size)
    diff_std = np.std(a - b)
    effect_size = float(observed_diff / diff_std) if diff_std > 0 else 0.0

    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(observed_diff),
        "p_value": float(p_value),
        "significant": p_value < 0.05,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "effect_size": effect_size,
    }
