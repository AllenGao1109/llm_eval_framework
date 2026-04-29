"""
Report Generation
=================
Generates matplotlib charts for notebook-based evaluation reports.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import Optional

from eval_framework.runner import ModelResults
from eval_framework.stats import compute_bootstrap_ci, paired_bootstrap_test


# Color palette (colorblind-friendly)
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def generate_report(
    results: dict[str, ModelResults],
    figsize: tuple = (14, 10),
    save_path: Optional[str] = None,
):
    """
    Generate a full evaluation report with 4 panels.

    Args:
        results: {model_name: ModelResults} dict
        figsize: Figure size
        save_path: If set, save figure to this path
    """
    model_names = list(results.keys())
    n_models = len(model_names)

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle("LLM Evaluation Report", fontsize=16, fontweight="bold", y=1.02)

    # Panel 1: Overall scores with bootstrap CI
    _plot_overall_scores(axes[0, 0], results, model_names)

    # Panel 2: Category breakdown (grouped bar chart)
    _plot_category_breakdown(axes[0, 1], results, model_names)

    # Panel 3: Subcategory heatmap
    _plot_subcategory_heatmap(axes[1, 0], results, model_names)

    # Panel 4: Latency vs accuracy scatter
    _plot_latency_vs_accuracy(axes[1, 1], results, model_names)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ Report saved to {save_path}")

    plt.show()


def plot_significance_matrix(
    results: dict[str, ModelResults],
    figsize: tuple = (8, 6),
):
    """
    Pairwise significance test matrix between all models.
    Shows which model differences are statistically significant.
    """
    model_names = list(results.keys())
    n = len(model_names)

    if n < 2:
        print("Need at least 2 models for significance testing.")
        return

    fig, ax = plt.subplots(figsize=figsize)

    matrix = np.zeros((n, n))
    annotations = [['' for _ in range(n)] for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i][j] = 0
                annotations[i][j] = "-"
                continue

            scores_i = results[model_names[i]].get_scores_array()
            scores_j = results[model_names[j]].get_scores_array()

            if len(scores_i) != len(scores_j):
                annotations[i][j] = "N/A"
                continue

            test = paired_bootstrap_test(scores_i, scores_j)
            matrix[i][j] = test["diff"]

            sig = "**" if test["p_value"] < 0.01 else ("*" if test["significant"] else "")
            annotations[i][j] = f"{test['diff']:+.3f}\np={test['p_value']:.3f}{sig}"

    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto",
                   vmin=-0.3, vmax=0.3)

    # Add text annotations
    for i in range(n):
        for j in range(n):
            ax.text(j, i, annotations[i][j], ha="center", va="center", fontsize=9)

    short_names = [n.split("/")[-1][:20] for n in model_names]
    ax.set_xticks(range(n))
    ax.set_xticklabels(short_names, rotation=45, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(short_names)
    ax.set_title("Paired Bootstrap Significance (row - col)\n* p<0.05, ** p<0.01")

    plt.colorbar(im, ax=ax, label="Score Difference")
    plt.tight_layout()
    plt.show()


def plot_error_analysis(
    results: dict[str, ModelResults],
    model_name: str,
    n_worst: int = 10,
):
    """
    Show the worst-performing samples for a given model.
    Essential for debugging and improving prompts.
    """
    if model_name not in results:
        print(f"Model {model_name} not found.")
        return

    model_results = results[model_name]
    sorted_results = sorted(model_results.sample_results, key=lambda r: r.score)
    worst = sorted_results[:n_worst]

    short_name = model_name.split("/")[-1]
    print(f"\n{'='*80}")
    print(f"Error Analysis: {short_name} — Bottom {n_worst} samples")
    print(f"{'='*80}")

    for i, r in enumerate(worst):
        print(f"\n--- [{i+1}] {r.task_id} | score={r.score:.2f} | {r.subcategory} ---")
        print(f"Prompt:     {r.prompt[:100]}...")
        print(f"Reference:  {r.reference[:80]}")
        print(f"Prediction: {r.prediction[:80]}")
        print(f"Scorers:    {r.scorer_scores}")


def plot_latency_distribution(
    results: dict[str, ModelResults],
    figsize: tuple = (10, 5),
):
    """Box plot of latency distributions across models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    model_names = list(results.keys())
    short_names = [n.split("/")[-1][:20] for n in model_names]

    # Latency box plot
    latencies = [
        [r.generation.latency_s for r in results[m].sample_results]
        for m in model_names
    ]
    bp1 = ax1.boxplot(latencies, labels=short_names, patch_artist=True)
    for patch, color in zip(bp1["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax1.set_ylabel("Latency (seconds)")
    ax1.set_title("Latency Distribution")

    # Tokens/sec box plot
    tps_data = [
        [r.generation.tokens_per_second for r in results[m].sample_results]
        for m in model_names
    ]
    bp2 = ax2.boxplot(tps_data, labels=short_names, patch_artist=True)
    for patch, color in zip(bp2["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax2.set_ylabel("Tokens / second")
    ax2.set_title("Throughput Distribution")

    plt.tight_layout()
    plt.show()


# =============================================================================
# INTERNAL PLOTTING HELPERS
# =============================================================================

def _plot_overall_scores(ax, results, model_names):
    """Bar chart with bootstrap confidence intervals."""
    means = []
    ci_lowers = []
    ci_uppers = []

    for name in model_names:
        scores = results[name].get_scores_array()
        ci = compute_bootstrap_ci(scores)
        means.append(ci["mean"])
        ci_lowers.append(ci["mean"] - ci["ci_lower"])
        ci_uppers.append(ci["ci_upper"] - ci["mean"])

    short_names = [n.split("/")[-1][:20] for n in model_names]
    x = range(len(model_names))

    bars = ax.bar(x, means, color=COLORS[:len(model_names)], alpha=0.8)
    ax.errorbar(x, means, yerr=[ci_lowers, ci_uppers],
                fmt="none", color="black", capsize=5, linewidth=2)

    # Add score labels on bars
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{mean:.3f}", ha="center", va="bottom", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Overall Score (95% Bootstrap CI)")


def _plot_category_breakdown(ax, results, model_names):
    """Grouped bar chart by category."""
    all_cats = set()
    for r in results.values():
        all_cats.update(r.scores_by_category().keys())
    categories = sorted(all_cats)

    x = np.arange(len(categories))
    width = 0.8 / len(model_names)

    for i, name in enumerate(model_names):
        cat_scores = results[name].scores_by_category()
        values = [cat_scores.get(c, 0) for c in categories]
        short = name.split("/")[-1][:15]
        ax.bar(x + i * width, values, width, label=short,
               color=COLORS[i % len(COLORS)], alpha=0.8)

    ax.set_xticks(x + width * (len(model_names) - 1) / 2)
    ax.set_xticklabels(categories, rotation=30, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Score by Category")
    ax.legend(fontsize=8)


def _plot_subcategory_heatmap(ax, results, model_names):
    """Heatmap of scores by subcategory x model."""
    all_subs = set()
    for r in results.values():
        all_subs.update(r.scores_by_subcategory().keys())
    subcats = sorted(all_subs)

    matrix = np.zeros((len(model_names), len(subcats)))
    for i, name in enumerate(model_names):
        sub_scores = results[name].scores_by_subcategory()
        for j, sub in enumerate(subcats):
            matrix[i, j] = sub_scores.get(sub, 0)

    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)

    # Add score text
    for i in range(len(model_names)):
        for j in range(len(subcats)):
            color = "white" if matrix[i, j] > 0.5 else "black"
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color=color)

    short_names = [n.split("/")[-1][:15] for n in model_names]
    ax.set_xticks(range(len(subcats)))
    ax.set_xticklabels(subcats, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(model_names)))
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_title("Subcategory Heatmap")
    plt.colorbar(im, ax=ax, shrink=0.8)


def _plot_latency_vs_accuracy(ax, results, model_names):
    """Scatter plot: latency vs accuracy (Pareto frontier visualization)."""
    for i, name in enumerate(model_names):
        r = results[name]
        short = name.split("/")[-1][:15]
        ax.scatter(
            r.mean_latency, r.mean_score,
            s=150, color=COLORS[i % len(COLORS)],
            label=short, zorder=5, edgecolors="black", linewidth=0.5,
        )
        ax.annotate(
            f"{r.mean_tps:.0f} tok/s",
            (r.mean_latency, r.mean_score),
            textcoords="offset points", xytext=(10, -10),
            fontsize=8, color=COLORS[i % len(COLORS)],
        )

    ax.set_xlabel("Mean Latency (seconds)")
    ax.set_ylabel("Mean Score")
    ax.set_title("Latency vs Accuracy")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
