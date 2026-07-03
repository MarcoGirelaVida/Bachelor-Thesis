"""
viz.py — Plotting utilities for per-case evaluation analysis.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


# Consistent styling
PALETTE = sns.color_palette("Set2")
METRIC_LABELS = {
    "dice": "Dice",
    "nsd5": "NSD@5mm",
    "masd": "MASD (mm)",
    "hd95": "HD95 (mm)",
    "volume_error_mm3": "Volume Error (mm³)",
    "gt_volume_mm3": "GT Volume (mm³)",
    "pred_volume_mm3": "Pred Volume (mm³)",
}


def plot_metric_boxplots(
    df: pd.DataFrame,
    metric: str,
    groupby: str = "class_name",
    ax: plt.Axes | None = None,
    violin: bool = True,
) -> plt.Axes:
    """Box/violin plot of a metric across classes (or another groupby column)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    data = df.dropna(subset=[metric])
    if violin:
        sns.violinplot(data=data, x=groupby, y=metric, ax=ax, palette=PALETTE,
                       inner="box", cut=0)
    else:
        sns.boxplot(data=data, x=groupby, y=metric, ax=ax, palette=PALETTE)

    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_xlabel("")
    ax.set_title(f"{METRIC_LABELS.get(metric, metric)} by {groupby}")
    return ax


def plot_metric_distribution(
    df: pd.DataFrame,
    metric: str,
    class_name: str,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Histogram + KDE for a single metric/class."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    data = df[(df["class_name"] == class_name)][metric].dropna()
    sns.histplot(data, kde=True, ax=ax, color=PALETTE[0], edgecolor="white")
    ax.set_xlabel(METRIC_LABELS.get(metric, metric))
    ax.set_title(f"{METRIC_LABELS.get(metric, metric)} — {class_name}")
    return ax


def plot_case_ranking_bar(
    df: pd.DataFrame,
    metric: str,
    class_name: str,
    n: int = 10,
    best: bool = True,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Horizontal bar chart of the best or worst N cases."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3, n * 0.4)))

    subset = df[df["class_name"] == class_name].dropna(subset=[metric])
    lower_is_better = metric in ("hd95", "masd", "volume_error_mm3")
    ascending = best if lower_is_better else not best
    top = subset.sort_values(metric, ascending=ascending).head(n)

    # Plot in reverse so best is on top
    top = top.iloc[::-1]
    colors = [sns.color_palette("RdYlGn", n_colors=n)[i] for i in range(n)]
    if not best:
        colors = colors[::-1]

    ax.barh(top["case_id"], top[metric], color=colors)
    ax.set_xlabel(METRIC_LABELS.get(metric, metric))
    label = "Best" if best else "Worst"
    ax.set_title(f"{label} {n} cases — {METRIC_LABELS.get(metric, metric)} — {class_name}")
    ax.tick_params(axis="y", labelsize=9)
    return ax


def plot_category_comparison(
    df: pd.DataFrame,
    metric: str,
    category_col: str,
    class_name: str | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Grouped boxplot comparing a metric across categories (difficulty, type, phase)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))

    data = df.dropna(subset=[metric, category_col])
    if class_name is not None:
        data = data[data["class_name"] == class_name]

    sns.boxplot(data=data, x=category_col, y=metric, hue="class_name" if class_name is None else None,
                ax=ax, palette=PALETTE)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_xlabel(category_col.capitalize())
    title = METRIC_LABELS.get(metric, metric) + f" by {category_col}"
    if class_name:
        title += f" — {class_name}"
    ax.set_title(title)
    return ax


def plot_correlation_matrix(
    df: pd.DataFrame,
    metrics: list[str] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Seaborn heatmap of metric-to-metric Pearson correlations."""
    if metrics is None:
        metrics = ["dice", "nsd5", "masd", "hd95"]

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    corr = df[metrics].corr()
    labels = [METRIC_LABELS.get(m, m) for m in metrics]
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                xticklabels=labels, yticklabels=labels, ax=ax,
                vmin=-1, vmax=1, square=True)
    ax.set_title("Metric Correlations")
    return ax


def plot_multi_metric_boxplots(
    df: pd.DataFrame,
    metrics: list[str] | None = None,
    groupby: str = "class_name",
    figsize: tuple = (16, 10),
) -> plt.Figure:
    """Create a 2x2 grid of box/violin plots for the main metrics."""
    if metrics is None:
        metrics = ["dice", "nsd5", "hd95", "masd"]

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    for ax, metric in zip(axes.flat, metrics):
        plot_metric_boxplots(df, metric, groupby=groupby, ax=ax)
    fig.tight_layout()
    return fig
