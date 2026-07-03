"""
stats.py — Descriptive statistics and case ranking utilities.
"""

import pandas as pd
import numpy as np
from scipy import stats as sp_stats


def descriptive_stats(
    df: pd.DataFrame,
    metric: str,
    groupby: str = "class_name",
) -> pd.DataFrame:
    """
    Compute descriptive statistics for a metric, grouped by class (or other column).

    Returns a DataFrame with rows = groups, columns = stat names.
    """
    def _stats(s: pd.Series) -> pd.Series:
        s = s.dropna()
        q1, median, q3 = s.quantile([0.25, 0.5, 0.75])
        return pd.Series({
            "count":    len(s),
            "mean":     s.mean(),
            "std":      s.std(),
            "var":      s.var(),
            "median":   median,
            "Q1":       q1,
            "Q3":       q3,
            "IQR":      q3 - q1,
            "min":      s.min(),
            "max":      s.max(),
            "skew":     sp_stats.skew(s) if len(s) >= 3 else np.nan,
        })

    return df.groupby(groupby)[metric].apply(_stats).unstack()


def rank_cases(
    df: pd.DataFrame,
    metric: str,
    class_name: str,
    n: int = 5,
    best: bool = True,
) -> pd.DataFrame:
    """
    Return the top-N best or worst cases for a given metric and class.

    For Dice/NSD: best = highest. For HD95/MASD: best = lowest.
    """
    subset = df[df["class_name"] == class_name].dropna(subset=[metric])
    # For distance metrics, "best" means lowest
    lower_is_better = metric in ("hd95", "masd", "volume_error_mm3")
    ascending = best if lower_is_better else not best
    return subset.sort_values(metric, ascending=ascending).head(n)


def best_worst_summary(
    df: pd.DataFrame,
    metrics: list[str] | None = None,
    classes: list[str] | None = None,
    n: int = 5,
) -> dict:
    """
    Return a nested dict: {metric: {class_name: {"best": df, "worst": df}}}.
    """
    if metrics is None:
        metrics = ["dice", "nsd5", "hd95", "masd"]
    if classes is None:
        classes = df["class_name"].unique().tolist()

    result = {}
    for metric in metrics:
        result[metric] = {}
        for cls in classes:
            result[metric][cls] = {
                "best":  rank_cases(df, metric, cls, n=n, best=True),
                "worst": rank_cases(df, metric, cls, n=n, best=False),
            }
    return result
