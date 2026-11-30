"""
Statistical Validation for FL-IDS Experiments.

Tests performed:
  1. Wilcoxon Signed-Rank Test  — paired comparison vs each baseline
  2. Friedman Test              — overall comparison across all methods
  3. Nemenyi Post-Hoc Test      — pairwise post-hoc after Friedman
  4. Paired t-test              — parametric alternative
  5. Effect size (Cohen's d)    — magnitude of improvement
  6. Bootstrap Confidence Intervals — 95% CI for all metrics
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple
from scipy import stats
from scipy.stats import wilcoxon, friedmanchisquare, ttest_rel, shapiro

logger = logging.getLogger(__name__)

# ─── Wilcoxon Signed-Rank Test ─────────────────────────────────────────────────

def wilcoxon_test(
    proposed_scores: List[float],
    baseline_scores: List[float],
    alternative: str = "greater",
    alpha: float = 0.05
) -> Dict:
    """
    Wilcoxon Signed-Rank Test: non-parametric paired comparison.

    H0: Proposed method is NOT significantly better than baseline.
    H1: Proposed method IS significantly better (one-sided 'greater').

    Returns:
        statistic, p_value, significant (bool), effect_size
    """
    if len(proposed_scores) < 2:
        return {"statistic": np.nan, "p_value": np.nan,
                "significant": False, "effect_size": np.nan}

    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stat, pval = wilcoxon(proposed_scores, baseline_scores,
                                  alternative=alternative, zero_method="wilcox")
    except Exception as e:
        logger.warning(f"Wilcoxon test failed: {e}")
        return {"statistic": np.nan, "p_value": 1.0,
                "significant": False, "effect_size": 0.0}

    # Guard against NaN p-value (all differences zero)
    if np.isnan(pval):
        pval = 1.0

    # Effect size r = Z / sqrt(n)
    n = len(proposed_scores)
    z_score = stats.norm.ppf(max(pval / 2, 1e-10)) if alternative != "two-sided" else stats.norm.ppf(max(pval, 1e-10))
    effect_size = abs(z_score) / np.sqrt(n)

    return {
        "statistic":  float(stat),
        "p_value":    float(pval),
        "significant": pval < alpha,
        "effect_size": float(effect_size),
        "alpha":      alpha,
    }


# ─── Friedman Test ─────────────────────────────────────────────────────────────

def friedman_test(
    scores_per_method: Dict[str, List[float]],
    alpha: float = 0.05
) -> Dict:
    """
    Friedman Test: non-parametric comparison of multiple methods.

    Args:
        scores_per_method: {method_name: [scores across runs]}

    Returns:
        statistic, p_value, significant, cd (critical difference)
    """
    methods = list(scores_per_method.keys())
    score_arrays = [scores_per_method[m] for m in methods]

    # All must have same length
    min_len = min(len(s) for s in score_arrays)
    score_arrays = [s[:min_len] for s in score_arrays]

    try:
        stat, pval = friedmanchisquare(*score_arrays)
    except Exception as e:
        logger.warning(f"Friedman test failed: {e}")
        return {"statistic": np.nan, "p_value": 1.0, "significant": False}

    # Critical difference (Nemenyi at α=0.05)
    k = len(methods)
    n = min_len
    cd = _nemenyi_cd(k, n, alpha)

    return {
        "statistic":   float(stat),
        "p_value":     float(pval),
        "significant": pval < alpha,
        "n_methods":   k,
        "n_runs":      n,
        "critical_difference": float(cd),
        "methods":     methods,
    }


def _nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference for post-hoc comparison."""
    # q_alpha values for α=0.05 (Nemenyi)
    q_alpha_table = {
        2: 1.960, 3: 2.344, 4: 2.569, 5: 2.728,
        6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164
    }
    q = q_alpha_table.get(k, 2.728)
    if n == 0:
        return float("inf")
    return q * np.sqrt(k * (k + 1) / (6 * n))


def pairwise_nemenyi(
    scores_per_method: Dict[str, List[float]],
    cd: float
) -> pd.DataFrame:
    """
    Pairwise Nemenyi post-hoc test based on average ranks.

    Returns DataFrame with pairwise significance indicators.
    """
    methods = list(scores_per_method.keys())
    n = min(len(v) for v in scores_per_method.values())
    k = len(methods)

    # Compute average ranks
    all_scores = np.array([scores_per_method[m][:n] for m in methods])  # [k, n]
    ranks = np.zeros_like(all_scores)
    for i in range(n):
        col = all_scores[:, i]
        # Higher score = better rank (rank 1 = best)
        ranks[:, i] = stats.rankdata(-col)

    avg_ranks = ranks.mean(axis=1)
    rank_dict  = {m: avg_ranks[i] for i, m in enumerate(methods)}

    # Build pairwise significance matrix
    sig_matrix = pd.DataFrame(np.zeros((k, k), dtype=bool),
                              index=methods, columns=methods)
    diff_matrix = pd.DataFrame(np.zeros((k, k)),
                               index=methods, columns=methods)

    for i, m1 in enumerate(methods):
        for j, m2 in enumerate(methods):
            if i != j:
                diff = abs(avg_ranks[i] - avg_ranks[j])
                diff_matrix.loc[m1, m2] = diff
                sig_matrix.loc[m1, m2]  = diff > cd

    return sig_matrix, diff_matrix, rank_dict


# ─── Paired t-test ─────────────────────────────────────────────────────────────

def paired_ttest(
    proposed_scores: List[float],
    baseline_scores: List[float],
    alpha: float = 0.05,
    alternative: str = "greater"
) -> Dict:
    """
    Paired t-test for parametric comparison.
    Check normality of differences first.
    """
    diffs = np.array(proposed_scores) - np.array(baseline_scores)

    # Shapiro-Wilk normality test
    if len(diffs) >= 3:
        _, normality_p = shapiro(diffs)
    else:
        normality_p = 0.5

    # Paired t-test
    try:
        stat, pval = ttest_rel(proposed_scores, baseline_scores,
                               alternative=alternative)
    except Exception:
        stat, pval = np.nan, 1.0

    # Cohen's d effect size
    n   = len(diffs)
    d   = diffs.mean() / (diffs.std(ddof=1) + 1e-8)

    return {
        "statistic":     float(stat),
        "p_value":       float(pval),
        "significant":   pval < alpha,
        "cohens_d":      float(d),
        "normality_p":   float(normality_p),
        "normality_ok":  normality_p > 0.05,
    }


# ─── Bootstrap Confidence Intervals ───────────────────────────────────────────

def bootstrap_ci(
    values: List[float],
    n_bootstrap: int = 10_000,
    ci: float = 0.95,
    statistic=np.mean
) -> Dict:
    """
    Compute bootstrap confidence interval for a statistic.

    Args:
        values: Sample values
        ci: Confidence level (e.g., 0.95 for 95% CI)
    """
    values = np.array(values, dtype=np.float64)
    rng    = np.random.RandomState(42)
    n      = len(values)
    boot_stats = [
        statistic(rng.choice(values, n, replace=True))
        for _ in range(n_bootstrap)
    ]
    alpha = (1 - ci) / 2
    lower = float(np.percentile(boot_stats, 100 * alpha))
    upper = float(np.percentile(boot_stats, 100 * (1 - alpha)))

    return {
        "mean":  float(statistic(values)),
        "lower": lower,
        "upper": upper,
        "ci":    ci,
    }


# ─── Full Statistical Report ──────────────────────────────────────────────────

def full_statistical_report(
    results_per_method: Dict[str, List[Dict]],
    proposed_method: str = "TABAD",
    metric: str = "accuracy",
    alpha: float = 0.05
) -> Dict:
    """
    Generate a complete statistical validation report.

    Args:
        results_per_method: {method: [metrics_run1, metrics_run2, ...]}
        proposed_method: Name of the proposed method
        metric: Primary metric to compare on

    Returns:
        Comprehensive statistical report dictionary
    """
    # Extract metric scores
    scores_dict = {}
    for method, runs in results_per_method.items():
        vals = [r.get(metric, 0.0) for r in runs if isinstance(r, dict)]
        scores_dict[method] = vals

    proposed_scores = scores_dict.get(proposed_method, [])
    report = {"metric": metric, "proposed_method": proposed_method}

    # ── Friedman Test ────────────────────────────────────────────────────────
    friedman = friedman_test(scores_dict, alpha)
    report["friedman_test"] = friedman
    cd = friedman.get("critical_difference", 1.0)

    # ── Pairwise Nemenyi Post-Hoc ────────────────────────────────────────────
    sig_mat, diff_mat, avg_ranks = pairwise_nemenyi(scores_dict, cd)
    report["avg_ranks"] = avg_ranks
    report["nemenyi_significant"] = {
        m: bool(sig_mat.loc[proposed_method, m])
        for m in sig_mat.columns if m != proposed_method
    }

    # ── Wilcoxon vs each baseline ────────────────────────────────────────────
    report["wilcoxon_tests"] = {}
    report["paired_ttests"]  = {}

    baselines = [m for m in scores_dict if m != proposed_method]
    for baseline in baselines:
        bl_scores = scores_dict[baseline]
        min_n = min(len(proposed_scores), len(bl_scores))
        if min_n < 2:
            continue

        wx = wilcoxon_test(
            proposed_scores[:min_n], bl_scores[:min_n], alpha=alpha
        )
        report["wilcoxon_tests"][baseline] = wx

        tt = paired_ttest(
            proposed_scores[:min_n], bl_scores[:min_n], alpha=alpha
        )
        report["paired_ttests"][baseline] = tt

    # ── Bootstrap CI for proposed method ─────────────────────────────────────
    if proposed_scores:
        report["bootstrap_ci"] = bootstrap_ci(proposed_scores)

    # ── Summary statistics per method ────────────────────────────────────────
    report["summary"] = {}
    for method, vals in scores_dict.items():
        if vals:
            report["summary"][method] = {
                "mean":   float(np.mean(vals)),
                "std":    float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
                "median": float(np.median(vals)),
                "min":    float(np.min(vals)),
                "max":    float(np.max(vals)),
            }

    return report
