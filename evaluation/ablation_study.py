"""
Ablation Study for TABAD.

Tests the contribution of each trajectory feature component by
systematically disabling one component at a time.

Ablation Variants:
  TABAD-Full       — All 5 features + adaptive threshold (proposed)
  w/o-DCS          — Remove Direction Consistency Score
  w/o-MSS          — Remove Magnitude Stability Score
  w/o-GDS          — Remove Gradient Drift Score
  w/o-AV           — Remove Angular Velocity
  w/o-TPD          — Remove Trajectory Principal Deviation
  Fixed-Threshold  — Replace adaptive IQR threshold with fixed mean+2σ
"""

import numpy as np
import logging
from typing import Dict, List, Any
from copy import deepcopy

logger = logging.getLogger(__name__)

# Ablation variant configurations
ABLATION_VARIANTS = {
    "TABAD-Full":      {"use_dcs": True,  "use_mss": True,  "use_gds": True,
                        "use_av": True,   "use_tpd": True,  "adaptive_threshold": True},
    "w/o-DCS":         {"use_dcs": False, "use_mss": True,  "use_gds": True,
                        "use_av": True,   "use_tpd": True,  "adaptive_threshold": True},
    "w/o-MSS":         {"use_dcs": True,  "use_mss": False, "use_gds": True,
                        "use_av": True,   "use_tpd": True,  "adaptive_threshold": True},
    "w/o-GDS":         {"use_dcs": True,  "use_mss": True,  "use_gds": False,
                        "use_av": True,   "use_tpd": True,  "adaptive_threshold": True},
    "w/o-AV":          {"use_dcs": True,  "use_mss": True,  "use_gds": True,
                        "use_av": False,  "use_tpd": True,  "adaptive_threshold": True},
    "w/o-TPD":         {"use_dcs": True,  "use_mss": True,  "use_gds": True,
                        "use_av": True,   "use_tpd": False, "adaptive_threshold": True},
    "Fixed-Threshold": {"use_dcs": True,  "use_mss": True,  "use_gds": True,
                        "use_av": True,   "use_tpd": True,  "adaptive_threshold": False},
}


def analyze_ablation_results(
    ablation_results: Dict[str, List[Dict]],
    metrics: List[str] = None
) -> Dict:
    """
    Analyze ablation study results.

    Args:
        ablation_results: {variant_name: [metrics per run]}
        metrics: List of metric names to analyze

    Returns:
        Summary dict with mean ± std per variant per metric
    """
    if metrics is None:
        metrics = [
            "accuracy", "f1_score", "roc_auc", "auc_pr",
            "mcc", "detection_rate", "false_positive_rate"
        ]

    summary = {}
    full_variant = "TABAD-Full"
    full_vals = ablation_results.get(full_variant, [])

    for variant, run_list in ablation_results.items():
        summary[variant] = {}
        for metric in metrics:
            vals = [r.get(metric, np.nan) for r in run_list if isinstance(r, dict)]
            vals = [v for v in vals if not np.isnan(v)]
            if vals:
                mean_val = float(np.mean(vals))
                std_val  = float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
                summary[variant][metric] = {
                    "mean": mean_val,
                    "std":  std_val,
                    "values": vals
                }

                # Compute contribution: how much does removing this component hurt?
                if variant != full_variant and full_vals:
                    full_metric_vals = [r.get(metric, np.nan) for r in full_vals]
                    full_metric_vals = [v for v in full_metric_vals if not np.isnan(v)]
                    if full_metric_vals:
                        full_mean = np.mean(full_metric_vals)
                        delta = float(full_mean - mean_val)  # Positive = component helps
                        summary[variant][metric]["delta_from_full"] = delta
                        summary[variant][metric]["relative_drop_%"] = (
                            delta / (full_mean + 1e-8) * 100
                        )

    # Feature importance ranking (by performance drop when removed)
    importance = {}
    feature_variants = {
        "DCS": "w/o-DCS", "MSS": "w/o-MSS", "GDS": "w/o-GDS",
        "AV":  "w/o-AV",  "TPD": "w/o-TPD"
    }
    for feat, variant in feature_variants.items():
        if variant in summary:
            drops = []
            for metric in ["accuracy", "f1_score", "detection_rate"]:
                info = summary[variant].get(metric, {})
                drops.append(info.get("delta_from_full", 0.0))
            importance[feat] = float(np.mean(drops))

    return {
        "summary":    summary,
        "importance": importance,
        "variants":   list(ablation_results.keys()),
    }


def format_ablation_table(
    analysis: Dict,
    metrics: List[str] = None,
    latex: bool = False
) -> str:
    """Format ablation results as a table (plain text or LaTeX)."""
    if metrics is None:
        metrics = ["accuracy", "f1_score", "roc_auc", "detection_rate"]

    summary  = analysis["summary"]
    variants = analysis["variants"]

    if latex:
        lines = [
            r"\begin{table}[ht]",
            r"\centering",
            r"\caption{Ablation Study Results}",
            r"\label{tab:ablation}",
            r"\begin{tabular}{l" + "c" * len(metrics) + "}",
            r"\hline",
            "Variant & " + " & ".join(m.replace("_", " ").title() for m in metrics) + r" \\",
            r"\hline",
        ]
        for v in variants:
            row = v
            for m in metrics:
                info = summary.get(v, {}).get(m, {})
                mean = info.get("mean", 0.0)
                std  = info.get("std", 0.0)
                row += f" & {mean:.4f}±{std:.4f}"
            lines.append(row + r" \\")
        lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
        return "\n".join(lines)
    else:
        header = f"{'Variant':<20}" + "".join(f"{m[:12]:>14}" for m in metrics)
        lines  = [header, "-" * len(header)]
        for v in variants:
            row = f"{v:<20}"
            for m in metrics:
                info = summary.get(v, {}).get(m, {})
                mean = info.get("mean", 0.0)
                std  = info.get("std", 0.0)
                row += f"{mean:.4f}±{std:.3f}  "
            lines.append(row)
        return "\n".join(lines)
