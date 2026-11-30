"""
Comprehensive Evaluation Metrics for FL-IDS Research.

Metrics beyond standard accuracy/precision/recall/F1:
  ─ Matthews Correlation Coefficient (MCC)
  ─ Cohen's Kappa (κ)
  ─ Area Under Precision-Recall Curve (AUC-PR)
  ─ Balanced Accuracy
  ─ G-Mean (Geometric Mean of Sensitivity and Specificity)
  ─ Specificity (True Negative Rate)
  ─ False Negative Rate (FNR) — critical for IDS (missed attacks)
  ─ Attack Detection Rate (ADR) — system-level metric
  ─ Robustness Degradation (RD) — % drop from clean baseline
  ─ Communication Cost (bits transmitted)
  ─ Convergence Speed (rounds to target accuracy)
"""

import numpy as np
from typing import Dict, Optional, List
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, matthews_corrcoef, cohen_kappa_score,
    balanced_accuracy_score, roc_curve, precision_recall_curve
)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None,
    average: str = "binary",
    pos_label: int = 1
) -> Dict[str, float]:
    """
    Compute the full suite of classification metrics.

    Args:
        y_true:  Ground truth labels
        y_pred:  Predicted labels
        y_probs: Predicted probabilities (shape [n, n_classes] or [n])
        average: "binary" | "macro" | "weighted"
        pos_label: Positive class label (default 1 for binary)

    Returns:
        Dictionary of metric_name → float value
    """
    metrics = {}
    n_classes = len(np.unique(y_true))
    is_binary = (n_classes == 2)

    # ── Standard Metrics ────────────────────────────────────────────────────
    metrics["accuracy"]  = float(accuracy_score(y_true, y_pred))
    metrics["precision"] = float(precision_score(
        y_true, y_pred, average=average, zero_division=0, pos_label=pos_label
    ))
    metrics["recall"]    = float(recall_score(
        y_true, y_pred, average=average, zero_division=0, pos_label=pos_label
    ))
    metrics["f1_score"]  = float(f1_score(
        y_true, y_pred, average=average, zero_division=0, pos_label=pos_label
    ))

    # ── Advanced Metrics ────────────────────────────────────────────────────
    metrics["mcc"]              = float(matthews_corrcoef(y_true, y_pred))
    metrics["cohen_kappa"]      = float(cohen_kappa_score(y_true, y_pred))
    metrics["balanced_accuracy"]= float(balanced_accuracy_score(y_true, y_pred))

    # Confusion matrix derived metrics
    cm = confusion_matrix(y_true, y_pred)
    if is_binary and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp + 1e-8)
        sensitivity = tp / (tp + fn + 1e-8)  # Same as recall/TPR
        g_mean      = np.sqrt(sensitivity * specificity)
        fnr         = fn / (fn + tp + 1e-8)  # False Negative Rate
        fpr         = fp / (fp + tn + 1e-8)  # False Positive Rate
        npv         = tn / (tn + fn + 1e-8)  # Negative Predictive Value
        ppv         = tp / (tp + fp + 1e-8)  # Positive Predictive Value (Precision)
        informedness= sensitivity + specificity - 1.0  # Youden's J
        markedness  = ppv + npv - 1.0

        metrics["specificity"]    = float(specificity)
        metrics["sensitivity"]    = float(sensitivity)
        metrics["g_mean"]         = float(g_mean)
        metrics["fnr"]            = float(fnr)   # Missed attack rate
        metrics["fpr"]            = float(fpr)   # False alarm rate
        metrics["npv"]            = float(npv)
        metrics["ppv"]            = float(ppv)
        metrics["youdens_j"]      = float(informedness)
        metrics["markedness"]     = float(markedness)
        metrics["tp"]             = int(tp)
        metrics["tn"]             = int(tn)
        metrics["fp"]             = int(fp)
        metrics["fn"]             = int(fn)
    else:
        # Multiclass: macro-averaged specificity
        per_class_spec = []
        for i in range(cm.shape[0]):
            tp_i = cm[i, i]
            fn_i = cm[i, :].sum() - tp_i
            fp_i = cm[:, i].sum() - tp_i
            tn_i = cm.sum() - tp_i - fn_i - fp_i
            spec_i = tn_i / (tn_i + fp_i + 1e-8)
            per_class_spec.append(spec_i)
        metrics["specificity"] = float(np.mean(per_class_spec))
        metrics["g_mean"]      = float(np.sqrt(metrics["recall"] * metrics["specificity"]))
        metrics["fnr"]         = 1.0 - metrics["recall"]
        metrics["fpr"]         = 1.0 - metrics["specificity"]

    # ── Probabilistic Metrics ───────────────────────────────────────────────
    if y_probs is not None:
        if is_binary:
            if y_probs.ndim == 2:
                prob_pos = y_probs[:, 1]
            else:
                prob_pos = y_probs

            try:
                metrics["roc_auc"]  = float(roc_auc_score(y_true, prob_pos))
                metrics["auc_pr"]   = float(average_precision_score(y_true, prob_pos))
            except Exception:
                metrics["roc_auc"]  = 0.5
                metrics["auc_pr"]   = float((y_true == pos_label).mean())

            # Optimal threshold from ROC curve
            fpr_arr, tpr_arr, thresholds = roc_curve(y_true, prob_pos)
            j_scores = tpr_arr - fpr_arr
            best_thresh = float(thresholds[np.argmax(j_scores)])
            metrics["optimal_threshold"] = best_thresh
        else:
            try:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
                )
            except Exception:
                metrics["roc_auc"] = 0.0
            metrics["auc_pr"] = float(
                average_precision_score(
                    y_true,
                    y_probs if y_probs.ndim == 2 else y_probs[:, None],
                    average="macro"
                ) if y_probs.ndim == 2 else 0.0
            )
    else:
        metrics["roc_auc"] = 0.0
        metrics["auc_pr"]  = 0.0

    return metrics


def compute_robustness_degradation(
    clean_metrics: Dict,
    attacked_metrics: Dict,
    key: str = "accuracy"
) -> float:
    """
    Robustness Degradation (RD): measures model performance drop under attack.

    RD = (clean_metric - attacked_metric) / clean_metric × 100%

    Lower RD is better (less degradation under attack).
    """
    clean_val   = clean_metrics.get(key, 0.0)
    attacked_val = attacked_metrics.get(key, 0.0)
    if clean_val == 0:
        return 0.0
    return float((clean_val - attacked_val) / clean_val * 100)


def compute_convergence_speed(
    val_accs: List[float],
    target_acc: float = 0.90,
    window: int = 3
) -> int:
    """
    Convergence Speed: rounds to first achieve target accuracy
    (averaged over `window` consecutive rounds).

    Returns -1 if target never reached.
    """
    for r in range(window - 1, len(val_accs)):
        if np.mean(val_accs[r - window + 1: r + 1]) >= target_acc:
            return r - window + 2  # 1-indexed round number
    return -1


def compute_communication_cost(
    n_rounds: int,
    n_clients_per_round: int,
    model_params: int,
    bytes_per_param: int = 4  # float32
) -> float:
    """
    Total communication cost in megabytes.

    Cost = n_rounds × n_clients × model_size × 2 (upload + download)
    """
    total_bytes = n_rounds * n_clients_per_round * model_params * bytes_per_param * 2
    return total_bytes / (1024 ** 2)  # MB


def detection_metrics(
    true_malicious: List[bool],
    detected_malicious: List[bool]
) -> Dict[str, float]:
    """
    Compute detection performance for poisoning client identification.

    Returns: TPR (Detection Rate), FPR, Precision, F1 for detection task.
    """
    tp = sum(d and t for d, t in zip(detected_malicious, true_malicious))
    fp = sum(d and not t for d, t in zip(detected_malicious, true_malicious))
    tn = sum(not d and not t for d, t in zip(detected_malicious, true_malicious))
    fn = sum(not d and t for d, t in zip(detected_malicious, true_malicious))

    n_pos = tp + fn
    n_neg = fp + tn

    tpr = tp / n_pos if n_pos > 0 else 0.0
    fpr = fp / n_neg if n_neg > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1   = 2 * prec * tpr / (prec + tpr + 1e-8)

    return {
        "detection_rate": tpr,
        "false_positive_rate": fpr,
        "detection_precision": prec,
        "detection_f1": f1,
    }


def aggregate_runs(run_metrics: List[Dict]) -> Dict:
    """
    Aggregate metrics across multiple runs (mean ± std).

    Returns dict with metric_name → {"mean": ..., "std": ..., "values": [...]}
    """
    all_keys = set()
    for m in run_metrics:
        all_keys.update(m.keys())

    result = {}
    for key in all_keys:
        vals = [m.get(key, np.nan) for m in run_metrics]
        vals = [v for v in vals if isinstance(v, (int, float)) and not np.isnan(v)]
        if vals:
            result[key] = {
                "mean":   float(np.mean(vals)),
                "std":    float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
                "values": vals,
            }
    return result
