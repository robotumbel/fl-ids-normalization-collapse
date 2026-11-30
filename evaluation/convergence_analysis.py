"""
Convergence Analysis for Federated Learning Methods.

Analyzes:
  1. Validation loss / accuracy curves over FL rounds
  2. Convergence speed (rounds to reach target accuracy)
  3. Stability index (variance in last N rounds)
  4. Attack detection trajectory over rounds
  5. Trust score evolution per client
  6. Communication-accuracy trade-off
"""

import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


def extract_convergence_curves(
    round_history: List[Dict],
    metrics: List[str] = None
) -> Dict[str, List[float]]:
    """
    Extract metric values per FL round.

    Args:
        round_history: List of per-round dictionaries from FL server

    Returns:
        {metric_name: [val_round1, val_round2, ...]}
    """
    if metrics is None:
        metrics = ["val_loss", "val_acc", "train_loss",
                   "detection_rate", "false_positive_rate"]

    curves = {m: [] for m in metrics}
    for record in round_history:
        for m in metrics:
            val = record.get(m, record.get(m.replace("val_", ""), np.nan))
            curves[m].append(float(val) if val is not None else np.nan)

    return curves


def convergence_speed(
    val_accs: List[float],
    target: float = 0.90,
    window: int = 3
) -> int:
    """
    Rounds to first achieve `target` accuracy (smoothed over `window` rounds).
    Returns -1 if target never reached.
    """
    for r in range(window - 1, len(val_accs)):
        window_mean = np.mean(val_accs[max(0, r - window + 1): r + 1])
        if window_mean >= target:
            return r - window + 2  # 1-indexed
    return -1


def stability_index(
    values: List[float],
    last_n: int = 10
) -> float:
    """
    Stability Index: variance of metric values in last N rounds.
    Lower = more stable convergence.
    """
    tail = values[-last_n:] if len(values) >= last_n else values
    return float(np.std(tail)) if len(tail) > 1 else 0.0


def communication_accuracy_curve(
    round_history: List[Dict],
    n_clients_per_round: int,
    model_params: int,
    bytes_per_param: int = 4
) -> Dict[str, List[float]]:
    """
    Communication cost vs accuracy curve.

    Returns cumulative communication cost (MB) at each round.
    """
    cumulative_mb  = []
    val_accs       = []
    bytes_per_round = n_clients_per_round * model_params * bytes_per_param * 2

    for i, record in enumerate(round_history):
        cumulative_mb.append((i + 1) * bytes_per_round / (1024 ** 2))
        val_accs.append(record.get("val_acc", 0.0))

    return {"cumulative_comm_mb": cumulative_mb, "val_acc": val_accs}


def analyze_trust_evolution(
    trust_history: List[Dict],
    true_malicious_ids: List[int]
) -> Dict:
    """
    Analyze how trust scores evolve over rounds.

    Returns:
        - Mean trust per malicious/benign client over rounds
        - Trust separation (gap between malicious and benign)
        - Round where malicious clients first consistently detected
    """
    rounds = sorted(set(h["round"] for h in trust_history))
    mal_ids = set(true_malicious_ids)

    mal_trust_per_round  = []
    ben_trust_per_round  = []
    separation_per_round = []

    for h in trust_history:
        scores = h.get("trust_scores", {})
        mal_scores = [v for k, v in scores.items() if k in mal_ids]
        ben_scores = [v for k, v in scores.items() if k not in mal_ids]

        mal_mean = np.mean(mal_scores) if mal_scores else np.nan
        ben_mean = np.mean(ben_scores) if ben_scores else np.nan
        sep      = (ben_mean - mal_mean) if (not np.isnan(mal_mean) and
                                             not np.isnan(ben_mean)) else np.nan

        mal_trust_per_round.append(float(mal_mean) if not np.isnan(mal_mean) else 0)
        ben_trust_per_round.append(float(ben_mean) if not np.isnan(ben_mean) else 1)
        separation_per_round.append(float(sep) if not np.isnan(sep) else 0)

    # First round with clear separation (sep > 0.2)
    separation_threshold = 0.2
    first_clear_sep = -1
    for i, sep in enumerate(separation_per_round):
        if sep > separation_threshold:
            first_clear_sep = rounds[i] if i < len(rounds) else -1
            break

    return {
        "rounds":               rounds,
        "mal_trust":            mal_trust_per_round,
        "ben_trust":            ben_trust_per_round,
        "trust_separation":     separation_per_round,
        "first_clear_separation": first_clear_sep,
        "mean_separation":      float(np.mean(separation_per_round)),
    }


def compute_all_convergence_metrics(
    round_history: List[Dict],
    trust_history: List[Dict] = None,
    true_malicious_ids: List[int] = None,
    n_clients: int = 20,
    model_params: int = 100_000,
    target_acc: float = 0.90
) -> Dict:
    """
    Full convergence analysis report for a single method run.
    """
    curves = extract_convergence_curves(round_history)
    val_accs = curves.get("val_acc", [])

    result = {
        "val_acc_curve":   val_accs,
        "val_loss_curve":  curves.get("val_loss", []),
        "train_loss_curve":curves.get("train_loss", []),
        "dr_curve":        curves.get("detection_rate", []),
        "fpr_curve":       curves.get("false_positive_rate", []),
        "convergence_speed": convergence_speed(val_accs, target_acc),
        "stability_index":   stability_index(val_accs),
        "final_val_acc":     float(val_accs[-1]) if val_accs else 0.0,
        "peak_val_acc":      float(max(val_accs)) if val_accs else 0.0,
    }

    # Communication-accuracy trade-off
    comm_curve = communication_accuracy_curve(
        round_history, n_clients, model_params
    )
    result["comm_curve"] = comm_curve

    # Trust evolution (only for TABAD)
    if trust_history and true_malicious_ids is not None:
        trust_analysis = analyze_trust_evolution(trust_history, true_malicious_ids)
        result["trust_analysis"] = trust_analysis

    return result
