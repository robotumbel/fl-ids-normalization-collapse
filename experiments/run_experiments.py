"""
Main Experiment Runner for:
"Trajectory-Based Anomaly Detection Against Data Poisoning Attacks in
 Federated Learning-Based Intrusion Detection System for Cloud Computing"

Usage:
    python run_experiments.py --dataset CICIoT --rounds 50 --clients 20
    python run_experiments.py --dataset CICDAID --rounds 50 --clients 20
    python run_experiments.py --dataset all --quick   # Quick smoke test
"""

import os
import sys
import json
import time
from datetime import datetime

# Fix Windows console encoding for special characters
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
import logging
import argparse
import copy
import traceback
from pathlib import Path
from typing import Dict, List

# ── Run-level output directory (timestamped) ───────────────────────────────────
# Created once per invocation so repeated runs never overwrite previous results.
_RUN_TIMESTAMP = datetime.now().strftime("%Y-%m-%d_%H%M%S")
_RUN_OUTDIR: str = ""   # Set in main() after RESULTS_DIR is known

import numpy as np
import torch
from sklearn.metrics import (
    roc_curve, precision_recall_curve, confusion_matrix, roc_auc_score
)

# ── Project Imports ────────────────────────────────────────────────────────────
from config import (
    FL_CONFIG, MODEL_CONFIG, ATTACK_CONFIG, TABAD_CONFIG,
    KRUM_CONFIG, TRIMMED_CONFIG, FLTRUST_CONFIG, FLAME_CONFIG,
    EVAL_CONFIG, ABLATION_VARIANTS, RESULTS_DIR, LOGS_DIR
)
from data.dataset_loader    import load_dataset
from data.data_partitioner  import partition_data, get_server_root_data
from models.ids_model       import build_model

from federated.client       import create_clients
from defense.tabad          import TABADServer
from defense.fedavg         import FedAvgServer
from defense.multi_krum     import MultiKrumServer
from defense.trimmed_mean   import TrimmedMeanServer
from defense.fltrust        import FLTrustServer
from defense.flame          import FLAMEServer

from evaluation.metrics              import compute_all_metrics, aggregate_runs
from evaluation.statistical_validation import full_statistical_report
from evaluation.ablation_study       import analyze_ablation_results, ABLATION_VARIANTS
from evaluation.convergence_analysis import compute_all_convergence_metrics
from visualization.plots             import generate_all_figures, plot_convergence, set_save_dir

# ── Logging Setup ─────────────────────────────────────────────────────────────
def setup_logging(log_level: str = "INFO") -> logging.Logger:
    log_path = os.path.join(LOGS_DIR, f"experiment_{int(time.time())}.log")
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path),
        ]
    )
    return logging.getLogger("TABAD-Experiment")


# ── Device Detection ──────────────────────────────────────────────────────────
def get_device() -> str:
    if torch.cuda.is_available():
        device = "cuda"
        props  = torch.cuda.get_device_properties(0)
        print(f"[GPU] Using {props.name} ({props.total_memory // 1024**2} MB VRAM)")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        print("[GPU] Using Apple MPS")
    else:
        device = "cpu"
        print("[CPU] No GPU found — running on CPU (slower)")
    return device


# ── Server Factory ────────────────────────────────────────────────────────────
def build_server(
    method: str,
    global_model,
    X_val, y_val, X_test, y_test,
    device: str,
    n_classes: int,
    X_root=None, y_root=None,
    ablation_flags: Dict = None,
) -> object:
    """Factory that creates the appropriate server for each method."""
    kwargs = dict(
        global_model=global_model, X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test, device=device, n_classes=n_classes
    )

    if method == "TABAD":
        tabad_kwargs = dict(
            trajectory_window=TABAD_CONFIG.trajectory_window,
            iqr_multiplier=TABAD_CONFIG.iqr_multiplier,
            trust_decay=TABAD_CONFIG.trust_decay,
            warmup_rounds=TABAD_CONFIG.warmup_rounds,
            reputation_beta=getattr(TABAD_CONFIG, "reputation_beta", 0.0),
            feature_weights=TABAD_CONFIG.feature_weights,
            min_trust_weight=TABAD_CONFIG.min_trust_weight,
            min_iqr=getattr(TABAD_CONFIG, "min_iqr", 0.5),
        )
        if ablation_flags:
            tabad_kwargs.update(ablation_flags)
        return TABADServer(**kwargs, **tabad_kwargs)

    elif method == "FedAvg":
        return FedAvgServer(**kwargs)

    elif method == "MultiKrum":
        return MultiKrumServer(
            **kwargs,
            n_malicious_assumed=FL_CONFIG.n_malicious,
            n_select=FL_CONFIG.n_clients - FL_CONFIG.n_malicious,
        )

    elif method == "TrimmedMean":
        return TrimmedMeanServer(**kwargs, trim_ratio=TRIMMED_CONFIG.trim_ratio)

    elif method == "FLTrust":
        assert X_root is not None, "FLTrust requires root data"
        return FLTrustServer(
            **kwargs, X_root=X_root, y_root=y_root,
            server_lr=1e-3, cos_threshold=FLTRUST_CONFIG.cos_threshold
        )

    elif method == "FLAME":
        return FLAMEServer(
            **kwargs,
            noise_multiplier=FLAME_CONFIG.noise_multiplier,
            eps_dbscan=0.5, min_samples=FLAME_CONFIG.min_cluster_size
        )
    else:
        raise ValueError(f"Unknown method: {method}")


# ── Single-Run Experiment ─────────────────────────────────────────────────────
def run_single_experiment(
    method: str,
    dataset_info: Dict,
    seed: int,
    device: str,
    n_rounds: int,
    n_clients: int,
    n_malicious: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    attack_type: str,
    poison_rate: float,
    iid: bool,
    ablation_flags: Dict = None,
    logger: logging.Logger = None,
) -> Dict:
    """
    Run a single FL experiment with the given method and seed.
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    X_train, y_train = dataset_info["X_train"], dataset_info["y_train"]
    X_val,   y_val   = dataset_info["X_val"],   dataset_info["y_val"]
    X_test,  y_test  = dataset_info["X_test"],  dataset_info["y_test"]
    n_features        = dataset_info["n_features"]
    n_classes         = dataset_info["n_classes"]

    logger.info(
        f"[{method}] Seed={seed} | Clients={n_clients} "
        f"(malicious={n_malicious}) | Rounds={n_rounds} | "
        f"Attack={attack_type} ({poison_rate:.0%})"
    )

    # ── Partition data across clients ─────────────────────────────────────────
    partitions = partition_data(
        X_train, y_train,
        n_clients=n_clients,
        iid=iid,
        alpha=FL_CONFIG.alpha,
        random_state=seed
    )

    # ── Create clients ────────────────────────────────────────────────────────
    clients = create_clients(
        partitions,
        n_malicious=n_malicious,
        attack_type=attack_type,
        poison_rate=poison_rate,
        device=device,
        random_state=seed,
        flip_from=ATTACK_CONFIG.flip_from,
        flip_to=ATTACK_CONFIG.flip_to,
    )

    # ── Build global model ────────────────────────────────────────────────────
    global_model = build_model(
        n_features=n_features,
        n_classes=n_classes,
        hidden_dims=MODEL_CONFIG.hidden_dims,
        dropout=MODEL_CONFIG.dropout,
        device=device
    )

    # ── FLTrust: reserve root dataset ─────────────────────────────────────────
    X_root, y_root = get_server_root_data(X_train, y_train,
                                           fraction=0.01, random_state=seed)

    # ── Build server ──────────────────────────────────────────────────────────
    server = build_server(
        method, global_model, X_val, y_val, X_test, y_test,
        device=device, n_classes=n_classes,
        X_root=X_root, y_root=y_root,
        ablation_flags=ablation_flags
    )

    # ── Run FL training ───────────────────────────────────────────────────────
    fl_result = server.run(
        clients=clients,
        n_rounds=n_rounds,
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=FL_CONFIG.weight_decay,
        client_fraction=FL_CONFIG.client_fraction,
        random_state=seed,
    )

    # ── Final evaluation ──────────────────────────────────────────────────────
    test_eval = fl_result["test_metrics"]
    y_true    = test_eval["labels"]
    y_pred    = test_eval["preds"]
    y_probs   = test_eval["probs"]

    all_metrics = compute_all_metrics(
        y_true, y_pred, y_probs,
        average="binary" if n_classes == 2 else "macro"
    )

    # Add detection metrics from round history
    if fl_result["round_history"]:
        all_dr  = [h.get("detection_rate", 0) for h in fl_result["round_history"]]
        all_fpr = [h.get("false_positive_rate", 0) for h in fl_result["round_history"]]
        all_metrics["detection_rate"]       = float(np.mean(all_dr[-10:]))
        all_metrics["false_positive_rate"]  = float(np.mean(all_fpr[-10:]))
        all_metrics["peak_detection_rate"]  = float(max(all_dr))

    # Convergence metrics
    val_accs = [h.get("val_acc", 0) for h in fl_result["round_history"]]
    conv_speed = 0
    for r, acc in enumerate(val_accs):
        if acc >= 0.85:
            conv_speed = r + 1
            break
    all_metrics["convergence_speed"] = conv_speed
    all_metrics["final_val_acc"]     = float(val_accs[-1]) if val_accs else 0.0

    # ROC / PR data
    roc_data, pr_data = None, None
    if n_classes == 2 and y_probs is not None and y_probs.ndim == 2:
        prob_pos = y_probs[:, 1]
        try:
            fpr_arr, tpr_arr, _ = roc_curve(y_true, prob_pos)
            prec_arr, rec_arr, _ = precision_recall_curve(y_true, prob_pos)
            auc_val = roc_auc_score(y_true, prob_pos)
            roc_data = (fpr_arr, tpr_arr, auc_val)
            pr_data  = (prec_arr, rec_arr, all_metrics.get("auc_pr", 0))
        except Exception:
            pass

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    return {
        "method":       method,
        "seed":         seed,
        "metrics":      all_metrics,
        "round_history":fl_result["round_history"],
        "trust_history":fl_result.get("trust_history", []),
        "roc_data":     roc_data,
        "pr_data":      pr_data,
        "cm":           cm,
        "total_time":   fl_result["total_time"],
        "n_params":     global_model.n_parameters,
    }


# ── Multi-Run Experiment (Statistical Validation) ─────────────────────────────
def run_multi_seed(
    method: str,
    dataset_info: Dict,
    device: str,
    seeds: List[int],
    n_rounds: int,
    n_clients: int,
    n_malicious: int,
    local_epochs: int = 3,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    attack_type: str = "label_flip",
    poison_rate: float = 0.3,
    iid: bool = False,
    ablation_flags: Dict = None,
    logger: logging.Logger = None,
    metrics_cache_path: str = None
) -> Dict:
    """Run experiment across multiple seeds for statistical validation.

    If `metrics_cache_path` is given, per-(method,seed) metrics are flushed to
    that JSON file after each seed and reloaded on restart, so a long multi-seed
    run (e.g. 10 seeds x 3 datasets) survives interruptions and resumes from the
    last completed seed. Only the per-seed `metrics` dict is cached (sufficient
    for aggregation and the Wilcoxon/Friedman tests); round/trust histories are
    collected only for seeds actually executed this session and are used for
    figures, which already tolerate partial input.
    """
    all_metrics = []
    all_histories = []
    all_trust_hist = []
    roc_data_list = []
    pr_data_list  = []
    cms = []

    # ── Load per-seed metrics cache (resume) ──────────────────────────────────
    metrics_cache = {}
    if metrics_cache_path and os.path.exists(metrics_cache_path):
        try:
            with open(metrics_cache_path, "r", encoding="utf-8") as f:
                metrics_cache = json.load(f)
        except Exception:
            metrics_cache = {}

    for seed in seeds:
        ckey = f"{method}__seed{seed}"
        if ckey in metrics_cache:
            all_metrics.append(metrics_cache[ckey])
            if logger:
                logger.info(f"  [resume] skip {method} seed={seed} (cached)")
            continue
        try:
            result = run_single_experiment(
                method=method, dataset_info=dataset_info,
                seed=seed, device=device, n_rounds=n_rounds,
                n_clients=n_clients, n_malicious=n_malicious,
                local_epochs=local_epochs, batch_size=batch_size,
                learning_rate=learning_rate,
                attack_type=attack_type, poison_rate=poison_rate,
                iid=iid, ablation_flags=ablation_flags, logger=logger
            )
            all_metrics.append(result["metrics"])
            all_histories.append(result["round_history"])
            all_trust_hist.append(result["trust_history"])
            if result.get("roc_data"):
                roc_data_list.append(result["roc_data"])
            if result.get("pr_data"):
                pr_data_list.append(result["pr_data"])
            cms.append(result["cm"])

            # Flush this seed's metrics for resume
            if metrics_cache_path:
                metrics_cache[ckey] = result["metrics"]
                with open(metrics_cache_path, "w", encoding="utf-8") as f:
                    json.dump(metrics_cache, f, indent=2, default=float)

        except Exception as e:
            if logger:
                logger.error(f"[{method}] Seed {seed} failed: {e}")
                logger.debug(traceback.format_exc())
            # Clear CUDA cache on GPU errors to recover for next seed
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            except Exception:
                pass

    aggregated = aggregate_runs(all_metrics)

    return {
        "method":        method,
        "all_metrics":   all_metrics,
        "aggregated":    aggregated,
        "round_histories": all_histories,
        "trust_histories": all_trust_hist,
        "roc_data_list": roc_data_list,
        "pr_data_list":  pr_data_list,
        "cms":           cms,
    }


# ── Ablation Study Runner ─────────────────────────────────────────────────────
def run_ablation_study(
    dataset_info: Dict,
    device: str,
    seeds: List[int],
    n_rounds: int,
    n_clients: int,
    n_malicious: int,
    logger: logging.Logger = None,
    **fl_kwargs
) -> Dict:
    """Run all TABAD ablation variants."""
    results = {}
    for variant_name, flags in ABLATION_VARIANTS.items():
        logger.info(f"[Ablation] Running variant: {variant_name}")
        res = run_multi_seed(
            method="TABAD",
            dataset_info=dataset_info,
            device=device,
            seeds=seeds[:3],  # Fewer seeds for ablation
            n_rounds=n_rounds,
            n_clients=n_clients,
            n_malicious=n_malicious,
            ablation_flags=flags,
            logger=logger,
            **fl_kwargs
        )
        results[variant_name] = res["all_metrics"]

    analysis = analyze_ablation_results(results)
    return {"raw": results, "analysis": analysis}


# ── Robustness Analysis (varying poison rate) ──────────────────────────────────
def run_robustness_analysis(
    methods: List[str],
    dataset_info: Dict,
    device: str,
    seeds: List[int],
    n_rounds: int,
    n_clients: int,
    n_malicious: int,
    poison_rates: List[float] = None,
    logger: logging.Logger = None,
    **fl_kwargs
) -> Dict:
    """Test all methods under varying poisoning rates."""
    if poison_rates is None:
        poison_rates = [0.1, 0.2, 0.3, 0.4]

    results_by_rate = {}
    for rate in poison_rates:
        logger.info(f"[Robustness] Poison rate = {rate:.0%}")
        results_by_rate[rate] = {}
        for method in methods:
            res = run_multi_seed(
                method=method, dataset_info=dataset_info,
                device=device, seeds=seeds[:3],
                n_rounds=n_rounds, n_clients=n_clients,
                n_malicious=n_malicious, poison_rate=rate,
                logger=logger, **fl_kwargs
            )
            results_by_rate[rate][method] = {
                k: v for k, v in res["aggregated"].items()
            }

    return results_by_rate


# ── Malicious-Client-Ratio Sweep (varying rho = M/N) ───────────────────────────
def run_malicious_ratio_analysis(
    methods: List[str],
    dataset_info: Dict,
    device: str,
    seeds: List[int],
    n_rounds: int,
    n_clients: int,
    malicious_ratios: List[float] = None,
    logger: logging.Logger = None,
    resume_path: str = None,
    **fl_kwargs
) -> Dict:
    """
    Test all methods under varying malicious-client ratios rho = M/N.

    This is the robustness dimension referenced in the paper as
    rho in {10%, 20%, 30%, 40%} (fraction of the federation that is
    compromised), distinct from `run_robustness_analysis` which varies
    the per-client data-poison fraction. `poison_rate` is held at its
    default (0.3) here so only the malicious-client ratio varies.

    Incremental + resumable: after every (rho, method) cell completes, the
    partial results are flushed to `resume_path`. On restart, already-computed
    cells are loaded and skipped — so an interrupted run (e.g. laptop sleep)
    loses at most one cell and resumes where it stopped.

    NOTE: Multi-Krum's assumed malicious count comes from FL_CONFIG and is
    NOT updated per ratio (a defense does not know the true count a priori);
    its curve therefore reflects a fixed-assumption deployment. TABAD,
    FLTrust, TrimmedMean, FLAME, and FedAvg do not require this assumption.
    """
    if malicious_ratios is None:
        malicious_ratios = [0.1, 0.2, 0.3, 0.4]

    # ── Resume from a previous partial run if available ───────────────────────
    results_by_ratio = {}
    if resume_path and os.path.exists(resume_path):
        try:
            with open(resume_path, "r", encoding="utf-8") as f:
                results_by_ratio = json.load(f)
            done = sum(len(v) for v in results_by_ratio.values())
            if logger:
                logger.info(f"[MaliciousSweep] Resuming — {done} (rho,method) "
                            f"cells already done in {resume_path}")
        except Exception:
            results_by_ratio = {}

    def _flush():
        if resume_path:
            with open(resume_path, "w", encoding="utf-8") as f:
                json.dump(results_by_ratio, f, indent=2, default=float)

    for ratio in malicious_ratios:
        rkey = str(ratio)                      # string key for stable JSON resume
        n_mal = max(1, int(round(ratio * n_clients)))
        logger.info(
            f"[MaliciousSweep] rho = {ratio:.0%} "
            f"({n_mal}/{n_clients} clients malicious)"
        )
        results_by_ratio.setdefault(rkey, {})
        for method in methods:
            if method in results_by_ratio[rkey]:
                logger.info(f"  [resume] skip rho={ratio:.0%} {method} (cached)")
                continue
            res = run_multi_seed(
                method=method, dataset_info=dataset_info,
                device=device, seeds=seeds[:3],
                n_rounds=n_rounds, n_clients=n_clients,
                n_malicious=n_mal,
                logger=logger, **fl_kwargs
            )
            results_by_ratio[rkey][method] = {
                k: v for k, v in res["aggregated"].items()
            }
            _flush()                           # persist after each cell

    return results_by_ratio


# ── Save Results ──────────────────────────────────────────────────────────────
def save_results(results: Dict, name: str):
    """Save results to JSON (serializable version)."""
    def _serialize(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, bool):
            return obj                       # plain bool is JSON-safe
        if isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        if isinstance(obj, (np.float64, np.float32, np.float16)):
            return float(obj)
        if isinstance(obj, dict):
            return {str(k): _serialize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_serialize(v) for v in obj]
        if obj is None or isinstance(obj, (str, int, float)):
            return obj
        # Fallback: convert to string to avoid crash
        return str(obj)

    out_dir = _RUN_OUTDIR if _RUN_OUTDIR else RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_serialize(results), f, indent=2)
    print(f"  Saved: {path}")


def print_results_table(aggregated_per_method: Dict, dataset: str):
    """Print formatted comparison table."""
    metrics = [
        "accuracy", "precision", "recall", "f1_score", "roc_auc", "auc_pr",
        "mcc", "cohen_kappa", "balanced_accuracy", "g_mean",
        "specificity", "fnr", "detection_rate", "false_positive_rate"
    ]

    print(f"\n{'-'*120}")
    print(f"  RESULTS -- Dataset: {dataset}")
    print(f"{'-'*120}")
    header = f"{'Method':<15}" + "".join(f"{m[:14]:>16}" for m in metrics)
    print(header)
    print("-" * len(header))

    for method, agg in aggregated_per_method.items():
        tag = " <- proposed" if method == "TABAD" else ""
        row = f"{method:<15}"
        for m in metrics:
            info = agg.get(m, {})
            if isinstance(info, dict):
                mean = info.get("mean", 0.0)
                std  = info.get("std",  0.0)
                row += f"{mean:.4f}+{std:.3f}".ljust(16)
            else:
                row += f"{float(info):.4f}        ".ljust(16)
        print(row + tag)

    print(f"{'-'*120}\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="TABAD FL-IDS Experiment Runner")
    parser.add_argument("--dataset",   type=str, default="CICIoT",
                        choices=["CICIoT", "CICDAID", "CICIoMT", "all"])
    parser.add_argument("--rounds",    type=int, default=50)
    parser.add_argument("--clients",   type=int, default=20)
    parser.add_argument("--malicious", type=int, default=6)
    parser.add_argument("--epochs",    type=int, default=3)
    parser.add_argument("--batch",     type=int, default=256)
    parser.add_argument("--lr",        type=float, default=1e-3)
    parser.add_argument("--attack",    type=str, default="label_flip",
                        choices=["label_flip", "backdoor"])
    parser.add_argument("--poison",    type=float, default=0.3)
    parser.add_argument("--seeds",     type=int, default=5)
    parser.add_argument("--iid",       action="store_true")
    parser.add_argument("--quick",      action="store_true",
                        help="Quick smoke-test: 5 rounds, 2 seeds, 15k samples")
    parser.add_argument("--ablation",   action="store_true")
    parser.add_argument("--robustness", action="store_true",
                        help="Sweep per-client data-poison fraction {10,20,30,40%%}")
    parser.add_argument("--malicious-sweep", action="store_true",
                        help="Sweep malicious-client ratio rho=M/N {10,20,30,40%%} "
                             "(matches paper's rho robustness claim)")
    parser.add_argument("--sweep-only", action="store_true",
                        help="Run ONLY the malicious-client-ratio sweep (skip main "
                             "experiment, statistical validation, ablation, figures). "
                             "Implies --malicious-sweep.")
    parser.add_argument("--log",        type=str, default="INFO")
    parser.add_argument("--methods",    type=str, nargs="+",
                        default=["TABAD", "FedAvg", "MultiKrum",
                                 "TrimmedMean", "FLTrust", "FLAME"])
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples for CICIoT (default: use config value)")
    parser.add_argument("--max-samples-per-file", type=int, default=None,
                        help="Max samples per file for CICDAID (default: use config value)")
    args = parser.parse_args()

    logger = setup_logging(args.log)
    device = get_device()

    # ── Set timestamped output directory ──────────────────────────────────────
    global _RUN_OUTDIR
    _RUN_OUTDIR = os.path.join(RESULTS_DIR, _RUN_TIMESTAMP)
    os.makedirs(os.path.join(_RUN_OUTDIR, "figures"), exist_ok=True)
    set_save_dir(os.path.join(_RUN_OUTDIR, "figures"))  # Direct all figures here
    logger.info(f"Output directory: {_RUN_OUTDIR}")

    # Apply sample limits first (before quick override)
    from config import DATASETS
    if getattr(args, "max_samples", None):
        DATASETS["CICIoT"]["max_samples"] = args.max_samples
    if getattr(args, "max_samples_per_file", None):
        DATASETS["CICDAID"]["max_samples_per_file"] = args.max_samples_per_file

    # Quick test overrides
    if args.quick:
        args.rounds, args.seeds, n_clients = 5, 2, 10
        n_malicious = 3
        DATASETS["CICIoT"]["max_samples"]           = 15_000
        DATASETS["CICDAID"]["max_samples_per_file"]  = 5_000
    else:
        n_clients   = args.clients
        n_malicious = args.malicious

    seeds = EVAL_CONFIG.seeds[:args.seeds]

    # --sweep-only implies running the sweep
    if args.sweep_only:
        args.malicious_sweep = True

    datasets = (["CICIoT", "CICDAID", "CICIoMT"] if args.dataset == "all"
                else [args.dataset])

    all_results = {}

    for dataset_name in datasets:
        logger.info(f"\n{'='*70}")
        logger.info(f"  DATASET: {dataset_name}")
        logger.info(f"{'='*70}")

        # Load dataset
        try:
            dataset_info = load_dataset(
                dataset_name, task="binary",
                test_size=0.2, val_size=0.1,
                random_state=42
            )
        except Exception as e:
            logger.error(f"Failed to load {dataset_name}: {e}")
            logger.debug(traceback.format_exc())
            continue

        n_features = dataset_info["n_features"]
        n_classes  = dataset_info["n_classes"]

        logger.info(
            f"Features: {n_features}, Classes: {n_classes}, "
            f"Train: {len(dataset_info['X_train'])}, "
            f"Test:  {len(dataset_info['X_test'])}"
        )

        # ── Main Experiments ──────────────────────────────────────────────────
        method_results = {}
        stat_report = None
        ablation_results = None
        robustness_results = None

        if not args.sweep_only:
            # Per-seed resume cache (config-specific so distinct runs never mix)
            main_cache_path = os.path.join(
                RESULTS_DIR,
                f"mainexp_cache_{dataset_name}_s{len(seeds)}_r{args.rounds}_m{n_malicious}_p{args.poison}.json"
            )
            for method in args.methods:
                logger.info(f"\n  Method: {method}")
                res = run_multi_seed(
                    method=method,
                    dataset_info=dataset_info,
                    device=device,
                    seeds=seeds,
                    n_rounds=args.rounds,
                    n_clients=n_clients,
                    n_malicious=n_malicious,
                    local_epochs=args.epochs,
                    batch_size=args.batch,
                    learning_rate=args.lr,
                    attack_type=args.attack,
                    poison_rate=args.poison,
                    iid=args.iid,
                    logger=logger,
                    metrics_cache_path=main_cache_path,
                )
                method_results[method] = res

            # ── Statistical Validation ────────────────────────────────────────
            logger.info("\n  Running statistical validation...")
            stat_inputs = {m: r["all_metrics"] for m, r in method_results.items()}
            stat_report = full_statistical_report(
                stat_inputs, proposed_method="TABAD", metric="f1_score"
            )

            # ── Ablation Study ────────────────────────────────────────────────
            if args.ablation:
                logger.info("\n  Running ablation study...")
                ablation_results = run_ablation_study(
                    dataset_info=dataset_info, device=device,
                    seeds=seeds[:3], n_rounds=args.rounds,
                    n_clients=n_clients, n_malicious=n_malicious,
                    local_epochs=args.epochs, batch_size=args.batch,
                    learning_rate=args.lr, attack_type=args.attack,
                    poison_rate=args.poison, iid=args.iid, logger=logger
                )

            # ── Robustness Analysis ────────────────────────────────────────────
            if args.robustness:
                logger.info("\n  Running robustness analysis (poison-rate sweep)...")
                robustness_results = run_robustness_analysis(
                    methods=args.methods, dataset_info=dataset_info,
                    device=device, seeds=seeds[:3],
                    n_rounds=args.rounds, n_clients=n_clients,
                    n_malicious=n_malicious, logger=logger,
                    local_epochs=args.epochs, batch_size=args.batch,
                    learning_rate=args.lr, attack_type=args.attack, iid=args.iid
                )

        # ── Malicious-Client-Ratio Sweep (paper's rho robustness) ─────────────
        malicious_sweep_results = None
        if args.malicious_sweep:
            logger.info("\n  Running malicious-client-ratio sweep (rho = M/N)...")
            sweep_resume_path = os.path.join(
                RESULTS_DIR, f"malicious_sweep_{dataset_name}_partial.json"
            )
            malicious_sweep_results = run_malicious_ratio_analysis(
                methods=args.methods, dataset_info=dataset_info,
                device=device, seeds=seeds[:3],
                n_rounds=args.rounds, n_clients=n_clients,
                malicious_ratios=[0.1, 0.2, 0.3, 0.4], logger=logger,
                resume_path=sweep_resume_path,
                local_epochs=args.epochs, batch_size=args.batch,
                learning_rate=args.lr, attack_type=args.attack,
                poison_rate=args.poison, iid=args.iid
            )

        # ── Convergence Analysis + Tables (skipped in sweep-only mode) ────────
        convergence_analysis = {}
        aggregated = {}
        if not args.sweep_only:
            true_malicious_ids = list(range(n_malicious))  # First n_malicious clients
            for method, res in method_results.items():
                if res["round_histories"]:
                    conv = compute_all_convergence_metrics(
                        round_history=res["round_histories"][0],
                        trust_history=res["trust_histories"][0] if res.get("trust_histories") else None,
                        true_malicious_ids=true_malicious_ids,
                        n_clients=n_clients,
                        model_params=build_model(
                            n_features, n_classes, MODEL_CONFIG.hidden_dims
                        ).n_parameters
                    )
                    convergence_analysis[method] = conv

            # ── Print Table ───────────────────────────────────────────────────
            aggregated = {m: r["aggregated"] for m, r in method_results.items()}
            print_results_table(aggregated, dataset_name)

            # ── Print Statistical Summary ─────────────────────────────────────
            print("\n  Statistical Validation (Wilcoxon Signed-Rank Test on F1):")
            for bl, wx in (stat_report or {}).get("wilcoxon_tests", {}).items():
                sig = "✓ SIGNIFICANT" if wx.get("significant") else "✗ not significant"
                print(f"    TABAD vs {bl:<14}: p={wx.get('p_value', 1):.4f}, "
                      f"r={wx.get('effect_size', 0):.3f}  [{sig}]")

        # ── Save Results ──────────────────────────────────────────────────────
        experiment_data = {
            "dataset":          dataset_name,
            "config": {
                "n_rounds": args.rounds, "n_clients": n_clients,
                "n_malicious": n_malicious, "attack": args.attack,
                "poison_rate": args.poison, "iid": args.iid,
                "seeds": seeds,
            },
            "methods":          {m: {"aggregated": r["aggregated"]}
                                 for m, r in method_results.items()},
            "aggregated":       aggregated,
            "statistical_report": stat_report,
            "ablation":         ablation_results,
            "robustness":       robustness_results,
            "malicious_sweep":  malicious_sweep_results,
            "convergence":      convergence_analysis,
        }

        save_results(experiment_data, f"{dataset_name}_results")
        all_results[dataset_name] = experiment_data

        # ── Generate Figures (skipped in sweep-only mode) ─────────────────────
        if not args.sweep_only:
            logger.info("  Generating publication figures...")
            # Convergence figure (from first run)
            histories = {m: r["round_histories"][0] if r["round_histories"] else []
                         for m, r in method_results.items()}
            fig_dir = os.path.join(_RUN_OUTDIR, "figures") if _RUN_OUTDIR else os.path.join(RESULTS_DIR, "figures")
            try:
                plot_convergence(histories, "val_acc", dataset_name)
                plot_convergence(histories, "val_loss", dataset_name)
                generate_all_figures(experiment_data, dataset_name)
                logger.info(f"  Figures saved to {fig_dir}/")
            except Exception as e:
                logger.warning(f"  Figure generation error: {e}")

    # ── Cross-Dataset Summary ─────────────────────────────────────────────────
    if len(all_results) > 1:
        print("\n" + "="*70)
        print("  CROSS-DATASET SUMMARY")
        print("="*70)
        for ds, res in all_results.items():
            tabad_agg = res["aggregated"].get("TABAD", {})
            acc  = tabad_agg.get("accuracy",  {}).get("mean", 0)
            f1   = tabad_agg.get("f1_score",  {}).get("mean", 0)
            roc  = tabad_agg.get("roc_auc",   {}).get("mean", 0)
            dr   = tabad_agg.get("detection_rate", {}).get("mean", 0)
            print(f"  {ds:<10} | TABAD: Acc={acc:.4f} F1={f1:.4f} "
                  f"AUC={roc:.4f} DR={dr:.4f}")

    save_results(all_results, "all_results_summary")
    logger.info("\n  All experiments complete. Results saved to 'results/' folder.")


if __name__ == "__main__":
    main()
