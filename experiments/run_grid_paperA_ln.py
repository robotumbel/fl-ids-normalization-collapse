"""
Paper A -- stage 3: the CORRECTED protocol (RQ5).

The normalization diagnostic established that averaging BatchNorm running
statistics across clients, not poisoning and not client heterogeneity, is what
destroys the decision threshold. Replacing BatchNorm with LayerNorm (which has
no cross-client statistics to average) restores MCC from ~0.03 to ~0.72, i.e.
to the centralized ceiling, and cuts seed variance by more than an order of
magnitude.

This stage re-runs the full defense comparison under that corrected protocol,
to answer the pre-registered RQ5: once the confound is removed, which defense
benefits survive?

Everything else is identical to stage 1: same data, same partitions, same
seeds, same attack, same TABAD configuration (paper Table 7).
"""
import os
import sys
import json
import time
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import config as C

# ---- corrected protocol: LayerNorm in place of BatchNorm -------------------
_REAL_BN = nn.BatchNorm1d


class _LN(nn.LayerNorm):
    """LayerNorm exposing BatchNorm1d's constructor signature."""

    def __init__(self, dim, *a, **k):
        super().__init__(dim)


nn.BatchNorm1d = _LN
# ---------------------------------------------------------------------------

# TABAD locked to its PUBLISHED configuration (paper Table 7), as in stage 1
C.TABAD_CONFIG.feature_weights = [-2.0, 0.5, 2.0, -0.5, -0.5]
C.TABAD_CONFIG.iqr_multiplier = 1.5
C.TABAD_CONFIG.trust_decay = 5.0
C.TABAD_CONFIG.warmup_rounds = 3
C.TABAD_CONFIG.min_iqr = 0.5

from config import TABAD_CONFIG
from data.dataset_loader import load_dataset
from run_experiments import run_multi_seed

PROJ = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(PROJ, "results")
OUT = os.path.join(RESULTS, "paperA_grid_ln.json")

METHODS = ["FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
DATASETS_RUN = ["CICIoT_bal", "CICIoMT", "CICIoT"]
ARMS = [0, 6]
SEEDS = [42, 123, 456, 789, 1234]
ROUNDS = 15
NCLIENTS = 20
POISON = 0.3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_ln.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("paperA_ln")

device = "cuda" if torch.cuda.is_available() else "cpu"
log.info("device=" + device + "  normalization=LayerNorm (corrected protocol)")
log.info("TABAD weights = " + str(TABAD_CONFIG.feature_weights))

grid = {}
if os.path.exists(OUT):
    try:
        grid = json.load(open(OUT, encoding="utf-8"))
        log.info("[resume] loaded " + OUT)
    except Exception:
        grid = {}


def flush():
    tmp = OUT + ".tmp"
    json.dump(grid, open(tmp, "w", encoding="utf-8"), indent=2, default=float)
    os.replace(tmp, OUT)


t0 = time.time()
for ds in DATASETS_RUN:
    log.info("=" * 70)
    log.info("DATASET " + ds)
    try:
        info = load_dataset(ds, task="binary", test_size=0.2, val_size=0.1,
                            random_state=42)
    except Exception as e:
        log.error("load failed " + ds + ": " + str(e))
        continue

    import numpy as np
    grid.setdefault(ds, {})["_benign_share_test"] = float(
        np.mean(info["y_test"] == 0))
    flush()

    for n_mal in ARMS:
        arm = "m" + str(n_mal)
        grid[ds].setdefault(arm, {})
        cache = os.path.join(
            RESULTS, "paperA_lncache_" + ds + "_s" + str(len(SEEDS))
            + "_r" + str(ROUNDS) + "_m" + str(n_mal) + "_p" + str(POISON)
            + ".json")

        for m in METHODS:
            if m in grid[ds][arm]:
                log.info("[resume] skip " + ds + " " + arm + " " + m)
                continue
            log.info("--> " + ds + " | " + arm + " | " + m + " | LayerNorm")
            try:
                res = run_multi_seed(
                    method=m, dataset_info=info, device=device, seeds=SEEDS,
                    n_rounds=ROUNDS, n_clients=NCLIENTS, n_malicious=n_mal,
                    local_epochs=3, batch_size=256, learning_rate=1e-3,
                    attack_type="label_flip", poison_rate=POISON, iid=False,
                    logger=log, metrics_cache_path=cache)
                agg = {k: v for k, v in res["aggregated"].items()}
                if "mcc" not in agg:
                    log.error("no metrics for " + ds + " " + arm + " " + m)
                    continue
                grid[ds][arm][m] = agg
                flush()
                log.info("    MCC=" + format(agg["mcc"]["mean"], ".4f")
                         + " +- " + format(agg["mcc"]["std"], ".4f")
                         + "  ROC=" + format(agg["roc_auc"]["mean"], ".4f")
                         + "  Acc=" + format(agg["accuracy"]["mean"], ".4f")
                         + "  elapsed="
                         + format((time.time() - t0) / 60, ".1f") + "min")
            except Exception as e:
                log.error("FAILED " + ds + " " + arm + " " + m + ": " + str(e))
                import traceback
                log.debug(traceback.format_exc())

nn.BatchNorm1d = _REAL_BN
log.info("LN GRID DONE in " + format((time.time() - t0) / 60, ".1f") + " min")
