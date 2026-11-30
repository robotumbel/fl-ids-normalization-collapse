"""
Paper A -- stage 4: REVERSE-DIRECTION label flip (benign -> attack).

Stage 3 found that the canonical attack (attack -> benign) causes no harm and,
on the most attack-dominant benchmark, HELPS (FedAvg MCC 0.4582 -> 0.6266).
Proposed mechanism: flipping attack -> benign injects pseudo-benign labels and
moves the training prior toward balance, so "attack severity" is confounded
with class rebalancing.

That mechanism makes a falsifiable prediction. Reversing the flip direction
(benign -> attack) moves the prior the OTHER way:
  - on CICIoT (2.34% benign) it destroys a scarce class -> should HURT clearly;
  - on CICIoT_bal (50/50) both directions carry equal intensity -> the effect
    should be roughly symmetric with the forward flip's small negative effect.

Only the attacked arm is run: with 0 malicious clients nothing is flipped, so
the m0 cells of results/paperA_grid_ln.json are the correct shared baseline
and are reused for ASB. Protocol is otherwise identical to stage 3 (LayerNorm,
same data, partitions, seeds, rounds, TABAD paper Table 7 configuration).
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

# ---- corrected protocol: LayerNorm in place of BatchNorm (as stage 3) ------
_REAL_BN = nn.BatchNorm1d


class _LN(nn.LayerNorm):
    """LayerNorm exposing BatchNorm1d's constructor signature."""

    def __init__(self, dim, *a, **k):
        super().__init__(dim)


nn.BatchNorm1d = _LN

# TABAD locked to its PUBLISHED configuration (paper Table 7)
C.TABAD_CONFIG.feature_weights = [-2.0, 0.5, 2.0, -0.5, -0.5]
C.TABAD_CONFIG.iqr_multiplier = 1.5
C.TABAD_CONFIG.trust_decay = 5.0
C.TABAD_CONFIG.warmup_rounds = 3
C.TABAD_CONFIG.min_iqr = 0.5

from config import TABAD_CONFIG
from data.dataset_loader import load_dataset
from run_experiments import run_multi_seed
import federated.client as fedclient

# ---- reverse the flip direction -------------------------------------------
# run_multi_seed does not forward attack kwargs, so patch at the call site in
# federated.client instead of changing the shared runner (keeps the stage-1..3
# grids byte-reproducible). flip_from=0 (benign) -> flip_to=1 (attack).
_ORIG_APPLY = fedclient.apply_attack
_FLIP_STATS = {"n_flipped": 0, "n_total": 0, "calls": 0}


def _reverse_apply(X, y, attack_type, poison_rate=0.3, random_state=42, **kw):
    kw["flip_from"] = 0
    kw["flip_to"] = 1
    Xp, yp, mask = _ORIG_APPLY(X, y, attack_type=attack_type,
                               poison_rate=poison_rate,
                               random_state=random_state, **kw)
    _FLIP_STATS["n_flipped"] += int(mask.sum())
    _FLIP_STATS["n_total"] += int(len(y))
    _FLIP_STATS["calls"] += 1
    return Xp, yp, mask


fedclient.apply_attack = _reverse_apply
# ---------------------------------------------------------------------------

PROJ = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(PROJ, "results")
OUT = os.path.join(RESULTS, "paperA_grid_rev.json")

METHODS = ["FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
DATASETS_RUN = ["CICIoT_bal", "CICIoT"]
ARMS = [6]                      # m0 is flip-direction-independent: reuse stage 3
SEEDS = [42, 123, 456, 789, 1234]
ROUNDS = 15
NCLIENTS = 20
POISON = 0.3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_rev.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("paperA_rev")

device = "cuda" if torch.cuda.is_available() else "cpu"
log.info("device=" + device + "  norm=LayerNorm  flip=benign->attack (REVERSED)")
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
            RESULTS, "paperA_revcache_" + ds + "_s" + str(len(SEEDS))
            + "_r" + str(ROUNDS) + "_m" + str(n_mal) + "_p" + str(POISON)
            + ".json")

        for m in METHODS:
            if m in grid[ds][arm]:
                log.info("[resume] skip " + ds + " " + arm + " " + m)
                continue
            log.info("--> " + ds + " | " + arm + " | " + m + " | REVERSED flip")
            before = dict(_FLIP_STATS)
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
                nf = _FLIP_STATS["n_flipped"] - before["n_flipped"]
                nt = _FLIP_STATS["n_total"] - before["n_total"]
                if nt:
                    grid[ds][arm][m]["_realized_flip_share"] = nf / nt
                flush()
                log.info("    MCC=" + format(agg["mcc"]["mean"], ".4f")
                         + " +- " + format(agg["mcc"]["std"], ".4f")
                         + "  ROC=" + format(agg["roc_auc"]["mean"], ".4f")
                         + "  Acc=" + format(agg["accuracy"]["mean"], ".4f")
                         + "  flipped=" + format(nf / nt if nt else 0, ".4f")
                         + "  elapsed="
                         + format((time.time() - t0) / 60, ".1f") + "min")
            except Exception as e:
                log.error("FAILED " + ds + " " + arm + " " + m + ": " + str(e))
                import traceback
                log.debug(traceback.format_exc())

fedclient.apply_attack = _ORIG_APPLY
nn.BatchNorm1d = _REAL_BN
log.info("REV GRID DONE in " + format((time.time() - t0) / 60, ".1f") + " min")
