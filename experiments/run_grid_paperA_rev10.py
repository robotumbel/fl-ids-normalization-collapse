"""
Paper A -- stage 5: 10-seed escalation for the ONE cell where a defense
benefit might survive.

Stage 4 found that under the reverse-direction flip (benign -> attack), which
is the direction that actually damages the model, all five defenses turn
POSITIVE on attack-specific benefit on CICIoT2023-std (+0.076 to +0.122).
None reaches p < 0.05, and at n = 5 none can: the two-sided Wilcoxon floor is
2/2^5 = 0.0625. The pre-registered protocol specifies 10 seeds for headline
comparisons, and this cell has become one.

Two arms are needed, both at the same 10 seeds, because ASB is paired:
  m0  (no attacker)      -- LayerNorm, flip direction irrelevant
  m6  (reverse flip)     -- LayerNorm, benign -> attack

The 5-seed caches from stages 3 and 4 are copied in, so only the five new
seeds are computed. Everything else is identical to stage 3.
"""
import os
import sys
import json
import time
import shutil
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import config as C

# ---- corrected protocol: LayerNorm in place of BatchNorm ------------------
_REAL_BN = nn.BatchNorm1d


class _LN(nn.LayerNorm):
    def __init__(self, dim, *a, **k):
        super().__init__(dim)


nn.BatchNorm1d = _LN

C.TABAD_CONFIG.feature_weights = [-2.0, 0.5, 2.0, -0.5, -0.5]
C.TABAD_CONFIG.iqr_multiplier = 1.5
C.TABAD_CONFIG.trust_decay = 5.0
C.TABAD_CONFIG.warmup_rounds = 3
C.TABAD_CONFIG.min_iqr = 0.5

from config import TABAD_CONFIG
from data.dataset_loader import load_dataset
from run_experiments import run_multi_seed
import federated.client as fedclient

_ORIG_APPLY = fedclient.apply_attack
_FLIP = {"n": 0, "tot": 0}


def _reverse_apply(X, y, attack_type, poison_rate=0.3, random_state=42, **kw):
    kw["flip_from"] = 0
    kw["flip_to"] = 1
    Xp, yp, mask = _ORIG_APPLY(X, y, attack_type=attack_type,
                               poison_rate=poison_rate,
                               random_state=random_state, **kw)
    _FLIP["n"] += int(mask.sum())
    _FLIP["tot"] += int(len(y))
    return Xp, yp, mask


PROJ = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(PROJ, "results")
OUT = os.path.join(RESULTS, "paperA_grid_rev10.json")

METHODS = ["FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
DS = "CICIoT"
SEEDS5 = [42, 123, 456, 789, 1234]
SEEDS = SEEDS5 + [2024, 7, 99, 555, 888]
ROUNDS = 15
NCLIENTS = 20
POISON = 0.3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_rev10.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("paperA_rev10")

device = "cuda" if torch.cuda.is_available() else "cpu"
log.info("device=" + device + "  norm=LayerNorm  10-seed escalation on " + DS)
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


def seed_cache(src, dst):
    """Copy a 5-seed cache forward so only the new seeds are computed."""
    if os.path.exists(dst) or not os.path.exists(src):
        return
    try:
        shutil.copyfile(src, dst)
        log.info("[cache] seeded " + os.path.basename(dst)
                 + " from " + os.path.basename(src))
    except Exception as e:
        log.error("[cache] could not seed " + dst + ": " + str(e))


info = load_dataset(DS, task="binary", test_size=0.2, val_size=0.1,
                    random_state=42)
import numpy as np
grid.setdefault(DS, {})["_benign_share_test"] = float(np.mean(info["y_test"] == 0))
flush()

# arm spec: (arm key, n_malicious, reverse flip?, 5-seed cache basename)
ARMSPEC = [
    ("m0", 0, False,
     "paperA_lncache_" + DS + "_s5_r" + str(ROUNDS) + "_m0_p" + str(POISON) + ".json"),
    ("m6rev", 6, True,
     "paperA_revcache_" + DS + "_s5_r" + str(ROUNDS) + "_m6_p" + str(POISON) + ".json"),
]

t0 = time.time()
for arm, n_mal, reverse, src5 in ARMSPEC:
    grid[DS].setdefault(arm, {})
    cache = os.path.join(RESULTS, "paperA_rev10cache_" + DS + "_" + arm + ".json")
    seed_cache(os.path.join(RESULTS, src5), cache)

    fedclient.apply_attack = _reverse_apply if reverse else _ORIG_APPLY
    log.info("=" * 70)
    log.info("ARM " + arm + "  n_malicious=" + str(n_mal)
             + "  flip=" + ("benign->attack" if reverse else "n/a"))

    for m in METHODS:
        if m in grid[DS][arm]:
            log.info("[resume] skip " + arm + " " + m)
            continue
        log.info("--> " + DS + " | " + arm + " | " + m + " | 10 seeds")
        before = dict(_FLIP)
        try:
            res = run_multi_seed(
                method=m, dataset_info=info, device=device, seeds=SEEDS,
                n_rounds=ROUNDS, n_clients=NCLIENTS, n_malicious=n_mal,
                local_epochs=3, batch_size=256, learning_rate=1e-3,
                attack_type="label_flip", poison_rate=POISON, iid=False,
                logger=log, metrics_cache_path=cache)
            agg = {k: v for k, v in res["aggregated"].items()}
            if "mcc" not in agg:
                log.error("no metrics for " + arm + " " + m)
                continue
            grid[DS][arm][m] = agg
            nt = _FLIP["tot"] - before["tot"]
            if nt:
                grid[DS][arm][m]["_realized_flip_share"] = \
                    (_FLIP["n"] - before["n"]) / nt
            flush()
            log.info("    MCC=" + format(agg["mcc"]["mean"], ".4f")
                     + " +- " + format(agg["mcc"]["std"], ".4f")
                     + "  n=" + str(len(agg["mcc"]["values"]))
                     + "  ROC=" + format(agg["roc_auc"]["mean"], ".4f")
                     + "  FPR=" + format(agg["fpr"]["mean"], ".4f")
                     + "  elapsed="
                     + format((time.time() - t0) / 60, ".1f") + "min")
        except Exception as e:
            log.error("FAILED " + arm + " " + m + ": " + str(e))
            import traceback
            log.debug(traceback.format_exc())

fedclient.apply_attack = _ORIG_APPLY
nn.BatchNorm1d = _REAL_BN
log.info("REV10 GRID DONE in " + format((time.time() - t0) / 60, ".1f") + " min")
