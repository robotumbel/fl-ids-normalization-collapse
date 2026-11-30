"""
Paper A -- G2: turn the prevalence claim into a within-dataset dose-response.

The paper currently shows the attack's effect on FedAvg is monotone in benign
prevalence using three points: -0.0055 at 50.00% (CICIoT2023-bal), +0.0062 at
5.94% (CICIoMT2024) and +0.1684 at 2.34% (CICIoT2023-std). Those are three
DIFFERENT datasets with different feature spaces, label sets and capture
conditions, so prevalence is not the only thing that varies. A reviewer can
reasonably refuse the monotonicity reading.

This sweep varies prevalence and nothing else. Source is CICIoT2023-bal
(88,382 per class). For each target benign share we keep every attack row and
subsample the benign rows in train, validation and test to hit the target. The
feature space, the scaler, the attack-class data, the model, the partitioner
and the seeds are identical across levels; only the number of benign rows
changes.

The dependent variable is the PAIRED attack effect, Delta MCC = MCC(m6) -
MCC(m0), measured at the same prevalence with the same seeds. Absolute MCC is
not comparable across different test priors, but the paired difference is.

PRE-REGISTERED PREDICTION (written before the run, see PROTOCOL.md 18.1):
  1. Delta MCC increases monotonically as benign share falls.
  2. Delta MCC is approximately zero at 50% and positive at the lowest share.
  3. FedAvg's FPR falls under attack by more as benign share falls.
  4. Realized flip share rises as benign share falls, since the spec flips a
     fraction of the attack class and that class grows.
Falsification: a non-monotone or flat Delta profile would refute the
rebalancing mechanism as the explanation of the three-benchmark pattern.
"""
import os
import sys
import json
import time
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import config as C

_REAL_BN = nn.BatchNorm1d


class _LN(nn.LayerNorm):
    def __init__(self, dim, *a, **k):
        super().__init__(dim)


nn.BatchNorm1d = _LN

from data.dataset_loader import load_dataset
from run_experiments import run_multi_seed
import federated.client as fedclient

PROJ = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(PROJ, "results")
OUT = os.path.join(RESULTS, "paperA_g2_prevalence.json")

SEEDS = [42, 123, 456, 789, 1234]
SHARES = [0.50, 0.25, 0.10, 0.05, 0.0234]
ROUNDS = 15
NCLIENTS = 20
POISON = 0.3

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_g2.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("g2")
device = "cuda" if torch.cuda.is_available() else "cpu"
log.info("device=%s  norm=LayerNorm  prevalence sweep %s" % (device, SHARES))

_ORIG_APPLY = fedclient.apply_attack
_FLIP = {"n": 0, "tot": 0}


def _counting_apply(X, y, attack_type, poison_rate=0.3, random_state=42, **kw):
    Xp, yp, mask = _ORIG_APPLY(X, y, attack_type=attack_type,
                               poison_rate=poison_rate,
                               random_state=random_state, **kw)
    _FLIP["n"] += int(mask.sum())
    _FLIP["tot"] += int(len(y))
    return Xp, yp, mask


fedclient.apply_attack = _counting_apply

base = load_dataset("CICIoT_bal", task="binary", test_size=0.2, val_size=0.1,
                    random_state=42)


def thin_benign(X, y, share, rng):
    """Keep every attack row; subsample benign rows to hit `share` benign."""
    ib = np.flatnonzero(y == 0)
    ia = np.flatnonzero(y == 1)
    n_a = len(ia)
    # share = n_b / (n_b + n_a)  ->  n_b = share * n_a / (1 - share)
    n_b = int(round(share * n_a / (1.0 - share)))
    n_b = min(n_b, len(ib))
    keep = np.concatenate([rng.choice(ib, size=n_b, replace=False), ia])
    rng.shuffle(keep)
    return X[keep], y[keep]


def make_info(share):
    rng = np.random.default_rng(12345)       # fixed: same thinning every seed
    info = dict(base)
    for sp in ("train", "val", "test"):
        X, y = thin_benign(base["X_" + sp], base["y_" + sp], share, rng)
        info["X_" + sp], info["y_" + sp] = X, y
    return info


grid = {}
if os.path.exists(OUT):
    try:
        grid = json.load(open(OUT, encoding="utf-8"))
        log.info("[resume] loaded %s" % OUT)
    except Exception:
        grid = {}


def flush():
    tmp = OUT + ".tmp"
    json.dump(grid, open(tmp, "w", encoding="utf-8"), indent=2, default=float)
    os.replace(tmp, OUT)


t0 = time.time()
for share in SHARES:
    sk = "b%.4f" % share
    info = make_info(share)
    realized = float(np.mean(info["y_test"] == 0))
    grid.setdefault(sk, {})
    grid[sk]["_target_benign_share"] = share
    grid[sk]["_realized_benign_share_test"] = realized
    grid[sk]["_n_train"] = int(len(info["y_train"]))
    flush()
    log.info("=" * 70)
    log.info("benign share target=%.4f realized(test)=%.4f  n_train=%d"
             % (share, realized, len(info["y_train"])))

    for arm, n_mal in (("m0", 0), ("m6", 6)):
        if arm in grid[sk]:
            log.info("[resume] skip %s %s" % (sk, arm))
            continue
        cache = os.path.join(RESULTS, "paperA_g2cache_%s_%s.json" % (sk, arm))
        before = dict(_FLIP)
        log.info("--> %s | %s | FedAvg | %d seeds" % (sk, arm, len(SEEDS)))
        try:
            res = run_multi_seed(
                method="FedAvg", dataset_info=info, device=device, seeds=SEEDS,
                n_rounds=ROUNDS, n_clients=NCLIENTS, n_malicious=n_mal,
                local_epochs=3, batch_size=256, learning_rate=1e-3,
                attack_type="label_flip", poison_rate=POISON, iid=False,
                logger=log, metrics_cache_path=cache)
            agg = res["aggregated"]
            if "mcc" not in agg:
                log.error("no metrics for %s %s" % (sk, arm))
                continue
            nt = _FLIP["tot"] - before["tot"]
            if nt:
                agg["_realized_flip_share"] = (_FLIP["n"] - before["n"]) / nt
            grid[sk][arm] = agg
            flush()
            log.info("    MCC=%.4f +- %.4f  ROC=%.4f  FPR=%.4f  flip=%.4f  "
                     "[%.1fmin]"
                     % (agg["mcc"]["mean"], agg["mcc"]["std"],
                        agg["roc_auc"]["mean"], agg["fpr"]["mean"],
                        agg.get("_realized_flip_share", float("nan")),
                        (time.time() - t0) / 60))
        except Exception as e:
            log.error("FAILED %s %s: %s" % (sk, arm, e))
            import traceback
            log.debug(traceback.format_exc())

    if "m0" in grid[sk] and "m6" in grid[sk]:
        a = np.array(grid[sk]["m0"]["mcc"]["values"], dtype=float)
        b = np.array(grid[sk]["m6"]["mcc"]["values"], dtype=float)
        log.info("    DELTA MCC = %+.4f  (up in %d/%d seeds)"
                 % (float((b - a).mean()), int((b > a).sum()), len(a)))

fedclient.apply_attack = _ORIG_APPLY
nn.BatchNorm1d = _REAL_BN
log.info("G2 DONE in %.1f min" % ((time.time() - t0) / 60))
