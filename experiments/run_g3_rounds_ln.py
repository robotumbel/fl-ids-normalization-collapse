"""
Paper A -- G3: does the corrected protocol's null on attack damage survive a
longer horizon?

The corrected grid ran 15 rounds. The obvious objection is that a poisoning
attack needs more rounds to accumulate, so a 15-round null is uninformative.
This sweep repeats the attack-effect measurement under LayerNorm at 15, 30 and
50 rounds on the benchmark where the forward attack had the largest effect
(CICIoT2023-std) and on the balanced benchmark, FedAvg only, both arms.

If the attack effect is still non-negative at 50 rounds, the null stands on a
horizon longer than the one the literature uses.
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

_REAL_BN = nn.BatchNorm1d


class _LN(nn.LayerNorm):
    def __init__(self, dim, *a, **k):
        super().__init__(dim)


nn.BatchNorm1d = _LN

from data.dataset_loader import load_dataset
from run_experiments import run_multi_seed

PROJ = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(PROJ, "results")
OUT = os.path.join(RESULTS, "paperA_g3_rounds_ln.json")

SEEDS = [42, 123, 456, 789, 1234]
ROUND_GRID = [30, 50]            # 15 already measured in the main LN grid
DATASETS = ["CICIoT", "CICIoT_bal"]
NCLIENTS = 20
POISON = 0.3

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_g3.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("g3")
device = "cuda" if torch.cuda.is_available() else "cpu"
log.info("device=%s  norm=LayerNorm  round sweep %s" % (device, ROUND_GRID))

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
for ds in DATASETS:
    info = load_dataset(ds, task="binary", test_size=0.2, val_size=0.1,
                        random_state=42)
    grid.setdefault(ds, {})
    for nr in ROUND_GRID:
        rk = "r%d" % nr
        grid[ds].setdefault(rk, {})
        for arm, n_mal in (("m0", 0), ("m6", 6)):
            if arm in grid[ds][rk]:
                log.info("[resume] skip %s %s %s" % (ds, rk, arm))
                continue
            cache = os.path.join(
                RESULTS, "paperA_g3cache_%s_%s_%s.json" % (ds, rk, arm))
            log.info("--> %s | %d rounds | %s | FedAvg | %d seeds"
                     % (ds, nr, arm, len(SEEDS)))
            try:
                res = run_multi_seed(
                    method="FedAvg", dataset_info=info, device=device,
                    seeds=SEEDS, n_rounds=nr, n_clients=NCLIENTS,
                    n_malicious=n_mal, local_epochs=3, batch_size=256,
                    learning_rate=1e-3, attack_type="label_flip",
                    poison_rate=POISON, iid=False, logger=log,
                    metrics_cache_path=cache)
                agg = res["aggregated"]
                if "mcc" not in agg:
                    log.error("no metrics for %s %s %s" % (ds, rk, arm))
                    continue
                grid[ds][rk][arm] = agg
                flush()
                log.info("    MCC=%.4f +- %.4f  ROC=%.4f  FPR=%.4f  [%.1fmin]"
                         % (agg["mcc"]["mean"], agg["mcc"]["std"],
                            agg["roc_auc"]["mean"], agg["fpr"]["mean"],
                            (time.time() - t0) / 60))
            except Exception as e:
                log.error("FAILED %s %s %s: %s" % (ds, rk, arm, e))
                import traceback
                log.debug(traceback.format_exc())

nn.BatchNorm1d = _REAL_BN
log.info("G3 DONE in %.1f min" % ((time.time() - t0) / 60))
