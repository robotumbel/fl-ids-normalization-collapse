"""
Paper A -- G4: raise CICIoT2023-bal to ten seeds so the "defenses are harmful
on a clean balanced task" claim rests on pairwise tests, not on an omnibus
Friedman.

At five seeds the per-defense gaps against FedAvg were -0.0253, -0.0212,
-0.2326, -0.3004 and -0.0163, each at the attainable Wilcoxon floor of 0.0625
with all five seeds agreeing in sign. The Friedman test was significant
(chi2 = 16.54, p = 0.0055), but Friedman tests whether the six rules DIFFER,
not whether the defenses are WORSE than federated averaging. Ten seeds make the
pairwise test able to reach p < 0.05, which is what the claim needs.

Both arms are run so that attack-specific benefit on this benchmark also moves
to n = 10; ASB is paired and needs the same seeds in both arms.

Corrected protocol throughout (LayerNorm). Five-seed caches from the main LN
grid are copied forward, so only the five new seeds are computed.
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

PROJ = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(PROJ, "results")
OUT = os.path.join(RESULTS, "paperA_g4_bal10.json")

METHODS = ["FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
DS = "CICIoT_bal"
SEEDS = [42, 123, 456, 789, 1234, 2024, 7, 99, 555, 888]
ROUNDS = 15
NCLIENTS = 20
POISON = 0.3

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_g4.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("g4")
device = "cuda" if torch.cuda.is_available() else "cpu"
log.info("device=%s  norm=LayerNorm  10-seed escalation on %s" % (device, DS))
log.info("TABAD weights = %s" % str(TABAD_CONFIG.feature_weights))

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


def seed_cache(src, dst):
    if os.path.exists(dst) or not os.path.exists(src):
        return
    try:
        shutil.copyfile(src, dst)
        log.info("[cache] seeded %s from %s"
                 % (os.path.basename(dst), os.path.basename(src)))
    except Exception as e:
        log.error("[cache] could not seed %s: %s" % (dst, e))


info = load_dataset(DS, task="binary", test_size=0.2, val_size=0.1,
                    random_state=42)
grid.setdefault(DS, {})
flush()

t0 = time.time()
for arm, n_mal in (("m0", 0), ("m6", 6)):
    grid[DS].setdefault(arm, {})
    cache = os.path.join(RESULTS, "paperA_g4cache_%s_%s.json" % (DS, arm))
    src5 = os.path.join(RESULTS, "paperA_lncache_%s_s5_r%d_m%d_p%s.json"
                        % (DS, ROUNDS, n_mal, POISON))
    seed_cache(src5, cache)
    log.info("=" * 70)
    log.info("ARM %s  n_malicious=%d" % (arm, n_mal))

    for m in METHODS:
        if m in grid[DS][arm]:
            log.info("[resume] skip %s %s" % (arm, m))
            continue
        log.info("--> %s | %s | %s | %d seeds" % (DS, arm, m, len(SEEDS)))
        try:
            res = run_multi_seed(
                method=m, dataset_info=info, device=device, seeds=SEEDS,
                n_rounds=ROUNDS, n_clients=NCLIENTS, n_malicious=n_mal,
                local_epochs=3, batch_size=256, learning_rate=1e-3,
                attack_type="label_flip", poison_rate=POISON, iid=False,
                logger=log, metrics_cache_path=cache)
            agg = res["aggregated"]
            if "mcc" not in agg:
                log.error("no metrics for %s %s" % (arm, m))
                continue
            grid[DS][arm][m] = agg
            flush()
            log.info("    MCC=%.4f +- %.4f  n=%d  ROC=%.4f  FPR=%.4f  [%.1fmin]"
                     % (agg["mcc"]["mean"], agg["mcc"]["std"],
                        len(agg["mcc"]["values"]), agg["roc_auc"]["mean"],
                        agg["fpr"]["mean"], (time.time() - t0) / 60))
        except Exception as e:
            log.error("FAILED %s %s: %s" % (arm, m, e))
            import traceback
            log.debug(traceback.format_exc())

nn.BatchNorm1d = _REAL_BN
log.info("G4 DONE in %.1f min" % ((time.time() - t0) / 60))
