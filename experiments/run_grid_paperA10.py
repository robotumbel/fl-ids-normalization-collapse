"""
Paper A -- stage 2.

(A) Raise the headline comparisons from 5 to 10 seeds. This is PRE-REGISTERED
    in PROTOCOL.md Sec. 5 ("Seeds: fixed list, >= 5 for the grid, 10 for
    headline comparisons"), decided before any result was seen. It is needed
    because a two-sided Wilcoxon signed-rank test on 5 paired samples has a
    minimum attainable p-value of 2/2^5 = 0.0625: at n=5 no result can reach
    p < 0.05, whatever the effect size.

(B) Dirichlet sweep on FedAvg only, no attacker, to test whether the threshold
    collapse is specific to alpha=0.5 or general to non-IID averaging.

Seeds 42,123,456,789,1234 are reused from the stage-1 cache, so only the five
new seeds are actually trained.
"""
import os
import sys
import json
import time
import shutil
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import config as C

# TABAD locked to its PUBLISHED configuration (paper Table 7), as in stage 1
C.TABAD_CONFIG.feature_weights = [-2.0, 0.5, 2.0, -0.5, -0.5]
C.TABAD_CONFIG.iqr_multiplier = 1.5
C.TABAD_CONFIG.trust_decay = 5.0
C.TABAD_CONFIG.warmup_rounds = 3
C.TABAD_CONFIG.min_iqr = 0.5

from config import FL_CONFIG, TABAD_CONFIG
from data.dataset_loader import load_dataset
from run_experiments import run_multi_seed

PROJ = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(PROJ, "results")

METHODS = ["FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
HEADLINE_DS = ["CICIoT_bal", "CICIoMT"]
ARMS = [0, 6]
SEEDS5 = [42, 123, 456, 789, 1234]
SEEDS10 = SEEDS5 + [2024, 7, 99, 555, 888]
ROUNDS = 15
NCLIENTS = 20
POISON = 0.3
ALPHAS = [0.1, 5.0]          # 0.5 already measured in stage 1

OUT10 = os.path.join(RESULTS, "paperA_grid10.json")
OUTA = os.path.join(RESULTS, "paperA_alpha_sweep.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_grid10.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("paperA10")

device = "cuda" if torch.cuda.is_available() else "cpu"
log.info("device=" + device)
log.info("TABAD weights = " + str(TABAD_CONFIG.feature_weights))


def load_json(p):
    if os.path.exists(p):
        try:
            return json.load(open(p, encoding="utf-8"))
        except Exception:
            return {}
    return {}


def flush(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w", encoding="utf-8"), indent=2, default=float)
    os.replace(tmp, path)


def summarise(agg):
    out = {k: v for k, v in agg.items()}
    return out


t0 = time.time()

# ========================= (A) 10-seed headline ============================
grid10 = load_json(OUT10)
for ds in HEADLINE_DS:
    log.info("=" * 70)
    log.info("DATASET " + ds + " (10 seeds)")
    try:
        info = load_dataset(ds, task="binary", test_size=0.2, val_size=0.1,
                            random_state=42)
    except Exception as e:
        log.error("load failed " + ds + ": " + str(e))
        continue
    import numpy as np
    grid10.setdefault(ds, {})["_benign_share_test"] = float(
        np.mean(info["y_test"] == 0))
    flush(grid10, OUT10)

    for n_mal in ARMS:
        arm = "m" + str(n_mal)
        grid10[ds].setdefault(arm, {})
        c5 = os.path.join(RESULTS, "paperA_cache_" + ds + "_s5_r" + str(ROUNDS)
                          + "_m" + str(n_mal) + "_p" + str(POISON) + ".json")
        c10 = os.path.join(RESULTS, "paperA_cache_" + ds + "_s10_r" + str(ROUNDS)
                           + "_m" + str(n_mal) + "_p" + str(POISON) + ".json")
        if os.path.exists(c5) and not os.path.exists(c10):
            shutil.copyfile(c5, c10)
            log.info("[seeded] " + os.path.basename(c10) + " from stage-1 cache")

        for m in METHODS:
            if m in grid10[ds][arm]:
                log.info("[resume] skip " + ds + " " + arm + " " + m)
                continue
            log.info("--> " + ds + " | " + arm + " | " + m + " | 10 seeds")
            try:
                res = run_multi_seed(
                    method=m, dataset_info=info, device=device,
                    seeds=SEEDS10, n_rounds=ROUNDS, n_clients=NCLIENTS,
                    n_malicious=n_mal, local_epochs=3, batch_size=256,
                    learning_rate=1e-3, attack_type="label_flip",
                    poison_rate=POISON, iid=False, logger=log,
                    metrics_cache_path=c10)
                grid10[ds][arm][m] = summarise(res["aggregated"])
                flush(grid10, OUT10)
                mc = grid10[ds][arm][m].get("mcc", {})
                log.info("    MCC=" + format(mc.get("mean", float("nan")), ".4f")
                         + " +- " + format(mc.get("std", float("nan")), ".4f")
                         + "  n=" + str(len(mc.get("values", [])))
                         + "  elapsed=" + format((time.time() - t0) / 60, ".1f")
                         + "min")
            except Exception as e:
                log.error("FAILED " + ds + " " + arm + " " + m + ": " + str(e))
                import traceback
                log.debug(traceback.format_exc())

# ========================= (B) Dirichlet sweep =============================
log.info("=" * 70)
log.info("DIRICHLET SWEEP (FedAvg, no attacker, CICIoT_bal)")
sweep = load_json(OUTA)
try:
    info = load_dataset("CICIoT_bal", task="binary", test_size=0.2,
                        val_size=0.1, random_state=42)
except Exception as e:
    log.error("load failed: " + str(e))
    info = None

if info is not None:
    orig_alpha = FL_CONFIG.alpha
    for a in ALPHAS:
        key = "alpha_" + str(a)
        if key in sweep:
            log.info("[resume] skip " + key)
            continue
        FL_CONFIG.alpha = a
        log.info("--> FedAvg | CICIoT_bal | m0 | alpha=" + str(a))
        try:
            res = run_multi_seed(
                method="FedAvg", dataset_info=info, device=device,
                seeds=SEEDS5, n_rounds=ROUNDS, n_clients=NCLIENTS,
                n_malicious=0, local_epochs=3, batch_size=256,
                learning_rate=1e-3, attack_type="label_flip",
                poison_rate=POISON, iid=False, logger=log,
                metrics_cache_path=os.path.join(
                    RESULTS, "paperA_cache_alpha" + str(a) + "_CICIoT_bal.json"))
            sweep[key] = summarise(res["aggregated"])
            flush(sweep, OUTA)
        except Exception as e:
            log.error("FAILED alpha=" + str(a) + ": " + str(e))
    # IID reference
    if "iid" not in sweep:
        log.info("--> FedAvg | CICIoT_bal | m0 | IID")
        try:
            res = run_multi_seed(
                method="FedAvg", dataset_info=info, device=device,
                seeds=SEEDS5, n_rounds=ROUNDS, n_clients=NCLIENTS,
                n_malicious=0, local_epochs=3, batch_size=256,
                learning_rate=1e-3, attack_type="label_flip",
                poison_rate=POISON, iid=True, logger=log,
                metrics_cache_path=os.path.join(
                    RESULTS, "paperA_cache_iid_CICIoT_bal.json"))
            sweep["iid"] = summarise(res["aggregated"])
            flush(sweep, OUTA)
        except Exception as e:
            log.error("FAILED iid: " + str(e))
    FL_CONFIG.alpha = orig_alpha

log.info("STAGE2 DONE in " + format((time.time() - t0) / 60, ".1f") + " min")
