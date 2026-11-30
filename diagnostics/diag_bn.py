"""
Paper A -- decisive diagnostic for the cause of the threshold collapse.

The Dirichlet sweep showed the collapse is present under IID partitioning, so
client heterogeneity is NOT the cause. The remaining prime suspect is the
averaging of BatchNorm running statistics across clients, a known FL pathology.

Arms (FedAvg, CICIoT_bal exactly 50/50, 0 malicious clients, 15 rounds,
5 seeds), under both IID and Dirichlet alpha=0.5:
    bn    -- BatchNorm1d, the configuration used throughout the literature
    nobn  -- no normalization at all
    ln    -- LayerNorm, the standard remedy (client-independent statistics)

If MCC recovers under 'nobn' or 'ln', BatchNorm averaging is the cause and
LayerNorm is a one-line fix we can recommend.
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
from data.dataset_loader import load_dataset
from run_experiments import run_multi_seed

# NOTE: config.ModelConfig.batch_norm is dead config -- models/ids_model.py
# hardcodes nn.BatchNorm1d. We therefore patch the symbol the model module
# resolves at construction time. The replacement must be a real class, because
# ids_model._init_weights does isinstance(m, nn.BatchNorm1d) and then writes
# m.weight / m.bias.
_REAL_BN = nn.BatchNorm1d


class _NoNorm(nn.Module):
    """Identity with BatchNorm's parameter surface, so weight init still works."""

    def __init__(self, dim=1, *a, **k):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(dim), requires_grad=False)

    def forward(self, x):
        return x


class _LN(nn.LayerNorm):
    """LayerNorm with BatchNorm1d's constructor signature."""

    def __init__(self, dim, *a, **k):
        super().__init__(dim)


def set_norm(kind):
    nn.BatchNorm1d = {"bn": _REAL_BN, "nobn": _NoNorm, "ln": _LN}[kind]


PROJ = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(PROJ, "results", "paperA_bn_diag.json")
SEEDS = [42, 123, 456, 789, 1234]
ROUNDS = 15

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_bn.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("bn")

device = "cuda" if torch.cuda.is_available() else "cpu"
info = load_dataset("CICIoT_bal", task="binary", test_size=0.2, val_size=0.1,
                    random_state=42)

res = {}
if os.path.exists(OUT):
    try:
        res = json.load(open(OUT, encoding="utf-8"))
    except Exception:
        res = {}
# drop any entry left empty by an earlier failed run
for k in [k for k, v in res.items() if "mcc" not in v]:
    log.info("[clean] dropping failed entry " + k)
    del res[k]

CONFIGS = [("iid_bn", True, "bn"), ("iid_nobn", True, "nobn"),
           ("iid_ln", True, "ln"),
           ("a05_bn", False, "bn"), ("a05_nobn", False, "nobn"),
           ("a05_ln", False, "ln")]

t0 = time.time()
for key, iid, kind in CONFIGS:
    if key in res:
        log.info("[resume] skip " + key)
        continue
    set_norm(kind)
    C.FL_CONFIG.alpha = 0.5
    log.info("--> " + key + "  iid=" + str(iid) + "  norm=" + kind)
    try:
        r = run_multi_seed(
            method="FedAvg", dataset_info=info, device=device, seeds=SEEDS,
            n_rounds=ROUNDS, n_clients=20, n_malicious=0, local_epochs=3,
            batch_size=256, learning_rate=1e-3, attack_type="label_flip",
            poison_rate=0.3, iid=iid, logger=log,
            metrics_cache_path=os.path.join(
                PROJ, "results", "paperA_bncache_" + key + ".json"))
        agg = {k: v for k, v in r["aggregated"].items()}
        if "mcc" not in agg:
            log.error("no metrics produced for " + key + "; not recording")
            continue
        res[key] = agg
        json.dump(res, open(OUT, "w", encoding="utf-8"), indent=2, default=float)
        log.info("    MCC=" + format(agg["mcc"]["mean"], ".4f") + " +- "
                 + format(agg["mcc"]["std"], ".4f")
                 + "  ROC=" + format(agg["roc_auc"]["mean"], ".4f")
                 + "  Acc=" + format(agg["accuracy"]["mean"], ".4f")
                 + "  elapsed=" + format((time.time() - t0) / 60, ".1f") + "min")
    except Exception as e:
        log.error("FAILED " + key + ": " + str(e))
        import traceback
        log.error(traceback.format_exc())

set_norm("bn")
log.info("BN DIAG DONE in " + format((time.time() - t0) / 60, ".1f") + " min")
for k, _, _ in CONFIGS:
    v = res.get(k)
    if not v:
        log.info("RESULT " + k.ljust(10) + " (missing)")
        continue
    log.info("RESULT " + k.ljust(10)
             + " MCC=" + format(v["mcc"]["mean"], ".4f")
             + " +-" + format(v["mcc"]["std"], ".4f")
             + " ROC=" + format(v["roc_auc"]["mean"], ".4f")
             + " Acc=" + format(v["accuracy"]["mean"], ".4f"))
