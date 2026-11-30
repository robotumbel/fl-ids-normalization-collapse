"""
Paper A -- G1b: does post-hoc BatchNorm recalibration also fix the benchmark
that LayerNorm does not fix?

G1 on CICIoT2023-bal found that recomputing the global model's BatchNorm
running statistics with a single forward pass over held-out data restores a
fully collapsed model (MCC 0.0000) to 0.7182, above the LayerNorm reference
(0.7126) and at the centralized ceiling (0.7192), with no retraining and no
change to any learned weight.

That raises a sharper question. Under LayerNorm the balanced benchmark is
repaired but CICIoT2023-std is not: FedAvg attains MCC 0.4582 +- 0.1610 at a
false-positive rate of 0.729 with no attacker, against ROC-AUC 0.9952. If the
residual failure there is also a statistics problem rather than a learning
problem, BatchNorm plus recalibration should beat LayerNorm on that benchmark.

Arms per cell, all evaluated on the SAME trained weights:
  bn_std          standard pipeline
  bn_recalib_val  buffers recomputed over the validation split
  bn_recalib_2k   same, first 2048 validation rows only
  bn_evalbatch    BN left in train mode at eval (test-batch statistics)
  ln_ref          LayerNorm, trained separately

Datasets and arms are given on the command line, e.g.
  python run_g1b_recalib.py CICIoT m0,m6
"""
import os
import sys
import json
import time
import copy
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import models.ids_model as M
import run_experiments as R
from data.dataset_loader import load_dataset
from evaluation.metrics import compute_all_metrics

_REAL_BN = nn.BatchNorm1d


class _LN(nn.LayerNorm):
    def __init__(self, dim, *a, **k):
        super().__init__(dim)


PROJ = os.path.dirname(os.path.abspath(__file__))
DATASETS = (sys.argv[1].split(",") if len(sys.argv) > 1
            else ["CICIoT", "CICIoMT"])
ARMS = [(a, 0 if a == "m0" else 6)
        for a in (sys.argv[2].split(",") if len(sys.argv) > 2
                  else ["m0", "m6"])]
OUT = os.path.join(PROJ, "results", "paperA_g1b_recalib.json")

SEEDS = [42, 123, 456, 789, 1234]
ROUNDS = 15
NCLIENTS = 20
POISON = 0.3
KEEP = ("mcc", "roc_auc", "accuracy", "fpr", "precision", "recall")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_g1b.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("g1b")
device = "cuda" if torch.cuda.is_available() else "cpu"
log.info("device=%s  datasets=%s  arms=%s" % (device, DATASETS, ARMS))

_CAP = {}
_ORIG_BUILD = R.build_server


def _cap_build(*a, **k):
    srv = _ORIG_BUILD(*a, **k)
    _CAP["server"] = srv
    return srv


R.build_server = _cap_build


def predict(model, X, y, bn_train_mode=False):
    model.eval()
    if bn_train_mode:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.train()
    loader = DataLoader(
        TensorDataset(torch.tensor(np.asarray(X), dtype=torch.float32),
                      torch.tensor(np.asarray(y), dtype=torch.long)),
        batch_size=1024, shuffle=False)
    lg, lb = [], []
    with torch.no_grad():
        for xb, yb in loader:
            lg.append(model(xb.to(device)).cpu())
            lb.append(yb)
    logits = torch.cat(lg)
    labels = torch.cat(lb).numpy()
    probs = torch.softmax(logits, dim=1).numpy()
    model.eval()
    met = compute_all_metrics(labels, logits.argmax(dim=1).numpy(), probs,
                              average="binary")
    return {k: float(met[k]) for k in KEEP if k in met}


def recalibrate(model, X, n=None):
    """Recompute BN running statistics by forward passes. No weight changes."""
    m2 = copy.deepcopy(model)
    bns = [m for m in m2.modules() if isinstance(m, nn.BatchNorm1d)]
    if not bns:
        return m2
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    m2.eval()
    for m in bns:
        m.train()
    Xs = np.asarray(X) if n is None else np.asarray(X)[:n]
    loader = DataLoader(torch.tensor(Xs, dtype=torch.float32),
                        batch_size=1024, shuffle=False)
    with torch.no_grad():
        for xb in loader:
            m2(xb.to(device))
    m2.eval()
    return m2


def buffer_report(model):
    return [{"layer": n,
             "mean_abs_running_mean": float(m.running_mean.abs().mean()),
             "mean_running_var": float(m.running_var.mean()),
             "num_batches_tracked": int(m.num_batches_tracked)}
            for n, m in model.named_modules() if isinstance(m, nn.BatchNorm1d)]


def train(info, seed, n_mal):
    R.run_single_experiment(
        method="FedAvg", dataset_info=info, seed=seed, device=device,
        n_rounds=ROUNDS, n_clients=NCLIENTS, n_malicious=n_mal, local_epochs=3,
        batch_size=256, learning_rate=1e-3, attack_type="label_flip",
        poison_rate=POISON, iid=False, logger=log)
    return _CAP["server"].global_model


res = {}
if os.path.exists(OUT):
    try:
        res = json.load(open(OUT, encoding="utf-8"))
    except Exception:
        res = {}


def flush():
    tmp = OUT + ".tmp"
    json.dump(res, open(tmp, "w", encoding="utf-8"), indent=2, default=float)
    os.replace(tmp, OUT)


t0 = time.time()
for ds in DATASETS:
    info = load_dataset(ds, task="binary", test_size=0.2, val_size=0.1,
                        random_state=42)
    Xva, Xte, yte = info["X_val"], info["X_test"], info["y_test"]
    res.setdefault(ds, {})["_benign_share_test"] = float(np.mean(yte == 0))
    for arm, n_mal in ARMS:
        res[ds].setdefault(arm, {})
        for seed in SEEDS:
            key = str(seed)
            if key in res[ds][arm]:
                log.info("[resume] skip %s %s seed=%d" % (ds, arm, seed))
                continue
            cell = {}

            nn.BatchNorm1d = _REAL_BN
            M.nn.BatchNorm1d = _REAL_BN
            model = train(info, seed, n_mal)
            cell["_buffers"] = buffer_report(model)
            cell["bn_std"] = predict(model, Xte, yte)
            cell["bn_recalib_val"] = predict(recalibrate(model, Xva), Xte, yte)
            cell["bn_recalib_2k"] = predict(recalibrate(model, Xva, n=2048),
                                            Xte, yte)
            cell["bn_evalbatch"] = predict(model, Xte, yte, bn_train_mode=True)

            nn.BatchNorm1d = _LN
            M.nn.BatchNorm1d = _LN
            cell["ln_ref"] = predict(train(info, seed, n_mal), Xte, yte)
            nn.BatchNorm1d = _REAL_BN
            M.nn.BatchNorm1d = _REAL_BN

            res[ds][arm][key] = cell
            flush()
            log.info("%s %s seed=%d  bn_std=%.4f recalib_val=%.4f "
                     "recalib_2k=%.4f evalbatch=%.4f ln=%.4f  [%.1fmin]"
                     % (ds, arm, seed, cell["bn_std"]["mcc"],
                        cell["bn_recalib_val"]["mcc"],
                        cell["bn_recalib_2k"]["mcc"],
                        cell["bn_evalbatch"]["mcc"], cell["ln_ref"]["mcc"],
                        (time.time() - t0) / 60))
            log.info("   FPR bn_std=%.4f recalib_val=%.4f ln=%.4f"
                     % (cell["bn_std"]["fpr"], cell["bn_recalib_val"]["fpr"],
                        cell["ln_ref"]["fpr"]))

log.info("G1B DONE in %.1f min" % ((time.time() - t0) / 60))
