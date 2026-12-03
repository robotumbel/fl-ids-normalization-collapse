# -*- coding: utf-8 -*-
"""
Paper A -- G6: the missing identification control.

Two council reviewers independently raised the same objection, and it is
correct. The paper reports that the broken-BatchNorm model "ranks at ROC-AUC
0.99 and decides at chance", which is a THRESHOLD failure, and then repairs it
by supplying the missing BatchNorm statistics. But every arm labelled
"recalibration" in tab_recalib/tab_recalib2 supplies statistics; the three
routes that "agree within 0.0084 MCC" are three flavours of ONE intervention.
Nothing in the paper leaves the buffers broken and simply MOVES THE DECISION
THRESHOLD.

If one scalar recovers a comparable share of the gap, then BatchNorm is
sufficient but not necessary for the collapse, and the headline causal claim is
unidentified as written.

Arms, all on the SAME trained weights per seed:
  bn_std          argmax (threshold 0.5)                 -- the reported collapse
  bn_thresh_2k    buffers LEFT BROKEN, threshold chosen
                  on the same 2048 held-out rows          -- THE MISSING CONTROL
  bn_recalib_2k   buffers re-estimated on those 2048 rows -- the paper's remedy
  bn_both_2k      re-estimated AND threshold tuned        -- do they compose?
  ln_std          LayerNorm, argmax
  ln_thresh_2k    LayerNorm + threshold tuned on the same rows

ln_thresh_2k is a control the reviewers did not ask for but that the inference
needs: if tuning the threshold also lifts a HEALTHY model a lot, then threshold
tuning is just good practice under class skew and tells us nothing specific
about BatchNorm. Only the CONTRAST between what tuning buys on a broken model
and on a healthy one identifies the mechanism.

Threshold rule is fixed in advance: Youden's J (max TPR-FPR) on the held-out
rows, never on test. Prior-matched threshold is recorded alongside but is not
the primary rule.
"""
import copy
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import models.ids_model as M
import run_experiments as R
from data.dataset_loader import load_dataset
from evaluation.metrics import compute_all_metrics

PROJ = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(PROJ, "results", "paperA_g6_threshold.json")

SEEDS = [42, 123, 456, 789, 1234]
DATASETS = ["CICIoT_bal", "CICIoT"]
ROUNDS, NCLIENTS, NCAL = 15, 20, 2048

KEEP = ["mcc", "accuracy", "f1_score", "precision", "recall", "fpr",
        "roc_auc", "balanced_accuracy"]

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_g6.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("g6")
device = "cuda" if torch.cuda.is_available() else "cpu"

_REAL_BN = nn.BatchNorm1d


class _LN(nn.LayerNorm):
    def __init__(self, dim, *a, **k):
        super().__init__(dim)


_CAP = {}
_ORIG_BUILD = R.build_server


def _cap_build(*a, **k):
    srv = _ORIG_BUILD(*a, **k)
    _CAP["server"] = srv
    return srv


R.build_server = _cap_build


def probs_of(model, X, y, bn_train_mode=False):
    """Positive-class probabilities for X under the given model."""
    model.eval()
    if bn_train_mode:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.train()
    ds = TensorDataset(torch.tensor(np.asarray(X), dtype=torch.float32),
                       torch.tensor(np.asarray(y), dtype=torch.long))
    lg, lb = [], []
    with torch.no_grad():
        for xb, yb in DataLoader(ds, batch_size=1024, shuffle=False):
            lg.append(model(xb.to(device)).cpu())
            lb.append(yb)
    model.eval()
    logits = torch.cat(lg)
    return (torch.softmax(logits, dim=1).numpy(),
            torch.cat(lb).numpy())


def metrics_at(probs, labels, thr):
    pred = (probs[:, 1] >= thr).astype(int)
    met = compute_all_metrics(labels, pred, probs, average="binary")
    return {k: float(met[k]) for k in KEEP if k in met}


def youden_threshold(probs, labels):
    """Max TPR - FPR on the calibration rows. Chosen before seeing test."""
    p = probs[:, 1]
    order = np.argsort(-p)
    ps, ys = p[order], labels[order]
    P = max(int((ys == 1).sum()), 1)
    N = max(int((ys == 0).sum()), 1)
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    j = tp / P - fp / N
    i = int(np.argmax(j))
    return float(ps[i]), float(j[i])


def recalibrate(model, X, n=None):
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
    with torch.no_grad():
        for xb in DataLoader(torch.tensor(Xs, dtype=torch.float32),
                             batch_size=1024, shuffle=False):
            m2(xb.to(device))
    m2.eval()
    return m2


def train(info, seed):
    R.run_single_experiment(
        method="FedAvg", dataset_info=info, seed=seed, device=device,
        n_rounds=ROUNDS, n_clients=NCLIENTS, n_malicious=0, local_epochs=3,
        batch_size=256, learning_rate=1e-3, attack_type="label_flip",
        poison_rate=0.3, iid=False, logger=log)
    return _CAP["server"].global_model


res = {}
if os.path.exists(OUT):
    try:
        res = json.load(open(OUT, encoding="utf-8"))
        log.info("[resume] loaded %s" % OUT)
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
    Xva, yva = info["X_val"][:NCAL], info["y_val"][:NCAL]
    Xte, yte = info["X_test"], info["y_test"]
    res.setdefault(ds, {})
    res[ds]["_benign_share_test"] = float(np.mean(yte == 0))
    res[ds]["_n_calibration_rows"] = int(len(yva))
    flush()
    log.info("=" * 70)
    log.info("%s  benign share(test)=%.4f  calibration rows=%d"
             % (ds, res[ds]["_benign_share_test"], len(yva)))

    for seed in SEEDS:
        key = str(seed)
        if key in res[ds]:
            log.info("[resume] skip %s seed %s" % (ds, key))
            continue
        cell = {}

        # ---- BatchNorm, as the pipeline runs it -------------------------
        nn.BatchNorm1d = _REAL_BN
        M.nn.BatchNorm1d = _REAL_BN
        bn = train(info, seed)

        pte, lte = probs_of(bn, Xte, yte)
        cell["bn_std"] = metrics_at(pte, lte, 0.5)

        pva, lva = probs_of(bn, Xva, yva)
        thr, jv = youden_threshold(pva, lva)
        cell["bn_thresh_2k"] = metrics_at(pte, lte, thr)
        cell["bn_thresh_2k"]["_threshold"] = thr
        cell["bn_thresh_2k"]["_youden_on_cal"] = jv

        rc = recalibrate(bn, Xva, n=NCAL)
        prc, _ = probs_of(rc, Xte, yte)
        cell["bn_recalib_2k"] = metrics_at(prc, lte, 0.5)

        prv, lrv = probs_of(rc, Xva, yva)
        thr2, _ = youden_threshold(prv, lrv)
        cell["bn_both_2k"] = metrics_at(prc, lte, thr2)
        cell["bn_both_2k"]["_threshold"] = thr2

        # ---- LayerNorm reference, with and without a tuned threshold ----
        nn.BatchNorm1d = _LN
        M.nn.BatchNorm1d = _LN
        ln = train(info, seed)
        pl, ll = probs_of(ln, Xte, yte)
        cell["ln_std"] = metrics_at(pl, ll, 0.5)
        plv, llv = probs_of(ln, Xva, yva)
        thr3, _ = youden_threshold(plv, llv)
        cell["ln_thresh_2k"] = metrics_at(pl, ll, thr3)
        cell["ln_thresh_2k"]["_threshold"] = thr3
        nn.BatchNorm1d = _REAL_BN
        M.nn.BatchNorm1d = _REAL_BN

        res[ds][key] = cell
        flush()
        log.info("%s seed=%s | bn_std=%.4f  bn_thresh=%.4f  bn_recalib=%.4f "
                 "bn_both=%.4f | ln_std=%.4f ln_thresh=%.4f  [%.1fmin]"
                 % (ds, key, cell["bn_std"]["mcc"], cell["bn_thresh_2k"]["mcc"],
                    cell["bn_recalib_2k"]["mcc"], cell["bn_both_2k"]["mcc"],
                    cell["ln_std"]["mcc"], cell["ln_thresh_2k"]["mcc"],
                    (time.time() - t0) / 60))
        log.info("    FPR bn_std=%.4f bn_thresh=%.4f bn_recalib=%.4f "
                 "ln_std=%.4f" % (cell["bn_std"]["fpr"],
                                  cell["bn_thresh_2k"]["fpr"],
                                  cell["bn_recalib_2k"]["fpr"],
                                  cell["ln_std"]["fpr"]))

log.info("G6 DONE in %.1f min" % ((time.time() - t0) / 60))
