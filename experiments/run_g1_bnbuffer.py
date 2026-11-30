"""
Paper A -- G1: isolate the BatchNorm mechanism exactly.

Code inspection says the running statistics are never aggregated at all.
IDSModel.get_flat_params()/set_flat_params() iterate self.parameters(), which
excludes buffers, and nothing else in client.py or server.py transfers a
state_dict entry. The server never puts the model in train mode. So after
training, the global model's BatchNorm running_mean/running_var should still be
at their initialization (0 and 1), while the affine parameters have been
trained on clients against the clients' own batch statistics.

If that is the mechanism, then recomputing the running statistics with forward
passes over held-out data must restore MCC, with no retraining and without
changing a single learned weight.

Arms, FedAvg only, no attacker, CICIoT2023-bal, Non-IID alpha=0.5, 15 rounds:
  bn_std           standard pipeline (the reported collapse)
  bn_recalib_val   same weights, buffers recomputed on the validation split
  bn_recalib_2k    same, using only the first 2048 validation rows
  bn_evalbatch     same weights, BN left in train mode at eval (test-batch
                   statistics): a second, independent way to supply statistics
  ln_ref           LayerNorm reference point, trained separately

Arms 2-4 reuse arm 1's trained model, so the cost is two training runs per seed.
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
OUT = os.path.join(PROJ, "results", "paperA_g1_bnbuffer.json")
SEEDS = [42, 123, 456, 789, 1234]
ROUNDS = 15
NCLIENTS = 20
KEEP = ("mcc", "roc_auc", "accuracy", "fpr", "precision", "recall")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(PROJ, "logs", "paperA_g1.log"),
                                  encoding="utf-8"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("g1")
device = "cuda" if torch.cuda.is_available() else "cpu"

# capture the server (and therefore the trained global model)
_CAP = {}
_ORIG_BUILD = R.build_server


def _cap_build(*a, **k):
    srv = _ORIG_BUILD(*a, **k)
    _CAP["server"] = srv
    return srv


R.build_server = _cap_build

info = load_dataset("CICIoT_bal", task="binary", test_size=0.2, val_size=0.1,
                    random_state=42)
Xva, yva = info["X_val"], info["y_val"]
Xte, yte = info["X_test"], info["y_test"]
log.info("val=%s test=%s benign_test=%.4f"
         % (Xva.shape, Xte.shape, float(np.mean(yte == 0))))


def predict(model, X, y, bn_train_mode=False):
    model.eval()
    if bn_train_mode:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.train()
    loader = DataLoader(TensorDataset(torch.tensor(np.asarray(X), dtype=torch.float32),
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
        m.momentum = None            # exact cumulative average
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
    out = []
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm1d):
            out.append({"layer": name,
                        "mean_abs_running_mean": float(m.running_mean.abs().mean()),
                        "mean_running_var": float(m.running_var.mean()),
                        "num_batches_tracked": int(m.num_batches_tracked)})
    return out


def train(seed):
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
    except Exception:
        res = {}


def flush():
    tmp = OUT + ".tmp"
    json.dump(res, open(tmp, "w", encoding="utf-8"), indent=2, default=float)
    os.replace(tmp, OUT)


t0 = time.time()
for seed in SEEDS:
    key = str(seed)
    if key in res:
        log.info("[resume] skip seed %d" % seed)
        continue
    cell = {}

    nn.BatchNorm1d = _REAL_BN
    M.nn.BatchNorm1d = _REAL_BN
    model = train(seed)
    cell["_buffers_after_training"] = buffer_report(model)
    cell["bn_std"] = predict(model, Xte, yte)
    cell["bn_recalib_val"] = predict(recalibrate(model, Xva), Xte, yte)
    cell["bn_recalib_2k"] = predict(recalibrate(model, Xva, n=2048), Xte, yte)
    cell["bn_evalbatch"] = predict(model, Xte, yte, bn_train_mode=True)

    nn.BatchNorm1d = _LN
    M.nn.BatchNorm1d = _LN
    cell["ln_ref"] = predict(train(seed), Xte, yte)
    nn.BatchNorm1d = _REAL_BN
    M.nn.BatchNorm1d = _REAL_BN

    res[key] = cell
    flush()
    log.info("seed=%d bn_std=%.4f recalib_val=%.4f recalib_2k=%.4f "
             "evalbatch=%.4f ln=%.4f  [%.1fmin]"
             % (seed, cell["bn_std"]["mcc"], cell["bn_recalib_val"]["mcc"],
                cell["bn_recalib_2k"]["mcc"], cell["bn_evalbatch"]["mcc"],
                cell["ln_ref"]["mcc"], (time.time() - t0) / 60))
    log.info("   buffers: %s" % cell["_buffers_after_training"])

log.info("G1 DONE in %.1f min" % ((time.time() - t0) / 60))
