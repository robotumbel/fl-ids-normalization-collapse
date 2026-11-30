"""
Paper A -- RQ3/RQ5 confirmatory grid.

Grid: {6 defenses} x {0 malicious, 6 malicious} x {CICIoT_bal, CICIoMT, CICIoT}
      x 5 seeds, 15 rounds.

Pre-registered in PROTOCOL.md (2026-11-28). No metric or seed changes after
seeing results. Every cell is cached per (method, seed) so the run resumes.

NOTE on fairness: MultiKrum/TrimmedMean keep their deployed assumption f=6 in
BOTH arms (a real defense does not know the attacker count). TABAD uses the
configuration documented in the paper's own Table 7, NOT the config.py values.
"""
import os, sys, json, time, logging
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import config as C

# ---- lock TABAD to its PUBLISHED configuration (paper Table 7) --------------
C.TABAD_CONFIG.feature_weights = [-2.0, 0.5, 2.0, -0.5, -0.5]
C.TABAD_CONFIG.iqr_multiplier  = 1.5
C.TABAD_CONFIG.trust_decay     = 5.0
C.TABAD_CONFIG.warmup_rounds   = 3
C.TABAD_CONFIG.min_iqr         = 0.5

from config import DATASETS, FL_CONFIG, TABAD_CONFIG
from data.dataset_loader import load_dataset
from run_experiments import run_multi_seed

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT     = os.path.join(RESULTS, "paperA_grid.json")

METHODS  = ["FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
DATASETS_RUN = ["CICIoT_bal", "CICIoMT", "CICIoT"]
ARMS     = [0, 6]                       # malicious client count
SEEDS    = [42, 123, 456, 789, 1234]
ROUNDS   = 15
NCLIENTS = 20
POISON   = 0.3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "logs", "paperA_grid.log"),
            encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("paperA")

device = "cuda" if torch.cuda.is_available() else "cpu"
log.info(f"device={device}  torch={torch.__version__}")
log.info(f"TABAD weights (paper Table 7) = {TABAD_CONFIG.feature_weights}")

# ---- resume outer ledger ----------------------------------------------------
grid = {}
if os.path.exists(OUT):
    try:
        grid = json.load(open(OUT, encoding="utf-8"))
        log.info(f"[resume] loaded {OUT}")
    except Exception:
        grid = {}

def flush():
    tmp = OUT + ".tmp"
    json.dump(grid, open(tmp, "w", encoding="utf-8"), indent=2, default=float)
    os.replace(tmp, OUT)

t0 = time.time()
for ds in DATASETS_RUN:
    log.info("=" * 70)
    log.info(f"DATASET {ds}")
    try:
        info = load_dataset(ds, task="binary", test_size=0.2, val_size=0.1,
                            random_state=42)
    except Exception as e:
        log.error(f"load failed {ds}: {e}")
        continue

    import numpy as np
    prev = float(np.mean(info["y_test"] == 0))
    log.info(f"  n_feat={info['n_features']}  benign share (test)={prev:.4f}")
    grid.setdefault(ds, {})["_benign_share_test"] = prev
    flush()

    for n_mal in ARMS:
        arm = f"m{n_mal}"
        grid[ds].setdefault(arm, {})
        cache = os.path.join(
            RESULTS, f"paperA_cache_{ds}_s{len(SEEDS)}_r{ROUNDS}_m{n_mal}_p{POISON}.json")

        for m in METHODS:
            if m in grid[ds][arm]:
                log.info(f"[resume] skip {ds} {arm} {m}")
                continue
            log.info(f"--> {ds} | {arm} | {m}")
            try:
                res = run_multi_seed(
                    method=m, dataset_info=info, device=device,
                    seeds=SEEDS, n_rounds=ROUNDS, n_clients=NCLIENTS,
                    n_malicious=n_mal, local_epochs=3, batch_size=256,
                    learning_rate=1e-3, attack_type="label_flip",
                    poison_rate=POISON, iid=False, logger=log,
                    metrics_cache_path=cache,
                )
                agg = {k: v for k, v in res["aggregated"].items()}
                agg["_per_seed_mcc"] = [
                    float(x.get("mcc", float("nan"))) for x in res.get("all_metrics", [])
                ]
                grid[ds][arm][m] = agg
                flush()
                _m = agg.get('mcc', {}); _r = agg.get('roc_auc', {})
                log.info(f"    MCC={_m.get('mean', float('nan')):.4f}"
                         f"+-{_m.get('std', float('nan')):.4f} "
                         f"ROC-AUC={_r.get('mean', float('nan')):.4f} "
                         f"seeds={[round(v,3) for v in _m.get('values', [])]} "
                         f"elapsed={(time.time()-t0)/60:.1f}min")
            except Exception as e:
                log.error(f"FAILED {ds} {arm} {m}: {e}")
                import traceback; log.debug(traceback.format_exc())

log.info(f"GRID DONE in {(time.time()-t0)/60:.1f} min -> {OUT}")
