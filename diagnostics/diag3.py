"""True per-feature separation (captured inside the real scoring call)."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.dataset_loader import load_dataset
from defense.tabad import TABADServer
from run_experiments import run_single_experiment, get_device

N_CLIENTS, N_MAL, ROUNDS = 20, 6, 20
NAMES = ["DCS","MSS","GDS","AV","TPD"]
CUR = {"ci": None}; ROWS = []

o_agg = TABADServer.aggregate
o_ext = TABADServer._extract_trajectory_features
def p_agg(self, deltas, clients, client_indices, true_malicious, round_idx, **k):
    CUR["ci"] = list(client_indices); CUR["r"] = round_idx+1; CUR["buf"] = []
    res = o_agg(self, deltas=deltas, clients=clients, client_indices=client_indices,
                true_malicious=true_malicious, round_idx=round_idx, **k)
    if CUR["buf"]:
        ROWS.append((CUR["r"], list(CUR["ci"]), np.asarray(CUR["buf"], dtype=float)))
    return res
def p_ext(self, *a, **k):
    f = o_ext(self, *a, **k)
    CUR["buf"].append(np.asarray(f, dtype=float).ravel()[:5])
    return f
TABADServer.aggregate = p_agg
TABADServer._extract_trajectory_features = p_ext

dev = get_device()
ds = load_dataset("CICIoMT", task="binary", test_size=0.2, val_size=0.1, random_state=42)
for seed in (42, 123):
    run_single_experiment(method="TABAD", dataset_info=ds, seed=seed, device=dev,
        n_rounds=ROUNDS, n_clients=N_CLIENTS, n_malicious=N_MAL, local_epochs=3,
        batch_size=256, learning_rate=1e-3, attack_type="label_flip",
        poison_rate=0.3, iid=False)

print(f"\ncaptured {len(ROWS)} rounds with features")
mal = {j: [] for j in range(5)}; ben = {j: [] for j in range(5)}
for r, ci, F in ROWS:
    if r <= 3 or F.shape[0] != len(ci): continue
    z = (F - F.mean(0)) / (F.std(0) + 1e-8)
    mi = [i for i, c in enumerate(ci) if c < N_MAL]
    bi = [i for i, c in enumerate(ci) if c >= N_MAL]
    for j in range(5):
        mal[j].append(z[mi, j].mean()); ben[j].append(z[bi, j].mean())

print(f"\n=== TRUE z-scored feature means, post-warmup ({len(mal[0])} round-samples) ===")
print(f"{'feat':>5} {'malicious':>10} {'benign':>9} {'separation':>11} {'current w':>10} {'w SHOULD be':>12}")
cur_w = [-2.0, 0.5, 2.0, -0.5, -0.5]
for j, nm in enumerate(NAMES):
    m, b = float(np.mean(mal[j])), float(np.mean(ben[j]))
    sep = m - b
    want = "positive" if sep > 0.05 else ("negative" if sep < -0.05 else "~0 (useless)")
    print(f"{nm:>5} {m:>10.3f} {b:>9.3f} {sep:>11.3f} {cur_w[j]:>10.1f} {want:>12}")
print("\nRule: weight sign must match separation sign, so malicious get a HIGHER anomaly score.")
