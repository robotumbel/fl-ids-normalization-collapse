"""RQ-diagnostic: how much poisoning actually happens under Dirichlet non-IID?
Nominal rate (30% of malicious clients' attack samples) vs REALIZED flips."""
import sys, os, logging
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
logging.disable(logging.WARNING)
from config import FL_CONFIG
from data.dataset_loader import load_dataset
from data.data_partitioner import partition_data

N, NM, SEEDS, RATE = 20, 6, [42,123,456,789,1234], 0.3
print(f"{'dataset':<16} {'seed':>5} {'mal clients w/ 0 attack':>24} {'flips':>8} {'% of all train':>15}")
for name in ("CICIoT","CICIoT_bal"):
    d = load_dataset(name, task="binary", test_size=0.2, val_size=0.1, random_state=42)
    Xtr, ytr = d["X_train"], d["y_train"]
    tot_rows = len(ytr)
    agg = []
    for s in SEEDS:
        parts = partition_data(Xtr, ytr, n_clients=N, iid=False,
                               alpha=FL_CONFIG.alpha, random_state=s)
        zero, flips = 0, 0
        for i in range(NM):
            _, yc = parts[i]
            n_atk = int((np.asarray(yc) == 1).sum())
            if n_atk == 0: zero += 1
            flips += int(np.floor(n_atk * RATE))
        agg.append((zero, flips))
        print(f"{name:<16} {s:>5} {zero:>24} {flips:>8} {flips/tot_rows:>14.2%}")
    z = np.mean([a[0] for a in agg]); f = np.mean([a[1] for a in agg])
    print(f"{name:<16} {'MEAN':>5} {z:>24.1f} {f:>8.0f} {f/tot_rows:>14.2%}\n")
