import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.dataset_loader import load_dataset
d = load_dataset("CICIoT_bal", task="binary", test_size=0.2, val_size=0.1, random_state=42)
for s in ("y_train","y_val","y_test"):
    y=np.asarray(d[s]); n=len(y); pos=int((y==1).sum())
    print(f"VERIFY {s:8s} n={n:6d}  benign={n-pos:6d} ({(n-pos)/n:.2%})  attack={pos:6d} ({pos/n:.2%})")
print("VERIFY n_features =", d["n_features"], " n_classes =", d["n_classes"])
