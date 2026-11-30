"""Build a BALANCED binary CICIoT2023 task from the official per-class CSV release.

Pre-registered construction (fixed before any result was seen):
  - Source: official CICIoT2023 CSV release, one folder per class.
  - Binary label: Benign_Final -> 0 ; all 34 attack classes -> 1
  - Target: 100,000 benign + 100,000 attack  (50/50 balanced)
  - Attack half stratified equally across the 34 attack classes (~2,941 each)
  - Per class: read up to CAP rows, then random-sample without replacement, seed=42
"""
import os, glob, sys
import numpy as np, pandas as pd

# Point this at your own copy of the official CICIoT2023 CSV
# release (one folder per class). Override with CICIOT2023_CSV_DIR.
SRC  = os.environ.get("CICIOT2023_CSV_DIR",
                      "/path/to/CICIoT2023/CSV")
OUT  = os.path.join("Dataset", "CICIoT_balanced", "ciciot2023_balanced_binary.csv")
N_PER_SIDE, CAP, SEED = 100_000, 60_000, 42
rng = np.random.RandomState(SEED)

classes = sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)))
attack_classes = [c for c in classes if c != "Benign_Final"]
per_attack = int(np.ceil(N_PER_SIDE / len(attack_classes)))
print(f"attack classes={len(attack_classes)}  per-class target={per_attack}")

def take(folder, need):
    files = sorted(glob.glob(os.path.join(SRC, folder, "*.csv")))
    got, rows = 0, []
    for f in files:
        if got >= need: break
        try:
            df = pd.read_csv(f, nrows=CAP, low_memory=False)
        except Exception as e:
            print("  skip", os.path.basename(f), type(e).__name__); continue
        df = df.dropna()
        if len(df) == 0: continue
        k = min(need - got, len(df))
        idx = rng.choice(len(df), size=k, replace=False)
        rows.append(df.iloc[idx]); got += k
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

print("reading benign ...")
ben = take("Benign_Final", N_PER_SIDE); ben["Label"] = 0
print(f"  benign rows: {len(ben)}")

parts = []
for i, c in enumerate(attack_classes, 1):
    d = take(c, per_attack)
    if len(d): parts.append(d)
    print(f"  [{i:2d}/{len(attack_classes)}] {c:28s} {len(d):6d}")
atk = pd.concat(parts, ignore_index=True)
if len(atk) > N_PER_SIDE:
    atk = atk.iloc[rng.choice(len(atk), size=N_PER_SIDE, replace=False)]
atk["Label"] = 1
print(f"  attack rows: {len(atk)}")

full = pd.concat([ben, atk], ignore_index=True)
full = full.iloc[rng.permutation(len(full))].reset_index(drop=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
full.to_csv(OUT, index=False)
vc = full["Label"].value_counts()
print(f"\nSAVED {OUT}")
print(f"total={len(full)}  benign={int(vc.get(0,0))} ({vc.get(0,0)/len(full):.2%})  attack={int(vc.get(1,0))} ({vc.get(1,0)/len(full):.2%})")
print(f"features={full.shape[1]-1}")
