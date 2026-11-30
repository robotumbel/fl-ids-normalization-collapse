"""Does TABAD actually down-weight malicious clients and preserve benign ones?
Directly answers FGCS Reviewer #2 major comment 1."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.dataset_loader import load_dataset
from run_experiments import run_single_experiment, get_device

N_CLIENTS, N_MAL, ROUNDS, SEEDS = 20, 6, 20, [42, 123]
dev = get_device()
ds = load_dataset("CICIoMT", task="binary", test_size=0.2, val_size=0.1, random_state=42)

out = {}
for seed in SEEDS:
    r = run_single_experiment(
        method="TABAD", dataset_info=ds, seed=seed, device=dev,
        n_rounds=ROUNDS, n_clients=N_CLIENTS, n_malicious=N_MAL,
        local_epochs=3, batch_size=256, learning_rate=1e-3,
        attack_type="label_flip", poison_rate=0.3, iid=False)
    th = r.get("trust_history", [])
    rounds = []
    for rec in th:
        ts = {int(k): v for k, v in rec["trust_scores"].items()}
        mal = [ts[i] for i in range(N_MAL) if i in ts]
        ben = [ts[i] for i in range(N_MAL, N_CLIENTS) if i in ts]
        if mal and ben:
            rounds.append({"round": rec["round"],
                           "mal_mean": float(np.mean(mal)),
                           "ben_mean": float(np.mean(ben))})
    out[seed] = rounds
    print(f"SEED {seed}: captured {len(rounds)} rounds of trust data")

json.dump(out, open("trust_separation.json", "w"), indent=2)

print("\n=== MEAN TRUST WEIGHT: malicious vs benign (TABAD, CICIoMT, 30% attack) ===")
print(f"{'round':>6} {'malicious':>11} {'benign':>9} {'ratio m/b':>10}")
allm, allb = [], []
for seed, rounds in out.items():
    for rec in rounds:
        allm.append(rec["mal_mean"]); allb.append(rec["ben_mean"])
rounds0 = out[SEEDS[0]]
for rec in rounds0:
    ratio = rec["mal_mean"]/rec["ben_mean"] if rec["ben_mean"] else float('nan')
    print(f"{rec['round']:>6} {rec['mal_mean']:>11.4f} {rec['ben_mean']:>9.4f} {ratio:>10.3f}")
if allm:
    m, b = float(np.mean(allm)), float(np.mean(allb))
    print(f"\nOVERALL mean trust  malicious={m:.4f}  benign={b:.4f}  ratio={m/b:.3f}")
    print("INTERPRETATION: ratio ~1.0 means TABAD does NOT separate malicious from benign.")
    print("                ratio <<1.0 means TABAD genuinely suppresses malicious clients.")
