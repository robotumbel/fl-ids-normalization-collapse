"""Can the SAME model learn this data centrally? Isolates data vs FL-setup."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import matthews_corrcoef, accuracy_score, roc_auc_score
from data.dataset_loader import load_dataset
from models.ids_model import build_model
from config import MODEL_CONFIG

for name in ("CICIoT_bal", "CICIoT"):
    d = load_dataset(name, task="binary", test_size=0.2, val_size=0.1, random_state=42)
    Xtr, ytr, Xte, yte = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
    print(f"\n=== {name} ===")
    print(f"  train {Xtr.shape}  finite={np.isfinite(Xtr).all()}  "
          f"const_cols={(Xtr.std(0)==0).sum()}  min={Xtr.min():.3g} max={Xtr.max():.3g}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    m = build_model(Xtr.shape[1], 2, MODEL_CONFIG.hidden_dims, MODEL_CONFIG.dropout, device=dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lf = torch.nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.long, device=dev)
    m.train()
    for ep in range(8):
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 512):
            b = perm[i:i+512]
            opt.zero_grad(); loss = lf(m(Xt[b]), yt[b]); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        lo = m(torch.tensor(Xte, dtype=torch.float32, device=dev))
        pr = lo.argmax(1).cpu().numpy(); pp = torch.softmax(lo,1)[:,1].cpu().numpy()
    print(f"  CENTRALIZED  Acc={accuracy_score(yte,pr):.4f}  MCC={matthews_corrcoef(yte,pr):.4f}  "
          f"ROC-AUC={roc_auc_score(yte,pp):.4f}  pred_pos_rate={pr.mean():.3f}")
