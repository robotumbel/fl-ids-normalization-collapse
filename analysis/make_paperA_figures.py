# -*- coding: utf-8 -*-
"""Paper A -- generate every data figure from the measured JSON.

Same contract as make_paperA_tables.py: no number in any figure is typed by
hand. Each figure reads the same result files the tables read, so a figure and
its table cannot disagree.

Emits into the manuscript directory:
    fig_prevalence_sweep.png   the dose-response: collapse vs class prevalence
    fig_mechanism_recovery.png supplying the missing statistics, 3 benchmarks
    fig_round_horizon.png      the double dissociation across 15/30/50 rounds
    fig_defenses_clean.png     six rules on a clean balanced task, 10 seeds
    fig_rank_vs_decide.png     ranking intact while the decision collapses
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJ = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(PROJ) == "analysis":
    PROJ = os.path.dirname(PROJ)
RES = os.path.join(PROJ, "results")
# Where the figures are written. Override with PAPERA_OUTDIR.
OUTDIR = os.environ.get("PAPERA_OUTDIR",
                        os.path.join(PROJ, "figures"))
if not os.path.isdir(OUTDIR):
    os.makedirs(OUTDIR)

# ---------------------------------------------------------------- style ----
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
})

# colourblind-safe
C_CLEAN = "#0072B2"     # blue   : no attacker
C_ATK = "#D55E00"       # orange : under attack
C_FIX = "#009E73"       # green  : remedy
C_BAD = "#CC79A7"       # pink   : broken
GREY = "#555555"

W1 = 3.35               # one cas-dc column, inches
W2 = 7.0                # both columns

SEEDS5 = [42, 123, 456, 789, 1234]


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        print("  missing:", name)
        return {}
    return json.load(open(p, encoding="utf-8"))


def save(fig, name):
    p = os.path.join(OUTDIR, name)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", name)


def vals(d, *keys, met="mcc"):
    cur = d
    for k in keys:
        cur = cur[k]
    return np.array([float(v) for v in cur[met]["values"]], dtype=float)


# ============================================================ 1. prevalence
def fig_prevalence():
    g = load("paperA_g2_prevalence.json")
    if not g:
        return
    ks = sorted(g, key=lambda k: -g[k]["_realized_benign_share_test"])
    sh, m0, s0, m6, f0, f6, z0 = [], [], [], [], [], [], []
    for k in ks:
        c = g[k]
        if "m0" not in c or "m6" not in c:
            continue
        a, b = vals(c, "m0"), vals(c, "m6")
        sh.append(100.0 * c["_realized_benign_share_test"])
        m0.append(a.mean()); s0.append(a.std(ddof=1)); m6.append(b.mean())
        f0.append(c["m0"]["fpr"]["mean"]); f6.append(c["m6"]["fpr"]["mean"])
        z0.append(int((a < 1e-9).sum()))
    x = np.arange(len(sh))

    fig, ax = plt.subplots(2, 1, figsize=(W1, 3.9), sharex=True)
    ax[0].errorbar(x, m0, yerr=s0, marker="o", ms=4, color=C_CLEAN,
                   capsize=2.5, label="no attacker")
    ax[0].plot(x, m6, marker="s", ms=3.5, ls="--", color=C_ATK,
               label="6 of 20 malicious")
    for i, z in enumerate(z0):
        if z:
            ax[0].annotate("%d/5 at 0" % z, (x[i], m0[i]),
                           textcoords="offset points", xytext=(0, -15),
                           ha="center", fontsize=6, color=GREY)
    ax[0].set_ylabel("MCC")
    ax[0].set_title("(a) the baseline collapses with prevalence")
    ax[0].legend(frameon=False, loc="upper left", fontsize=6.8)
    ax[0].set_ylim(-0.08, 0.95)

    ax[1].plot(x, f0, marker="o", ms=4, color=C_CLEAN, label="no attacker")
    ax[1].plot(x, f6, marker="s", ms=3.5, ls="--", color=C_ATK,
               label="6 of 20 malicious")
    ax[1].set_ylabel("false-positive rate")
    ax[1].set_title("(b) and every benign flow is flagged")
    ax[1].set_ylim(-0.03, 1.12)

    for a_ in ax:
        a_.set_xticks(x)
        a_.set_xticklabels(["%.2f" % v for v in sh])
        a_.set_xlabel("benign share of the task (%)")
    save(fig, "fig_prevalence_sweep.png")


# ============================================================ 2. mechanism
def fig_mechanism():
    g1 = load("paperA_g1_bnbuffer.json")
    g1b = load("paperA_g1b_recalib.json")
    if not g1 and not g1b:
        return
    cells = []
    if g1:
        sd = sorted((k for k in g1 if not k.startswith("_")), key=int)
        cells.append(("CICIoT2023-bal",
                      {a: np.array([float(g1[s][a]["mcc"]) for s in sd])
                       for a in ("bn_std", "bn_recalib_val", "ln_ref")},
                      {a: np.array([float(g1[s][a]["fpr"]) for s in sd])
                       for a in ("bn_std", "bn_recalib_val", "ln_ref")}))
    for dk, dn in (("CICIoT", "CICIoT2023-std"), ("CICIoMT", "CICIoMT2024")):
        try:
            c = g1b[dk]["m0"]
        except Exception:
            continue
        sd = sorted((k for k in c if not k.startswith("_")), key=int)
        cells.append((dn,
                      {a: np.array([float(c[s][a]["mcc"]) for s in sd])
                       for a in ("bn_std", "bn_recalib_val", "ln_ref")},
                      {a: np.array([float(c[s][a]["fpr"]) for s in sd])
                       for a in ("bn_std", "bn_recalib_val", "ln_ref")}))
    if not cells:
        return

    labels = ["BatchNorm,\nas run", "statistics\nre-estimated", "LayerNorm"]
    keys = ["bn_std", "bn_recalib_val", "ln_ref"]
    cols = [C_BAD, C_FIX, C_CLEAN]
    fig, ax = plt.subplots(2, 1, figsize=(W1, 3.9), sharex=True)
    n = len(cells)
    width = 0.26
    xs = np.arange(n)
    for j, (k, lab, col) in enumerate(zip(keys, labels, cols)):
        mm = [c[1][k].mean() for c in cells]
        ss = [c[1][k].std(ddof=1) for c in cells]
        ff = [c[2][k].mean() for c in cells]
        off = (j - 1) * width
        ax[0].bar(xs + off, mm, width, yerr=ss, capsize=2, color=col,
                  edgecolor="none", label=lab)
        ax[1].bar(xs + off, ff, width, color=col, edgecolor="none", label=lab)
    ax[0].set_ylabel("MCC")
    ax[0].set_title("(a) no attacker present")
    ax[0].set_ylim(0, 1.08)
    ax[1].set_ylabel("false-positive rate")
    ax[1].set_title("(b) the same models' false alarms")
    ax[1].set_ylim(0, 1.08)
    for a_ in ax:
        a_.set_xticks(xs)
        a_.set_xticklabels([c[0] for c in cells], fontsize=7)
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend([h for h in h_], [l.replace("\n", " ") for l in l_],
               frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.08))
    save(fig, "fig_mechanism_recovery.png")


# ============================================================ 3. horizon
def fig_horizon():
    g3 = load("paperA_g3_rounds_ln.json")
    if not g3:
        return

    def r15(ds, arm, met="mcc"):
        p = os.path.join(RES, "paperA_lncache_%s_s5_r15_%s_p0.3.json" % (ds, arm))
        if not os.path.exists(p):
            return None
        d = json.load(open(p, encoding="utf-8"))
        return np.array([float(d["FedAvg__seed%d" % s][met]) for s in SEEDS5])

    def col(ds, h, arm, met="mcc"):
        if h == 15:
            return r15(ds, arm, met)
        try:
            return np.array([float(v) for v in
                             g3[ds]["r%d" % h][arm][met]["values"]])
        except Exception:
            return None

    hs = [15, 30, 50]
    fig, ax = plt.subplots(2, 1, figsize=(W1, 3.7), sharey=True)
    for i, (ds, name) in enumerate((("CICIoT_bal", "CICIoT2023-bal, 50.00% benign"),
                                    ("CICIoT", "CICIoT2023-std, 2.34% benign"))):
        for arm, c, lab, ls in (("m0", C_CLEAN, "no attacker", "-"),
                                ("m6", C_ATK, "6 of 20 malicious", "--")):
            mm, ss = [], []
            for h in hs:
                v = col(ds, h, arm)
                if v is None:
                    mm.append(np.nan); ss.append(0.0); continue
                mm.append(v.mean()); ss.append(v.std(ddof=1))
            ax[i].errorbar(hs, mm, yerr=ss, marker="o", ms=4, color=c,
                           ls=ls, capsize=2.5, label=lab)
        ax[i].set_title("(%s) %s" % ("ab"[i], name), fontsize=7.5)
        ax[i].set_xlabel("communication rounds")
        ax[i].set_xticks(hs)
    for a_ in ax:
        a_.set_ylabel("MCC")
    ax[0].set_ylim(-0.05, 1.02)
    ax[0].legend(frameon=False, loc="lower left", fontsize=6.8, ncol=2)
    save(fig, "fig_round_horizon.png")


# ============================================================ 4. defenses
def fig_defenses():
    g4 = load("paperA_g4_bal10.json")
    if not g4:
        return
    M = ["FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
    P = {"FedAvg": "FedAvg", "MultiKrum": "Multi-Krum",
         "TrimmedMean": "Trimmed mean", "FLTrust": "FLTrust",
         "FLAME": "FLAME", "TABAD": "Trajectory-based"}
    try:
        c0 = g4["CICIoT_bal"]["m0"]
        c6 = g4["CICIoT_bal"]["m6"]
    except Exception:
        return
    y = np.arange(len(M))[::-1]
    fig, ax = plt.subplots(2, 1, figsize=(W1, 4.3))
    h = 0.36
    for c, off, lab, col in ((c0, h / 2, "no attacker", C_CLEAN),
                             (c6, -h / 2, "6 of 20 malicious", C_ATK)):
        mm = [np.mean([float(v) for v in c[m]["mcc"]["values"]]) for m in M]
        ss = [np.std([float(v) for v in c[m]["mcc"]["values"]], ddof=1) for m in M]
        ff = [c[m]["fpr"]["mean"] for m in M]
        ax[0].barh(y + off, mm, h, xerr=ss, capsize=2, color=col,
                   edgecolor="none", label=lab)
        ax[1].barh(y + off, ff, h, color=col, edgecolor="none", label=lab)
    base = np.mean([float(v) for v in c0["FedAvg"]["mcc"]["values"]])
    ax[0].axvline(base, color=GREY, lw=0.9, ls=":")
    ax[0].set_xlabel("MCC")
    ax[0].set_title("(a) clean balanced task, 10 seeds")
    ax[0].set_xlim(0, 0.88)
    ax[1].set_xlabel("false-positive rate")
    ax[1].set_title("(b) what the rules cost in false alarms")
    for a_ in ax:
        a_.set_yticks(y)
        a_.set_yticklabels([P[m] for m in M], fontsize=7.5)
        a_.grid(axis="y", visible=False)
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, -0.06))
    save(fig, "fig_defenses_clean.png")


# ======================================================== 5. rank vs decide
def fig_rank_vs_decide():
    grid = load("paperA_grid.json")
    g10 = load("paperA_grid10.json")
    for ds, arms in (g10 or {}).items():
        grid.setdefault(ds, {})
        for arm, ms in arms.items():
            if isinstance(ms, dict) and not arm.startswith("_"):
                grid[ds].setdefault(arm, {}).update(ms)
    if not grid:
        return
    names = {"CICIoT_bal": "CICIoT2023-bal", "CICIoMT": "CICIoMT2024",
             "CICIoT": "CICIoT2023-std"}
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for ds, nm in names.items():
        try:
            c = grid[ds]["m0"]
        except Exception:
            continue
        for m, cell in c.items():
            if not isinstance(cell, dict) or "mcc" not in cell:
                continue
            try:
                r = float(cell["roc_auc"]["mean"]); q = float(cell["mcc"]["mean"])
            except Exception:
                continue
            ax.scatter(r, q, s=22, alpha=0.85,
                       label=nm if m == "FedAvg" else None,
                       color={"CICIoT_bal": C_CLEAN, "CICIoMT": C_FIX,
                              "CICIoT": C_ATK}[ds])
    ax.plot([0.5, 1.0], [0.0, 1.0], color=GREY, lw=0.8, ls=":")
    ax.annotate("a model that could decide\nas well as it ranks",
                (0.86, 0.72), fontsize=6.3, color=GREY, ha="center")
    ax.set_xlabel("ROC-AUC (ranking)")
    ax.set_ylabel("MCC (deciding)")
    ax.set_xlim(0.5, 1.02)
    ax.set_ylim(-0.05, 1.02)
    ax.set_title("no attacker, uncorrected protocol", fontsize=8)
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    save(fig, "fig_rank_vs_decide.png")




# =============================================== 6. the gap with no attacker
# ================================= 5b. rank vs decide, one benchmark ======
def fig_rank_decide_bal():
    """The per-rule view of the same dissociation, on the balanced benchmark.

    The manuscript has always shown this figure, but until now it was the
    output of an earlier script that is no longer part of the pipeline, so it
    was neither regenerated nor in the replication package. It is rebuilt here
    from the same result files the tables read, which is the contract the rest
    of this script keeps.
    """
    grid = load("paperA_grid.json")
    g10 = load("paperA_grid10.json")
    for ds, arms in (g10 or {}).items():
        grid.setdefault(ds, {})
        for arm, ms in arms.items():
            if isinstance(ms, dict) and not arm.startswith("_"):
                grid[ds].setdefault(arm, {}).update(ms)
    M = ["FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
    P = {"FedAvg": "FedAvg", "MultiKrum": "Multi-Krum",
         "TrimmedMean": "Trimmed mean", "FLTrust": "FLTrust",
         "FLAME": "FLAME", "TABAD": "Trajectory-based"}
    try:
        c = grid["CICIoT_bal"]["m0"]
    except Exception:
        return
    if any(m not in c for m in M):
        return
    n = None
    series = []
    for met in ("roc_auc", "accuracy", "mcc"):
        mu, sd = [], []
        for m in M:
            try:
                v = np.array([float(x) for x in c[m][met]["values"]],
                             dtype=float)
            except Exception:
                return
            n = len(v) if n is None else n
            mu.append(v.mean())
            sd.append(v.std(ddof=1))
        series.append((met, np.array(mu), np.array(sd)))

    x = np.arange(len(M))
    w = 0.27
    cols = {"roc_auc": C_CLEAN, "accuracy": GREY, "mcc": C_ATK}
    labs = {"roc_auc": "ROC-AUC (ranking)", "accuracy": "accuracy",
            "mcc": "MCC (deciding)"}
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    for k, (met, mu, sd) in enumerate(series):
        ax.bar(x + (k - 1) * w, mu, w, yerr=sd, capsize=1.8,
               color=cols[met], edgecolor="none", label=labs[met],
               error_kw={"lw": 0.7})
    ax.axhline(0.5, color="black", lw=0.8, ls="--")
    ax.annotate("no-skill accuracy 0.500", (len(M) - 0.45, 0.52),
                fontsize=6.2, color="black", ha="right")
    ax.axhline(0.0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([P[m] for m in M], fontsize=6.4, rotation=18,
                       ha="right")
    ax.set_ylabel("score")
    ax.set_ylim(-0.15, 1.05)
    ax.set_title("CICIoT2023-bal, no attacker, %d seeds" % (n or 0),
                 fontsize=8)
    ax.legend(frameon=False, ncol=3, fontsize=6.2, loc="upper center",
              bbox_to_anchor=(0.5, 1.02), columnspacing=1.0,
              handlelength=1.2)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_rank_vs_decide_CICIoT_bal.png")


def fig_gap_no_attacker():
    """RQ3: the defense-minus-FedAvg gap, computed with and without attackers,
    uncorrected protocol. Already reported in tab_control."""
    grid = load("paperA_grid.json")
    for ds, arms in (load("paperA_grid10.json") or {}).items():
        grid.setdefault(ds, {})
        for arm, ms in arms.items():
            if isinstance(ms, dict) and not arm.startswith("_"):
                grid[ds].setdefault(arm, {}).update(ms)
    if not grid:
        return
    M = ["MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
    PR = {"MultiKrum": "Multi-Krum", "TrimmedMean": "Trimmed mean",
          "FLTrust": "FLTrust", "FLAME": "FLAME", "TABAD": "Trajectory"}
    DS = [("CICIoT_bal", "CICIoT2023-bal"), ("CICIoMT", "CICIoMT2024"),
          ("CICIoT", "CICIoT2023-std")]
    fig, ax = plt.subplots(len(DS), 1, figsize=(W1, 4.6), sharex=True)
    y = np.arange(len(M))[::-1]
    h = 0.36
    for i, (dk, dn) in enumerate(DS):
        for arm, off, lab, col in (("m0", h / 2, "no attacker", C_CLEAN),
                                   ("m6", -h / 2, "6 of 20 malicious", C_ATK)):
            try:
                cell = grid[dk][arm]
                fa = np.array([float(v) for v in cell["FedAvg"]["mcc"]["values"]])
            except Exception:
                continue
            g = []
            for m in M:
                try:
                    v = np.array([float(x) for x in cell[m]["mcc"]["values"]])
                    g.append(float((v - fa).mean()))
                except Exception:
                    g.append(np.nan)
            ax[i].barh(y + off, g, h, color=col, edgecolor="none", label=lab)
        ax[i].axvline(0, color=GREY, lw=0.8)
        ax[i].set_title(dn, fontsize=7.5)
        ax[i].set_yticks(y)
        ax[i].set_yticklabels([PR[m] for m in M], fontsize=7)
        ax[i].grid(axis="y", visible=False)
    ax[-1].set_xlabel("MCC gap over FedAvg")
    ax[0].legend(frameon=False, fontsize=6.8, loc="lower right")
    save(fig, "fig_gap_no_attacker.png")


# ================================================== 7. attack-specific benefit
def fig_asb_forest():
    """H2: ASB per defense and benchmark, corrected protocol. tab_asb."""
    g = load("paperA_grid_ln.json")
    if not g:
        return
    M = ["MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
    PR = {"MultiKrum": "Multi-Krum", "TrimmedMean": "Trimmed mean",
          "FLTrust": "FLTrust", "FLAME": "FLAME", "TABAD": "Trajectory"}
    DS = [("CICIoT_bal", "CICIoT2023-bal", C_CLEAN),
          ("CICIoMT", "CICIoMT2024", C_FIX),
          ("CICIoT", "CICIoT2023-std", C_ATK)]
    rows, labels, cols = [], [], []
    for dk, dn, col in DS:
        for m in M:
            try:
                c0, c6 = g[dk]["m0"], g[dk]["m6"]
                f0 = np.array([float(v) for v in c0["FedAvg"]["mcc"]["values"]])
                f6 = np.array([float(v) for v in c6["FedAvg"]["mcc"]["values"]])
                d0 = np.array([float(v) for v in c0[m]["mcc"]["values"]])
                d6 = np.array([float(v) for v in c6[m]["mcc"]["values"]])
            except Exception:
                continue
            asb = (d6 - f6) - (d0 - f0)
            rows.append((float(asb.mean()),
                         float(asb.std(ddof=1) / np.sqrt(len(asb)))))
            labels.append("%s, %s" % (PR[m], dn))
            cols.append(col)
    if not rows:
        return
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(W1, 4.6))
    for i, ((mu, se), c) in enumerate(zip(rows, cols)):
        ax.errorbar(mu, y[i], xerr=se, fmt="o", ms=3.5, color=c,
                    capsize=2, lw=1.1)
    ax.axvline(0, color=GREY, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.3)
    ax.set_xlabel("attack-specific benefit (MCC)")
    ax.set_title("corrected protocol, 15 cells", fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_asb_forest.png")


# ====================================================== 8. flip direction
def fig_flip_direction():
    """The attack's effect reverses with the flip direction. tab_reverse."""
    ln = load("paperA_grid_ln.json")
    rv = load("paperA_grid_rev.json")
    if not ln or not rv:
        return
    DS = [("CICIoT_bal", "CICIoT2023-bal"), ("CICIoT", "CICIoT2023-std")]
    M = ["FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
    PR = {"FedAvg": "FedAvg", "MultiKrum": "Multi-Krum",
          "TrimmedMean": "Trimmed", "FLTrust": "FLTrust", "FLAME": "FLAME",
          "TABAD": "Trajectory"}
    fig, ax = plt.subplots(len(DS), 1, figsize=(W1, 3.9), sharex=True)
    y = np.arange(len(M))[::-1]
    h = 0.36
    for i, (dk, dn) in enumerate(DS):
        for src, arm, off, lab, col in (
                (ln, "m6", h / 2, "forward (attack $\\to$ benign)", C_ATK),
                (rv, "m6", -h / 2, "reverse (benign $\\to$ attack)", C_BAD)):
            vals_ = []
            for m in M:
                try:
                    a = np.array([float(v) for v in
                                  ln[dk]["m0"][m]["mcc"]["values"]])
                    b = np.array([float(v) for v in
                                  src[dk][arm][m]["mcc"]["values"]])
                    vals_.append(float((b - a).mean()))
                except Exception:
                    vals_.append(np.nan)
            ax[i].barh(y + off, vals_, h, color=col, edgecolor="none",
                       label=lab)
        ax[i].axvline(0, color=GREY, lw=0.8)
        ax[i].set_title(dn, fontsize=7.5)
        ax[i].set_yticks(y)
        ax[i].set_yticklabels([PR[m] for m in M], fontsize=7)
        ax[i].grid(axis="y", visible=False)
    ax[-1].set_xlabel("change in MCC caused by the attack")
    ax[0].legend(frameon=False, fontsize=6.3, loc="lower left")
    save(fig, "fig_flip_direction.png")


# ================================================== 9. the seed escalation
def fig_seed_escalation():
    """Five seeds versus ten on the one cell that favoured the defenses.
    tab_asbrev and tab_rev10."""
    rv5 = load("paperA_grid_rev.json")
    rv10 = load("paperA_grid_rev10.json")
    ln = load("paperA_grid_ln.json")
    if not rv5 or not rv10:
        return
    M = ["MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
    PR = {"MultiKrum": "Multi-Krum", "TrimmedMean": "Trimmed mean",
          "FLTrust": "FLTrust", "FLAME": "FLAME", "TABAD": "Trajectory"}

    def asb(src_atk, arm, src_clean, clean_arm, m):
        try:
            f0 = np.array([float(v) for v in
                           src_clean["CICIoT"][clean_arm]["FedAvg"]["mcc"]["values"]])
            fa = np.array([float(v) for v in
                           src_atk["CICIoT"][arm]["FedAvg"]["mcc"]["values"]])
            d0 = np.array([float(v) for v in
                           src_clean["CICIoT"][clean_arm][m]["mcc"]["values"]])
            da = np.array([float(v) for v in
                           src_atk["CICIoT"][arm][m]["mcc"]["values"]])
        except Exception:
            return None
        v = (da - fa) - (d0 - f0)
        return float(v.mean())

    a5 = [asb(rv5, "m6", ln, "m0", m) for m in M]
    a10 = [asb(rv10, "m6rev", rv10, "m0", m) for m in M]
    if any(v is None for v in a5 + a10):
        return
    x = np.arange(len(M))
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for i in range(len(M)):
        ax.annotate("", xy=(x[i], a10[i]), xytext=(x[i], a5[i]),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9))
    ax.scatter(x, a5, s=26, color=C_BAD, zorder=3, label="5 seeds")
    ax.scatter(x, a10, s=26, color=C_CLEAN, zorder=3, label="10 seeds")
    ax.axhline(0, color=GREY, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([PR[m] for m in M], fontsize=6.6, rotation=18,
                       ha="right")
    ax.set_ylabel("attack-specific benefit (MCC)")
    ax.set_title("the one cell that favoured the defenses", fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    save(fig, "fig_seed_escalation.png")


# ================================================= 10. heterogeneity sweep
def fig_alpha_sweep():
    """Client heterogeneity is not the cause: the collapse is present under
    IID and is not monotone in the Dirichlet concentration. tab_norm."""
    al = load("paperA_alpha_sweep.json")
    bn = load("paperA_bn_diag.json")
    if not al and not bn:
        return
    pts = []
    for k, lab in (("alpha_0.1", r"$\alpha$=0.1"),
                   ("alpha_5.0", r"$\alpha$=5.0"), ("iid", "IID")):
        c = al.get(k)
        if c and "mcc" in c:
            pts.append((lab, float(c["mcc"]["mean"]),
                        float(c["mcc"].get("std", 0.0))))
    c = bn.get("a05_bn")
    if c and "mcc" in c:
        pts.insert(1, (r"$\alpha$=0.5", float(c["mcc"]["mean"]),
                       float(c["mcc"]["std"])))
    if not pts:
        return
    ln = bn.get("a05_ln")
    x = np.arange(len(pts))
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    ax.bar(x, [p[1] for p in pts], 0.55, yerr=[p[2] for p in pts],
           capsize=3, color=C_BAD, edgecolor="none", label="BatchNorm")
    if ln and "mcc" in ln:
        ax.axhline(float(ln["mcc"]["mean"]), color=C_CLEAN, lw=1.2, ls="--",
                   label="LayerNorm, $\\alpha$=0.5")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pts], fontsize=7.5)
    ax.set_xlabel("client heterogeneity")
    ax.set_ylabel("MCC")
    ax.set_title("no attacker, balanced benchmark", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_alpha_sweep.png")


# =================================================== 11. the literature audit
def fig_audit_matrix():
    """What the six comparable FL-IDS studies report. results/paperA_g5_audit.json."""
    g = load("paperA_g5_audit.json")
    ids = (g or {}).get("fl_ids_poisoning_defense", {})
    if not ids:
        return
    ORDER = ["zhangSecFedNIDS", "yangDependable", "theinPersonalized",
             "luongFedLSAE", "sameeraWeiDetect", "sanjalaweAGATFL"]
    SHORT = {"zhangSecFedNIDS": "SecFedNIDS '22",
             "yangDependable": "Yang et al. '23",
             "theinPersonalized": "pFL-IDS '24",
             "luongFedLSAE": "Fed-LSAE '24",
             "sameeraWeiDetect": "WeiDetect '25",
             "sanjalaweAGATFL": "AGAT-FL '25"}
    FACTS = [("A1_no_attack_arm", "no-attack\narm"),
             ("A2_normalizer_stated", "normalizer\nstated"),
             ("A3_threshold_independent", "threshold-indep.\nmetric")]
    rows = [k for k in ORDER if k in ids]
    Z = np.zeros((len(rows), len(FACTS)))
    txt = []
    for i, k in enumerate(rows):
        tr = []
        for j, (f, _) in enumerate(FACTS):
            v = ids[k].get(f)
            Z[i, j] = 1.0 if v is True else (0.5 if v == "partial" else 0.0)
            tr.append("yes" if v is True else
                      ("part" if v == "partial" else "no"))
        txt.append(tr)
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    ax.imshow(Z, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(FACTS)):
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=6.6,
                    color="black")
    ax.set_xticks(range(len(FACTS)))
    ax.set_xticklabels([f[1] for f in FACTS], fontsize=6.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([SHORT[k] for k in rows], fontsize=6.8)
    ax.set_title("what the comparable FL-IDS studies report", fontsize=8)
    ax.grid(False)
    save(fig, "fig_audit_matrix.png")


FIGURES = [
    ("fig_prevalence_sweep.png", lambda: fig_prevalence()),
    ("fig_mechanism_recovery.png", lambda: fig_mechanism()),
    ("fig_round_horizon.png", lambda: fig_horizon()),
    ("fig_defenses_clean.png", lambda: fig_defenses()),
    ("fig_rank_vs_decide.png", lambda: fig_rank_vs_decide()),
    ("fig_rank_vs_decide_CICIoT_bal.png", lambda: fig_rank_decide_bal()),
    ("fig_gap_no_attacker.png", lambda: fig_gap_no_attacker()),
    ("fig_asb_forest.png", lambda: fig_asb_forest()),
    ("fig_flip_direction.png", lambda: fig_flip_direction()),
    ("fig_seed_escalation.png", lambda: fig_seed_escalation()),
    ("fig_alpha_sweep.png", lambda: fig_alpha_sweep()),
    ("fig_audit_matrix.png", lambda: fig_audit_matrix()),
]


if __name__ == "__main__":
    if not os.path.isdir(OUTDIR):
        os.makedirs(OUTDIR)
    # One figure failing must not take the other ten with it: a result file
    # that is mid-recompute leaves a method missing from a cell, and we would
    # rather see which figures that costs than lose the whole run. Failures
    # are printed loudly, and the final count is what tells you the set is
    # complete.
    # Several functions return early when a result file is missing a method,
    # which leaves YESTERDAY'S figure on disk and in the paper with no error
    # anywhere. Checking the file's modification time is the only way to tell
    # a silent skip from a success, so that is what we check.
    t_start = time.time() - 1.0
    failed = []
    for name, fn in FIGURES:
        try:
            fn()
        except Exception as e:
            failed.append((name, type(e).__name__, str(e)[:120]))
            print("FAILED %s: %s: %s" % (name, type(e).__name__, str(e)[:120]))
            continue
        path = os.path.join(OUTDIR, name)
        if not os.path.exists(path):
            failed.append((name, "NotWritten", "no file"))
            print("FAILED %s: never written" % name)
        elif os.path.getmtime(path) < t_start:
            failed.append((name, "SilentSkip",
                           "returned without writing; the file on disk is "
                           "older than this run"))
            print("STALE  %s: the function returned without writing it"
                  % name)
    print("%d of %d figure groups produced"
          % (len(FIGURES) - len(failed), len(FIGURES)))
    if failed:
        print("INCOMPLETE -- do not ship this figure set:")
        for n, t, m in failed:
            print("   %-28s %s: %s" % (n, t, m))
        sys.exit(1)
    print("done")
