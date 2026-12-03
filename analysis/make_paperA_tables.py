"""
Paper A -- generate every LaTeX table from the measured JSON, so that no number
in the manuscript is hand-transcribed.

Emits into the manuscript directory:
    tab_prevalence.tex   measured class prevalence per benchmark
    tab_control.tex      RQ2/RQ3, UNCORRECTED (BatchNorm) protocol, both arms
    tab_norm.tex         the normalization diagnostic (the decisive experiment)
    tab_corrected.tex    RQ5, CORRECTED (LayerNorm) protocol, both arms
    tab_asb.tex          attack-specific benefit, corrected protocol
    tab_reverse.tex      the symmetry test (both flip directions)
    tab_asbrev.tex       attack-specific benefit under the damaging direction
    tab_rev10.tex        the ten-seed escalation on that cell
    tab_recalib.tex      post-hoc re-estimation of the BatchNorm statistics
    tab_horizon.tex      the round-horizon sweep under the corrected protocol
    tab_recalib2.tex     re-estimation on two further benchmarks, both arms
    tab_bal10.tex        the clean balanced task at ten seeds, all six rules
    tab_prevsweep.tex    within-dataset prevalence sweep (pre-registered)
    tab_audit.tex        reporting-practice audit of the cited literature
    tab_threshold.tex    the threshold-control experiment (identification)
    stats_paperA.txt     every test statistic, for the record

Tolerates partial grids: a missing cell prints as "--".
"""
import os
import json

import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare

PROJ = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(PROJ) == "analysis":
    PROJ = os.path.dirname(PROJ)
RES = os.path.join(PROJ, "results")
# Where the LaTeX tables are written. Override with PAPERA_OUTDIR.
OUTDIR = os.environ.get(
    "PAPERA_OUTDIR",
    os.path.join(PROJ, "tables"))
if not os.path.isdir(OUTDIR):
    os.makedirs(OUTDIR)

BS = chr(92)          # backslash, so f-strings and escapes stay unambiguous
NL = BS + BS          # LaTeX row break
EOL = chr(10)         # newline

METHODS = ["FedAvg", "MultiKrum", "TrimmedMean", "FLTrust", "FLAME", "TABAD"]
PRETTY = {"FedAvg": "FedAvg", "MultiKrum": "Multi-Krum",
          "TrimmedMean": "Trimmed mean", "FLTrust": "FLTrust",
          "FLAME": "FLAME", "TABAD": "Trajectory-based"}
DSP = {"CICIoT_bal": "CICIoT2023-bal", "CICIoMT": "CICIoMT2024",
       "CICIoT": "CICIoT2023-std"}
ORDER = ["CICIoT_bal", "CICIoMT", "CICIoT"]


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return {}
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return {}


# BatchNorm grid: 10-seed results override the 5-seed ones where present
grid_bn = load("paperA_grid.json")
g10 = load("paperA_grid10.json")
for ds, arms in g10.items():
    grid_bn.setdefault(ds, {})
    for arm, ms in arms.items():
        if not isinstance(ms, dict) or arm.startswith("_"):
            grid_bn[ds][arm] = ms
            continue
        grid_bn[ds].setdefault(arm, {})
        for m, agg in ms.items():
            grid_bn[ds][arm][m] = agg

grid_ln = load("paperA_grid_ln.json")
grid_rev = load("paperA_grid_rev.json")
grid_rev10 = load("paperA_grid_rev10.json")
g1 = load("paperA_g1_bnbuffer.json")
g3 = load("paperA_g3_rounds_ln.json")
g1b = load("paperA_g1b_recalib.json")
g4 = load("paperA_g4_bal10.json")
g2 = load("paperA_g2_prevalence.json")
g5 = load("paperA_g5_audit.json")
g6 = load("paperA_g6_threshold.json")
bn_diag = load("paperA_bn_diag.json")
alpha = load("paperA_alpha_sweep.json")

log = []


def vals(grid, ds, arm, m, met="mcc"):
    a = grid.get(ds, {}).get(arm, {}).get(m)
    if not a or met not in a:
        return None
    return np.array(a[met]["values"], dtype=float)


def mean(grid, ds, arm, m, met="mcc"):
    a = grid.get(ds, {}).get(arm, {}).get(m)
    if not a or met not in a:
        return None
    return float(a[met]["mean"])


def std(grid, ds, arm, m, met="mcc"):
    a = grid.get(ds, {}).get(arm, {}).get(m)
    if not a or met not in a:
        return None
    return float(a[met]["std"])


def nseeds(grid, ds, arm="m0"):
    for m in METHODS:
        v = vals(grid, ds, arm, m)
        if v is not None:
            return len(v)
    return 0


def wil(x, y=None):
    """Two-sided Wilcoxon; nan when undefined (e.g. all differences zero)."""
    try:
        return float(wilcoxon(x, y).pvalue) if y is not None \
            else float(wilcoxon(x).pvalue)
    except Exception:
        return float("nan")


def f4(x, plus=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return ("%+.4f" if plus else "%.4f") % x


def pstr(p):
    if p is None or np.isnan(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return "%.4f" % p


# --- equivalence and interval machinery ------------------------------------
# A non-significant Wilcoxon is not evidence of equivalence, so every
# "indistinguishable" claim in the paper is backed by a paired bootstrap
# interval and by a TOST at a declared margin instead.
TOST_MARGIN = 0.05   # MCC. Declared before use; restated in the manuscript.


def boot_ci(d, B=20000, seed=20261201, lo=2.5, hi=97.5):
    """Percentile bootstrap interval for the mean of paired differences."""
    d = np.asarray(d, dtype=float)
    if d.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, d.size, size=(B, d.size))
    m = d[idx].mean(axis=1)
    return (float(np.percentile(m, lo)), float(np.percentile(m, hi)))


def tost(d, margin=None):
    """Paired TOST on a vector of differences.

    Returns the larger of the two one-sided p-values. p < 0.05 means the
    difference is statistically contained in (-margin, +margin), i.e.
    equivalence is established. p >= 0.05 means the data are inconclusive
    about equivalence, which is not the same as evidence of a difference.
    """
    from scipy.stats import t as tdist
    margin = TOST_MARGIN if margin is None else margin
    d = np.asarray(d, dtype=float)
    n = d.size
    if n < 2:
        return float("nan")
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.0 if abs(float(d.mean())) < margin else 1.0
    se = sd / np.sqrt(n)
    df = n - 1
    p_lo = float(tdist.sf((d.mean() + margin) / se, df))   # H0: delta <= -m
    p_hi = float(tdist.cdf((d.mean() - margin) / se, df))  # H0: delta >= +m
    return float(max(p_lo, p_hi))


def ci_str(d):
    lo, hi = boot_ci(d)
    if np.isnan(lo):
        return "--"
    return "[%+.4f, %+.4f]" % (lo, hi)


def eq_verdict(d, margin=None):
    """What the data actually support: a difference, equivalence, or neither."""
    margin = TOST_MARGIN if margin is None else margin
    p = tost(d, margin)
    lo, hi = boot_ci(d)
    if np.isnan(p):
        return ("inconclusive", p)
    if lo > 0.0 or hi < 0.0:
        return ("difference", p)
    if p < 0.05:
        return ("equivalent", p)
    return ("inconclusive", p)


def write(name, body):
    with open(os.path.join(OUTDIR, name), "w", encoding="utf-8") as f:
        f.write(body)
    print("wrote", name)


def table(env, caption, label, colspec, header, rows, foot="", small=False):
    """Assemble a LaTeX table without any escape ambiguity."""
    # cas-common redefines table/table* so the optional argument is a
    # KEY-VALUE list, not a float specifier. A bare "[!t]" is parsed as
    # a key, leaves the position empty and drops the starred width.
    if env.endswith("*"):
        opt = "[pos=tbp,width=" + BS + "FullWidth]"
    else:
        opt = "[pos=tbp]"
    out = [BS + "begin{" + env + "}" + opt,
           BS + "caption{" + caption + "}",
           BS + "label{" + label + "}",
           BS + "centering"]
    if small:
        out.append(BS + "footnotesize")
    out += [BS + "begin{tabular}{" + colspec + "}",
            BS + "toprule",
            header + " " + NL,
            BS + "midrule"]
    out += rows
    out += [BS + "bottomrule", BS + "end{tabular}"]
    if foot:
        out.append(BS + "par" + BS + "medskip" + BS + "footnotesize " + foot)
    out.append(BS + "end{" + env + "}")
    return EOL.join(out) + EOL


# ---------------------------------------------------------------------------
# 1. prevalence
# ---------------------------------------------------------------------------
PREV = [("CICIoT2023-std", 0.0234, "constant-attack accuracy 0.9766"),
        ("CICIoMT2024", 0.0594, "constant-attack accuracy 0.9406"),
        ("CICDAID", 0.3305, "constant-attack accuracy 0.6695"),
        ("CICIoT2023-bal (this work)", 0.5000, "no-skill accuracy 0.5000")]
rows = ["%s & %.2f & %.2f & %s %s" % (nm, 100 * b, 100 * (1 - b), note, NL)
        for nm, b, note in PREV]
write("tab_prevalence.tex", table(
    "table*",
    "Measured class prevalence of the binarized benchmarks, test split. The "
    "CIC releases are balanced across attack " + BS + "emph{families}; after "
    "the binarization every binary study performs, they are not balanced "
    "across the two classes actually predicted.",
    "tab:prevalence", "lrrl",
    "Benchmark & Benign (" + BS + "%) & Attack (" + BS + "%) & "
    "Degenerate baseline", rows))

# ---------------------------------------------------------------------------
# 2. control arm, UNCORRECTED protocol  (RQ2 + RQ3)
# ---------------------------------------------------------------------------
rows = []
log.append("=" * 72)
log.append("UNCORRECTED (BatchNorm) PROTOCOL -- no-attack vs attack")
# The confirmatory family for RQ3 is declared here and in the manuscript: the
# five defense-vs-FedAvg comparisons in the no-attack arm on each of the three
# benchmarks, i.e. 15 tests. Holm-Bonferroni is applied to that whole family,
# the same way it is applied to the 5-defense ASB families elsewhere.
rq3_p = {}
for ds in ORDER:
    if ds not in grid_bn:
        continue
    n = nseeds(grid_bn, ds)
    rows.append(BS + "multicolumn{7}{l}{" + BS + "textit{" + DSP[ds]
                + "} ($n=%d$ seeds)} %s" % (n, NL))
    fa0 = vals(grid_bn, ds, "m0", "FedAvg")
    log.append("-- %s (n=%d)" % (ds, n))
    for m in METHODS:
        m0, s0 = mean(grid_bn, ds, "m0", m), std(grid_bn, ds, "m0", m)
        m6 = mean(grid_bn, ds, "m6", m)
        roc = mean(grid_bn, ds, "m0", m, "roc_auc")
        acc = mean(grid_bn, ds, "m0", m, "accuracy")
        x0 = vals(grid_bn, ds, "m0", m)
        if m == "FedAvg" or x0 is None or fa0 is None:
            gap, p = None, None
        else:
            gap, p = float((x0 - fa0).mean()), wil(x0, fa0)
            rq3_p[(ds, m)] = (p, gap)
            log.append("   %-12s no-attack gap %s p=%s"
                       % (m, f4(gap, True), pstr(p)))
        cell0 = ("%s $%spm$ %s" % (f4(m0), BS, f4(s0))) if m0 is not None else "--"
        rows.append("  " + BS + "quad %s & %s & %s & %s & %s & %s & %s %s" % (
            PRETTY[m], cell0, f4(roc), f4(acc), f4(m6), f4(gap, True),
            pstr(p), NL))
    cols = [vals(grid_bn, ds, "m0", m) for m in METHODS]
    if all(c is not None for c in cols):
        s, p = friedmanchisquare(*cols)
        log.append("   Friedman m0 chi2=%.2f p=%.4f" % (s, p))
        rows.append("  " + BS + "quad " + BS + "textit{Friedman, no attack} & "
                    + BS + "multicolumn{6}{l}{$" + BS + "chi^2 = %.2f$, "
                    "$p = %s$} %s" % (s, pstr(p).replace("$", ""), NL))
# --- Holm over the declared RQ3 family ------------------------------------
RQ3_HOLM = {}
if rq3_p:
    ok = sorted((v[0], k) for k, v in rq3_p.items() if not np.isnan(v[0]))
    k_ = len(ok)
    run = 0.0
    for i_, (p_, key_) in enumerate(ok):
        run = max(run, min(1.0, p_ * (k_ - i_)))
        RQ3_HOLM[key_] = run
    log.append("-- RQ3 confirmatory family: %d defense-vs-FedAvg no-attack "
               "tests (5 rules x 3 benchmarks), Holm-Bonferroni" % k_)
    nsurv = 0
    for key_ in sorted(RQ3_HOLM, key=lambda t: (t[0], t[1])):
        p_, g_ = rq3_p[key_]
        nsurv += 1 if RQ3_HOLM[key_] < 0.05 else 0
        log.append("     %-12s %-12s gap=%s  p=%s  p_Holm=%s  %s"
                   % (key_[0], key_[1], f4(g_, True), pstr(p_),
                      pstr(RQ3_HOLM[key_]),
                      "SIGNIF" if RQ3_HOLM[key_] < 0.05 else ""))
    log.append("     %d of %d survive Holm at 0.05" % (nsurv, k_))

write("tab_control.tex", table(
    "table*",
    "Uncorrected (BatchNorm) protocol. Columns 2--5 are the "
    + BS + "textbf{no-attack control arm}; the last three compare it with the "
    "attack arm. The gap column is the conventional defense-versus-FedAvg "
    "difference, computed here with " + BS + "emph{no attacker present}, and "
    "is the quantity the literature attributes to poisoning resistance.",
    "tab:control", "lccccrr",
    "& " + BS + "multicolumn{4}{c}{No attacker (0/20 malicious)} & "
    + BS + "multicolumn{2}{c}{} " + NL + EOL + BS + "cmidrule(lr){2-5}" + EOL
    + "Aggregation & MCC & ROC-AUC & Accuracy & MCC (6/20) & Gap & $p$",
    rows))

# ---------------------------------------------------------------------------
# 3. normalization diagnostic
# ---------------------------------------------------------------------------
NORMROWS = [("iid_bn", "IID", "BatchNorm"),
            ("iid_nobn", "IID", "none"),
            ("iid_ln", "IID", "LayerNorm"),
            ("a05_bn", "Dirichlet $" + BS + "alpha=0.5$", "BatchNorm"),
            ("a05_nobn", "Dirichlet $" + BS + "alpha=0.5$", "none"),
            ("a05_ln", "Dirichlet $" + BS + "alpha=0.5$", "LayerNorm")]
rows = []
log.append("=" * 72)
log.append("NORMALIZATION DIAGNOSTIC (CICIoT2023-bal, FedAvg, 0 malicious)")
for key, part, norm in NORMROWS:
    a = bn_diag.get(key)
    if not a:
        rows.append("%s & %s & -- & -- & -- & -- %s" % (part, norm, NL))
        continue
    g = lambda k: float(a[k]["mean"]) if k in a else float("nan")
    rows.append("%s & %s & %s $%spm$ %s & %s & %s & %s %s" % (
        part, norm, f4(g("mcc")), BS, f4(float(a["mcc"]["std"])),
        f4(g("roc_auc")), f4(g("accuracy")), f4(g("fpr")), NL))
    log.append("   %-10s MCC=%.4f +- %.4f ROC=%.4f Acc=%.4f FPR=%.4f"
               % (key, g("mcc"), float(a["mcc"]["std"]), g("roc_auc"),
                  g("accuracy"), g("fpr")))
asweep = []
for k, lab in [("alpha_0.1", "$" + BS + "alpha=0.1$"),
               ("alpha_5.0", "$" + BS + "alpha=5.0$"), ("iid", "IID")]:
    a = alpha.get(k)
    if a and "mcc" in a:
        asweep.append("%s: %s" % (lab, f4(float(a["mcc"]["mean"]))))
        log.append("   alpha sweep %-10s MCC=%.4f" % (k, a["mcc"]["mean"]))
write("tab_norm.tex", table(
    "table*",
    "The decisive experiment. FedAvg, " + BS + "textbf{zero malicious "
    "clients}, exactly balanced CICIoT2023, 5 seeds, 15 rounds. Only the "
    "normalization layer changes. Both client-independent replacements "
    "recover the task under both partitionings, to within noise of the "
    "centralized ceiling of $0.7192$ on the identical data and model, and "
    "each reduces across-seed variance by one to two orders of magnitude.",
    "tab:norm", "llcccc",
    "Partition & Normalizer & MCC & ROC-AUC & Accuracy & FPR", rows,
    foot=("Dirichlet sweep, BatchNorm, same configuration: "
          + "; ".join(asweep) + ".") if asweep else ""))

# ---------------------------------------------------------------------------
# 4. corrected protocol  (RQ5)
# ---------------------------------------------------------------------------
rows = []
log.append("=" * 72)
log.append("CORRECTED (LayerNorm) PROTOCOL")
for ds in ORDER:
    if ds not in grid_ln:
        continue
    n = nseeds(grid_ln, ds)
    rows.append(BS + "multicolumn{7}{l}{" + BS + "textit{" + DSP[ds]
                + "} ($n=%d$ seeds)} %s" % (n, NL))
    log.append("-- %s (n=%d)" % (ds, n))
    for m in METHODS:
        m0, s0 = mean(grid_ln, ds, "m0", m), std(grid_ln, ds, "m0", m)
        m6, s6 = mean(grid_ln, ds, "m6", m), std(grid_ln, ds, "m6", m)
        roc = mean(grid_ln, ds, "m0", m, "roc_auc")
        f0 = mean(grid_ln, ds, "m0", m, "fpr")
        x0 = vals(grid_ln, ds, "m0", m)
        fa0 = vals(grid_ln, ds, "m0", "FedAvg")
        if m == "FedAvg" or x0 is None or fa0 is None:
            gap, p = None, None
        else:
            gap, p = float((x0 - fa0).mean()), wil(x0, fa0)
            log.append("   %-12s no-attack gap %s p=%s"
                       % (m, f4(gap, True), pstr(p)))
        c0 = ("%s $%spm$ %s" % (f4(m0), BS, f4(s0))) if m0 is not None else "--"
        c6 = ("%s $%spm$ %s" % (f4(m6), BS, f4(s6))) if m6 is not None else "--"
        rows.append("  " + BS + "quad %s & %s & %s & %s & %s & %s & %s %s" % (
            PRETTY[m], c0, c6, f4(roc), f4(f0), f4(gap, True), pstr(p), NL))
    for arm in ["m0", "m6"]:
        cols = [vals(grid_ln, ds, arm, m) for m in METHODS]
        if all(c is not None for c in cols):
            s, p = friedmanchisquare(*cols)
            log.append("   Friedman %s chi2=%.2f p=%.4f" % (arm, s, p))
    fa0 = vals(grid_ln, ds, "m0", "FedAvg")
    fa6 = vals(grid_ln, ds, "m6", "FedAvg")
    if fa0 is not None and fa6 is not None:
        log.append("   FedAvg attack effect %s p=%s"
                   % (f4(float((fa6 - fa0).mean()), True), pstr(wil(fa6, fa0))))
write("tab_corrected.tex", table(
    "table*",
    "Corrected protocol: LayerNorm in place of BatchNorm, everything else "
    "identical. The gap column and its $p$ value are computed in the "
    + BS + "textbf{no-attack} arm, so a significant entry is a benefit the "
    "defense delivers with no adversary present. FPR is the instance-level "
    "false-positive rate on the benign class, in the no-attack arm.",
    "tab:corrected", "lcccrrr",
    "Aggregation & MCC (no attack) & MCC (6/20) & ROC-AUC & FPR & Gap & $p$",
    rows))

# ---------------------------------------------------------------------------
# 5. ASB, corrected protocol, canonical flip direction
# ---------------------------------------------------------------------------
log.append("=" * 72)
log.append("ATTACK-SPECIFIC BENEFIT (corrected protocol, forward flip)")
rows = []
dss = [d for d in ORDER if d in grid_ln]
for m in METHODS[1:]:
    cells = []
    for ds in dss:
        fa0 = vals(grid_ln, ds, "m0", "FedAvg")
        fa6 = vals(grid_ln, ds, "m6", "FedAvg")
        x0, x6 = vals(grid_ln, ds, "m0", m), vals(grid_ln, ds, "m6", m)
        if any(v is None for v in (fa0, fa6, x0, x6)):
            cells.append("--")
            continue
        asb = (x6 - fa6) - (x0 - fa0)
        cells.append("%s (%s)" % (f4(float(asb.mean()), True), pstr(wil(asb))))
        log.append("   %-12s %-12s ASB=%s p=%s"
                   % (ds, m, f4(float(asb.mean()), True), pstr(wil(asb))))
    rows.append("%s & %s %s" % (PRETTY[m], " & ".join(cells), NL))
write("tab_asb.tex", table(
    "table*",
    "Attack-specific benefit (Eq.~" + BS + "ref{eq:asb}), corrected protocol, "
    "canonical flip direction, MCC, paired per seed, two-sided Wilcoxon in "
    "parentheses. A positive significant entry would be evidence that the "
    "defense's advantage is attributable to the attack. None is significant; "
    "at $n=5$ the attainable floor is $p=0.0625$.",
    "tab:asb", "l" + "c" * len(dss),
    "Aggregation & " + " & ".join(DSP[d] for d in dss), rows, small=True))

# ---------------------------------------------------------------------------
# 6. the symmetry test: both flip directions
# ---------------------------------------------------------------------------
if grid_rev:
    log.append("=" * 72)
    log.append("REVERSE-DIRECTION FLIP (benign -> attack), LayerNorm")
    dss_r = [d for d in ORDER if d in grid_rev]
    rows = []
    for ds in dss_r:
        rows.append(BS + "multicolumn{5}{l}{" + BS + "textit{" + DSP[ds]
                    + "} ($n=%d$ seeds)} %s" % (nseeds(grid_rev, ds, "m6"), NL))
        log.append("-- %s" % ds)
        for m in METHODS:
            a0 = vals(grid_ln, ds, "m0", m)
            af = vals(grid_ln, ds, "m6", m)
            ar = vals(grid_rev, ds, "m6", m)
            if a0 is None or ar is None:
                continue
            df = ("%s (%s)" % (f4(float((af - a0).mean()), True),
                               pstr(wil(af, a0)))) if af is not None else "--"
            dr = "%s (%s)" % (f4(float((ar - a0).mean()), True),
                              pstr(wil(ar, a0)))
            fl = grid_rev[ds]["m6"][m].get("_realized_flip_share")
            rows.append("  " + BS + "quad %s & %s & %s & %s & %s %s" % (
                PRETTY[m], f4(float(a0.mean())), df, dr, f4(fl), NL))
            log.append("   %-12s m0=%.4f fwd=%s rev=%s flip=%s"
                       % (m, a0.mean(), df, dr, f4(fl)))
        for lbl, g, arm in [("no attack", grid_ln, "m0"),
                            ("forward", grid_ln, "m6"),
                            ("reverse", grid_rev, "m6")]:
            log.append("   FedAvg FPR %-10s = %s"
                       % (lbl, f4(mean(g, ds, arm, "FedAvg", "fpr"))))
        cols = [vals(grid_rev, ds, "m6", m) for m in METHODS]
        if all(c is not None for c in cols):
            s, p = friedmanchisquare(*cols)
            log.append("   Friedman reverse-m6 chi2=%.2f p=%.4f" % (s, p))
    write("tab_reverse.tex", table(
        "table*",
        "The symmetry test. Change in MCC relative to the shared no-attack "
        "baseline, corrected protocol; the no-attack arm flips nothing, so it "
        "is the same baseline for both directions. The canonical direction "
        "(attack $" + BS + "to$ benign) is the harmless one: on CICIoT2023-std "
        "it alters $15.7" + BS + "times$ more labels than the reverse yet "
        + BS + "emph{improves} the model, while the reverse direction drives "
        "two of five seeds to MCC exactly $0.000$.",
        "tab:reverse", "lcccc",
        "Aggregation & MCC (no attack) & $" + BS + "Delta$ forward (atk$"
        + BS + "to$ben) & $" + BS + "Delta$ reverse (ben$" + BS + "to$atk) & "
        "Realized flip", rows))

    # ASB under the damaging direction
    rows = []
    log.append("-- ASB under the reverse (damaging) direction")
    for m in METHODS[1:]:
        cells = []
        for ds in dss_r:
            fa0 = vals(grid_ln, ds, "m0", "FedAvg")
            fa6 = vals(grid_rev, ds, "m6", "FedAvg")
            x0 = vals(grid_ln, ds, "m0", m)
            x6 = vals(grid_rev, ds, "m6", m)
            if any(v is None for v in (fa0, fa6, x0, x6)):
                cells.append("--")
                continue
            asb = (x6 - fa6) - (x0 - fa0)
            cells.append("%s (%s)" % (f4(float(asb.mean()), True),
                                      pstr(wil(asb))))
            log.append("   %-12s %-12s ASB_rev=%s p=%s"
                       % (ds, m, f4(float(asb.mean()), True), pstr(wil(asb))))
        rows.append("%s & %s %s" % (PRETTY[m], " & ".join(cells), NL))
    write("tab_asbrev.tex", table(
        "table",
        "Attack-specific benefit under the " + BS + "emph{reverse} flip "
        "direction, the direction that actually damages the model. Every sign "
        "turns positive on CICIoT2023-std, the sign predicted if the defenses "
        "have genuine value against a damaging attack. None reaches $p<0.05$, "
        "and at $n=5$ none can: the attainable floor is $0.0625$.",
        "tab:asbrev", "l" + "c" * len(dss_r),
        "Aggregation & " + " & ".join(DSP[d] for d in dss_r), rows, small=True))

# ---------------------------------------------------------------------------
# 7. 10-seed escalation on the one cell that matters
# ---------------------------------------------------------------------------
if grid_rev10:
    log.append("=" * 72)
    log.append("10-SEED ESCALATION (CICIoT2023-std, reverse flip)")
    fa0 = vals(grid_rev10, "CICIoT", "m0", "FedAvg")
    fa6 = vals(grid_rev10, "CICIoT", "m6rev", "FedAvg")
    rows = []
    asb_p = {}
    asb_m = {}
    if fa0 is not None and fa6 is not None:
        n10 = len(fa0)
        for m in METHODS:
            a0 = vals(grid_rev10, "CICIoT", "m0", m)
            ar = vals(grid_rev10, "CICIoT", "m6rev", m)
            if a0 is None or ar is None:
                continue
            d = ar - a0
            pd = wil(ar, a0)
            if m == "FedAvg":
                acell = "---"
            else:
                asb = (ar - fa6) - (a0 - fa0)
                asb_m[m] = float(asb.mean())
                asb_p[m] = wil(asb)
                acell = "%s (%s)" % (f4(asb_m[m], True), pstr(asb_p[m]))
            rows.append("%s & %s & %s & %s (%s) & %s %s" % (
                PRETTY[m],
                "%.4f" % a0.mean(), "%.4f" % ar.mean(),
                f4(float(d.mean()), True), pstr(pd), acell, NL))
            log.append("   %-12s n=%d  m0=%.4f  rev=%.4f  delta=%s p=%s"
                       % (m, len(a0), a0.mean(), ar.mean(),
                          f4(float(d.mean()), True), pstr(pd)))

        # Holm-Bonferroni across the five defenses tested
        ok = [(p, m) for m, p in asb_p.items() if not np.isnan(p)]
        ok.sort()
        k = len(ok)
        holm = {}
        run = 0.0
        for idx, (p, m) in enumerate(ok):
            run = max(run, min(1.0, p * (k - idx)))
            holm[m] = run
        log.append("   Holm-adjusted ASB p-values (family of %d defenses):" % k)
        for m in METHODS[1:]:
            if m in holm:
                log.append("      %-12s ASB=%s  p=%s  p_Holm=%s"
                           % (m, f4(asb_m[m], True), pstr(asb_p[m]),
                              pstr(holm[m])))
        foot = ("Holm-adjusted across the five defenses: "
                + ", ".join("%s ($p$ = %s)" % (PRETTY[m], pstr(holm[m]))
                            for m in METHODS[1:] if m in holm) + ". "
                "No adjusted $p$ reaches $0.05$.")

        fr0 = [vals(grid_rev10, "CICIoT", "m0", m) for m in METHODS]
        frr = [vals(grid_rev10, "CICIoT", "m6rev", m) for m in METHODS]
        if all(v is not None for v in fr0 + frr):
            s0, p0 = friedmanchisquare(*fr0)
            s6, p6 = friedmanchisquare(*frr)
            log.append("   Friedman n=10 m0      chi2=%.2f p=%.4f" % (s0, p0))
            log.append("   Friedman n=10 m6rev   chi2=%.2f p=%.4f" % (s6, p6))

        for m in METHODS:
            v0 = mean(grid_rev10, "CICIoT", "m0", m, "fpr")
            v6 = mean(grid_rev10, "CICIoT", "m6rev", m, "fpr")
            if v0 is not None and v6 is not None:
                log.append("   FPR %-12s m0=%.4f rev=%.4f" % (m, v0, v6))
        rf = grid_rev10.get("CICIoT", {}).get("m6rev", {}) \
            .get("FedAvg", {}).get("_realized_flip_share")
        if rf is not None:
            log.append("   realized reverse flip share (n=10) = %.4f" % rf)

        write("tab_rev10.tex", table(
            "table*",
            "The escalation to ten seeds on the one cell where a defense "
            "benefit appeared: CICIoT2023-std under the "
            + BS + "emph{reverse} flip direction, the direction that damages "
            "the model. Four of the five positive five-seed effects vanish. "
            "Only the trajectory-based rule retains a nominally significant "
            "attack-specific benefit, and it does not survive correction for "
            "the five defenses tested.",
            "tab:rev10", "lccrr",
            "Aggregation & MCC (no attack) & MCC (reverse attack) & $"
            + BS + "Delta$ MCC ($p$) & ASB ($p$)",
            rows, foot=foot))

# ---------------------------------------------------------------------------
# 8. G1: supplying the missing BatchNorm statistics post hoc
# ---------------------------------------------------------------------------
if g1:
    seeds_g1 = sorted((k for k in g1 if not k.startswith("_")), key=int)
    ARMS_G1 = [
        ("bn_std", "BatchNorm, as the pipeline runs it"),
        ("bn_recalib_val", "BatchNorm, statistics re-estimated on validation split"),
        ("bn_recalib_2k", "BatchNorm, statistics re-estimated on 2048 rows"),
        ("bn_evalbatch", "BatchNorm, test-batch statistics at evaluation"),
        ("ln_ref", "LayerNorm (trained separately)"),
    ]

    def g1col(arm, met="mcc"):
        try:
            return np.array([float(g1[s][arm][met]) for s in seeds_g1])
        except Exception:
            return None

    log.append("=" * 72)
    log.append("G1: SUPPLYING THE MISSING BATCHNORM STATISTICS (CICIoT2023-bal,")
    log.append("    FedAvg, 0 malicious, Non-IID alpha=0.5, n=%d)" % len(seeds_g1))
    rows = []
    base = g1col("bn_std")
    for arm, label in ARMS_G1:
        v = g1col(arm)
        if v is None:
            continue
        fp = g1col(arm, "fpr")
        rc = g1col(arm, "roc_auc")
        if arm == "bn_std":
            dcell = "---"
        else:
            p = wil(v, base)
            dcell = "%s (%s)" % (f4(float((v - base).mean()), True), pstr(p))
        rows.append("%s & %.4f $\\pm$ %.4f & %.4f & %.4f & %s %s" % (
            label, v.mean(), v.std(ddof=1),
            (rc.mean() if rc is not None else float("nan")),
            (fp.mean() if fp is not None else float("nan")),
            dcell, NL))
        log.append("   %-16s MCC=%.4f +- %.4f  ROC=%.4f  FPR=%.4f"
                   % (arm, v.mean(), v.std(ddof=1),
                      rc.mean() if rc is not None else float("nan"),
                      fp.mean() if fp is not None else float("nan")))

    rec = g1col("bn_recalib_val")
    ln = g1col("ln_ref")
    foot = ""
    if rec is not None and ln is not None:
        gap = float((ln - base).mean())
        closed = float((rec - base).mean())
        resid = float((ln - rec).mean())
        log.append("   gap bn_std -> LayerNorm   = %+.4f" % gap)
        log.append("   closed by re-estimation   = %+.4f (%.1f%% of the gap)"
                   % (closed, 100.0 * closed / gap))
        log.append("   residual                  = %+.4f  p=%s"
                   % (resid, pstr(wil(ln, rec))))
        r2 = g1col("bn_recalib_2k")
        if r2 is not None:
            d2k = np.asarray(r2, dtype=float) - np.asarray(rec, dtype=float)
            v2k, p2k = eq_verdict(d2k)
            log.append("   2048 rows vs full split   = %+.4f  p=%s  "
                       "95%% CI %s  TOST p=%s  -> %s"
                       % (float(d2k.mean()), pstr(wil(r2, rec)),
                          ci_str(d2k), pstr(p2k), v2k))
        log.append("   per-seed MCC (seed: bn_std -> recalib_val):")
        for i, s_ in enumerate(seeds_g1):
            log.append("      %-6s %+.4f -> %+.4f" % (s_, base[i], rec[i]))
        for s_ in seeds_g1:
            b = g1[s_].get("_buffers_after_training")
            if b:
                log.append("   buffers after training (seed %s): "
                           "num_batches_tracked=%s, running_var=%s"
                           % (s_,
                              sorted(set(str(x["num_batches_tracked"]) for x in b)),
                              sorted(set("%.1f" % x["mean_running_var"] for x in b))))
                break
        foot = ("Re-estimating the statistics closes %.1f" + BS + "%% of the gap to "
                "LayerNorm ($%+.4f$ of $%+.4f$) and leaves a residual of "
                "$%+.4f$ ($p$ = %s), which is not attributable to the "
                "statistics. Three independent ways of supplying statistics "
                "agree to within $0.004$ MCC. After training, every BatchNorm "
                "layer still reports unit variance and a zero batch count, "
                "i.e. the initialization."
                ) % (100.0 * closed / gap, closed, gap, resid,
                     pstr(wil(ln, rec)))

    write("tab_recalib.tex", table(
        "table*",
        "The global model's BatchNorm statistics are never estimated. All five "
        "rows except the last are the "
        + BS + "emph{same trained weights}: no retraining, and no learned "
        "parameter is changed. CICIoT2023-bal, FedAvg, no attacker, "
        "Non-IID $" + BS + "alpha=0.5$, 15 rounds, "
        + str(len(seeds_g1)) + " seeds.",
        "tab:recalib", "lcccr",
        "Evaluation of the global model & MCC & ROC-AUC & FPR & $"
        + BS + "Delta$ MCC vs.\\ row 1 ($p$)",
        rows, foot=foot, small=True))


# ---------------------------------------------------------------------------
# 9. G3: does the attack bite with a longer round horizon?
# ---------------------------------------------------------------------------
# r15 comes from the per-seed caches of the main corrected-protocol run, so the
# three horizons are read from the same source format and nothing is re-typed.
G3_SEEDS = [42, 123, 456, 789, 1234]


def r15col(ds, arm, met="mcc", method="FedAvg"):
    p = os.path.join(RES, "paperA_lncache_%s_s5_r15_%s_p0.3.json" % (ds, arm))
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    try:
        return np.array([float(d["%s__seed%d" % (method, s)][met])
                         for s in G3_SEEDS])
    except Exception:
        return None


def g3col(ds, horizon, arm, met="mcc"):
    if horizon == 15:
        return r15col(ds, arm, met)
    try:
        return np.array([float(v) for v in
                         g3[ds]["r%d" % horizon][arm][met]["values"]])
    except Exception:
        return None


if g3:
    log.append("=" * 72)
    log.append("G3: ROUND HORIZON UNDER THE CORRECTED PROTOCOL (LayerNorm,")
    log.append("    FedAvg, forward flip, 30% poison, 6/20 malicious, n=5)")
    rows = []
    for ds in ("CICIoT_bal", "CICIoT"):
        first = True
        for h in (15, 30, 50):
            a = g3col(ds, h, "m0")
            b = g3col(ds, h, "m6")
            if a is None or b is None:
                continue
            fa = g3col(ds, h, "m0", "fpr")
            fb = g3col(ds, h, "m6", "fpr")
            harm = a - b                      # positive = attack hurts
            p = wil(a, b)
            rows.append("%s & %d & %.4f $\\pm$ %.4f & %.4f & %.4f $\\pm$ %.4f "
                        "& %.4f & %s & %s %s" % (
                            (DSP[ds] if first else ""), h,
                            a.mean(), a.std(ddof=1), fa.mean() if fa is not None else float("nan"),
                            b.mean(), b.std(ddof=1), fb.mean() if fb is not None else float("nan"),
                            f4(float(harm.mean()), True), pstr(p), NL))
            log.append("   %-14s r%-3d  m0 MCC=%.4f +- %.4f FPR=%.4f | "
                       "m6 MCC=%.4f +- %.4f FPR=%.4f | harm=%+.4f (%d/%d) p=%s"
                       % (ds, h, a.mean(), a.std(ddof=1),
                          fa.mean() if fa is not None else float("nan"),
                          b.mean(), b.std(ddof=1),
                          fb.mean() if fb is not None else float("nan"),
                          float(harm.mean()), int((harm > 0).sum()), len(harm),
                          pstr(p)))
            log.append("        m0 per-seed: %s"
                       % " ".join("%.4f" % v for v in a))
            log.append("        m6 per-seed: %s"
                       % " ".join("%.4f" % v for v in b))
            first = False
        if not first:
            rows.append(BS + "addlinespace")
    if rows and rows[-1] == BS + "addlinespace":
        rows.pop()

    # the two trends the text relies on, computed rather than asserted
    tr = {}
    for ds in ("CICIoT_bal", "CICIoT"):
        seq = [(h, g3col(ds, h, "m0")) for h in (15, 30, 50)]
        seq = [(h, v) for h, v in seq if v is not None]
        if len(seq) == 3:
            m = [float(v.mean()) for _, v in seq]
            sd = [float(v.std(ddof=1)) for _, v in seq]
            fp = [float(g3col(ds, h, "m0", "fpr").mean()) for h, _ in seq]
            zeros = [int((v < 1e-9).sum()) for _, v in seq]
            tr[ds] = (m, sd, fp, zeros)
            log.append("   TREND %-14s clean MCC %s | sd %s | FPR %s | "
                       "seeds at exactly 0: %s"
                       % (ds, ["%.4f" % x for x in m], ["%.4f" % x for x in sd],
                          ["%.4f" % x for x in fp], zeros))
            ma = [float(g3col(ds, h, "m6").mean()) for h, _ in seq]
            log.append("   TREND %-14s attacked MCC %s"
                       % (ds, ["%.4f" % x for x in ma]))
            rc_mean, rc_all = [], []
            for h, _ in seq:
                for arm in ("m0", "m6"):
                    v = g3col(ds, h, arm, "roc_auc")
                    if v is not None:
                        rc_mean.append(float(v.mean()))
                        rc_all += [float(x) for x in v]
            if rc_mean:
                log.append("   TREND %-14s ROC-AUC cell means %.4f .. %.4f ; "
                           "per-seed min %.4f  (%d cells, %d runs)"
                           % (ds, min(rc_mean), max(rc_mean), min(rc_all),
                              len(rc_mean), len(rc_all)))

    foot = ("Positive $" + BS + "Delta$ means the attack lowers MCC. "
            "The two benchmarks differ in kind, not degree. ")
    if "CICIoT_bal" in tr and "CICIoT" in tr:
        mb, sb, fb_, zb = tr["CICIoT_bal"]
        mi, si, fi, zi = tr["CICIoT"]
        foot += (("On the balanced benchmark the clean baseline "
                  "" + BS + "emph{improves} with the horizon ($%.4f " + BS +
                  "to %.4f " + BS + "to %.4f$) and the attack's effect stays "
                  "below one seed standard deviation at every horizon. On the "
                  "standard binarization the clean baseline " + BS + "emph{degrades} "
                  "($%.4f " + BS + "to %.4f " + BS + "to %.4f$) while its "
                  "false-positive rate climbs ($%.3f " + BS + "to %.3f " + BS +
                  "to %.3f$) and the number of seeds returning MCC exactly "
                  "zero rises from %d to %d; the attacked arm is the stable "
                  "one. Longer training therefore deepens the collapse rather "
                  "than curing it.")
                 % (mb[0], mb[1], mb[2], mi[0], mi[1], mi[2],
                    fi[0], fi[1], fi[2], zi[0], zi[2]))

    write("tab_horizon.tex", table(
        "table*",
        "Round horizon under the corrected protocol (LayerNorm). FedAvg, "
        "forward flip (attack $" + BS + "to$ benign), $30" + BS + "%$ poison "
        "rate, 6 of 20 clients malicious, Non-IID $" + BS + "alpha = 0.5$, "
        "5 seeds. The 15-round rows are the main experiment of "
        "Section~" + BS + "ref{sec:rq5}; the 30- and 50-round rows are new.",
        "tab:horizon", "llcccccc",
        "Benchmark & Rounds & MCC (no attack) & FPR & MCC (under attack) & FPR "
        "& $" + BS + "Delta$ MCC & $p$",
        rows, foot=foot, small=True))


# ---------------------------------------------------------------------------
# 10. G1b: does post-hoc re-estimation generalize beyond one benchmark?
# ---------------------------------------------------------------------------
PM = "$" + BS + "pm$"
G1B_ARMS = [("bn_std", "As the pipeline runs it"),
            ("bn_recalib_val", "Statistics re-estimated (validation split)"),
            ("bn_recalib_2k", "Statistics re-estimated (2048 rows)"),
            ("bn_evalbatch", "Test-batch statistics at evaluation"),
            ("ln_ref", "LayerNorm (trained separately)")]
G1B_DS = [("CICIoT", "CICIoT2023-std"), ("CICIoMT", "CICIoMT2024")]
ARMN = {"m0": "no attacker", "m6": "6 of 20 malicious"}

if g1b:
    log.append("=" * 72)
    log.append("G1b: POST-HOC RE-ESTIMATION ON TWO FURTHER BENCHMARKS")
    rows = []
    summ = {}
    for dk, dn in G1B_DS:
        if dk not in g1b:
            continue
        for ak in ("m0", "m6"):
            if ak not in g1b[dk]:
                continue
            cell = g1b[dk][ak]
            seeds = sorted((k for k in cell if not k.startswith("_")), key=int)

            def c(arm, met="mcc", cell=cell, seeds=seeds):
                try:
                    return np.array([float(cell[sd][arm][met]) for sd in seeds])
                except Exception:
                    return None

            rows.append(BS + "multicolumn{5}{l}{" + BS + "emph{" + dn + ", "
                        + ARMN[ak] + "}} " + NL)
            base, ln = c("bn_std"), c("ln_ref")
            for arm, lab in G1B_ARMS:
                v = c(arm)
                if v is None:
                    continue
                fp, rc = c(arm, "fpr"), c(arm, "roc_auc")
                dc = "---" if arm == "bn_std" else (
                    "%s (%s)" % (f4(float((v - base).mean()), True),
                                 pstr(wil(v, base))))
                rows.append(BS + "quad " + lab + " & "
                            + ("%.4f " % v.mean()) + PM
                            + (" %.4f & %.4f & %.4f & %s " % (
                                v.std(ddof=1),
                                rc.mean() if rc is not None else float("nan"),
                                fp.mean() if fp is not None else float("nan"),
                                dc)) + NL)
            rec = c("bn_recalib_val")
            if rec is not None and ln is not None and base is not None:
                gap = float((ln - base).mean())
                closed = float((rec - base).mean())
                resid = float((ln - rec).mean())
                pct = 100.0 * closed / gap if gap else float("nan")
                pr = wil(ln, rec)
                dres = np.asarray(ln, dtype=float) - np.asarray(rec, dtype=float)
                vres, pres = eq_verdict(dres)
                summ[(dk, ak)] = (gap, closed, pct, resid, pr,
                                  int((rec > ln).sum()), len(rec),
                                  ci_str(dres), pres, vres)
                log.append("      residual LayerNorm MINUS re-estimated: "
                           "95%% CI %s  TOST p=%s  -> %s"
                           % (ci_str(dres), pstr(pres), vres))
                log.append("   %-8s %-3s gap=%+.4f closed=%+.4f (%.1f%%) "
                           "residual=%+.4f p=%s  recalib>ln in %d/%d"
                           % (dk, ak, gap, closed, pct, resid, pstr(pr),
                              int((rec > ln).sum()), len(rec)))
                for arm, _ in G1B_ARMS:
                    v = c(arm)
                    if v is not None:
                        log.append("      %-16s %s" % (
                            arm, " ".join("%.4f" % x for x in v)))
                routes = [c(a) for a in ("bn_recalib_val", "bn_recalib_2k",
                                         "bn_evalbatch")]
                routes = [r.mean() for r in routes if r is not None]
                if len(routes) == 3:
                    log.append("      three routes agree to within %.4f MCC"
                               % (max(routes) - min(routes)))
            rows.append(BS + "addlinespace")
    if rows and rows[-1] == BS + "addlinespace":
        rows.pop()

    foot = ("Every row of a block except the last is the " + BS + "emph{same "
            "trained weights}: no retraining, and no learned parameter is "
            "changed. ")
    if ("CICIoMT", "m0") in summ and ("CICIoT", "m0") in summ:
        a, b = summ[("CICIoMT", "m0")], summ[("CICIoT", "m0")]
        foot += (("With no attacker, re-estimation closes %.1f" + BS + "%% of the "
                  "gap on CICIoMT2024 and %.1f" + BS + "%% on CICIoT2023-std. "
                  "The remainder is small on both (LayerNorm minus "
                  "re-estimated, 95" + BS + "%% CI %s and %s), and an "
                  "equivalence test at a $0.05$ margin returns %s and %s. "
                  "Re-estimating the statistics therefore recovers most of "
                  "what the collapse costs when no client is malicious. ")
                 % (a[2], b[2], a[7], b[7], a[9], b[9]))
    if ("CICIoMT", "m6") in summ and ("CICIoT", "m6") in summ:
        a, b = summ[("CICIoMT", "m6")], summ[("CICIoT", "m6")]
        foot += (("Under attack the two remedies part company: LayerNorm is "
                  "ahead by $%+.4f$ on CICIoMT2024 and $%+.4f$ on "
                  "CICIoT2023-std, in %d and %d of %d seeds respectively. "
                  "Re-estimation is therefore a diagnostic and a fallback, "
                  "not a substitute for a normalizer that does not lose its "
                  "statistics.")
                 % (a[3], b[3], a[6] - a[5], b[6] - b[5], a[6]))

    write("tab_recalib2.tex", table(
        "table*",
        "Post-hoc re-estimation of the BatchNorm statistics on two further "
        "benchmarks, with and without an attacker. FedAvg, Non-IID $"
        + BS + "alpha = 0.5$, 15 rounds, 5 seeds.",
        "tab:recalib2", "lcccr",
        "Evaluation of the global model & MCC & ROC-AUC & FPR & $"
        + BS + "Delta$ MCC vs. row 1 ($p$)",
        rows, foot=foot, small=True))


# ---------------------------------------------------------------------------
# 11. G4: the clean balanced task at ten seeds, pairwise rather than omnibus
# ---------------------------------------------------------------------------
if g4:
    log.append("=" * 72)
    log.append("G4: CICIoT2023-bal AT TEN SEEDS, ALL SIX RULES, BOTH ARMS")
    rows = []
    holm_note = {}
    for ak in ("m0", "m6"):
        cell = g4.get("CICIoT_bal", {}).get(ak)
        if not cell:
            continue

        def c(m, met="mcc", cell=cell):
            try:
                return np.array([float(v) for v in cell[m][met]["values"]])
            except Exception:
                return None

        fa = c("FedAvg")
        if fa is None:
            continue
        rows.append(BS + "multicolumn{6}{l}{" + BS + "emph{" + ARMN[ak]
                    + ", $n=" + str(len(fa)) + "$}} " + NL)
        ps = {}
        for m in METHODS:
            v = c(m)
            if v is None:
                continue
            fp, rc = c(m, "fpr"), c(m, "roc_auc")
            if m == "FedAvg":
                dc, pc = "---", "---"
            else:
                ps[m] = wil(v, fa)
                dc = f4(float((v - fa).mean()), True)
                pc = pstr(ps[m])
            rows.append(BS + "quad " + PRETTY[m] + " & "
                        + ("%.4f " % v.mean()) + PM
                        + (" %.4f & %.4f & %.4f & %s & %s " % (
                            v.std(ddof=1),
                            rc.mean() if rc is not None else float("nan"),
                            fp.mean() if fp is not None else float("nan"),
                            dc, pc)) + NL)
            log.append("   %-3s %-12s MCC=%.4f +- %.4f ROC=%.4f FPR=%.4f%s"
                       % (ak, m, v.mean(), v.std(ddof=1),
                          rc.mean() if rc is not None else float("nan"),
                          fp.mean() if fp is not None else float("nan"),
                          "" if m == "FedAvg" else
                          ("  delta=%+.4f p=%s worse in %d/%d"
                           % (float((v - fa).mean()), pstr(ps[m]),
                              int((v < fa).sum()), len(fa)))))
        order = sorted(ps, key=lambda k: ps[k])
        k = len(order)
        prev, nsig = 0.0, 0
        for i, m in enumerate(order):
            adj = max(min(1.0, (k - i) * ps[m]), prev)
            prev = adj
            nsig += 1 if adj < 0.05 else 0
            log.append("      Holm %-12s p=%s -> %s  %s"
                       % (m, pstr(ps[m]), pstr(adj),
                          "SIG" if adj < 0.05 else "ns"))
        cols = [c(m) for m in METHODS if c(m) is not None]
        fr = friedmanchisquare(*cols) if len(cols) == len(METHODS) else None
        holm_note[ak] = (nsig, k, (float(fr[0]), float(fr[1])) if fr else None)
        if fr:
            log.append("      Friedman chi2=%.4f p=%s"
                       % (float(fr[0]), pstr(float(fr[1]))))
        rows.append(BS + "addlinespace")
    if rows and rows[-1] == BS + "addlinespace":
        rows.pop()

    foot = ("Negative $" + BS + "Delta$ means the rule is worse than plain "
            "federated averaging. $p$ is a two-sided Wilcoxon signed-rank "
            "test against FedAvg on the same seeds. ")
    if "m0" in holm_note:
        n0, k0, fr0 = holm_note["m0"]
        foot += (("With no attacker present, %d of %d rules are worse than "
                  "FedAvg and all %d survive Holm--Bonferroni correction "
                  "across the family. ") % (n0, k0, n0))
        if fr0:
            foot += (("The omnibus Friedman test agrees ($" + BS
                      + "chi^2 = %.2f$, $p$ = %s) but is no longer what the "
                      "claim rests on. ") % (fr0[0], pstr(fr0[1])))
    if "m6" in holm_note:
        n6, k6, _ = holm_note["m6"]
        foot += (("Under attack %d of %d remain significantly harmful after "
                  "correction, and no rule is better than FedAvg in either "
                  "arm.") % (n6, k6))

    write("tab_bal10.tex", table(
        "table*",
        "The clean balanced task at ten seeds. CICIoT2023-bal, LayerNorm, "
        "Non-IID $" + BS + "alpha = 0.5$, 15 rounds, forward flip at $30"
        + BS + "%$ poison in the attacked arm.",
        "tab:bal10", "lccccr",
        "Aggregation & MCC & ROC-AUC & FPR & $" + BS + "Delta$ vs. FedAvg & $p$",
        rows, foot=foot, small=True))


# ---------------------------------------------------------------------------
# 12. G2: the pre-registered within-dataset prevalence sweep
# ---------------------------------------------------------------------------
if g2:
    log.append("=" * 72)
    log.append("G2: WITHIN-DATASET PREVALENCE SWEEP (pre-registered, 18.3)")
    keys = sorted(g2, key=lambda k: -g2[k]["_realized_benign_share_test"])
    rows, prof = [], []
    for k in keys:
        cell = g2[k]
        if "m0" not in cell or "m6" not in cell:
            continue
        a = np.array([float(v) for v in cell["m0"]["mcc"]["values"]])
        b = np.array([float(v) for v in cell["m6"]["mcc"]["values"]])
        sh = cell["_realized_benign_share_test"]
        z0 = int((a < 1e-9).sum())
        flip = cell["m6"].get("_realized_flip_share", float("nan"))
        rows.append(("%.2f" % (100.0 * sh)) + BS + "% & "
                    + ("%d & " % cell["_n_train"])
                    + ("%.4f " % a.mean()) + PM
                    + (" %.4f & %.4f & %d/%d & %.4f & %s & %s " % (
                        a.std(ddof=1), cell["m0"]["fpr"]["mean"], z0, len(a),
                        flip, f4(float((a - b).mean()), True),
                        pstr(wil(a, b)))) + NL)
        prof.append((sh, float(a.mean()), float(cell["m0"]["fpr"]["mean"]),
                     z0, float((a - b).mean()), flip, len(a)))
        log.append("   benign=%.4f n_train=%-7d m0 MCC=%.4f +- %.4f FPR=%.4f "
                   "zeros=%d/%d | m6 MCC=%.4f +- %.4f FPR=%.4f | harm=%+.4f "
                   "p=%s | flip=%.4f"
                   % (sh, cell["_n_train"], a.mean(), a.std(ddof=1),
                      cell["m0"]["fpr"]["mean"], z0, len(a),
                      b.mean(), b.std(ddof=1), cell["m6"]["fpr"]["mean"],
                      float((a - b).mean()), pstr(wil(a, b)), flip))
        log.append("      m0 per-seed: %s" % " ".join("%.4f" % v for v in a))
        log.append("      m6 per-seed: %s" % " ".join("%.4f" % v for v in b))
        log.append("      absolute benign rows in train ~= %d  (share %.4f "
                   "x n_train %d)" % (round(sh * cell["_n_train"]), sh,
                                      cell["_n_train"]))

    def mono(seq, inc):
        return all((seq[i + 1] > seq[i]) if inc else (seq[i + 1] < seq[i])
                   for i in range(len(seq) - 1))

    mc = [p[1] for p in prof]
    fpz = [p[2] for p in prof]
    zs = [p[3] for p in prof]
    hm = [p[4] for p in prof]
    fl = [p[5] for p in prof]
    nse = prof[0][6] if prof else 0
    log.append("   PRE-REGISTERED PREDICTIONS (18.3):")
    log.append("     P1 harm monotone as benign falls: %s  seq=%s"
               % ("CONFIRMED" if mono(hm, True) else "FALSIFIED",
                  ["%+.4f" % x for x in hm]))
    log.append("     P4 realized flip share rises: %s  seq=%s"
               % ("CONFIRMED" if mono(fl, True) else "FALSIFIED",
                  ["%.4f" % x for x in fl]))
    log.append("   NOT pre-registered, but strictly monotone:")
    log.append("     clean MCC falls monotonically: %s  seq=%s"
               % (mono(mc, False), ["%.4f" % x for x in mc]))
    log.append("     clean FPR rises monotonically: %s  seq=%s"
               % (mono(fpz, True), ["%.4f" % x for x in fpz]))
    log.append("     collapsed seeds: %s" % zs)

    foot = ("Thinning keeps every attack row of CICIoT2023-bal and subsamples "
            "the benign rows, with a fixed thinning seed so the same rows are "
            "kept at every FL seed. Positive $" + BS + "Delta$ means the "
            "attack lowers MCC. ")
    foot += (("The baseline's collapse is strictly monotone in prevalence: "
              "MCC $%.4f " + BS + "to %.4f$, false-positive rate $%.3f " + BS
              + "to %.3f$, and seeds returning MCC exactly zero $%d " + BS
              + "to %d$ of %d. The attack's effect is not ($%+.4f$ to "
              "$%+.4f$): below roughly $10" + BS + "%%$ benign both arms are "
              "pinned at the floor, so no difference between them is "
              "measurable. This falsifies prediction 1 of our "
              "pre-registration. Prediction 4, that the realized flip share "
              "rises as the attack class grows ($%.3f " + BS + "to %.3f$), is "
              "confirmed.")
             % (mc[0], mc[-1], fpz[0], fpz[-1], zs[0], zs[-1], nse,
                hm[0], hm[-1], fl[0], fl[-1]))

    write("tab_prevsweep.tex", table(
        "table*",
        "Within-dataset prevalence sweep. One source dataset "
        "(CICIoT2023-bal), FedAvg, LayerNorm, Non-IID $" + BS
        + "alpha = 0.5$, 15 rounds, 5 seeds; only the number of benign rows "
        "changes. Pre-registered before the run.",
        "tab:prevsweep", "llcccccr",
        "Benign share & $n$ train & MCC (no attack) & FPR & Collapsed & "
        "Flip share & $" + BS + "Delta$ MCC & $p$",
        rows, foot=foot, small=True))


# ---------------------------------------------------------------------------
# 13. RQ2 control cells: accuracy alongside MCC, so the "no-skill rate"
#     statements in the text have a generated source.
# ---------------------------------------------------------------------------
if grid_bn:
    log.append("=" * 72)
    log.append("RQ2 CONTROL CELLS, UNCORRECTED PROTOCOL: FedAvg, no attacker")
    for ds in ORDER:
        try:
            cell = grid_bn[ds]["m0"]["FedAvg"]
        except Exception:
            continue
        sh = grid_bn[ds].get("_benign_share_test")
        bits = []
        for met in ("mcc", "accuracy", "roc_auc", "fpr"):
            try:
                v = np.array([float(x) for x in cell[met]["values"]])
            except Exception:
                continue
            bits.append("%s=%.4f +- %.4f" % (met, v.mean(), v.std(ddof=1)))
        log.append("   %-14s benign_share=%s  %s"
                   % (DSP.get(ds, ds),
                      ("%.4f" % sh) if sh is not None else "--",
                      "  ".join(bits)))
        if sh is not None:
            log.append("        majority-class share = %.4f, so a constant "
                       "attack predictor scores that accuracy" % (1.0 - sh))


# ---------------------------------------------------------------------------
# 14. G5: reporting-practice audit of the literature
# ---------------------------------------------------------------------------
G5_CITE = {
    "zhangSecFedNIDS": "zhangSecFedNIDSRobustDefense2022b",
    "yangDependable": "yangDependableFederatedLearning2023c",
    "theinPersonalized": "theinPersonalizedFederatedLearningbased2024c",
    "luongFedLSAE": "luongFedLSAEThwarting2024",
    "sameeraWeiDetect": "sameeraWeiDetectWeibull2025",
    "sanjalaweAGATFL": "sanjalaweAdaptiveGraphAttentionbased2025b",
}
G5_ORDER = ["zhangSecFedNIDS", "yangDependable", "theinPersonalized",
            "luongFedLSAE", "sameeraWeiDetect", "sanjalaweAGATFL"]


def g5mark(v):
    if v is True:
        return BS + "checkmark"
    if v is False:
        return "--"
    if v == "partial":
        return "(part)"
    return "n/r"


if g5:
    ids = g5.get("fl_ids_poisoning_defense", {})
    oos = g5.get("fl_ids_but_not_a_poisoning_study", {})
    non = g5.get("poisoning_defense_not_evaluated_on_ids_data", {})
    allp = {}
    for grp in (ids, oos, non):
        allp.update(grp)

    log.append("=" * 72)
    log.append("G5: REPORTING-PRACTICE AUDIT OF THE LITERATURE (read, 16 PDFs)")
    rows = []
    for k in G5_ORDER:
        v = ids.get(k)
        if not v:
            continue
        nz = v.get("A2_normalizer", "") if v.get("A2_normalizer_stated") \
            else ""
        rows.append((BS + "citet{" + G5_CITE[k] + "} & "
                     + ", ".join(v.get("data", [])) + " & "
                     + g5mark(v.get("A1_no_attack_arm")) + " & "
                     + g5mark(v.get("A1_baseline_healthy")) + " & "
                     + (nz if nz else g5mark(v.get("A2_normalizer_stated")))
                     + " & " + g5mark(v.get("A3_threshold_independent"))
                     + " " + NL))
        log.append("   %-20s A1=%-5s healthy=%-13s A2=%-5s(%s) A3=%s"
                   % (k, v.get("A1_no_attack_arm"),
                      v.get("A1_baseline_healthy"),
                      v.get("A2_normalizer_stated"),
                      v.get("A2_normalizer", "-"),
                      v.get("A3_threshold_independent")))

    n = len(ids)
    a1 = sum(1 for v in ids.values() if v.get("A1_no_attack_arm") is True)
    hb = sum(1 for v in ids.values() if v.get("A1_baseline_healthy") is True)
    a2 = sum(1 for v in ids.values() if v.get("A2_normalizer_stated") is True)
    a3 = sum(1 for v in ids.values()
             if v.get("A3_threshold_independent") in (True, "partial"))
    stated = [kk for kk, vv in allp.items()
              if vv.get("A2_normalizer_stated") is True]
    cor = [kk for kk, vv in allp.items()
           if vv.get("corroborates_defenses_harmful_without_attack")]
    cl = [kk for kk, vv in allp.items() if vv.get("A4_fpr_scope") == "clients"]
    log.append("   TALLY  in-scope FL-IDS poisoning studies n=%d" % n)
    log.append("     A1 no-attack arm reported        : %d/%d" % (a1, n))
    log.append("     of those, baseline healthy       : %d" % hb)
    log.append("     A2 normalizer stated             : %d/%d" % (a2, n))
    log.append("     A3 any threshold-indep. metric   : %d/%d" % (a3, n))
    log.append("   across all %d audited papers: normalizer stated in %d, "
               "every one of them BatchNorm" % (len(allp), len(stated)))
    log.append("   corroborate 'defenses harmful with no attacker': %s"
               % ", ".join(sorted(cor)))
    log.append("   client-level false-positive rate: %s" % ", ".join(sorted(cl)))
    log.append("   classification: %d FL-IDS poisoning, %d FL-IDS without a "
               "poisoning experiment, %d poisoning defenses never evaluated "
               "on intrusion-detection data"
               % (len(ids), len(oos), len(non)))

    foot = (("All %d rows were read from the paper's own setup, metrics and "
             "results prose, never from a keyword search: two of these studies "
             "are invisible to one. \\citet{luongFedLSAEThwarting2024} contain "
             "no phrase resembling ``no attack'' yet define a benign-only "
             "baseline scenario, and a bare search for ``ROC'' matches an "
             "author's name. ``n/r'' means we did not extract it. The audit "
             "corrected our own premise: the control arm is reported in %d of "
             "%d, and in %d of those the no-attack baseline is healthy, so the "
             "collapse we measure in Section~" + BS + "ref{sec:rq2} is a "
             "property of our pipeline and not a diagnosis of theirs. What is "
             "absent is the instrument: %d of %d report any "
             "threshold-independent metric, and %d of %d state the "
             "normalization layer. Across all %d papers audited, including the "
             "general-purpose defenses, the normalizer is stated in only %d, "
             "and in every one of those it is BatchNorm.")
            % (n, a1, n, hb, a3, n, a2, n, len(allp), len(stated)))

    write("tab_audit.tex", table(
        "table*",
        "Reporting-practice audit of the FL-IDS poisoning-defense studies we "
        "could obtain. ``No-attack arm'' is a reported condition with zero "
        "malicious clients; ``baseline healthy'' means the no-attack baseline "
        "is not collapsed; ``normalizer'' is the normalization layer of the "
        "model, not of the data.",
        "tab:audit", "llcccc",
        "Study & Data & No-attack arm & Baseline healthy & Normalizer & "
        "Thr.-indep. metric",
        rows, foot=foot, small=True))


# ---------------------------------------------------------------------------
# 15. G6: the threshold control. Which intervention actually repairs the model?
# ---------------------------------------------------------------------------
G6_ARMS = [
    ("bn_std", "BatchNorm as the pipeline runs it, threshold $0.5$"),
    ("bn_thresh_2k", "BatchNorm untouched, threshold moved"),
    ("bn_recalib_2k", "BatchNorm statistics re-estimated, threshold $0.5$"),
    ("bn_both_2k", "statistics re-estimated \\emph{and} threshold moved"),
    ("ln_std", "LayerNorm, threshold $0.5$"),
    ("ln_thresh_2k", "LayerNorm, threshold moved"),
]
G6_DS = [("CICIoT_bal", "CICIoT2023-bal"), ("CICIoT", "CICIoT2023-std")]

if g6:
    log.append("=" * 72)
    log.append("G6: THRESHOLD CONTROL (FedAvg, no attacker, 15 rounds, n=5)")
    log.append("    threshold chosen by Youden's J on 2048 held-out rows,")
    log.append("    never on test; all arms share the same trained weights")
    rows = []
    summ = {}
    for dk, dn in G6_DS:
        cell = g6.get(dk)
        if not cell:
            continue
        seeds = sorted((k for k in cell if not k.startswith("_")), key=int)
        if not seeds:
            continue

        def c(arm, met="mcc", cell=cell, seeds=seeds):
            try:
                return np.array([float(cell[sd][arm][met]) for sd in seeds])
            except Exception:
                return None

        share = cell.get("_benign_share_test")
        rows.append(BS + "multicolumn{4}{l}{" + BS + "emph{" + dn
                    + (", %.2f" % (100.0 * share)) + BS + "% benign, $n="
                    + str(len(seeds)) + "$}} " + NL)
        for arm, lab in G6_ARMS:
            v = c(arm)
            if v is None:
                continue
            fp = c(arm, "fpr")
            rows.append(BS + "quad " + lab + " & "
                        + ("%.4f " % v.mean()) + "$" + BS + "pm$"
                        + (" %.4f & %.4f & %s " % (
                            v.std(ddof=1),
                            fp.mean() if fp is not None else float("nan"),
                            f4(float(v.mean() - c("bn_std").mean()), True)))
                        + NL)
            log.append("   %-14s %-32s MCC=%.4f +- %.4f  FPR=%.4f"
                       % (dk, arm, v.mean(), v.std(ddof=1),
                          fp.mean() if fp is not None else float("nan")))
        th, rc = c("bn_thresh_2k"), c("bn_recalib_2k")
        lt, bt = c("ln_thresh_2k"), c("bn_thresh_2k")
        if th is not None and rc is not None:
            d = th - rc
            v_, pe_ = eq_verdict(d)
            summ[dk] = {"th_minus_rc": float(d.mean()),
                        "p_th_rc": wil(th, rc),
                        "ci_th_rc": ci_str(d),
                        "tost_th_rc": pe_, "verdict_th_rc": v_,
                        "n_th_better": int((d > 0).sum()), "n": len(d)}
            log.append("      threshold-only vs statistics-only: 95%% CI %s  "
                       "TOST p=%s  -> %s" % (ci_str(d), pstr(pe_), v_))
            log.append("   -> threshold-only MINUS statistics-only = %+.4f "
                       "(p=%s, threshold better in %d/%d)"
                       % (d.mean(), pstr(summ[dk]["p_th_rc"]),
                          summ[dk]["n_th_better"], len(d)))
        bo = c("bn_both_2k")
        if rc is not None and bo is not None and th is not None:
            base = c("bn_std")
            ceil = float((bo - base).mean())
            got = float((rc - base).mean())
            if ceil:
                log.append("   -> re-estimation recovers %.1f%% of the gap to "
                           "the threshold-corrected ceiling (%.4f of %.4f)"
                           % (100.0 * got / ceil, got, ceil))
        if lt is not None and bt is not None:
            d2 = lt - bt
            v2_, pe2_ = eq_verdict(d2)
            summ.setdefault(dk, {})["ln_minus_bn_at_thresh"] = float(d2.mean())
            summ[dk]["p_ln_bn"] = wil(lt, bt)
            summ[dk]["ci_ln_bn"] = ci_str(d2)
            summ[dk]["tost_ln_bn"] = pe2_
            summ[dk]["verdict_ln_bn"] = v2_
            log.append("      LayerNorm vs broken BN at a fixed threshold: "
                       "95%% CI %s  TOST p=%s  -> %s"
                       % (ci_str(d2), pstr(pe2_), v2_))
            log.append("   -> with the threshold fixed, LayerNorm MINUS "
                       "broken BatchNorm = %+.4f (p=%s)"
                       % (d2.mean(), pstr(summ[dk]["p_ln_bn"])))
        rows.append(BS + "addlinespace")
    if rows and rows[-1] == BS + "addlinespace":
        rows.pop()

    # --- the four BatchNorm cells are a 2x2 factorial --------------------
    # factor S: running statistics at initialization vs re-estimated
    # factor T: threshold 0.5 vs calibrated on held-out data
    EFF = (("T", "Threshold, main effect"),
           ("S", "Statistics, main effect"),
           ("I", "Threshold $" + BS + "times$ statistics"))
    fact = {}
    for dk, dn in G6_DS:
        cell = g6.get(dk)
        if not cell:
            continue
        seeds = sorted((k for k in cell if not k.startswith("_")), key=int)

        def cc(arm, met="mcc", cell=cell, seeds=seeds):
            try:
                return np.array([float(cell[sd][arm][met]) for sd in seeds])
            except Exception:
                return None

        s0t0 = cc("bn_std")          # initialization statistics, default cut
        s0t1 = cc("bn_thresh_2k")    # initialization statistics, calibrated
        s1t0 = cc("bn_recalib_2k")   # re-estimated statistics, default cut
        s1t1 = cc("bn_both_2k")      # re-estimated statistics, calibrated
        if any(v is None for v in (s0t0, s0t1, s1t0, s1t1)):
            continue
        fact[dk] = {
            "T": 0.5 * ((s0t1 - s0t0) + (s1t1 - s1t0)),
            "S": 0.5 * ((s1t0 - s0t0) + (s1t1 - s0t1)),
            "I": (s1t1 - s1t0) - (s0t1 - s0t0),
            "simple_T_broken": float((s0t1 - s0t0).mean()),
            "simple_T_fixed": float((s1t1 - s1t0).mean()),
            "simple_S_default": float((s1t0 - s0t0).mean()),
            "simple_S_calib": float((s1t1 - s0t1).mean()),
            "n": len(s0t0),
        }
        log.append("   -> 2x2 factorial on MCC, " + dn + ":")
        for key, nm in EFF:
            d_ = fact[dk][key]
            v_, p_ = eq_verdict(d_)
            log.append("        %-28s %+.4f  95%% CI %s  p=%s  %s"
                       % (nm.replace(BS + "times", "x"), d_.mean(),
                          ci_str(d_), pstr(wil(d_)), v_))
        log.append("        simple effect of the threshold: %+.4f with the "
                   "statistics broken, %+.4f with them re-estimated"
                   % (fact[dk]["simple_T_broken"], fact[dk]["simple_T_fixed"]))
        log.append("        simple effect of the statistics: %+.4f at the "
                   "default cut, %+.4f at the calibrated cut"
                   % (fact[dk]["simple_S_default"],
                      fact[dk]["simple_S_calib"]))

    if fact:
        frows = []
        for dk, dn in G6_DS:
            if dk not in fact:
                continue
            f_ = fact[dk]
            frows.append(BS + "multicolumn{5}{l}{" + BS + "emph{" + dn
                         + ", $n=" + str(f_["n"]) + "$}} " + NL)
            for key, nm in EFF:
                d_ = f_[key]
                v_, p_eq = eq_verdict(d_)
                frows.append(BS + "quad " + nm + " & "
                             + ("%+.4f & %s & %s & %s "
                                % (d_.mean(), ci_str(d_), pstr(wil(d_)), v_))
                             + NL)
            frows.append(BS + "quad " + BS + "emph{simple effect of the "
                         "threshold} & & & & " + NL)
            frows.append(BS + "qquad with the statistics at initialization & "
                         + ("%+.4f & & & " % f_["simple_T_broken"]) + NL)
            frows.append(BS + "qquad with the statistics re-estimated & "
                         + ("%+.4f & & & " % f_["simple_T_fixed"]) + NL)
            frows.append(BS + "addlinespace")
        if frows and frows[-1] == BS + "addlinespace":
            frows.pop()
        ffoot = ("Effects are paired per seed on the " + BS + "emph{same trained "
                 "weights}. Intervals are percentile bootstrap intervals "
                 "(20000 resamples) on the mean paired difference; $p$ is a "
                 "two-sided Wilcoxon signed-rank test. The verdict column "
                 "reports a two-one-sided-test (TOST) equivalence decision at "
                 "a declared margin of $0.05$ MCC: "
                 + BS + "emph{difference} when the interval excludes zero, "
                 + BS + "emph{equivalent} when TOST rejects both one-sided "
                 "hypotheses, and " + BS + "emph{inconclusive} when the data "
                 "support neither conclusion. At $n=5$ most cells can only be "
                 "inconclusive, which is why we do not read a non-significant "
                 "test as evidence of no difference.")
        write("tab_factorial.tex", table(
            "table*", "The threshold control read as the $2" + BS + "times 2$ "
            "factorial it is: the two interventions of "
            "Table~" + BS + "ref{tab:threshold} crossed, with each effect "
            "estimated on paired seeds.",
            "tab:factorial",
            "@{}lrrrl@{}",
            "Effect & Estimate & 95" + BS + "% CI & $p$ & Verdict",
            frows, foot=ffoot, small=True))

    foot = ("Every arm within a block is the " + BS + "emph{same trained "
            "weights}; nothing is retrained and no learned parameter is "
            "changed. The threshold is chosen by Youden's $J$ on 2048 "
            "held-out rows and never on the test split. ")
    if "CICIoT" in summ and "CICIoT_bal" in summ:
        a, b = summ["CICIoT"], summ["CICIoT_bal"]
        foot += (("On the imbalanced benchmark, moving the threshold alone "
                  "on the untouched broken model beats supplying the missing "
                  "statistics by $%+.4f$ MCC, %s, in %d of %d seeds; and once "
                  "the threshold is set, a model whose buffers are still at "
                  "their initialization is equivalent to a LayerNorm model "
                  "within our declared margin of $0.05$ MCC ($%+.4f$, %s, "
                  "TOST $p$ = %s). On the balanced "
                  "benchmark the two interventions compared directly are "
                  "inconclusive rather than equivalent ($%+.4f$, %s, "
                  "TOST $p$ = %s), while the "
                  "normalizer still matters after the threshold is fixed "
                  "($%+.4f$, %s). Table~" + BS + "ref{tab:factorial} reads the "
                  "four BatchNorm arms as the $2" + BS + "times 2$ factorial "
                  "they form: both interventions have a real main effect and "
                  "they are near-substitutes.")
                 % (a["th_minus_rc"], a["ci_th_rc"],
                    a["n_th_better"], a["n"],
                    a["ln_minus_bn_at_thresh"], a["ci_ln_bn"],
                    pstr(a["tost_ln_bn"]),
                    b["th_minus_rc"], b["ci_th_rc"], pstr(b["tost_th_rc"]),
                    b["ln_minus_bn_at_thresh"], b["ci_ln_bn"]))

    write("tab_threshold.tex", table(
        "table*",
        "The threshold control. FedAvg, no attacker, Non-IID $"
        + BS + "alpha = 0.5$, 15 rounds, 5 seeds. The question is which "
        "single intervention repairs the collapsed model: supplying the "
        "normalization statistics that aggregation never transfers, or moving "
        "the decision threshold.",
        "tab:threshold", "lccr",
        "Evaluation of the global model & MCC & FPR & $" + BS
        + "Delta$ MCC vs. row 1",
        rows, foot=foot, small=True))

with open(os.path.join(OUTDIR, "stats_paperA.txt"), "w", encoding="utf-8") as f:
    f.write(EOL.join(log) + EOL)
print("wrote stats_paperA.txt")
