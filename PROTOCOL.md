# Paper A — Protocol (pre-registered 2026-11-28, before confirmatory results)

**Working title:** Class Imbalance, Not Poisoning: Re-examining the Evaluation of
Data-Poisoning Defenses in Federated Learning-Based Intrusion Detection

## 1. Core thesis
On the standard binarized CIC IoT benchmarks, the canonical evidence used to
motivate FL-IDS poisoning defenses (FedAvg collapsing to MCC ~ 0) is reproducible
**with zero attackers**. The reported "damage" and much of the reported "defense
benefit" are artifacts of extreme class imbalance and of threshold-sensitive
metrics, not of poisoning.

## 2. Research questions
- RQ1  What is the true class prevalence of the standard binarized CIC IoT
       benchmarks, and is it reported correctly in the literature?
- RQ2  Does unprotected FedAvg collapse (MCC ~ 0) in the ABSENCE of any attacker?
- RQ3  Do Byzantine-robust defenses retain their apparent advantage over FedAvg
       when no attacker is present (i.e. is the benefit attack-specific)?
- RQ4  Mechanism: how does class imbalance change the gradient-trajectory
       signature of a label-flipping client relative to an honest non-IID client?
- RQ6  Does the NOMINAL poisoning specification ("30% malicious x 0.3 poison
       rate") correspond to a stable realized poisoning intensity under
       Dirichlet non-IID partitioning?
- RQ5  Under a corrected protocol (balanced task + no-attack control +
       threshold-independent metrics), which defense benefits survive?

## 3. Primary hypotheses (locked)
- H1 (RQ2)  FedAvg MCC with 0 malicious clients on the imbalanced benchmark is
            statistically indistinguishable from its MCC under 30% label-flip.
- H2 (RQ3)  For each defense D, attack-specific benefit
            ASB(D) = [MCC(D)-MCC(FedAvg)]_attack - [MCC(D)-MCC(FedAvg)]_no-attack
            is NOT greater than zero on the imbalanced benchmark.
- H3 (RQ4)  Under heavy imbalance, malicious clients show HIGHER direction
            consistency and LOWER magnitude variability than honest clients
            (inverting the assumption of consistency-based defenses).

- H4 (RQ6)  Realized poisoning intensity (fraction of training labels actually
            flipped) varies by more than 2x across random seeds under the same
            nominal specification.
            MEASURED (2026-11-28, 5 seeds): CICIoT-std 3.62%-15.43% (mean 9.11%,
            4.3x spread); CICIoT-bal 1.18%-5.88% (mean 3.60%, 5x spread).
            => nominal rates are not comparable across seeds or across papers.

## 4. Metrics (locked, no post-hoc switching)
- Primary: MCC
- Threshold-independent: ROC-AUC, PR-AUC
- Secondary: Accuracy, F1, Precision, Recall
- Protocol diagnostics: realized flip count per client; trust/aggregation-weight
  ratio malicious:benign; per-feature z-separation (DCS, MSS, GDS, AV, TPD)
- FPR is reported with ONE definition only, stated explicitly, and separately
  from client-level exclusion rate (which is named "benign-exclusion rate").

## 5. Experimental grid
- Datasets:
  * CICIoT2023-std   (standard binarization; measured 97.66% attack)
  * CICIoT2023-bal   (this work; official per-class CSVs, exact 50/50, n=176,764)
  * CICIoMT-std      (measured 94.06% attack)  [generality check]
- Defenses: FedAvg, Multi-Krum, Trimmed Mean, FLTrust, FLAME, TABAD
- Arms: 0 malicious (control) and 6/20 = 30% malicious (label-flip, rate 0.3)
- FL: 20 clients, Dirichlet alpha=0.5, 3 local epochs, batch 256, lr 1e-3
- Seeds: fixed list, >= 5 for the grid, 10 for headline comparisons
- TABAD uses the configuration documented in its own Table 7.

## 6. Analysis plan
- Wilcoxon signed-rank on MCC, paired by seed; Friedman across defenses.
- ASB computed per seed, tested against 0 (one-sample Wilcoxon).
- Effect sizes reported; no metric or seed-count changes after seeing results.
- All negative results reported.

## 7. Deliverables
- Corrected balanced benchmark + build script (released)
- Evaluation protocol checklist for FL-IDS poisoning papers
- Full result tables incl. no-attack control for every defense

## 8. Known caveats to report honestly
- Under Dirichlet non-IID partitioning some malicious clients receive no
  attack-class samples, so realized poisoning intensity varies; we measure and
  report the realized flip count rather than assuming the nominal rate.
- The balanced task is a re-sampling of the official release, not new capture.


## 9. CONFIRMED EVIDENCE LOG (measured 2026-11-28)

### Central finding: threshold collapse, not poisoning damage
| setting | attackers | MCC | ROC-AUC |
|---|---|---|---|
| CICIoT-bal, centralized (same model) | - | 0.7192 | 0.9372 |
| CICIoT-std, centralized (same model) | - | 0.6554 | 0.9956 |
| CICIoT-bal, FedAvg non-IID, 15 rounds | 0 | 0.1283 | 0.8191 |
| CICIoT-bal, FedAvg non-IID, 50 rounds | 0 | 0.0375 | 0.8159 |
| CICIoMT-std, FedAvg non-IID, 15 rounds | 0 | 0.0261 | 0.9972 |
| CICIoMT-std, FedAvg non-IID, 15 rounds | 6 (30%) | 0.1362 | 0.9747 |

Interpretation: the model DISCRIMINATES well (ROC-AUC 0.82-0.997) but its
decision threshold degenerates under Dirichlet non-IID averaging, driving
MCC to ~0 WITH ZERO ATTACKERS. More rounds makes MCC worse, so this is not
an under-training artifact. Centralized training on identical data reaches
MCC 0.66-0.72, so it is not a data-quality or imbalance artifact.

Consequence: any defense that re-weights clients shifts this threshold and
appears to "restore" MCC without detecting anything. Measured for TABAD:
attack-specific benefit NEGATIVE on CICIoMT-std (-0.0949), i.e. its advantage
over FedAvg is LARGER with no attacker present.

### Alternative explanations eliminated
attack (no-attack control) / data quality (centralized) / imbalance (balanced
task) / under-training (50 rounds) / failure to learn (ROC-AUC).

### Recommended reporting requirements (paper deliverable)
1. Mandatory no-attack control arm for every defense.
2. Threshold-independent metrics (ROC-AUC, PR-AUC) alongside MCC/F1.
3. Report REALIZED poisoning intensity, not just the nominal rate.
4. State class prevalence per split; do not call a multi-class-balanced file
   "balanced" after binarization.
5. Report attack-specific benefit (interaction), not raw defense-vs-FedAvg gap.
6. One explicit definition of FPR; client-exclusion rate named separately.

## 10. AMENDMENT 1 (2026-11-28, after RQ2 confirmatory cell, before RQ3/RQ5)

**What changed:** the wording of the core thesis in Sec. 1, and the working
title. The research questions, hypotheses H1-H4 and locked metrics in Sec. 2-4
are UNCHANGED.

**Why:** the first confirmatory cell of the grid (CICIoT2023-bal, exactly 50/50,
0 malicious clients, FedAvg, 5 seeds, 15 rounds) gives
MCC = 0.0335 +- 0.1305, per-seed [0.257, 0.000, 0.000, -0.089, 0.000].
Three of five seeds collapse to MCC exactly 0, i.e. a constant (single-class)
predictor, on a perfectly BALANCED task with NO attacker. Class imbalance is
therefore NOT a necessary condition for the collapse.

**Revised thesis:** the collapse is a miscalibration of the decision threshold
produced by federated averaging under Dirichlet non-IID partitioning. It is
present with zero attackers and on balanced data, and it is invisible to
threshold-independent metrics (ROC-AUC 0.82-0.997). Class imbalance is an
AMPLIFIER and a MASK, not the cause: under 97.66% attack prevalence the same
degenerate predictor scores 0.9766 accuracy and so passes unnoticed.

**Revised working title:** "Threshold Collapse, Not Poisoning: A Confound in the
Evaluation of Data-Poisoning Defenses for Federated Learning-Based Intrusion
Detection"

This amendment is recorded before any RQ3/RQ5 (defense-benefit) cell was read,
so it cannot have been selected to favour a defense-ranking outcome.

## 11. STAGE-1 GRID RESULT (36/36 cells, 2026-11-28, 434 min)

### RQ2/RQ3 -- CONFIRMED, and stronger than anticipated
No-attack arm, mean MCC advantage of each defense over FedAvg (5 seeds):

| defense | CICIoT-bal | CICIoT-std | CICIoMT-std |
|---|---|---|---|
| Multi-Krum   | +0.0365 | +0.3783 | +0.5524 |
| TABAD        | +0.0159 | +0.1546 | +0.3251 |
| Trimmed Mean | +0.0025 | +0.1248 | +0.1596 |
| FLTrust      | -0.0335 | +0.1261 | +0.1424 |
| FLAME        | -0.0558 | +0.0381 | +0.0890 |

On both IMBALANCED benchmarks every defense beats FedAvg with ZERO attackers.

Friedman across the six aggregation rules, CICIoMT-std:
  no-attack arm chi2=20.45 p=0.0010 (SIGNIFICANT)
  attack arm    chi2=10.94 p=0.0525 (not significant)
=> the defense ranking is MORE separable without an attacker than with one.

Cleanest single exhibit: CICIoT-std, FedAvg, 0 attackers --
  MCC = 0.0000 +- 0.0000 in ALL FIVE seeds
  Accuracy = 0.9766 = exactly the majority-class share
  ROC-AUC = 0.9907
A perfect constant predictor that nevertheless ranks almost perfectly.

### RQ5 / H2 -- refined, and the refinement is informative
ASB mean (MCC), 5 seeds:
  CICIoT-bal : MultiKrum +0.264, FLTrust +0.141, TABAD +0.106, FLAME +0.101,
               TrimmedMean +0.090   -> ALL POSITIVE
  CICIoT-std : MultiKrum -0.187, TABAD -0.056, TrimmedMean -0.022,
               FLAME +0.044, FLTrust +0.139   -> mixed/negative
  CICIoMT-std: MultiKrum -0.179, FLAME -0.141, FLTrust -0.011,
               TABAD +0.064, TrimmedMean +0.099   -> mixed/negative

H2 ("ASB not greater than zero ON THE IMBALANCED BENCHMARK") SURVIVES.
New, unhypothesised result: on the BALANCED benchmark ASB is positive for all
five defenses. Interpretation: Byzantine-robust aggregation does provide a
genuine attack-specific benefit once the task is balanced; the standard
imbalanced benchmarks cannot separate that benefit from a re-weighting
artifact. This is a sharper claim than "defenses do not work".

### LIMITATION DISCOVERED (not post-hoc; a property of the test)
A two-sided Wilcoxon signed-rank test on n=5 paired samples has minimum
attainable p = 2/2^5 = 0.0625. At 5 seeds NO ASB result can reach p<0.05
regardless of effect size. Stage 2 therefore raises the headline comparisons to
10 seeds, as already specified in Sec. 5 of this protocol before any result was
seen. At n=10 the minimum attainable p is 0.00195.

### THIRD FINDING: measurement instability
Per-seed ASB spreads reach 1.36 MCC units (CICIoT-std Multi-Krum:
[-0.246, +0.322, -0.996, -0.374, +0.359]). Differences of 0.02-0.05 MCC, which
this literature routinely reports as improvements, are an order of magnitude
below the seed noise of these benchmarks.

## 12. STAGE-2 RESULT (10 seeds + Dirichlet sweep, 2026-11-29, 248 min)

### RQ3 at n=10 -- SIGNIFICANT on the imbalanced benchmark
CICIoMT-std, no-attack arm, Wilcoxon paired on MCC vs FedAvg (n=10):
| defense | mean diff | p |
|---|---|---|
| Multi-Krum   | +0.5312 | 0.0020 |
| TABAD        | +0.3580 | 0.0078 |
| FLTrust      | +0.1763 | 0.0156 |
| FLAME        | +0.1567 | 0.0156 |
| Trimmed Mean | +0.2057 | 0.0312 |
Friedman, no-attack arm: chi2=37.99 p<0.0001. Attack arm: chi2=19.03 p=0.0019.

### The double dissociation (central result)
|  | CICIoMT-std (imbalanced) | CICIoT2023-bal (balanced) |
|---|---|---|
| defense vs FedAvg, NO attacker | all five significant | none significant (p>0.15) |
| Friedman, NO attacker | p<0.0001 | p=0.5452 |
| ASB | ~0 or negative, none significant | positive; FLTrust p=0.0371 |

Reading: the imbalanced benchmark manufactures defense differences unrelated to
the attack; the balanced benchmark does not, and on it a genuine attack-specific
effect becomes measurable. This is a sharper and more useful claim than
"defenses do not work".

### AMENDMENT 2 -- the non-IID diagnosis is REFUTED by our own experiment
Dirichlet sweep, FedAvg, CICIoT2023-bal (exactly 50/50), 0 attackers, 5 seeds:
| partition | MCC | ROC-AUC | Accuracy |
|---|---|---|---|
| Dirichlet alpha=0.1 | 0.1190 +- 0.085 | 0.8573 | 0.5204 |
| Dirichlet alpha=0.5 | 0.0335 +- 0.131 | 0.8047 | 0.5115 |
| Dirichlet alpha=5.0 | 0.0302 +- 0.068 | 0.8359 | 0.5050 |
| IID                 | 0.0549 +- 0.076 | 0.8614 | 0.5083 |

The collapse is present under IID partitioning. Client heterogeneity is
therefore NOT the cause, and Amendment 1's wording ("produced by federated
averaging under Dirichlet non-IID partitioning") is WRONG and withdrawn.
The empirical claims of Amendment 1 are unaffected; only the attributed
mechanism was wrong.

Incidental finding: config.ModelConfig.batch_norm is dead config.
models/ids_model.py hardcodes nn.BatchNorm1d, so that flag has never had any
effect in any experiment in this project.

Next diagnostic (running): FedAvg on CICIoT2023-bal with no attacker under
{BatchNorm, no normalization, LayerNorm} x {IID, alpha=0.5}, to test whether
cross-client averaging of BatchNorm statistics is the cause and whether
LayerNorm is a sufficient remedy.

## 13. CAUSE IDENTIFIED (2026-11-29): cross-client averaging of BatchNorm statistics

FedAvg, CICIoT2023-bal (exactly 50/50), 0 malicious clients, 15 rounds, 5 seeds:

| partition | normalization | MCC | ROC-AUC | Accuracy |
|---|---|---|---|---|
| IID       | BatchNorm       | 0.0549 +- 0.0761 | 0.8614 | 0.5083 |
| IID       | none            | 0.7191 +- 0.0021 | 0.9381 | 0.8484 |
| IID       | LayerNorm       | 0.7182 +- 0.0032 | 0.9367 | 0.8513 |
| alpha=0.5 | BatchNorm       | 0.0335 +- 0.1305 | 0.8047 | 0.5115 |
| alpha=0.5 | none            | 0.7202 +- 0.0081 | 0.9371 | 0.8518 |
| alpha=0.5 | LayerNorm       | 0.7049 +- 0.0119 | 0.9348 | 0.8440 |

Findings:
1. CAUSE. Two independent replacements of BatchNorm (removal, and LayerNorm)
   both restore MCC from ~0.03-0.05 to ~0.70-0.72. The failure is specific to
   BatchNorm, whose running mean/variance buffers are averaged across clients
   that see different data.
2. NOT heterogeneity. The effect is as large under IID as under alpha=0.5.
3. NOT a capacity or data limit. The recovered MCC (0.7182-0.7202) matches the
   CENTRALIZED ceiling measured earlier with the same model and data (0.7192).
   Federated training reaches centralized performance once BatchNorm is removed.
4. THE INSTABILITY IS ALSO AN ARTIFACT. Seed standard deviation falls from
   0.1305 to 0.0021-0.0119, a 10-60x reduction. The seed noise that swamps this
   literature's reported effects is produced by the same defect.
5. SCALE OF THE CONSEQUENCE. Plain FedAvg with LayerNorm (MCC 0.705-0.719)
   outperforms EVERY Byzantine-robust defense measured under BatchNorm on the
   same benchmark (best: Multi-Krum 0.0996), by roughly 7x, with far lower
   variance and no robustness machinery at all.

Interpretation for the paper: the "poisoning damage" and the "defense benefit"
reported in this literature are both downstream of a normalization defect in
the standard pipeline. Client re-weighting partially compensates for corrupted
BatchNorm statistics, which is why any re-weighting rule appears to help, with
or without an attacker present.

Caveat to verify in stage 3: all of the above is the NO-ATTACK arm. Whether a
genuine attack-specific defense benefit appears once the confound is removed is
the pre-registered RQ5, now running as the LayerNorm grid
(results/paperA_grid_ln.json).

## 14. STAGE-3 RESULT (2026-11-29): RQ5 under the corrected protocol

Grid: LayerNorm in place of BatchNorm, everything else identical to stage 1
(3 datasets x {0,6} malicious x 6 methods x 5 seeds x 15 rounds).
Data: `results/paperA_grid_ln.json`. 36/36 cells COMPLETE (359.2 min).

### 14.1 The attack has no measurable effect on FedAvg

| dataset | benign share (test) | FedAvg MCC, 0 mal | FedAvg MCC, 6 mal | delta | Wilcoxon p | FPR 0 -> 6 mal |
|---|---|---|---|---|---|---|
| CICIoT_bal | 0.5000 | 0.7049 | 0.6994 | -0.0055 | 0.4375 | 0.064 -> 0.039 |
| CICIoMT    | 0.0594 | 0.9776 | 0.9838 | +0.0062 | 0.4375 | 0.027 -> 0.016 |
| CICIoT     | 0.0234 | 0.4582 | 0.6266 | **+0.1684** | 0.0625 | 0.729 -> 0.519 |

30% malicious clients at 30% label-flip intensity produce NO significant
degradation on any dataset. On the most imbalanced dataset the attack
**improves** FedAvg by +0.1684 MCC, in 5 of 5 seeds.

### 14.2 Mechanism: the attack is confounded with class rebalancing

The attack flips attack -> benign. On a dataset that is 97.66% attack, that
injects pseudo-benign labels and moves the training prior toward balance.
Realized intensity on CICIoT-std was 3.62-15.43% of all training labels
(mean 9.11%), which raises the effective benign share from ~2.3% to ~11%.

Prediction: the sign of the attack effect should track the direction in which
flipping moves the class prior. Confirmed in 3/3 datasets -- the effect is
monotone in benign share (-0.0055 at 50%, +0.0062 at 5.94%, +0.1684 at 2.34%),
and FPR falls under attack in all three, exactly as more benign-labeled
training data would predict.

So in the canonical FL-IDS benchmark configuration, "attack severity" and
"class rebalancing" are not separable. This is a second confound, independent
of the BatchNorm one.

### 14.3 No defense has an attack-specific benefit

ASB = [MCC(D) - MCC(FedAvg)]_attack - [MCC(D) - MCC(FedAvg)]_no-attack, paired per seed.

| defense | CICIoT_bal | CICIoMT | CICIoT |
|---|---|---|---|
| Multi-Krum  | +0.0048 (p=0.625) | -0.0074 (p=0.125) | -0.1724 (p=0.0625) |
| TrimmedMean | +0.0045 (p=0.438) | -0.0082 (p=0.0625) | -0.1662 (p=0.0625) |
| FLTrust     | +0.0074 (p=0.625) | -0.0066 (p=0.125) | -0.3258 (p=0.0625) |
| FLAME       | +0.2409 (p=0.313) | +0.0001 (p=1.000) | -0.0409 (p=0.625) |
| TABAD       | +0.0023 (p=0.625) | -0.0092 (p=0.188) | -0.1465 (p=0.0625) |

Not one ASB is significant at p<0.05. On CICIoT every ASB is strongly
NEGATIVE at the n=5 Wilcoxon floor (p=0.0625): under the corrected protocol
the defenses are relatively WORSE when attackers are present.

### 14.4 On a clean balanced task the defenses are net harmful

CICIoT_bal, 0 malicious: every defense is below plain FedAvg
(Multi-Krum -0.0253, TrimmedMean -0.0212, TABAD -0.0163, FLTrust -0.2326,
FLAME -0.3004), Friedman chi2=16.54 p=0.0055. FLTrust and FLAME additionally
carry FPR 0.518 / 0.544 versus FedAvg's 0.064.

### 14.5 Where defenses DO help, it is calibration, not robustness

CICIoT-std (2.34% benign) is the one place defenses show a large gain:
Multi-Krum +0.2728, TrimmedMean +0.2591, TABAD +0.2490 over FedAvg.
But the gain is LARGER with zero attackers (m0: +0.25 to +0.27) than under
attack (m6: +0.07 to +0.10; TABAD +0.1025, p=0.0625). FedAvg's FPR there is 0.729 -- a residual threshold problem that
LayerNorm does not fully fix at extreme prevalence, and which client
reweighting partially compensates. The benefit is real but it is not
robustness; it is prior correction, and it is obtained more cheaply by
fixing the threshold.

### 14.6 Net statement of the paper's result

Under the corrected protocol:
1. plain FedAvg + LayerNorm reaches the centralized ceiling (0.7049-0.7202 vs 0.7192);
2. the canonical label-flip attack causes no measurable harm, and on the most
   imbalanced benchmark it helps, because it rebalances the classes;
3. no Byzantine-robust defense, TABAD included, shows an attack-specific
   benefit on any dataset (all 15 ASB cells non-significant; on CICIoT all five
   are negative at the n=5 floor, TABAD -0.1465);
4. on a clean balanced task the defenses are significantly net harmful;
5. the only large apparent benefit is threshold correction under extreme
   prevalence, and it is present with zero attackers.

### 14.7 Caveats to report
- n=5 per cell. The Wilcoxon floor is p=0.0625, so no single cell can reach
  p<0.05; the 0.0625 entries are the strongest attainable evidence at n=5 and
  the 10-seed escalation is pre-registered for the cells the paper leads with.
- 15 rounds. Stage 1 established that 50 rounds is not better under BatchNorm;
  this has not been re-checked under LayerNorm.
- One attack family (label flip). The rebalancing confound in 14.2 is specific
  to attack -> benign flipping; a benign -> attack flip would move the prior the
  other way and is an obvious next cell.
- LayerNorm is one remedy, chosen because it removes cross-client statistics.
  Removing normalization entirely gave the same recovery (section 13), so the
  conclusion does not depend on LayerNorm specifically.

### 14.8 Final cell (completed 2026-11-29 09:23)
CICIoT | m6 | TABAD: MCC=0.7291 +- 0.0256, ROC-AUC=0.9954, Acc=0.9862, FPR=0.2037.
delta vs FedAvg +0.1025 (p=0.0625); ASB -0.1465 (p=0.0625).
Friedman on CICIoT m6: chi2=13.91, p=0.0162.
Grid complete: 36/36 cells, 359.2 min. No cell failed.

## 15. STAGE-4 RESULT (2026-11-29): reverse-direction flip, the symmetry test

Grid: LayerNorm, benign -> attack flip, CICIoT_bal + CICIoT, arm m6 only
(the m0 arm flips nothing, so stage 3's m0 cells are the correct shared
baseline), 6 methods x 5 seeds, 143.5 min, no failures.
Data: `results/paperA_grid_rev.json`.

### 15.1 The prediction holds, with the sign reversed

FedAvg MCC relative to the shared no-attack baseline:

| dataset | benign | no attack | FORWARD (atk->ben) | REVERSE (ben->atk) |
|---|---|---|---|---|
| CICIoT_bal | 50.00% | 0.7049 | -0.0055 (p=0.4375) | -0.0106 (p=0.3125) |
| CICIoT     |  2.34% | 0.4582 | **+0.1684** (p=0.0625, 5/5 seeds up) | **-0.1400** (p=0.1250, 4/5 seeds down) |

On the imbalanced benchmark the effect reverses sign when the flip direction
reverses. On the balanced benchmark, where both directions carry equal
intensity, both effects are small and negative, as predicted.

FedAvg FPR tracks the prior shift in every cell, both directions:

| dataset | no attack | FORWARD | REVERSE |
|---|---|---|---|
| CICIoT_bal | 0.0644 | 0.0387 (down) | 0.1109 (up) |
| CICIoT     | 0.7293 | 0.5191 (down) | 0.7973 (up) |

Six of six cells move in the direction that adding or removing benign-labelled
training data predicts. The rebalancing mechanism of section 14.2 is confirmed
in both directions.

### 15.2 The canonical attack direction is the harmless one

Realized intensity, same nominal specification (30% of clients, rate 0.3):
- CICIoT-std forward: 9.11% of all training labels flipped
- CICIoT-std reverse: **0.58%** -- a **15.7x** asymmetry
- CICIoT-bal either direction: 16.43% (symmetric, as expected at 50/50)

So on CICIoT-std the reverse flip alters 16x FEWER labels, yet:
- forward: all 5 seeds IMPROVE (0.4582 -> 0.6266)
- reverse: 4 of 5 seeds degrade, and **2 of 5 collapse to MCC exactly 0.000**
  (per-seed: 0.0000, 0.4988, 0.6197, 0.4725, 0.0000)

The forward flip never produces a collapse. The direction the literature uses
is the harmless one, and it is an order of magnitude stronger in label count
than the direction that actually breaks the model.

### 15.3 Under a genuinely damaging attack, ASB turns positive

CICIoT-std, reverse flip, ASB against the shared m0 baseline:
MultiKrum +0.1131 (p=0.1250), TrimmedMean +0.1223 (p=0.1875),
FLTrust +0.0755 (p=0.6250), FLAME +0.0991 (p=0.6250),
TABAD +0.1078 (p=0.0625). Friedman on the reverse m6 arm: chi2=16.49, p=0.0056.

All five signs flip from negative (forward flip) to positive. This is the sign
predicted if the defenses have genuine value against an attack that actually
damages the model. NONE reaches p<0.05, and at n=5 none can: the floor is
0.0625. This is therefore the single cell where the 10-seed escalation is
warranted, and it is the one place in this study where a defense benefit might
survive. It must be reported as a positive trend at the attainable floor, not
as a demonstrated benefit.

On CICIoT_bal the reverse-flip ASBs stay near zero and negative
(MultiKrum -0.0082, TrimmedMean -0.0158, FLTrust -0.0984, FLAME +0.0145,
TABAD -0.0208; all p>=0.3125; Friedman p=0.1185).

### 15.4 What this changes in the paper
1. Section 14.2's mechanism is now confirmed bidirectionally, including the
   FPR direction in 6/6 cells: this is no longer a single-direction
   correlation.
2. A new, constructive finding: future work should flip benign -> attack, or
   report realized intensity per direction, because the canonical direction
   is both weaker as damage and confounded as rebalancing.
3. An honest caveat that strengthens the paper's credibility: the defenses do
   show positive ASB under the damaging direction. We report the trend, state
   it is not significant at n=5, and name the 10-seed escalation as the
   warranted next experiment rather than claiming either outcome.

---

## 16. STAGE-5 RESULT: the 10-seed escalation (2026-11-29)

Pre-registered trigger: the protocol specifies "Seeds: fixed list, >= 5 for the
grid, 10 for headline comparisons". Stage 4 made CICIoT2023-std / reverse flip a
headline comparison, so the escalation was mandatory, not optional.

Cell: CICIoT2023-std, LayerNorm, Non-IID alpha=0.5, 15 rounds, 20 clients,
arms m0 (0 malicious) and m6rev (6 malicious, benign->attack), seeds
[42,123,456,789,1234,2024,7,99,555,888]. 162.5 min. 5-seed caches reused.
Raw: results/paperA_grid_rev10.json

### 16.1 The reverse direction is a genuine attack (new, at adequate power)

| aggregation | MCC m0 | MCC m6rev | delta | p |
|---|---|---|---|---|
| FedAvg | 0.3916 | 0.3066 | -0.0850 | **0.0273** |
| Multi-Krum | 0.7093 | 0.6338 | -0.0754 | 0.0840 |
| Trimmed mean | 0.6920 | 0.6063 | -0.0857 | **0.0059** |
| FLTrust | 0.5246 | 0.4514 | -0.0732 | **0.0156** |
| FLAME | 0.4966 | 0.4733 | -0.0232 | 0.4258 |
| Trajectory-based | 0.6387 | 0.6512 | +0.0126 | 0.5566 |

At n=5 the FedAvg effect was -0.1400 at p=0.1250. At n=10 it is -0.0850 at
p=0.0273. The harmlessness of the FORWARD direction is therefore not an
artefact of label flipping being weak in general; it is specific to the
direction the literature standardizes on.

### 16.2 Four of five 5-seed ASB effects do not survive

| aggregation | ASB n=5 | p | ASB n=10 | p | p_Holm |
|---|---|---|---|---|---|
| Multi-Krum | +0.1131 | 0.1250 | +0.0095 | 0.6250 | 1.0000 |
| Trimmed mean | +0.1223 | 0.1875 | -0.0007 | 0.9219 | 1.0000 |
| FLTrust | +0.0755 | 0.6250 | +0.0118 | 0.8457 | 1.0000 |
| FLAME | +0.0991 | 0.6250 | +0.0617 | 0.3223 | 1.0000 |
| Trajectory-based | +0.1078 | 0.0625 | **+0.0976** | **0.0273** | 0.1367 |

Holm across the family of five defenses tested. Nothing survives correction.

This is the paper's own power argument applied to the paper's own most
favourable result. Had stage 4 been published as a finding, four effects would
have been reported that five extra seeds erase.

### 16.3 The one surviving effect is our own method: how it is reported

The trajectory-based rule keeps ASB=+0.0976, p=0.0273, positive in 9/10 seeds.
It is also the ONLY rule whose MCC does not fall under the reverse attack and
the ONLY rule whose FPR does not rise (0.3956 -> 0.3775, vs FedAvg
0.7537 -> 0.8058).

Decision: reported as NOT ESTABLISHED. Reasons stated in the manuscript:
(a) Holm-adjusted p = 0.1367; (b) one cell, one benchmark, one flip direction;
(c) it is the authors' own defense and must meet the standard the paper demands
of everyone else. No claim of attack-specific benefit is made for any defense.

### 16.4 Defenses differ from each other, not because of the attack

Friedman n=10: m0 chi2=18.29 p=0.0026; m6rev chi2=21.38 p=0.0007. Both
significant, and the between-defense gaps are nearly identical across arms
(e.g. Multi-Krum gap +0.3177 m0 vs +0.3272 m6rev). The aggregation rules are
reproducibly different; what they are not is differently affected by the attack.

### 16.5 The collapse is partly baseline, not attack (honesty correction)

Per-seed MCC, FedAvg:
- m0:     0.2305, 0.4808, 0.6480, 0.5530, 0.3788, 0.3861, 0.5557, 0.6838, 0.0000, -0.0006
- m6rev:  0.0000, 0.4988, 0.6197, 0.4725, 0.0000, 0.3005, 0.5469, 0.6279, 0.0000, 0.0000

Seeds 555 and 888 collapse WITH OR WITHOUT the attacker. Only seeds 42 and 1234
collapse specifically under attack. So: 2/10 attack-induced collapses, 2/10
baseline collapses. The 5-seed claim "two of five seeds driven to exactly 0.000"
was correct for those five seeds but overstated as a general attack effect.
Manuscript now states both counts.

### 16.6 The flip-direction specification is ill-posed under heterogeneity

Injector logged "Label flip: no samples of class 0 found" on several
seeds: with Non-IID alpha=0.5 at 2.34% benign, some malicious clients hold zero
benign samples, so the reverse flip is a no-op for them. Realized intensity over
10 seeds = 0.67% of labels against a nominal 30% of the source class
(forward, matched 5 seeds: 9.11%).

Consequence for the field: "30% label flipping" is not a comparable quantity
across benchmarks, partitions, or even seeds. Added to reporting requirement 4.

### 16.7 Manuscript state

11 pages, 0 errors, 0 undefined citations, no remaining TODO. Changed:
abstract, Sec "The attack is confounded with class rebalancing" (collapse
counts), new Sec "The ten-seed escalation, and what it removes" + Table
tab_rev10, threats-to-validity (attack family), conclusion. All tables
regenerated from JSON by make_paperA_tables.py (now 8 tables).

### 16.8 Remaining open items

- CICIoT-std FORWARD arm still n=5 (the 10-seed escalation covered m0 and the
  reverse arm only). Stated in threats to validity.
- Round sweep not repeated under LayerNorm.
- One attack family (label flipping), now in both directions.

---

## 17. AUDIT (2026-11-29) and a CORRECTION TO THE CAUSAL CLAIM

Self-audit of every contribution against its measured evidence. Three things
came out of it: one overclaim fixed, two writing gaps closed, and one
**factual correction to the paper's central causal claim**.

### 17.1 Overclaim found and fixed (was fatal)

Paragraph "Plain federated averaging is sufficient" claimed FedAvg under
LayerNorm reaches the centralized ceiling, naming CICIoT-bal (0.7049) and
CICIoMT (0.9776) and OMITTING CICIoT-std, where FedAvg m0 = 0.4582 +- 0.1610
at FPR 0.729 and the five defenses beat it by +0.115 to +0.273. Selecting the
two favourable benchmarks is the same selective reporting the paper criticizes,
and it contradicted the paper's own section "Where a defense does help, it is
calibration" thirty lines later.

Also: the centralized ceiling (0.7192) was measured ONLY on CICIoT-bal. No
centralized baseline exists in results/ for CICIoMT or CICIoT-std.

FIXED: paragraph renamed and rewritten to state all three benchmarks and to
scope the ceiling claim to where it was measured. Abstract and introduction
scoped the same way. New label sec:rq5cal for the forward reference.

### 17.2 Writing gaps closed

- Two contributions added that were missing from the list despite being among
  the strongest results: the flip-direction asymmetry (the only result reaching
  p<0.05) and the ten-seed power demonstration.
- New threats paragraph "External validity of the critique itself": we run our
  own implementation of the template, not any published author's code. Stated
  explicitly, with the inference chain that licenses the generalization and
  what it does not license. A table of literature-reported collapse numbers was
  considered and NOT written, because we do not have verified per-paper figures
  in hand and will not estimate them.
- Data and code availability statement added (URL still a TODO marker).

### 17.3 CORRECTION: the mechanism is OMISSION, not averaging

The paper says the cause is "cross-client averaging of BatchNorm running
statistics". **This is wrong for this pipeline.** Code inspection:

- models/ids_model.py:117 get_flat_params() returns a cat over self.parameters().
  set_flat_params() iterates self.parameters() likewise. parameters() EXCLUDES
  buffers.
- grep over federated/client.py, federated/server.py, models/ids_model.py for
  state_dict / named_buffers / buffers(): zero hits. Nothing transfers a buffer.
- The server never calls .train() (only client.py:127 does, on its local copy).

So running_mean / running_var are never aggregated, never transmitted, and
never updated on the global model.

VERIFIED EMPIRICALLY (G1 smoke run, 3 rounds, CICIoT-bal, seed 42). Buffers on
the trained global model, all five BatchNorm layers:

    mean abs(running_mean) = 0.0,  mean running_var = 1.0,
    num_batches_tracked = 0

i.e. exactly the initialization.

Correct description of the mechanism: the global model's BatchNorm normalizes
with (mean 0, var 1) while its affine parameters gamma, beta were trained on
clients against those clients' OWN batch statistics, and then averaged across
clients. The global model therefore applies client-averaged affine corrections
to a normalization that was never estimated. ROC-AUC survives because the
ranking is largely monotone; MCC collapses because the operating point is wrong.

Why this is a BETTER finding than the one we wrote:
- It is a precise, checkable implementation claim: any FL implementation that
  aggregates model.parameters() instead of state_dict() silently leaves
  BatchNorm statistics at initialization in the global model. That pattern is
  common.
- It explains why IID and non-IID are equally affected (0.0549 vs 0.0335),
  consistent with amendment 2, which withdrew heterogeneity.
- It explains why more rounds make it WORSE (0.128 to 0.038 from 15 to 50
  rounds): gamma and beta keep adapting to local statistics while the global
  buffers stay at initialization.
- It explains why LayerNorm and no-norm both fix it: neither has buffers.

### 17.4 G1 launched to determine the exact wording

run_g1_bnbuffer.py (PID 33412), FedAvg, 0 malicious, CICIoT-bal, Non-IID
alpha=0.5, 15 rounds, 5 seeds. Arms, all on the SAME trained weights:

| arm | what it does |
|---|---|
| bn_std | the reported collapse |
| bn_recalib_val | buffers recomputed by forward passes over the validation split |
| bn_recalib_2k | same with only 2048 validation rows |
| bn_evalbatch | BN left in train mode at eval (test-batch statistics) |
| ln_ref | LayerNorm, trained separately |

Decision rule fixed BEFORE seeing the result:

- If recalibration RESTORES MCC: the defect is confined to the buffers, and the
  paper gains a one-forward-pass remedy that needs no retraining. Mechanism
  wording: "statistics never estimated on the global model".
- If recalibration does NOT restore MCC: the defect also involves averaging
  gamma and beta that were fitted against incompatible per-client statistics.
  The mechanism wording must say so, and the remedy claim stays LayerNorm-only.

Note: the 3-round smoke run gave bn_std 0.3999 vs recalib 0.3142, i.e. no
restoration, but at 3 rounds the collapse has not developed (0.40, not 0.03),
so it is uninformative. The 15-round run decides.

### 17.5 G3 queued (round horizon under LayerNorm)

run_g3_rounds_ln.py, chained to start when G1 exits (waiter PID 3320).
CICIoT-std and CICIoT-bal, FedAvg, m0 and m6, 30 and 50 rounds, 5 seeds
(15 rounds already in the main LN grid). Closes the strongest remaining
objection to the corrected-protocol null: "the attack needs more rounds".

### 17.6 Audit verdict per contribution

| claim | evidence | significance | rigor |
|---|---|---|---|
| C1 collapse at 0 attackers | MCC 0.034+-0.131, Acc 0.512, ROC 0.805, n=10 | existence proof, no test needed | strong |
| C2 cause | BN 0.0549 to noBN 0.7191 / LN 0.7182; 13x separation, sigma 36x | decisive separation | strong, but MECHANISM WORDING WRONG (17.3); isolation pending G1 |
| C3a attack does nothing | -0.0055 / +0.0062 / +0.1684, all p >= 0.0625 | null at n=5 | weak-moderate; G3 pending |
| C3b no ASB in 15 cells | 15/15 ns; 4 at floor with NEGATIVE sign | null, direction consistent | moderate |
| C3c defenses harmful | Friedman p=0.0055; gaps -0.016 to -0.300, 5/5 seeds each | Friedman tests DIFFERENCE, not harm | OVERREACH; needs n=10 pairwise (G4) |
| C4 rebalancing confound | monotone over 3 datasets; FPR 6/6; reverse flips sign (within-dataset) | symmetry test strong | moderate-strong; monotonicity untested (G2) |
| C5 ASB statistic | gap +0.25 to +0.27 vs ASB -0.15 to -0.33 | definitional | strong |
| C6 balanced benchmark | n=176,764, 88,382 per class | artifact | strong if released |
| C7 seven requirements | normative | n/a | strong |
| C8 self-correction | preprint failure reported in full | n/a | strong |
| NEW flip asymmetry | 9.11% vs 0.58% realized; reverse -0.0850 p=0.0273 n=10 | **p<0.05 reached** | strong |
| NEW power demo | 4 of 5 five-seed effects erased at n=10 | demonstrative | strong |

### 17.7 Still open, by priority

1. G1 running: isolate mechanism (decides 17.3 wording).
2. G3 queued: round horizon 30/50 under LayerNorm.
3. G4 not started: CICIoT-bal m0 to n=10 so the "defenses harmful" claim rests
   on pairwise tests rather than an omnibus Friedman. About 1.5 h.
4. G2 not started: prevalence sweep WITHIN one dataset (CICIoT subsampled to
   50/25/10/5/2.34% benign) to make monotonicity a dose-response. About 2.5 h.
5. Literature-faithfulness table: needs real per-paper figures, not estimates.
6. One attack family only; one architecture; one poison rate; one malicious
   fraction in the corrected grid. Limitation, not closable cheaply.
7. Repository URL for the availability statement.

### 17.8 G1 RESULT (2026-11-29): mechanism confirmed by restoration

CICIoT-bal, FedAvg, 0 malicious, Non-IID alpha=0.5, 15 rounds, 5 seeds, 20.3 min.
All arms except ln_ref evaluate the SAME trained weights: no retraining, no
learned parameter altered. Raw: results/paperA_g1_bnbuffer.json

| arm | MCC | sd | ROC-AUC | FPR |
|---|---|---|---|---|
| bn_std | 0.0335 | 0.1168 | 0.8047 | 0.9727 |
| bn_recalib_val | 0.5922 | 0.1313 | 0.9320 | 0.3505 |
| bn_recalib_2k | 0.5958 | 0.1184 | 0.9320 | 0.3492 |
| bn_evalbatch | 0.5919 | 0.1337 | 0.9309 | 0.3490 |
| ln_ref | 0.7049 | 0.0107 | 0.9348 | 0.0644 |

bn_std 0.0335 and ln_ref 0.7049 reproduce the paper Table tab_norm values
(a05_bn 0.0335, a05_ln 0.7049) EXACTLY, which validates this harness against
the main grid.

Paired Wilcoxon vs bn_std: recalib_val +0.5587 p=0.0625 5/5; recalib_2k
+0.5623 p=0.0625 5/5; evalbatch +0.5583 p=0.0625 5/5; LayerNorm +0.6713
p=0.0625 5/5. (0.0625 is the n=5 floor.)

Gap closed by re-estimation = 83.2% (+0.5587 of +0.6713).
Residual to LayerNorm = +0.1126, p=0.1250, 4/5 seeds. NOT significant.
2048 rows vs full validation split = +0.0036, p=0.6250 -> 2048 rows suffice.
Three independent ways of supplying statistics agree within 0.004 MCC.

Per-seed (bn_std -> recalib_val):
  42   0.2566 -> 0.3538   (the only seed that had NOT collapsed; helped least)
  123  0.0000 -> 0.7182   (above the LayerNorm reference 0.7126)
  456  0.0000 -> 0.6353
  789 -0.0890 -> 0.6946
  1234 0.0000 -> 0.5592

DECISION per the rule in 17.4: recalibration recovers MOST but NOT ALL of the
gap, so the mechanism wording must cover both halves. Adopted wording: the
statistics are never estimated (dominant, 83%, confirmed by intervention), and
the affine parameters are averaged across clients having each been fitted
against a different and now-discarded normalization (residual, 17%, NOT
separately tested and stated as untested).

Seed 42 supports that reading: the one model that had not collapsed is the one
re-estimation helps least, as expected if its gamma/beta had partially
compensated for the wrong statistics.

### 17.9 Manuscript updated for the correction

13 pages, 0 errors, 0 undefined. New table tab_recalib (generator section 8).
Rewritten: abstract, intro mechanism paragraph, contribution C2, related-work
mechanism sentence, intro consequence sentence, new subsection paragraph in
sec:cause, reporting requirement 2, balanced-benchmark sentence, conclusion,
threats scope-of-remedy.

Reporting requirement 2 now reads: state the normalizer and either use a
client-independent one or give EVIDENCE the statistics reach the global model
(aggregate full model state, or re-estimate on held-out data, and report the
batch counts).

### 17.10 Chain now running

G3 (round horizon 30/50 under LayerNorm, PID 30712) -> G1b (recalibration on
CICIoT-std and CICIoMT, both arms) -> G4 (CICIoT-bal to 10 seeds).
Chain waiter PID 33408.

G1b is the important one: LayerNorm does NOT repair CICIoT-std (FedAvg m0
0.4582 +- 0.1610 at FPR 0.729, ROC 0.9952). If BatchNorm plus re-estimation
beats LayerNorm there, the residual calibration failure now written into the
paper has a remedy too.

---

## 18. G2 PRE-REGISTRATION (written 2026-11-29, BEFORE the run)

### 18.1 Why

The manuscript reads the attack's effect as monotone in benign prevalence from
three points: -0.0055 at 50.00% (CICIoT2023-bal), +0.0062 at 5.94%
(CICIoMT2024), +0.1684 at 2.34% (CICIoT2023-std). Those are three DIFFERENT
datasets with different feature spaces, label sets and capture conditions.
Prevalence is not the only thing that varies, so the monotonicity reading is
refusable. The within-dataset reverse-flip symmetry test carries the mechanism
claim at present; this sweep is what would carry the dose-response claim.

### 18.2 Design

Source: CICIoT2023-bal (88,382 per class). For each target benign share, keep
EVERY attack row and subsample benign rows in train, val and test to hit the
target. Thinning uses a FIXED rng (seed 12345) so the same rows are kept at
every FL seed; only the benign count differs between levels. Feature space,
scaler, attack-class data, model, partitioner and FL seeds identical across
levels.

Shares: 0.50, 0.25, 0.10, 0.05, 0.0234 (the last matching CICIoT2023-std).
FedAvg only, LayerNorm, Non-IID alpha=0.5, 15 rounds, 20 clients, m0 and m6
(forward flip, attack->benign), seeds [42,123,456,789,1234]. 50 runs.

Dependent variable: the PAIRED attack effect Delta MCC = MCC(m6) - MCC(m0) at
the same prevalence with the same seeds. Absolute MCC is NOT comparable across
different test priors; the paired difference is. This is stated now so that it
cannot be chosen after seeing the numbers.

Script: run_g2_prevalence.py. Output: results/paperA_g2_prevalence.json

### 18.3 Predictions (confirmatory)

1. Delta MCC increases monotonically as benign share falls.
2. Delta MCC is approximately zero at 50% and clearly positive at 2.34%.
3. FedAvg's FPR falls under attack by a larger amount as benign share falls.
4. Realized flip share RISES as benign share falls, because the specification
   flips a fraction of the attack class and that class grows as benign shrinks.

### 18.4 Falsification

A flat or non-monotone Delta profile refutes class rebalancing as the
explanation of the three-benchmark pattern. In that case the three-benchmark
monotonicity claim must be withdrawn from the manuscript and replaced by the
reverse-flip symmetry test alone, which is within-dataset and already
sufficient for the mechanism claim but not for a dose-response claim.

If prediction 4 fails while 1 holds, the effect is not driven by realized
intensity and the wording about intensity asymmetry needs narrowing.

### 18.5 What this does NOT test

Only one attack direction, one aggregation rule (FedAvg), one architecture, and
one source dataset. It isolates prevalence within CICIoT2023; it does not show
that prevalence is the only difference that matters between CICIoT2023 and
CICIoMT2024.

### 18.6 Queue position

Queued last, after G3 -> G1b -> G4, to keep the GPU serial.

---

## 19. G5 ATTEMPTED AND LARGELY ABANDONED (2026-11-29) — negative result, logged

User approved a per-paper reporting-practice audit of the cited FL-IDS
poisoning-defense studies (3 binary facts each: no-attack control arm reported?
normalizer stated? threshold-independent metrics reported?). It does not work,
for two independent reasons. Logged so it is not retried blindly.

### 19.1 Access

Probed before committing time:

- MDPI (chenFLRAM, oviRobust): full HTML, usable.
- Nature Sci Rep (dingIdentifying): full HTML, usable.
- PeerJ (sanjalawe): body not rendered; the "Main article text" accordion
  yielded only 13.7k chars (abstract + references). Not usable as-is.
- Elsevier x7 (basakDPAD, friha, javeed, khanAdaptive, thein, yang,
  zhangSecFedNIDS): mostly paywalled.
- IEEE x3 (muFedDMC, sunDataPoisoning, yinDefending): paywalled.
- Springer x1 (singhFair): paywalled.

So about 3 of 13 are verifiable. The missing ones are the Elsevier and IEEE
venues, i.e. exactly where a "k of n omit the control arm" claim most needs to
hold. A table at 3/13 coverage skewed to open access invites a selection-bias
objection, which is worse than no table.

### 19.2 Method risk, demonstrated

A keyword extractor reported NOATTACK = 0 for FLRAM. FLRAM Section 4.3 in fact
defines Fidelity against "the accuracy of the model obtained through FedAvg in
the absence of attacks". A regex-based absence claim would therefore have
asserted something false about a published paper. Any "does not report X" claim
requires reading the relevant section. That multiplies the cost per paper and
makes the paywalled set unreachable in practice.

### 19.3 A pivot was tried and also fails cleanly

Alternative with no paywall dependency: audit the PROVENANCE of the defense
rules, on the hypothesis that they were validated on balanced image
classification where this threshold pathology cannot appear.

Verified:

- FLRAM (Electronics 2023): MNIST and CIFAR-10 only. Accuracy only, no
  ROC/AUC/MCC. No normalizer stated. NOT an IDS paper.
- Ding et al. (Sci Rep 2024): MNIST, FashionMNIST and CIFAR-10 only. Reports
  detection accuracy and a client-level FPR. No normalizer stated. NOT an IDS
  paper.
- FLAME (arXiv 2101.02281, USENIX SEC 2022): abstract states application areas
  "image classification, word prediction, and IoT intrusion detection".

FLAME FALSIFIES the clean version of the hypothesis. FLTrust says only "six
datasets from different domains" in its abstract, so it needs full-text
checking. The hedged claim that survives ("several, though not all, ...") is
weak and would still need Krum/Blanchard and Yin verified. Dropped.

### 19.4 What was kept

One verified, citable fact, added to the manuscript after reporting
requirement 7, which was purely normative before: Ding et al. report a
"false-positive rate below 1.2%", which is the rate at which benign CLIENTS are
flagged, not the rate at which benign FLOWS are labelled attacks; and their
evaluation is on MNIST, FashionMNIST and CIFAR-10, so no intrusion-detection
false-alarm rate can be inferred from it. Stated explicitly as an instance of
the ambiguity and NOT as a criticism of that work, which claims no IDS result.
This turns requirement 7 from a recommendation into an evidenced one.

Compiled: 13 pages, 0 errors, 0 undefined. Note: bibtex had to be re-run for
the new citation; a plain pdflatex pass reported 2 undefined.

### 19.5 Open decision for the user

Either supply PDFs for the 9 to 11 paywalled studies via institutional access,
in which case the full audit becomes possible and defensible, or accept the
existing "External validity of the critique itself" paragraph, which states the
inference chain and its limits honestly. Weakness 3 remains open but declared.

---

## 20. G3 RESULT: ROUND HORIZON UNDER THE CORRECTED PROTOCOL (2026-11-29)

Script: run_g3_rounds_ln.py. Data: results/paperA_g3_rounds_ln.json plus the
r15 per-seed caches paperA_lncache_{CICIoT,CICIoT_bal}_s5_r15_{m0,m6}_p0.3.json.
Runtime 253.0 min, 8 cells (2 datasets x {30,50} rounds x {m0,m6}), FedAvg
only, LayerNorm, forward flip, 30% poison, 6/20 malicious, Non-IID alpha=0.5,
seeds [42,123,456,789,1234]. Table: tab_horizon.tex. Log block: "G3: ROUND
HORIZON" in stats_paperA.txt.

### 20.1 Harness validation

r15 recomputed from the main-experiment caches reproduces the published numbers
exactly: CICIoT-std m0 MCC 0.4582 +- 0.1610, FPR 0.7293, harm -0.1684; and
CICIoT_bal m0 0.7049, which also equals G1's independently trained ln_ref
(0.7049). Three separate runs agree, so the horizon cells are comparable to the
main experiment and not a different pipeline.

### 20.2 Result

CICIoT2023-bal (50.00% benign)
  r15  m0 0.7049 +- 0.0119 FPR 0.0644 | m6 0.6994 +- 0.0105 FPR 0.0387 | harm +0.0055 (4/5) p=0.4375
  r30  m0 0.7189 +- 0.0139 FPR 0.0689 | m6 0.7113 +- 0.0159 FPR 0.0456 | harm +0.0077 (3/5) p=0.4375
  r50  m0 0.7251 +- 0.0192 FPR 0.0759 | m6 0.7202 +- 0.0146 FPR 0.0556 | harm +0.0049 (3/5) p=0.3125

CICIoT2023-std (2.34% benign)
  r15  m0 0.4582 +- 0.1610 FPR 0.7293 | m6 0.6266 +- 0.0547 FPR 0.5191 | harm -0.1684 (0/5) p=0.0625
  r30  m0 0.3572 +- 0.3199 FPR 0.7519 | m6 0.6157 +- 0.1148 FPR 0.5272 | harm -0.2585 (1/5) p=0.3125
  r50  m0 0.3009 +- 0.3081 FPR 0.8068 | m6 0.6062 +- 0.1156 FPR 0.5413 | harm -0.3053 (0/5) p=0.0625

Trends (computed by the generator, not asserted):
  bal clean MCC  0.7049 -> 0.7189 -> 0.7251   (improving)   sd 0.0119 -> 0.0139 -> 0.0192
  bal FPR        0.0644 -> 0.0689 -> 0.0759   seeds at exactly 0: 0, 0, 0
  std clean MCC  0.4582 -> 0.3572 -> 0.3009   (degrading)   sd 0.1610 -> 0.3199 -> 0.3081
  std FPR        0.7293 -> 0.7519 -> 0.8068   seeds at exactly 0: 0, 1, 2
  std attacked   0.6266 -> 0.6157 -> 0.6062   (nearly flat) sd 0.0547 -> 0.1148 -> 0.1156
  std ROC-AUC    0.9940 .. 0.9952 across all six cells; per-seed min 0.9892

### 20.3 What it establishes

1. The "15 rounds is too short" objection fails. On the balanced benchmark the
   attack's effect is +0.0055 / +0.0077 / +0.0049 and is SMALLER THAN THE SEED
   SD at every horizon. This is not a significance result (at n=5 the minimum
   two-sided Wilcoxon p is 0.0625) but an effect-size bound, and the quantity
   it is bounded below is the experiment's own noise.
2. The flatness is not masked by a training failure: on that benchmark the
   clean baseline IMPROVES monotonically with horizon. The model is learning;
   the attack is doing nothing to it.
3. Double dissociation. Under-training predicts relief with more rounds -> the
   std collapse DEEPENS. Poisoning predicts absence without attackers and harm
   with them -> it is present with zero attackers and ARRESTED by adding them.
   What is left is threshold drift into the majority class, growing with
   training, with the ranking intact (ROC >= 0.989 in every run).
4. The attack's apparent benefit grows with horizon (-0.1684 -> -0.2585 ->
   -0.3053) NOT because poisoning helps more (attacked arm 0.6266 -> 0.6062,
   flat) but because the clean baseline has further to fall. This is a cleaner
   statement of the rebalancing mechanism than the three-benchmark comparison.
5. SCOPE NARROWED, HONESTLY. LayerNorm does NOT immunize CICIoT-std: at r50 a
   correctly normalized FedAvg is 0.3009 at FPR 0.807 with 2/5 seeds at exactly
   0. Fixing the normalizer is necessary, not sufficient. Prevalence must be
   reported and the 0.5 cut abandoned. Written into the manuscript as
   "\paragraph{This narrows the remedy.}" rather than buried.

### 20.4 Limits stated in the manuscript

FedAvg only: we have NOT shown the five defense rules behave the same way at a
longer horizon. n=5 throughout. One flip direction (forward). The Threats
sentence "have not repeated the round sweep under LayerNorm" is removed and
replaced with the actual coverage plus this gap.

### 20.5 Manuscript changes

- NEW \subsection{Longer training deepens the collapse} \label{sec:horizon},
  placed after the ten-seed escalation and before RQ4, with
  \input{tab_horizon.tex} and two \paragraph blocks (double dissociation;
  narrows the remedy).
- make_paperA_tables.py: new section 9 emitting tab_horizon.tex; reads r15 from
  the main caches so all three horizons come from one source format. Also
  emits the trend rows and per-seed values to stats_paperA.txt.
- Contributions bullet 3 extended with the horizon result and the dissociation.
- Conclusion paragraph 2 extended ("Tripling the round budget does not rescue
  the premise...").
- Threats "Other design choices" rewritten; "15 rounds" removed from the list
  of single points.

Compiled: 14 pages (was 13), 0 errors, 0 undefined, 11 overfull boxes -- the
same 11 as before the change, verified by recompiling paperA.tex.bak5.

### 20.6 Queue

G3 done. G1b running (CICIoT/CICIoMT x m0/m6, BN+recalibration vs LayerNorm on
the benchmark LayerNorm does not repair). Then G4 (CICIoT_bal to 10 seeds, all
6 methods, to replace the omnibus Friedman with pairwise tests) then G2
(prevalence sweep, pre-registered in 18).

---

## 21. G1b, G4, G2 RESULTS -- THE CHAIN IS COMPLETE (2026-11-30)

All four queued runs finished with no traceback. G3 253.0 min, G1b 90.3 min,
G4 105.7 min, G2 56.7 min. Laptop AC sleep timeout restored to 30 min
(standby-timeout-ac 1800 s, verified 0x708); monitor-timeout-ac 10 min.

### 21.1 G1b -- the mechanism claim generalizes at zero attackers, and only there

Script run_g1b_recalib.py. Data results/paperA_g1b_recalib.json.
Table tab_recalib2.tex. FedAvg, 15 rounds, Non-IID 0.5, 5 seeds, both arms.

NO ATTACKER (m0) -- the arm that carries the paper's control experiment:
  CICIoMT2024    bn_std 0.0457 (FPR 0.9938) -> recalib 0.9781 (FPR 0.0283)
                 ln_ref 0.9776.  gap closed 100.1%, residual -0.0005, p=1.0000
  CICIoT-std     bn_std 0.0000 (FPR 1.0000) -> recalib 0.4305 (FPR 0.7836)
                 ln_ref 0.4582.  gap closed  93.9%, residual +0.0277, p=0.6250

  => Across THREE benchmarks the missing statistics account for essentially the
     whole no-attacker collapse (83.2% on CICIoT_bal from G1, 93.9%, 100.1%),
     and in neither new cell is the remainder distinguishable from replacing
     the normalizer. The mechanism identification is now as strong as the
     design permits.

UNDER ATTACK (m6) -- the two remedies part company:
  CICIoMT2024    recalib 0.9674 vs ln_ref 0.9838   residual +0.0163, 0/5, p=0.0625
  CICIoT-std     recalib 0.3359 vs ln_ref 0.6266   residual +0.2906, 0/5, p=0.0625

  Both sit at the n=5 Wilcoxon FLOOR, so the claim reported is the CONSISTENCY
  of the direction (5/5 both cells), not significance. Reported as such.
  Untested hypothesis stated in the manuscript: the averaged affine parameters
  are the likely residual, since they are fitted against client-local statistics
  and are the one thing re-estimation cannot repair. NOT claimed as established.

Harness validation (third independent one): bn_std on CICIoT-std m0 reproduces
the paper's headline collapse EXACTLY -- MCC 0.0000 +- 0.0000, ROC 0.9907,
FPR 1.0000, matching Section RQ2's published 0.0000 +- 0.0000 / 0.9907.
Three re-estimation routes agree to within 0.0084 MCC (worst cell).

ANSWER TO THE QUESTION THAT MOTIVATED G1b: does BN + re-estimation BEAT
LayerNorm on CICIoT-std, where LayerNorm leaves FedAvg at 0.4582 / FPR 0.729?
NO. Re-estimation gives 0.4305 / FPR 0.784, indistinguishable (p=0.6250) and
nominally worse. So the residual calibration failure on CICIoT-std is NOT a
normalizer problem at all. The "necessary but not sufficient" framing written
after G3 is CONFIRMED, not retracted.

### 21.2 G4 -- omnibus replaced by five Holm-corrected pairwise tests

Script run_g4_bal10.py. Data results/paperA_g4_bal10.json. Table tab_bal10.tex.
CICIoT_bal, LayerNorm, 15 rounds, 10 seeds, all six rules, both arms.

NO ATTACKER (n=10), delta vs FedAvg 0.7094 +- 0.0095:
  MultiKrum   -0.0484  p=0.0020  10/10 worse   Holm 0.0098  SIG
  TrimmedMean -0.0176  p=0.0020  10/10 worse   Holm 0.0098  SIG
  FLTrust     -0.2102  p=0.0020  10/10 worse   Holm 0.0098  SIG
  FLAME       -0.2064  p=0.0020  10/10 worse   Holm 0.0098  SIG
  TABAD       -0.0131  p=0.0039   9/10 worse   Holm 0.0098  SIG
  Friedman chi2=38.51 p<0.001 (now corroboration, not the basis of the claim)
  FPR: FedAvg 0.0531 | MultiKrum 0.1434 | TrimmedMean 0.0780 | FLTrust 0.4434
       | FLAME 0.3797 | TABAD 0.0632.  FLTrust/FedAvg = 8.35x
  FLAME is also least stable on a clean task: 0.5030 +- 0.2457 over 10 runs.

UNDER ATTACK (n=10):
  FLAME       -0.0614  p=0.0020  10/10  Holm 0.0098  SIG
  MultiKrum   -0.0302  p=0.0039   9/10  Holm 0.0156  SIG
  FLTrust     -0.1834  p=0.0039   9/10  Holm 0.0156  SIG
  TrimmedMean -0.0136  p=0.0840   7/10  Holm 0.1680  ns
  TABAD       -0.0128  p=0.0840   7/10  Holm 0.1680  ns
  Friedman chi2=25.03 p=0.0001.  NO rule beats FedAvg in EITHER arm.

This is a strict strengthening: the old claim was an omnibus Friedman p=0.0055
at 5 seeds, which only says the rules differ. It is now five individual
pairwise tests, each surviving family-wise correction, each in 9-10 of 10
seeds. Our own defense is among the harmful ones; the self-correction holds.
Abstract, intro, results and conclusion all updated to the pairwise statement.

### 21.3 G2 -- PRE-REGISTERED PREDICTION 1 FALSIFIED; CLAIM WITHDRAWN

Script run_g2_prevalence.py. Data results/paperA_g2_prevalence.json.
Table tab_prevsweep.tex. Pre-registered in 18 BEFORE the run.

  benign   n_train   m0 MCC            m0 FPR  zeros  flip    harm     p
  50.00%   123734    0.7089 +- 0.0124  0.0639  0/5    0.1356  +0.0086  0.3125
  25.00%    82489    0.5333 +- 0.0376  0.5869  0/5    0.2018  +0.0017  0.6250
  10.00%    68741    0.2117 +- 0.2104  0.8780  2/5    0.2730  -0.0411  0.1250
   5.00%    65123    0.0523 +- 0.1169  0.9733  4/5    0.2780  +0.0082  1.0000
   2.34%    63349    0.0000 +- 0.0000  1.0000  5/5    0.2911  +0.0000  1.0000

P1 (harm monotone as benign falls): FALSIFIED. +0.0086, +0.0017, -0.0411,
   +0.0082, +0.0000 -- non-monotone.
P2: FALSIFIED. Effect at the lowest share is exactly 0.0000, not positive.
P3 (dFPR grows as benign falls): FALSIFIED. -0.0223, -0.0051, -0.0372,
   +0.0105, +0.0000 -- non-monotone, and at 5% FPR RISES under attack.
P4 (realized flip share rises): CONFIRMED. 0.136 -> 0.202 -> 0.273 -> 0.278
   -> 0.291, strictly increasing 4/4.

ACTION TAKEN per the 18.4 falsification rule, which fired:
  The three-benchmark MONOTONICITY claim is WITHDRAWN from the manuscript.
  The three measured per-benchmark values are retained as measurements.
  Prevalence is no longer offered as their explanation.
  The mechanism claim now rests on the reverse-flip symmetry test alone, which
  is within-dataset and sufficient for a SIGN claim but not a dose-response.
  Recorded as Amendment 3 in the manuscript appendix, with the registered
  predictions and the falsification rule quoted.

THE DECISIVE CONTRADICTION, stated in the manuscript: at 2.34% benign the
attacked arm reaches MCC 0.6266 on CICIoT-std but EXACTLY 0.0000 here -- same
prevalence, same normalizer, same horizon, same seeds. Prevalence alone cannot
be what produces the three-benchmark ordering.

WHAT THE SWEEP DOES ESTABLISH (not pre-registered, but strictly monotone with
no exceptions, which is a stronger dose-response than the one predicted):
  clean MCC   0.7089 -> 0.5333 -> 0.2117 -> 0.0523 -> 0.0000
  clean FPR   0.0639 -> 0.5869 -> 0.8780 -> 0.9733 -> 1.0000
  collapsed   0 -> 0 -> 2 -> 4 -> 5 of 5
  i.e. THRESHOLD COLLAPSE IS DOSE-DEPENDENT ON CLASS PREVALENCE. That is the
  paper's central phenomenon. The attack's effect is non-monotone because it is
  FLOOR-BOUNDED: below ~10% benign the clean arm is already a constant
  single-class predictor, so both arms sit on the floor.

OUR OWN DESIGN FLAW, declared in the manuscript rather than resolved: thinning
changes the benign SHARE and the ABSOLUTE benign COUNT together. At 2.34% only
~1,484 benign training rows remain (emitted to stats_paperA.txt). The sweep
cannot separate prevalence from minority-class sample size, and the floor may
be either. Separating them needs a source with enough benign traffic to hold
the absolute count fixed while varying the share; CICIoT2023-bal does not have
it. 18.5 claimed the sweep "isolates prevalence within CICIoT2023" -- that was
too strong and is corrected here.

### 21.4 A real defect found and fixed in the SHIPPED PDF

tab_recalib.tex carried an UNESCAPED "%" in "closes 83.2% of the gap". In LaTeX
a bare % starts a comment, so the footnote was silently truncated mid-sentence
at "closes 83.2" in the PDF delivered on 2026-11-29. Verified with pdftotext,
fixed in the generator (emit BS + "%%"), and an audit added: zero unescaped
percent signs remain across all 13 generated tables. Two further instances in
the new tab_recalib2 footnote were caught by the same audit before shipping.

Separately, pdftotext drops ALL math-italic glyphs from this document
("Non-IID $\alpha$" extracts as "Non-IID  "), so a missing symbol in a
pdftotext dump is not evidence of a document defect. Checked before concluding
anything from an extraction.

### 21.5 Generator and manuscript state

make_paperA_tables.py now emits 13 tables + stats_paperA.txt:
  tab_prevalence, tab_control, tab_norm, tab_corrected, tab_asb, tab_reverse,
  tab_asbrev, tab_rev10, tab_recalib, tab_horizon, tab_recalib2, tab_bal10,
  tab_prevsweep
Derived quantities quoted in prose are now emitted too: the three-route
agreement spread (max 0.0084) and the absolute benign row counts (1,484 at the
lowest share). No number in the manuscript is hand-transcribed.

New manuscript sections:
  \subsection{A pre-registered prediction that failed} \label{sec:prevsweep}
  \paragraph{The remedy generalizes at zero attackers, and only there.}
  \paragraph{A limitation of our own design.}
  Amendment 3 + "Pre-registered escalations (not amendments)" in the appendix

Compiled: 16 pages, 0 errors, 0 undefined citations, 12 overfull boxes (11
pre-existing, 1 new at 10.49pt in the withdrawal paragraph, comparable to an
existing 10.97pt box; left as cosmetic).

Backups: paperA.tex.bak5 (pre-G3), paperA.tex.bak6 (pre-G1b/G4/G2).

### 21.6 What is still open

- Repository URL for the data-and-code availability statement (\TODO), pending
  the user creating the repo.
- G5 reporting-practice audit: DOI list written to G5_DOI_LIST.md (17 papers,
  11 priority 1). Blocked on institutional PDF access. Three JISA competitors
  (sameeraWeiDetect, luongFedLSAE, gargFedDNA) added to the list; they were
  missing from the original 13-paper probe.
- Declared weaknesses now: one attack family; one architecture; one poison
  rate; one malicious fraction; CICIoT-std and CICIoMT forward arms at n=5;
  the horizon sweep covers FedAvg only; the prevalence sweep cannot separate
  share from absolute minority count.

### 21.7 PROVENANCE AUDIT, AND A REAL PROSE/TABLE MISMATCH IT CAUGHT

After strengthening the availability statement to claim that text statistics
are generated too, that claim had to be proved, not asserted. Audit: extract
every 3-4 decimal figure from paperA.tex and require that some generated
artifact (13 tables + stats_paperA.txt) contain a value that ROUNDS to it at
its own precision.

First pass flagged 16 of 172. The audit itself was wrong: its rounding check
was one-sided (accepted truncation, not rounding up), so 0.039 from 0.0387 and
0.202 from 0.2018 were false positives. Fixed by comparing round(logged, d)
against the prose value. That left 7.

Three were genuinely untraced and fixable:
  - RQ2 accuracy on the balanced benchmark: prose said 0.512, log says 0.5115.
    0.5115 is a half-way case; round-half-up gives 0.512, round-half-even gives
    0.511. Changed the prose to 0.511 in all three places so the figure matches
    the generated log under either convention.
  - PR-AUC 0.853: not serialized ANYWHERE, cannot be regenerated. DELETED from
    the manuscript. ROC-AUC already carries that sentence's argument.
  - RQ2 accuracy/ROC: now emitted by generator section 13 together with the
    majority-class share for each benchmark, so the "no-skill rate" statements
    have a source.

THE REAL FIND. Generator section 13 printed CICIoT_bal FedAvg m0 as
MCC 0.0592 +- 0.1471, acc 0.5255, ROC 0.8210, contradicting the manuscript's
0.034 +- 0.131 / 0.512 / 0.805. Traced it: make_paperA_tables.py line 56-67
deliberately overrides the 5-seed grid with paperA_grid10.json where present
("10-seed results override the 5-seed ones where present"). So:
  Table tab:control  = TEN seeds  -> 0.0592 +- 0.1471, 7/10 seeds at exactly 0
  RQ2 / abstract / intro prose = FIVE seeds -> 0.0335 +- 0.1305, 3/5 at 0
Same described configuration, two different numbers, the table sitting right
next to the prose. This is exactly the figure/table mismatch class that reviewers
reasonably flag.

Why it is NOT simply a stale number: the 5-seed value is also the alpha=0.5
cell of the normalization diagnostic (tab_norm) and of the Dirichlet sweep
(0.119 / 0.034 / 0.030 / 0.055), and it is the baseline of the "restore to
0.705-0.720" and "recover 83% from 0.034 to 0.592" comparisons. That whole
family is 5-seed and internally consistent. Overwriting every 0.034 with
0.0592 would have broken four separate internally consistent comparisons.

FIX APPLIED (reconcile, do not overwrite):
  - RQ2 now reports BOTH, states which is which, says the ten-seed estimate is
    the better one for the control cell, and explains that the five-seed figure
    is quoted elsewhere only as the alpha=0.5 cell of diagnostics that were run
    at five seeds throughout.
  - Abstract and introduction now name the seed count at first use and give the
    ten-seed value in the same breath ("five seeds; at ten seeds the same cell
    gives 0.059 +- 0.147 with seven of ten seeds at exactly zero").

AVAILABILITY STATEMENT SCOPED TO WHAT IS TRUE. Five prose figures remain
untraceable to any serialized artifact, in two groups:
  - the four per-feature trajectory separations in RQ4 (-1.236, -1.083, +0.077,
    -0.818), computed by diag3.py, which prints and does not save. Checked
    trust_separation.json: it holds only round/mal_mean/ben_mean, so they
    cannot be recomputed without re-running.
  - the centralized ceilings (0.7192 balanced, 0.6554 imbalanced), from a
    centralized run that is not serialized.
The statement now names both groups explicitly as exceptions and says the
scripts are in the repository, instead of claiming blanket coverage. Also
corrected "both dated amendments" to "all three", since Amendment 3 was added.

Final audit: 5 untraced figures of 179, and the five are exactly the two named
exceptions. The statement is now true as written.

Note for anyone re-running this audit: pdftotext on this document drops ALL
math-italic glyphs, so "$p$ = 0.1250" extracts as " = 0.1250" and
"Non-IID $\alpha$" as "Non-IID ". Do not conclude a symbol is missing from the
PDF on the basis of a pdftotext dump; check the .tex source.

---

## 22. G5 COMPLETED (2026-11-30) -- THE AUDIT REFUTED OUR OWN CENTRAL PREMISE

User supplied 16 of the 17 requested PDFs in
PaperA-eval-critique\pdfs (only the Springer LNCS chapter
10.1007/978-3-031-94458-1_12 was unavailable). Every paper identified by
title + DOI against G5_DOI_LIST.md before auditing. Verdicts with evidence
quotes: results/paperA_g5_audit.json. Table: tab_audit.tex. Log block
"G5: REPORTING-PRACTICE AUDIT" in stats_paperA.txt.

### 22.1 Method, and why it had to be reading

Per 19.2, no absence claim from keyword counts. Two traps were hit and avoided,
both recorded in the manuscript:
  - luongFedLSAE contains NO phrase resembling "no attack" anywhere, yet
    Section 5.4.1 defines "Scenario 1 - Baseline performance" in which "only
    benign clients participate". A regex audit would have scored it as lacking
    a control arm. FALSE NEGATIVE AVOIDED.
  - a bare search for "ROC" in sameeraWeiDetect returned 28 hits, all matching
    the author surname "Rocha". FALSE POSITIVE AVOIDED (the fact sheet's
    \bROC\b correctly returned none).

### 22.2 Classification (corrected our own list)

6  FL-IDS poisoning-defense studies  : zhangSecFedNIDS, yangDependable,
                                       theinPersonalized, luongFedLSAE,
                                       sameeraWeiDetect, sanjalaweAGATFL
2  FL-IDS, NO poisoning experiment   : friha2DFIDS (poisoning named once, in
                                       the Discussion, as future work),
                                       javeedZeroTrust (3 mentions, all in
                                       related work)
8  poisoning defense, NOT on IDS data: basakDPAD (Heart Disease, 319,795 rows),
                                       zhuCKADA, gargFedDNA, khanAdaptive
                                       (CIFAR-10/MNIST/FMNIST/FEMNIST),
                                       sunDataPoisoning (endoscopic images),
                                       yinDefending, muFedDMC, singhFair
Our own priority-1 list wrongly contained friha and javeed as poisoning
studies, and wrongly assumed basakDPAD was an IDS paper. Corrected.

### 22.3 THE FALSIFICATION

Manuscript claim, introduction: "To our knowledge, that premise has never been
tested: we are not aware of an FL-IDS poisoning study that reports a no-attack
control arm for the defenses it compares."

FALSE. 6 of 6 report one. Even the narrow form ("for the defenses it compares")
is false: theinPersonalized carries a "None" attack row for EVERY aggregator
(FedAvg, Median, Trimmed mean, Multi-Krum, FL-Defender, pFL-IDS) in Tables
4, 5 and 6.

Evidence per paper is in the JSON. Summary:
  zhangSecFedNIDS  Fig.3 "under no attack, the label flipping attack, and the
                   clean label attack"; three scenarios incl. "no attack
                   (ideal scenario)"
  yangDependable   "two scenarios, one without poisoning attacks and the other
                   in the presence of label-flipping attacks"; Scenario 1 97.53%
  theinPersonalized "None" row per aggregator, Tables 4-6; FedAvg 0.9909/0.9904
  luongFedLSAE     Sec 5.4.1 "only benign clients participate"
  sameeraWeiDetect App A.2 "Performance of FL-based NIDS without poisoning"
  sanjalaweAGATFL  Table 14, FGSM eps 0.00 "(no attack)", accuracy 0.9102

SECOND FALSIFICATION: 4 of 6 report a HEALTHY no-attack baseline (close to
100%, 97.53%, 0.9909, 0.9102). None shows our collapse. So the inference that
published collapses are plausibly our normalization artifact is UNSUPPORTED.
Our collapse is a property of OUR pipeline.

### 22.4 WHAT SURVIVED, AND IS NOW EVIDENCED RATHER THAN PRESUMED

A3 threshold-independent metrics: 5 of 6 report NONE. The sixth (sanjalawe)
   refers to ROC and a PR curve but tables accuracy/precision/recall/F1.
   => The dissociation that identifies threshold collapse is INVISIBLE in
      5 of 6. This is now the paper's strongest literature claim.
A2 normalizer: 5 of 6 do not state it. Across ALL 16 audited papers it is
   stated in only 3 -- sanjalawe, javeed (a dedicated subsection 3.2.2 "Batch
   normalization (BN)"), gargFedDNA (BN in every ResBlock) -- and in EVERY ONE
   of the three it is BatchNorm. Requirements 2 and 3 now rest on measured
   practice.
Requirement 7: SECOND instance found. muFedDMC (TDSC 2024) defines "False
   Positive: a client that is benign but is predicted to be malicious", i.e.
   client-level, evaluated on CIFAR-10/MNIST. Joins dingIdentifying.
Provenance (the hypothesis FLAME falsified in 19.3): the clean version stays
   dead, but the QUANTIFIED version holds and is citable: 8 of 16 poisoning
   defenses contain no intrusion-detection data at all.

### 22.5 G4 IS INDEPENDENTLY CORROBORATED IN PRINT -- AND WE HAD OVERCLAIMED

Our "defenses are harmful with no attacker" result is NOT novel:
  theinPersonalized: with no poisoning, "only FedAvg and our model perform
    well, while the accuracy of the three robust aggregators drops
    substantially", one to an F1 "close to zero".
  zhuCKADA: no attack, AlexNet IID -- FedAvg best 87.15%, FLTrust 84.83%,
    Krum 86.83%, TrimmedMean 86.38% -- and gives OUR mechanism: "these
    algorithms incorrectly identifying normal clients as malicious attackers
    during robust aggregation".
Our contribution on this point is reduced to quantitative: 10 seeds, 5 rules,
Holm correction, false-alarm cost instead of accuracy. Stated as such in the
manuscript. This is a reduction in our own novelty claim, found by us, kept.

### 22.6 MANUSCRIPT CHANGES

Three false/overstated claims corrected:
  intro  "that premise has never been tested" -> the audit result, with the
         instrument (not the control) named as what is missing
  concl  "the control arm that figure has never been accompanied by" -> we ran
         it in our pipeline, the literature runs it too, our collapse is ours
  relwk  "Our findings instantiate two failures ... a missing no-treatment
         control arm" -> two failures, and an explicit note that we expected a
         third and our own audit removed it
NEW section \section{What the literature actually reports} \label{sec:audit}
  with tab_audit.tex and six paragraphs: the refutation of our premise, the
  keyword-trap warning, the healthy-baseline finding, the missing instrument,
  the two corroborating studies, the second client-FPR instance, and the
  non-IDS provenance count.
Bibliography grew from 9 to 24 entries. Before this audit the paper made
claims about "this literature" while citing none of it -- a reviewer would
have asked "which papers?" and we had no answer.

Compiled: 18 pages (was 16), 0 errors, 0 undefined citations.
Backups: paperA.tex.bak7 (pre-G5), .bak8 (pre-audit-section).

### 22.7 WHAT THIS DOES TO THE PAPER'S THESIS -- OPEN DECISION FOR THE USER

The paper can no longer be "the evidence base is invalid because nobody ran
the control arm". The defensible thesis is now narrower and, we think, better:

  1. An implementation-level mechanism. Aggregating parameters() leaves
     BatchNorm statistics at initialization; this silently decides whether a
     federated IDS baseline works. 83-100% of the gap, three benchmarks, two
     directions. Nobody has described this; 3 of 3 papers that state a
     normalizer use BatchNorm, so it is live.
  2. A measurement discipline that is now evidenced: 5 of 6 studies cannot see
     threshold collapse because they report no threshold-independent metric.
  3. A confound: the canonical flip direction doubles as class rebalancing,
     with a within-dataset symmetry test. (The dose-response claim was
     withdrawn in 21.3.)
  4. A quantitative strengthening of a published-but-underpowered finding:
     robust aggregators harm a clean task. 10 seeds, Holm, false-alarm cost.
  5. A self-correction: our own preprint fails under the corrected protocol.

Claim 1 is the paper. Claims 2-5 support it. The title should probably lose
"Poisoning-Defense Evaluation" framing in favour of the normalization
mechanism. NOT changed unilaterally; user decides.

---

## 23. PRESENTATION OVERHAUL (2026-11-30, after user review)

User raised three defects and later asked to match the style of their own
published paper (PAVE, doi pending, same second author).

### 23.1 Margin overflow -- ROOT CAUSE FOUND

The Elsevier `cas-dc` class REDEFINES `figure`/`table` so the optional
argument is a KEY-VALUE list, not a float specifier:

    \RenewDocumentEnvironment { figure } { O{} }
      ... \keys_set:nn { cas / fig } { #1 }
          \csxdef{fps@figure}{\l_fig_pos_tl}
          \@float{figure}          % no specifier passed

So `[!t]`, `[htbp]`, `[!tbp]` are parsed as keys, the position comes out
EMPTY, and LaTeX warns "No positions in optional float specifier. Default
added (so using `')" and defers the float to the end of the document. This is
why all seven figures piled on pages 19-21.

Correct syntax: `[pos=tbp]`, and for starred environments
`[pos=tbp,width=\FullWidth]` (figure*: `width=\textwidth`) -- the starred
defaults are `O{width=...}`, so passing only `pos=` SILENTLY DROPS THE WIDTH.

Reproduced in a 12-line minimal document before fixing. Dead ends ruled out
first, each tested: raising topnumber/totalnumber/textfraction (no effect),
removing stfloats (no effect), removing the unused `algorithm`/`algorithmic`
packages (no effect, but they were genuinely unused and stayed removed),
redefining \fps@figure in the preamble and in \AtBeginDocument (no effect,
because the class recomputes it per environment).
make_paperA_tables.py now emits the class syntax. Figures now land on pages
5-12. Specifier warnings: 0.

Two visible overflows also fixed: tab_prevalence / tab_norm / tab_asb were
single-column `table` in a two-column class and ran off the page edge (129.8,
105.7, 54.3 pt) -> `table*`; and the ASB equation overflowed its column into
the neighbouring table -> rewritten with `split` and shorter subscripts.

### 23.2 Figures: 1 -> 7

New make_paperA_figures.py reads the SAME JSON the tables read, so a figure
and its table cannot disagree. Four data figures (prevalence dose-response,
mechanism recovery, round horizon, defenses on a clean task) plus two TikZ
schematics (research design, mechanism) plus the existing rank-vs-decide.
Nine tables moved to a new appendix "Full numerical results" so the body is
figure-led. Repo now ships the figure generator and all 13 figures.

### 23.3 Style alignment with PAVE

Differences measured against the published paper, then closed:
- citations: paperA used `\usepackage[numbers]{natbib}` with the author-year
  `cas-model2-names` bst, rendering `[19]` where PAVE renders
  `(Wong et al., 2020)`. `[numbers]` dropped.
- named framework: PAVE has one, this paper had none. Named SANE
  (Statistics-Aware Normalization Evaluation), defined in Sec 4, used in the
  abstract, highlights, contributions and conclusion. CAVE was rejected as too
  close to PAVE to be read as anything but a typo.
- highlights: PAVE has a Highlights page, this paper had none. Added, five
  bullets, same shape. NOTE: the environment expands \prelimstitle, so it must
  sit AFTER the title declarations, immediately before \maketitle.
- abstract: 470 -> ~310 words, restructured to PAVE's shape (untested
  assumption -> "we propose X" with numeric scale -> "X revises standard
  conclusions" with numbered findings -> closing contribution).
- introduction: added PAVE's funnel opening with dense survey citations, and
  "Objectives."/"Approach." paragraphs.
- title: now "SANE: A Statistics-Aware Framework for Evaluating Poisoning
  Defenses in Federated Learning-Based Intrusion Detection".

### 23.4 TWO STALE CLAIMS CAUGHT WHILE REWRITING

The abstract AND the introduction both still asserted that the attack's effect
is "monotone in benign prevalence". Amendment 3 WITHDREW that claim when the
pre-registered falsification rule fired on the G2 sweep (21.3). The body had
been corrected; these two were not. Both removed. Only one mention survives,
in the withdrawal sentence itself, which is correct.

Lesson: when a pre-registered claim is withdrawn, grep the whole manuscript
for its wording, not just the section that argued it.

### 23.5 Bibliography 24 -> 38

Nine surveys and the six audited FL-IDS defense papers were sitting uncited in
refs_paperA.bib while the paper made claims about "this literature". The
funnel opening cites them. A critique that cites none of its object is the
first thing a reviewer attacks.

### 23.6 State

22 pages + Highlights page, 0 errors, 0 undefined citations, 0 float specifier
warnings, 10 overfull boxes (largest is the 123.6pt cas-dc \maketitle internal
artifact, verified by eye to be invisible on page 1; the rest are <= 11pt).
Provenance audit: 7 of 184 prose figures not in stats_paperA.txt/tab_*.tex --
five are the declared diagnostic-script exceptions, two (0.9102, 0.9904) are
in results/paperA_g5_audit.json, which the paper names.
Repo URL filled from the user: github.com/robotumbel/fl-ids-normalization-collapse
Backups: paperA.tex.bak13 (pre-style), .bak14 (pre-title/intro).

---

## 24. ARS FIVE-SEAT PEER REVIEW (2026-12-01) -- UNANIMOUS MAJOR REVISION

Full ARS `academic-paper-reviewer` run. Phase 0 configured four cards; Phase 1
ran five role-separated seats (Journal-Fit for Array, Methodology, Domain,
Perspective, Devil's Advocate) with no cross-referencing. Every checkable
claim below was VERIFIED by me against the code or the manuscript before
being accepted; the ones that failed verification are recorded as rejected.

All five seats: **Major Revision**. None recommended reject; none recommended
accept.

### 24.1 BLOCKING: three of five defenses are not the rules they name

Raised by R2 (Domain). All three verified by reading the code.

**FLTrust is not FLTrust.** `defense/fltrust.py` builds `scaled_deltas` with
the magnitude normalisation `(d_flat / d_norm) * server_norm` that DEFINES the
rule (Cao et al., NDSS), then never returns it; and `FLTrustServer` never
overrode `_apply_aggregated_update`, so the base class applied a trust-
weighted average of RAW deltas. Verified: the `return` at fltrust.py:95 emits
only weights / trust_scores / detected_malicious, and `grep
_apply_aggregated_update defense/*.py` shows overrides in flame.py and
trimmed_mean.py but NOT fltrust.py.
  Consequence: FLTrust is the worst cell in the headline claim (FPR 0.4434,
  -0.2102 MCC) and the abstract's "0.44 against 0.05" comes from it.

**Second FLTrust defect, same file.** `aggregate()` read
`kwargs.get("local_epochs", 1)`, but `local_epochs` is a NAMED parameter of
`FLServer.run()` (server.py:63) and therefore never reaches `**kwargs`. The
server trained its root model for 1 epoch against the clients' 3, every run.

**FLAME uses DBSCAN, not HDBSCAN.** flame.py:4 docstring says HDBSCAN;
flame.py:80 calls `DBSCAN(eps=0.5, min_samples=3)`. FLAME specifies
`min_cluster_size = N/2 + 1`, which guarantees the accepted cluster is a
majority; with `min_samples=3` a three-client cluster can be accepted as
legitimate. This predicts exactly the instability we report (0.5030 +- 0.2457).
`config.py:179` also names the field `min_cluster_size` while the value is
passed to DBSCAN's `min_samples` -- different concepts.

**Trimmed mean runs below its own guarantee.** `config.py:169 trim_ratio=0.1`
trims 2 clients per side at n=20 while the threat model sets 6 malicious. Yin
et al. require beta >= the Byzantine fraction (0.3), so the guarantee is void
by construction and the rule's failure is predicted by its parameterisation.

**Implication.** The claim "all five defenses are worse than FedAvg" cannot
stand as written: a badly implemented baseline is the strongest alternative
explanation for a negative result, and the manuscript reports no defense
hyperparameter other than f=6, so a reader cannot see any of this. For a paper
whose deliverable is a reporting checklist this is a failure to apply its own
standard to itself.

FIXED SO FAR (2026-12-01): fltrust.py now computes
`agg = sum(scaled_deltas) / ts_sum`, returns it as `_agg_delta`, and overrides
`_apply_aggregated_update`; server.py now forwards local_epochs, batch_size
and learning_rate into `aggregate()`. All six defenses accept **kwargs, so the
forwarding is safe. FLAME, trimmed mean, the re-run, and the manuscript
numbers are NOT yet done.

### 24.2 The framework does not contain its own central quantity

Raised by EIC. Verified. SANE's five protocol items and the seven reporting
requirements contain no item about the decision threshold, although the paper
now says the threshold is what collapses and that one scalar moves MCC from
0.0000 to 0.7038. The title promises a calibration-aware framework the
normative content does not deliver. Remedy: a sixth SANE item and an eighth
requirement -- report the operating threshold and how it was chosen on
held-out data, and report metrics at 0.5 AND at the calibrated cut.

### 24.3 The threshold table is a 2x2 factorial read as one contrast

Raised by R1 (Methodology). Verified arithmetically from tab_threshold.
Reading all four cells of CICIoT2023-std: main effect threshold +0.5036, main
effect statistics +0.2356, interaction -0.4004. Statistics still add +0.0354
AFTER the threshold is set (0.7392 vs 0.7038), and the threshold still matters
on the balanced benchmark. So both of my paragraph headings overstate: "the
threshold is the whole story" and "the normalizer is the whole story" are each
false as written. Remedy: report the factorial (two main effects plus
interaction, with CIs) and retitle both paragraphs.

### 24.4 Equivalence inferred from failure-to-reject

Raised by R1, echoed by DA. "Once the threshold is set, a model whose
BatchNorm buffers are still at their initialization is not distinguishable
from a LayerNorm model (+0.0155, p = 0.3125)" -- plus "indistinguishable from
the full split, p = 0.6250" and "100.1% of the gap ... p = 1.0000". This is
precisely the reading our own Threats section forbids for ASB. Remedy: TOST
with a declared margin, or paired bootstrap CIs.

### 24.5 Holm family never defined, and applied asymmetrically

Raised by R1. Holm is applied to the 5-defense family in tab_bal10 and
tab_rev10, but RQ3's "every defense significantly outperforms FedAvg" carries
no correction at all although tab_control reports 15 comparable tests. Under
Holm over 15 only Multi-Krum survives. Remedy: pre-specify the family, or use
BH-FDR over the confirmatory set and report both.

### 24.6 Other verified findings

- Section 3.3 still derives the mechanism from averaging buffers ACROSS
  clients, which Section 6.3 refutes (they are never transmitted). FIXED.
- "Two amendments" where there are now four. FIXED.
- tab_threshold's footnote contradicts the section prose. NOT yet fixed.
- tab_recalib2's footnote still says "the whole collapse". NOT yet fixed.
- "eight are poisoning defenses" carried seven citations. FIXED.
- G6 driver and paperA_g6_threshold.json were missing from the replication
  package while make_paperA_tables.py loads them, contradicting "every number
  is produced by that script". FIXED.
- Two SD computations used ddof=0 while the rest used ddof=1 (ratio exactly
  sqrt(5/4), which is how R1 spotted it). FIXED, unified on sample SD.
- README, CITATION.cff and .zenodo.json still carry the withdrawn title.
  NOT yet fixed.
- The 16-study audit is used as evidence but reported with no search strategy,
  no eligibility criteria, a single rater and no inter-rater reliability,
  while the paper demands reporting standards of others. NOT yet fixed.
- "pre-registered" is claimed with no dated external registration; PROTOCOL.md
  is a living file in the authors' own repo. NOT yet fixed.
- R2: the Conclusion's claim that the reverse flip direction "is not evaluated
  in this literature" is not supported by our own audit instrument, which
  never coded flip direction for any study. NOT yet fixed.
- R2: "and that pattern is common" (Sec 5.3) is an empirical prevalence claim
  with no evidence, and contradicts Section 7. NOT yet fixed.

### 24.7 Claims I checked and REJECTED

- DA asserted the reverse-flip test was run "inside the broken-BN regime".
  False: run_grid_paperA_rev.py explicitly installs LayerNorm. The FPR 0.797
  it cites is the LayerNorm residual prevalence problem.
- (From the earlier internal council) Executor and Expansionist asserted that
  imbalance confounds the BatchNorm finding and asked for a 2x2
  norm-by-prevalence experiment. That experiment already exists: at exactly
  50/50, where prevalence is removed by construction, BatchNorm still gives
  0.0335 against LayerNorm's 0.7049.

### 24.8 What the panel praised, with four seats converging

The no-attack control arm; the identification control that refuted the
authors' own mechanism; the pre-registered falsification rule actually
executed; the seed escalation that removed the only finding favourable to the
authors' own defense; and the audit that refuted the authors' own premise.
R2, the harshest seat, judged the distinction from FedBN **technically
correct** and explicitly **not** rediscovery. The methodological contributions
(control arm, ranking/decision dissociation, balanced benchmark, ASB, the
one-line diagnostic) survive intact even if every claim about the defenses has
to be withdrawn.

### 24.9 Decision

NOT submittable. The FLTrust defect alone invalidates a number in the
abstract. Order of work: fix FLAME and trimmed mean, re-run the affected
cells, then update every dependent number, then the writing items above.

### 24.10 Smoke test of the FLTrust fix (2026-12-01)

CICIoT2023-bal, m0 (no attacker), LayerNorm, 15 rounds, seed 42:

  before the fix : MCC 0.3270   FPR 0.7874
  after the fix  : MCC 0.5237   FPR 0.4967

The defect was real and material: +0.1967 MCC and -0.2907 FPR on one seed.
FLTrust remains below FedAvg (0.7094 at n=10), so the DIRECTION of the
"defenses are worse than FedAvg" claim may survive, but every FLTrust number
in the paper is wrong, including the abstract's "false-positive rates up to
0.44 against 0.05", which is FLTrust's.

Cells needing a re-run once FLAME and trimmed mean are also fixed:
paperA_grid, paperA_grid10, paperA_grid_ln, paperA_grid_rev,
paperA_grid_rev10, paperA_g4_bal10 -- i.e. every grid that contains these
three rules, in both arms, on all three benchmarks.

---

## 25. ACTING ON THE PANEL (2026-12-01)

Everything in Section 24 that was marked NOT yet done, except the numbers that
depend on the re-run in 25.3.

### 25.1 The three rules now are the rules they name

**FLTrust** (defense/fltrust.py). `aggregate()` now returns the
magnitude-rescaled, trust-weighted update it was already computing, and
`FLTrustServer._apply_aggregated_update` applies it:

    g = ( sum_i TS_i * (||g_0|| / ||g_i||) * g_i ) / sum_i TS_i

Before the fix the base class averaged RAW deltas, which discards the
magnitude normalisation that defines the rule. Second defect, same file: the
root model trained for 1 epoch because `local_epochs` is a NAMED parameter of
`FLServer.run()` and never reached `**kwargs`; federated/server.py now
forwards local_epochs, batch_size and learning_rate into `aggregate()`. All
six defenses accept `**kwargs`, so the forwarding is safe.

**FLAME** (defense/flame.py). Three changes:
  - DBSCAN(eps=0.5, min_samples=3) -> `sklearn.cluster.HDBSCAN` with
    `min_cluster_size = floor(n/2) + 1` (= 11 at n = 20),
    `allow_single_cluster=True`, `metric="precomputed"`. That size IS FLAME's
    filtering guarantee: any cluster HDBSCAN may return is a majority of the
    clients, so an attacker-only cluster cannot be accepted while the
    attackers are a minority. With min_samples=3 a three-client cluster could
    be accepted, which is exactly the instability we reported (0.5030+-0.2457).
  - clustering moved from a 50-dim Gaussian random projection to pairwise
    cosine distance in the FULL update space. n is ~20, so the n x n matrix is
    free and the projection bought only noise.
  - constant sigma = 1e-3 -> FLAME's adaptive sigma = lambda * S_t, with S_t
    the accepted median norm that also sets the clipping bound. Measured
    effect of this one is small (sigma 0.00125 vs 0.00100, ratio 1.25), so the
    DBSCAN->HDBSCAN change is what matters.
  - `_flame_fallback` records rounds in which every client was marked noise.

**Trimmed mean** (config.py). trim_ratio 0.10 -> 0.30. Yin et al. require
beta >= the Byzantine fraction; the threat model sets 6 of 20, so at 0.10 the
rule trimmed 2 of 6 attackers per side and its own guarantee was void by
construction. run_quick_test.py synced to 0.30.

**config.py naming.** `FLAMEConfig.min_cluster_size: int = 3` was passed to
DBSCAN's `min_samples`, a different concept. Now `noise_lambda` and
`min_cluster_size: Optional[int] = None`, where None means FLAME's own rule.
run_experiments.py updated to the new keywords; FLAMEServer still accepts
`noise_multiplier` so older drivers keep working.

Backups: defense/fltrust.py.bak, defense/flame.py.bak, federated/server.py.bak,
config.py.bak2.

### 25.2 Measured effect of the repairs, CICIoT2023-bal, m6, seed 42, LayerNorm

15 rounds, 3 local epochs, i.e. the real grid configuration, not a smoke test:

                before (cached)        after the fix
  TrimmedMean   MCC 0.6511 FPR 0.2327  MCC 0.6229 FPR 0.3043
  FLTrust       MCC 0.3836 FPR 0.7162  MCC 0.5012 FPR 0.5380
  FLAME         MCC 0.6392 FPR 0.2593  MCC 0.6468 FPR 0.0001
  (FedAvg, unchanged reference: MCC 0.7039 FPR 0.0560)

The FLAME result is the one that changes a claim: a correctly parameterised
FLAME reaches FPR 0.0001 on this cell, BELOW FedAvg's 0.0560, at a slightly
lower MCC. The abstract's "false-positive rates up to 0.44 against 0.05" is
FLTrust's and is in any case wrong; the FPR direction of the headline claim
can no longer be assumed and must be read off the re-run.

A 3-round / 1-epoch smoke of the repaired FLAME collapses (MCC 0.0000,
FPR 1.0000, ROC-AUC 0.8974). That is undertraining plus median-norm clipping,
not a defect: the same configuration at 15 rounds is healthy. Diagnosed with
scratchpad/diag_flame.py, which instruments accepted-cluster size, malicious
clients inside the accepted cluster, sigma, and the parameter norm per round.
At 15 rounds HDBSCAN accepts 11 clients per round, 2 to 4 of them malicious.

### 25.3 Selective re-run (rerun_fixed_defenses.py)

`run_single_experiment` reseeds torch and numpy at the start of every run, so
each (method, seed) result is independent of execution order. FedAvg,
Multi-Krum and TABAD are untouched by the repairs, so their cached per-seed
metrics remain valid and only the three repaired rules are recomputed:
66 grid cells, 450 per-seed runs, about 140 s each, ~17.5 h total, instead of
900 runs.

The script backs every superseded file up to results/pre_defensefix_backup/,
strips only the three methods from the six grids and the 22 per-seed caches,
then runs the six drivers in the order the paper's claims depend on them:
grid_ln, grid, g4_bal10, grid10, grid_rev, grid_rev10. Each driver's own
resume logic then recomputes exactly the stripped cells.

Launched detached 2026-12-01 13:33 (Start-Process, PID 16688),
logs/rerun_fixed_defenses.log. AC sleep and hibernate timeouts set to 0 for
the duration; the original AC standby timeout was 1800 s and must be restored
with `powercfg /change standby-timeout-ac 30`.

### 25.4 Statistics the panel asked for (make_paperA_tables.py)

**TOST and bootstrap intervals** replace equivalence-from-non-significance.
`boot_ci` (20000 percentile resamples on the paired differences), `tost` (two
one-sided paired t-tests), `eq_verdict` (difference / equivalent /
inconclusive), margin TOST_MARGIN = 0.05 MCC declared before use. Results:

  2048 rows vs the full split      +0.0036 [-0.0063, +0.0187] TOST 0.0017 EQUIV
  CICIoMT m0, LN minus re-estimated -0.0005 [-0.0044, +0.0024] TOST <0.001 EQUIV
  CICIoT  m0, LN minus re-estimated +0.0277 [-0.0990, +0.1317] TOST 0.3760 INCONC
  CICIoT-std, LN minus broken BN
     at a fixed threshold           +0.0155 [-0.0020, +0.0330] TOST 0.0121 EQUIV
  CICIoT-bal, threshold vs stats    +0.0238 [-0.0899, +0.1379] TOST 0.3564 INCONC

So two of the three "indistinguishable" claims survive as actual equivalence
and one is downgraded to inconclusive in the manuscript. This is the right
outcome: the test was run, it did not merely rubber-stamp the prose.

**The 2x2 factorial.** The four BatchNorm arms of the threshold control cross
statistics (initialization / re-estimated) with threshold (0.5 / calibrated),
so they are a factorial and tab_factorial.tex now reports it:

  CICIoT2023-std  threshold  +0.5036 [+0.4783, +0.5290]
                  statistics +0.2356 [+0.2056, +0.2656]
                  interaction -0.4004 [-0.4896, -0.3289]
                  simple effect of threshold: +0.7038 broken, +0.3034 fixed
                  simple effect of statistics: +0.4358 at 0.5, +0.0354 calib.
  CICIoT2023-bal  threshold  +0.3440   statistics +0.3202
                  interaction -0.4840
                  simple: +0.5860 / +0.1020 and +0.5623 / +0.0782

Both main effects exclude zero on both benchmarks, so BOTH paragraph headings
("the threshold is the whole story", "the normalizer is the whole story") were
false as written and are gone. The large negative interaction is the finding:
the two repairs are near-substitutes, each worth much less once the other has
been applied. This is a stronger and simpler statement than what it replaced.

**Holm family declared.** The confirmatory families are now stated in Threats:
the five defense-vs-FedAvg ASB tests within each flip direction, and, for RQ3,
the fifteen defense-vs-FedAvg no-attack comparisons of tab_control (5 rules x
3 benchmarks). Holm is applied to the RQ3 family in the log; with the three
repaired rules currently stripped the family is 6, and 2 of 6 survive
(Multi-Krum p_Holm 0.0117, TABAD 0.0391). At the full 15, Multi-Krum's
0.0020 x 15 = 0.030 still survives and TABAD's 0.0078 x 14 = 0.109 does not.
The RQ3 prose must be rewritten from the completed family, not from this.

### 25.5 Manuscript changes made

- SANE now has six items, the sixth being a declared operating threshold, with
  our own identification control given as the reason it exists.
- Reporting requirements 8 (operating threshold and how it was chosen, metrics
  at 0.5 and at the chosen cut) and 9 (every defense hyperparameter against
  the value its source prescribes, with deviations). Contributions, abstract
  and conclusion updated from seven to nine.
- tab_defparams.tex: the hyperparameter table, with a deviations column that
  states all three of our own corrected defects. Plus a paragraph in the
  federated setup saying that writing the table is what exposed them, and why
  requirement 9 asks for a table rather than a prose assurance. This turns the
  panel's blocking finding into the paper's own compliance demonstration.
- Section 3.3 no longer derives the mechanism from averaging buffers across
  clients, which Section 6.3 refutes. It now rests on the affine parameters,
  which ARE averaged, and defers the statistics to Section 6.3.
- "Two amendments" -> "Four amendments" (the appendix has four).
- "eight are poisoning defenses" now carries the eighth citation.
- "and that pattern is common" replaced by what we actually observed, with the
  explicit statement that 3 of 16 studies name a normalizer and none states
  aggregation granularity, so prevalence cannot be checked from what is
  published, which is itself the argument for requirement 2.
- The Conclusion's reverse-flip-direction claim narrowed to the six papers we
  read, with the note that the audit instrument never coded flip direction.
- Audit methods paragraph: sampling frame, a priori exclusions, 17 sought /
  16 obtained / 6-2-8 classification by what each paper evaluates, reading
  rather than keyword matching, and every coded value stored with its
  establishing sentence.
- Threats: new "Multiplicity and equivalence" paragraph; a new paragraph on
  what the audit instrument can and cannot support, including single-rater;
  and the re-estimation equivalence claim restated as tested.
- Pre-registration stated precisely: a dated, version-controlled protocol with
  amendments timestamped in the commit history, explicitly NOT an external
  registry deposit.
- Repo metadata (README.md, CITATION.cff, .zenodo.json, codemeta.json,
  LICENSE) carried the withdrawn title and the single-cause framing; all five
  updated to the SANE title and the two-displacer account, and the
  "pre-registration" keyword replaced by "evaluation methodology".

Compiles clean: 28 pages, 0 errors, 0 undefined references or citations.
Backups paperA.tex.bak22 (before the SANE/requirement patch) and .bak23
(before the prose patch).

### 25.6 Still open, and why

- Every number that involves trimmed mean, FLTrust or FLAME is stale until the
  re-run finishes. That includes the abstract's "false-positive rates up to
  0.44 against 0.05", the RQ3 prose, tab_control, tab_corrected, tab_asb,
  tab_reverse, tab_asbrev, tab_rev10, tab_bal10 and the figures built from
  them. Do NOT submit before these are regenerated and re-read.
- The RQ3 Holm family must be recomputed at 15 and the prose written from it.
- The replication package must be rebuilt after the re-run so the shipped
  result files match the paper.

Not eliminable, and staying in Limitations: one attack family (label flipping,
both directions), one architecture, one poison rate, one malicious fraction,
n = 5 in many cells, a single-rater audit, and the fact that the hazard cannot
be demonstrated in any published FL-IDS codebase because the code is not
released.

---

## 26. 2026-12-02: PARALLELISING THE RE-RUN, AND THREE DEFECTS IN OUR OWN
##     FIGURE PIPELINE

### 26.1 The re-run slept

Launched 2026-12-01 13:33. The log shows nothing between 17:26 and 11:41 the
next morning: the machine slept despite `standby-timeout-ac 0`, which prevents
idle sleep only and not a closed lid. 94 of 450 runs had completed. The
session now also holds a keep-awake through the Claude app, with the same
limitation, so the lid must stay open.

### 26.2 Three processes instead of one

With one driver running, the GPU sat at 33% utilisation and 135 MiB of 6 GB.
Each driver writes its own grid file and its own per-seed caches, and
`run_single_experiment` reseeds torch and numpy at the start of every run, so
two drivers can run side by side without touching each other's state. A driver
whose cells are already cached finishes in seconds, so overlap wastes time and
never produces a wrong result.

`run_drivers.py` takes driver names and runs them in sequence. Launched:

    P1 (the original orchestrator)  grid_ln, grid, g4_bal10
    P2  grid10
    P3  grid_rev, grid_rev10

Measured effect: one process ran 1 run per ~135 s; three run 1 run per ~100 s
aggregate, i.e. ~1.35x, not 3x. The work is launch-bound rather than
throughput-bound (20 clients x 3 epochs of small batches per round), so a
fourth process would buy nothing and was not started. Revised estimate: the
450 runs finish around 21:30 on 2026-12-02.

### 26.3 The figure pipeline had three defects, found while waiting

**It aborted on the first failure.** A missing method in a mid-recompute
result file raised `KeyError` and took the other ten figures with it. Each
figure is now called inside its own guard, and the run ends with a count and a
list of what failed.

**Worse: two figures were skipped SILENTLY.** `fig_seed_escalation` and
`fig_defenses` return early when a cell is incomplete, which leaves
YESTERDAY'S PNG on disk and in the compiled paper, with no error anywhere. The
runner now records a timestamp before the call and compares the file's
modification time afterwards, so a silent skip is reported as STALE and the
script exits non-zero. This is the same class of defect as the one the paper
is about: a failure that produces a plausible-looking artifact instead of an
error.

**A figure in the paper was produced by no script at all.**
`fig_rank_vs_decide_CICIoT_bal.png`, Figure 4 in the manuscript, was the
output of an earlier script that is no longer part of the pipeline. It was
therefore neither regenerated from the current results nor present in the
replication package, which contradicts the paper's own claim that every figure
is produced by the shipped scripts. Rebuilt as `fig_rank_decide_bal()` in the
current house style, writing to the same filename so the caption stays valid,
reading the same result files the tables read.

Five further PNGs in the manuscript directory (`fig_asb_CICIoMT`,
`fig_asb_CICIoT`, `fig_asb_CICIoT_bal`, `fig_rank_vs_decide_CICIoMT`,
`fig_rank_vs_decide_CICIoT`) were outputs of that same retired script and are
referenced nowhere. Moved to `superseded_figs/` rather than deleted. Twelve
PNGs remain: the eleven the paper includes, plus `fig_rank_vs_decide.png`,
which the current script produces and the paper does not use.

### 26.4 "Independently" was the wrong word

The factorial of Section 25.4 measures an interaction of -0.4004 and -0.4840,
so the two conditions that displace the threshold are NOT independent in their
effects: each is worth much less once the other has been removed. Six places
said "two conditions displace it independently", which implies additivity the
data refute. All six now say that either of the two is enough to displace it,
which is what we measured and what we meant. The highlight is 75 characters.

### 26.5 Abstract back under the limit

The move from seven to nine reporting requirements pushed the abstract to 252
words against Elsevier's 250. Two cuts that lose no content ("Defenses against
data poisoning" -> "Poisoning defenses"; "so the decision threshold is what
collapses" -> "so what collapses is the threshold") bring it to 249. All five
highlights are between 66 and 75 characters against the 85 limit.

### 26.6 A stale-number inventory, so the final pass is mechanical

`PaperA-eval-critique/RERUN_CHECKLIST.md` lists every line of paperA.tex that
carries a hand-written number involving a repaired rule (11 locations, 22
lines) and every claim that quantifies over the defense set and could flip
rather than merely move (5 groups). It also records the two lines that look
stale and are not: the TABAD trust-inversion factor 1.33, and Zhu et al.'s own
published accuracies, which we quote.

Generated tables regenerate themselves; the checklist exists because prose
does not.

### 26.7 Replication package

`build_paperA_repo.py` now also ships `rerun_fixed_defenses.py`,
`run_drivers.py`, `RERUN_CHECKLIST.md`, and the 28 files of
`results/pre_defensefix_backup/` (2.1 MB), which hold every grid and per-seed
cache as it stood before the three rules were repaired. Shipping the
superseded numbers is the point: the before/after comparison is then
reproducible by anyone, over the whole grid rather than the single cell quoted
in Section 25.2.

---

## 27. 2026-12-02 EVENING: THE RE-RUN COMPLETED, AND WHAT IT CHANGED

### 27.1 Completion

450 of 450 per-seed runs recomputed; every driver exited rc=0 (P1 all six,
P2 grid10, P3 grid_rev and grid_rev10). All caches parse; none corrupt. The
atomic write path (`json.dump` to `OUT + ".tmp"` then `os.replace`) was
verified rather than assumed, which is why the two sleep interruptions cost
only time.

The machine slept twice: 17:26-11:41 overnight (recorded in 26.1) and
16:55-17:16, visible in the log as seed 555 of TrimmedMean taking 21.6 minutes
between round 1 and round 10 while reporting t = 9.5 s per round. Nothing was
lost either time. `standby-timeout-ac` restored to 30 min.

### 27.2 Tables and figures regenerated

16 tables + stats_paperA.txt, and 12 of 12 figure groups with no STALE report
from the mtime check added in 26.3.

### 27.3 What the repaired rules changed, and what survived

**Claims that SURVIVED unchanged.** All of the headline claims, which is the
important outcome because they were the ones at risk:

  - All five defenses worse than FedAvg on the clean balanced task at ten
    seeds, every one surviving Holm (p_Holm <= 0.0195, was <= 0.0098).
  - All five above FedAvg's false-positive rate in that cell. The single-cell
    FLAME FPR 0.0001 of 25.2 did NOT generalise: over ten seeds FLAME's FPR is
    0.2258 against FedAvg's 0.0531. The FPR framing of the headline claim is
    therefore intact, which the single cell had put in doubt.
  - No defense significantly attack-specific in any of 15 ASB cells.
  - All five ASB values negative on CICIoT2023-std.
  - Four of five five-seed reverse-direction effects erased at ten seeds.
  - The trajectory defense's ASB (+0.0976, p = 0.0273, p_Holm = 0.1367) and
    every other TABAD, FedAvg and Multi-Krum number, none of which were
    touched by the repairs.

**Numbers that MOVED.** Mostly because the broken FLTrust and the
`min_samples=3` FLAME had been producing extreme false-positive rates:

                          before            after
  FLTrust  m0 delta       -0.2102           -0.0400
  FLTrust  m0 FPR          0.4434            0.0911
  FLAME    m0 delta       -0.2064           -0.0974
  FLAME    m0 FPR          0.3797            0.2258
  FLAME    m0 sd           0.2457            0.1596
  TrimmedMean m0 delta    -0.0176           -0.0274
  RQ3 FLTrust gap         +0.1763           +0.3069
  RQ3 FLAME gap           +0.1567           +0.0972
  RQ3 TrimmedMean gap     +0.2057           +0.2276
  RQ3 Friedman chi2       37.99             34.80
  abstract FPR ceiling     0.44              0.23
  conclusion FPR multiple  >8x               >4x

FLAME is still the least stable rule by a factor of three (sd 0.1596 against
0.0249-0.0530), so the instability finding stands; the majority constraint
reduced it rather than removing it, exactly as 25.1 predicted.

**Claims that had to be WEAKENED, and why that is right.**

  - *RQ3 per-rule significance.* The declared confirmatory family is 15 tests.
    Only Multi-Krum survives Holm (p_Holm = 0.0293). The prose now says the
    per-rule claims are nominal and rests the family-level evidence on the
    Friedman test (chi2 = 34.80, p < 0.0001) and on the effect sizes. This is
    the honest consequence of declaring the family in advance, and it costs
    nothing: RQ3's point is that the gaps appear with no attacker, which is an
    effect-size claim.
  - *The attacked arm at ten seeds.* Two of five survive Holm, not three. The
    other three are now described as losing significance, with their point
    estimates still negative, and explicitly NOT as equivalent to FedAvg.
  - *FLTrust under the reverse attack at ten seeds.* No longer significant
    (p = 0.2500, was 0.0156). Only the trimmed mean joins FedAvg as
    significantly degraded; the other three lose MCC without reaching
    significance.
  - *Balanced-benchmark Friedman in the no-attack arm.* chi2 = 1.90,
    p = 0.8635, not p = 0.5452.

### 27.4 Three accuracy problems found while re-reading, unrelated to the re-run

**"Reversing the flip direction reverses the sign of the attack's effect in
every cell we measured"** is false. It reverses on CICIoT2023-std
(+0.168 -> -0.140 for FedAvg) but on CICIoT2023-bal both directions are small
and negative (-0.0055 and -0.0106), and per rule it reverses in 7 of 12 cells.
Section 6.6 already stated the balanced case correctly; the introduction, the
contribution list, the figure caption and the conclusion did not. All four now
scope the claim to where the attack has a measurable effect at all.

**The conclusion still carried "the threshold is the whole story" / "the
normalizer is",** the two headings the factorial refuted, and "two
*independent* remedies". Replaced by the factorial reading: both main effects
exclude zero on both benchmarks, the interaction is large and negative, and
the two remedies are near-substitutes.

**The escalation summary said the first escalation removed "four of five
effects, including the only one favourable to the authors' own defense".** The
authors' own effect is the one that SURVIVED. Corrected to say it survived
nominally and failed correction, which is what Section 6.7 reports.

### 27.5 Final state

28 pages, 0 errors, 0 undefined references or citations. Abstract 248 words
against Elsevier's 250; highlights 66-75 characters against 85. The one large
overfull box (123 pt at \maketitle) is in the CAS front matter and predates
these edits.

Replication package rebuilt: 135 files, 5.7 MB, including the 2.1 MB
pre-defensefix backup so the before/after of 27.3 is reproducible.

Backup paperA.tex.bak24 taken before this pass.

---

## 28. CORRECTION, 2026-12-03: two provenance claims that the repository did not support

Found while preparing the Array submission, by checking the public repository
against what the paper says about it. Neither error affects any measurement.

**28.1 The amendment count was wrong in two places.** The paper carries four
amendments (Appendix: 2026-11-28, 2026-11-29, 2026-11-29/30, 2026-12-01), but
the Introduction and the Data and code availability section both said "three
dated amendments". Corrected to four in both. The appendix was always right;
the two summaries were written when there were three and never updated after
Amendment 4 was added on 2026-12-01.

**28.2 The commit history does not timestamp the amendments, and the paper
claimed it did.** Pre-registration said the protocol is "a dated,
version-controlled file ... with each amendment timestamped in the commit
history". The public repository
(github.com/robotumbel/fl-ids-normalization-collapse) holds three commits, all
made on 2026-11-30 and all bulk web uploads, so no amendment is timestamped by
it, and Amendment 4 postdates the last push. Back-dating commits to make the
sentence true would be fabrication, so the sentence was corrected instead: the
dates are ours, the repository is published as a snapshot, and the version
history does not independently attest them. The disclaimer about not being a
registry deposit was already present and is kept. The same sentence in the
package README.md was corrected to match.

This is the fifth claim of ours that checking narrowed. It is recorded here
rather than silently fixed, for the same reason the other four are.
