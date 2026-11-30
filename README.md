# Unestimated Normalization Statistics Silently Break Federated Intrusion-Detection Baselines

Code, pre-registered protocol and raw per-seed results for the paper
*Unestimated Normalization Statistics Silently Break Federated
Intrusion-Detection Baselines: a Diagnostic, a Remedy, and What It Changes in
Poisoning-Defense Evaluation* (Kurniabudi and Winanto).

Every number in every table of the paper is produced by
`analysis/make_paperA_tables.py` from the files in `results/`. Nothing is
transcribed by hand. Two groups of figures in the running text are exceptions
and are named as such in the paper: the centralized ceilings, and the
per-feature trajectory separations, which come from `diagnostics/` scripts that
print rather than serialize their output.

---

## The finding in one paragraph

In PyTorch, `model.parameters()` does not include buffers. BatchNorm's
`running_mean`, `running_var` and `num_batches_tracked` are buffers. A federated
server that aggregates parameters only therefore never receives them, and never
estimates them itself unless it runs the model in training mode on server-side
data. After training, every normalization layer of the global model still
reports its initialization: zero mean, unit variance, zero batch count. The
affine scale and shift, meanwhile, *were* trained, on each client, against that
client's own batch statistics, and then averaged. The result is a
client-averaged affine correction applied to a normalization that was never
measured. The decision threshold is misplaced while the ranking stays almost
intact, so MCC collapses toward zero while ROC-AUC stays near 0.99.

Two conditions are both required:

1. the model uses a statistic-bearing normalizer (BatchNorm, and anything else
   that keeps running statistics in buffers), **and**
2. aggregation transfers parameters rather than the full model state.

## The one-minute diagnostic

Run this on your own trained global model. If it prints zeros, you have it:

```python
for m in global_model.modules():
    if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
        print(m.num_batches_tracked.item(), m.running_var.mean().item())
# 0 1.0  ->  the statistics were never estimated
```

Three remedies, in order of preference: aggregate `state_dict()` instead of
`parameters()`; use a client-independent normalizer (LayerNorm, or none); or
re-estimate the statistics post hoc with a single forward pass over held-out
data (`experiments/run_g1_bnbuffer.py` implements this, and 2048 rows suffice).

---

## Layout

```
config.py                 all hyperparameters; paths are relative to this file
requirements.txt

data/                     dataset loading, Dirichlet partitioning, attack injection
models/                   the IDS model (deep MLP with residual blocks)
federated/                FL client and server
defense/                  the six aggregation rules: fedavg, multi_krum,
                          trimmed_mean, fltrust, flame, tabad
evaluation/               metrics, statistical validation

benchmark/
  build_balanced_ciciot.py  builds the exactly balanced binary CICIoT2023 task
  verify_bal.py             checks the built file

experiments/              one driver per grid reported in the paper (below)
diagnostics/              scripts that identify the mechanism
analysis/
  make_paperA_tables.py     regenerates every table and the statistics log

results/                  raw per-seed result files (JSON)
tables/                   the generated LaTeX tables and stats_paperA.txt,
                          as they appear in the submitted paper
audit/                    the literature audit's DOI list (the verdicts are
                          results/paperA_g5_audit.json, read by the generator)
PROTOCOL.md               the pre-registration, with all three amendments
```

## Reproducing the tables without re-running anything

The result files are included, so the whole analysis runs in seconds:

```bash
pip install -r requirements.txt
python analysis/make_paperA_tables.py
```

This writes 14 `tab_*.tex` files and `stats_paperA.txt` into `tables/`
(override the destination with `PAPERA_OUTDIR`). We verified that this
reproduces the shipped `tables/` **byte for byte** from `results/` alone.

`stats_paperA.txt` is the audit trail: every test statistic, every trend and
every per-seed value quoted anywhere in the paper.

## Which driver produced which table

| Driver | Paper |
|---|---|
| `experiments/run_grid_paperA.py` | uncorrected (BatchNorm) protocol, 5 seeds — `tab_control` |
| `experiments/run_grid_paperA10.py` | the same cells at 10 seeds (these override the 5-seed ones) |
| `experiments/run_grid_paperA_ln.py` | corrected (LayerNorm) protocol — `tab_corrected`, `tab_asb` |
| `experiments/run_grid_paperA_rev.py` | reverse flip direction — `tab_reverse`, `tab_asbrev` |
| `experiments/run_grid_paperA_rev10.py` | the pre-registered escalation to 10 seeds — `tab_rev10` |
| `experiments/run_g1_bnbuffer.py` | the mechanism: statistics supplied post hoc — `tab_recalib` |
| `experiments/run_g1b_recalib.py` | the same on two further benchmarks, both arms — `tab_recalib2` |
| `experiments/run_g2_prevalence.py` | within-dataset prevalence sweep — `tab_prevsweep` |
| `experiments/run_g3_rounds_ln.py` | round horizon, 15/30/50 — `tab_horizon` |
| `experiments/run_g4_bal10.py` | clean balanced task, 10 seeds, six rules — `tab_bal10` |
| `experiments/sanity_centralized.py` | the centralized ceilings |
| `diagnostics/diag_bn.py`, `diagnostics/diag3.py` | buffer state and per-feature separations |
| `diagnostics/measure_realized_poison.py` | realized versus nominal flip share |
| — | `tab_audit` is built from `results/paperA_g5_audit.json` |

Drivers import from the repository root, so run them with the root on the path:

```bash
PYTHONPATH=. python experiments/run_g4_bal10.py
```

Every driver writes incrementally and resumes from its own cache, so an
interrupted run continues where it stopped.

## Data

**The datasets are not included.** CICIoT2023 and CICIoMT2024 are not ours to
redistribute, and they are gigabytes. Obtain them from the Canadian Institute
for Cybersecurity, then point `config.py` at them (`DATASET_DIR`, which is
relative to the repository root).

The exactly balanced benchmark used throughout the paper ships as its build
script rather than as re-hosted data. It is deterministic at seed 42, so it
rebuilds identically:

```bash
CICIOT2023_CSV_DIR=/path/to/CICIoT2023/CSV python benchmark/build_balanced_ciciot.py
python benchmark/verify_bal.py
```

It draws 100,000 benign rows and 100,000 attack rows, the attack half
stratified equally across the 34 attack classes, and yields 176,764 rows after
deduplication and cleaning, 88,382 per class.

Measured binary class prevalence of the three benchmarks, which the paper
argues must always be reported: CICIoT2023-std 2.34% benign, CICIoMT2024
5.94%, CICIoT2023-bal 50.00%.

## The literature audit

`results/paperA_g5_audit.json` holds the per-paper verdicts behind
`tables/tab_audit.tex`, each with the sentence from the paper that establishes
it. `audit/G5_DOI_LIST.md` lists what we sought and why.

The PDFs are not included, for copyright reasons. Two methodological notes are
recorded in the JSON because they cost us real errors:

- a keyword search is not sufficient. Luong et al. contain no phrase resembling
  "no attack" anywhere, yet define a benign-only baseline scenario in their
  Section 5.4.1. Every verdict here was read from the relevant section.
- a bare search for "ROC" matched an author's surname ("Rocha"), which is why
  the generator uses a word-bounded pattern.

The audit refuted our own starting premise, and the paper says so: all six
in-scope FL-IDS poisoning-defense studies do report a no-attack arm, and four
of the six report a healthy baseline in it. We also checked one released
codebase (SecFedNIDS) and found that it aggregates `state_dict()` and uses no
normalization layer, so it does not have the failure mode we describe. The
collapse we measure is a property of a pipeline built to the template's
specification; it is not a diagnosis of published work.

## Pre-registration

`PROTOCOL.md` is the working protocol as it was written, appended to in order,
with dated amendments. It records the hypotheses, the decision rules fixed
before each run, and three amendments that each narrowed our own claims:

1. the collapse was attributed to class imbalance; the balanced benchmark
   refuted it;
2. it was then attributed to client heterogeneity; the IID arm refuted it;
3. the attack's effect was claimed to be monotone in benign prevalence; our own
   pre-registered falsification rule fired on the within-dataset sweep, and the
   claim was withdrawn.

It also records that the only result favourable to the authors' own prior
defense did not survive Holm correction, and that we report it as
unestablished.

## Environment

Experiments were run on an NVIDIA RTX 4050 Laptop GPU (6 GB), PyTorch 2.10.0
with CUDA 12.8, Python 3.10. The analysis in `analysis/` needs only numpy and
scipy, and runs on CPU in seconds.

Seeds are `[42, 123, 456, 789, 1234]`, extended to
`[42, 123, 456, 789, 1234, 2024, 7, 99, 555, 888]` for the cells escalated to
ten.

## Licence

Code is MIT. The protocol, the raw result files, the generated tables and the
audit verdicts are CC BY 4.0. `LICENSE` states which paths fall under which,
and notes that the datasets themselves are not ours to license. If you need
different terms for the code, that is a one-file change.

## Citing

`CITATION.cff` is machine-readable and GitHub renders a "Cite this repository"
button from it; `codemeta.json` and `.zenodo.json` carry the same metadata for
CodeMeta consumers and for a Zenodo deposition. All three contain a
`REPLACE-WITH-REPOSITORY-URL` placeholder that must be filled in once the
repository has a permanent home, and `CITATION.cff` records the paper as
`status: submitted` until it is accepted.

Please cite the paper. If you use the balanced benchmark, please also cite the
original CICIoT2023 release (Neto et al., *Sensors* 23(13):5941, 2023).
