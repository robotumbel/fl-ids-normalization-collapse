# What must be re-read after the defense re-run

Three aggregation rules were repaired on 2026-12-01 (PROTOCOL.md §25.1):
trimmed mean (β 0.10 → 0.30), FLTrust (the update rule itself) and FLAME
(DBSCAN at `min_samples=3` → HDBSCAN at `min_cluster_size = ⌊n/2⌋+1`).
Every number that involves one of them is stale until the re-run completes.

Generated tables regenerate themselves from `make_paperA_tables.py`. This file
lists the places where a number or a claim is **written by hand in paperA.tex**
and therefore will not update itself. Line numbers are from the 2026-12-02
state of the manuscript and will drift as edits land; the quoted text is the
anchor.

---

## A. Numbers hand-written in the prose

| Line | What it says now | Why it is stale |
|---|---|---|
| 85 | abstract: "false-positive rates up to $0.44$ against $0.05$" | 0.44 is FLTrust's, from the broken update rule |
| 859–861 | RQ3: Multi-Krum +0.5312 (p 0.0020), trajectory +0.3580 (0.0078), FLTrust +0.1763 (0.0156), FLAME +0.1567 (0.0156), trimmed mean +0.2057 (0.0312); Friedman χ²=37.99 | three of five values, and the Friedman, recomputed |
| 895 | "the five defenses exceed it by $+0.115$ to …" | range spans the repaired rules |
| 921 | "None of the 15 ASB cells is significant" | ASB recomputed for 9 of 15 cells |
| 934–935 | figure caption: FLTrust raises FPR from 0.053 to 0.443, FLAME to 0.380 | both from the broken rules |
| 942–943 | corrected protocol: Multi-Krum −0.0484, trimmed mean −0.0176, trajectory −0.0131, FLTrust −0.2102, FLAME −0.2064 | three of five recomputed |
| 950–952 | FedAvg 0.0531 vs FLTrust 0.4434 and FLAME 0.3797; "FLAME is also the least stable, at 0.5030 ± 0.2457" | **expect this to change most.** The instability was predicted by `min_samples=3`, which could accept a three-client cluster; the majority constraint removes that mechanism |
| 957 | reverse direction: Multi-Krum +0.2728, trimmed mean +0.2591, trajectory … | two of the quoted values recomputed |
| 1035 | "None of the five reaches p<0.05, and at n=5 none can" | the second half stays true by construction; the first must be re-read |
| 1056 | trimmed mean (−0.0857, p 0.0059) and FLTrust (−0.0732, …) | both recomputed |
| 1062–1063 | seed escalation: Multi-Krum +0.113→+0.0095, trimmed mean +0.122→−0.0007, FLTrust +0.076→+0.0118, FLAME +0.099→+0.0617 | three of four arrows recomputed |

Not stale, checked: line 1247 (TABAD trust-inversion factor 1.33) and line 1404
(Zhu et al.'s own published accuracies, quoted, not ours).

## B. Claims that may flip, not just move

1. **Line 85 / 300 / 1626 — "all five defenses are worse than FedAvg".** The
   one cell already measured says a correctly parameterised FLAME reaches
   FPR 0.0001 on CICIoT2023-bal m6, *below* FedAvg's 0.0560, at a slightly
   lower MCC. The MCC direction may survive; the FPR framing may not. Read the
   regenerated `tab_bal10` before touching the prose.
2. **Lines 945 / 947 / 1076 / 1645 — the Holm claims.** The RQ3 family is now
   declared as 15 tests (5 rules × 3 benchmarks). With the three rules stripped
   the family is 6 and 2 survive; at 15, Multi-Krum's 0.0020 × 15 = 0.030 still
   survives and the trajectory defense's 0.0078 × 14 = 0.109 does not. Rewrite
   from the completed family in `stats_paperA.txt`, not from arithmetic.
3. **Line 327 / 1061 — "four of those five effects are lost at ten seeds".**
   Count again; the count is over the repaired rules.
4. **Line 226 / 298 / 1031 / 1640 — the "every one of the five" statements.**
   Each is a universal quantifier over a set whose members changed.
5. **Line 952 — FLAME's instability.** If it is now stable, say so. It is a
   result *for* the paper's thesis either way: the instability we reported was
   produced by a parameter deviation that requirement 9 would have exposed.

## C. Mechanical steps, in order

1. Wait for all 450 runs. Progress: count keys in
   `results/paperA_*cache*.json` whose method is one of the three.
2. `python make_paperA_tables.py` → 16 tables + `stats_paperA.txt`.
3. `python make_paperA_figures.py` → the 11 data figures.
4. Work through sections A and B above against the regenerated tables.
5. Recompile, confirm 0 errors and 0 undefined references.
6. `python build_paperA_repo.py` so the shipped result files match the paper.
7. Restore the machine's sleep setting:
   `powercfg /change standby-timeout-ac 30`.

## D. Superseded numbers are kept

`results/pre_defensefix_backup/` holds every grid file and per-seed cache as it
was before the repair, so the before/after comparison in PROTOCOL.md §25.2 can
be reproduced and extended to the full grid rather than the single cell.

---

## E. CLOSED, 2026-12-02 19:35

450 of 450 runs complete, every driver rc=0, no cache corrupt. Tables and
figures regenerated (16 tables + stats log; 12 of 12 figure groups, no STALE).
Sections A and B worked through against the regenerated tables; see
PROTOCOL.md Section 27 for the before/after table and for the three accuracy
problems found while re-reading that had nothing to do with the re-run.

Outcome in one line: **every headline claim survived, including the FPR
framing that the single cell of Section 25.2 had put in doubt**, and four
secondary claims were weakened to what the declared families actually support.

Manuscript: 28 pages, 0 errors, 0 undefined. Abstract 248 words, highlights
66--75 characters. Replication package rebuilt (135 files, 5.7 MB).
`standby-timeout-ac` restored to 30 minutes.
