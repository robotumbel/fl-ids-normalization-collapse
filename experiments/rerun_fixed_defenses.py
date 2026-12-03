# -*- coding: utf-8 -*-
"""Recompute every reported cell that contains one of the three repaired rules.

Three defenses were not the rules they name, and all three are fixed:

  FLTrust      the magnitude-normalised, trust-weighted update was computed and
               then discarded, so the server applied a trust-weighted mean of
               RAW deltas; and the root model trained for 1 epoch against the
               clients' 3 because local_epochs never reached **kwargs.
  FLAME        DBSCAN(eps=0.5, min_samples=3) on a 50-dim random projection,
               instead of HDBSCAN with min_cluster_size = floor(n/2)+1 on
               full-dimension cosine distance; and constant sigma instead of
               FLAME's adaptive sigma = lambda * S_t.
  TrimmedMean  beta = 0.1 trimmed 2 of 6 attackers per side, so Yin et al.'s
               guarantee was void by construction. Now beta = 0.3, the
               Byzantine fraction in the threat model.

FedAvg, Multi-Krum and TABAD are untouched, and run_single_experiment reseeds
at the start of every run, so each (method, seed) result is independent of
execution order. We therefore strip ONLY the three repaired methods from the
grids and the per-seed caches and let each driver's own resume logic recompute
exactly those cells: 450 runs instead of 900.

Everything removed is first copied to results/pre_defensefix_backup/, so the
superseded numbers remain available for the before/after comparison the paper
has to report.

Usage:  python rerun_fixed_defenses.py            (strip, then run all)
        python rerun_fixed_defenses.py --strip     (strip only, no runs)
        python rerun_fixed_defenses.py --run       (run only, no strip)
"""
import io
import json
import os
import shutil
import subprocess
import sys
import time

PROJ = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(PROJ, "results")
BACKUP = os.path.join(RESULTS, "pre_defensefix_backup")

FIXED = ("TrimmedMean", "FLTrust", "FLAME")

# grid files whose cells must be recomputed
GRIDS = [
    "paperA_grid_ln.json",
    "paperA_grid.json",
    "paperA_g4_bal10.json",
    "paperA_grid10.json",
    "paperA_grid_rev.json",
    "paperA_grid_rev10.json",
]

# per-seed caches holding the superseded runs
CACHES = [
    "paperA_lncache_CICIoT_bal_s5_r15_m0_p0.3.json",
    "paperA_lncache_CICIoT_bal_s5_r15_m6_p0.3.json",
    "paperA_lncache_CICIoMT_s5_r15_m0_p0.3.json",
    "paperA_lncache_CICIoMT_s5_r15_m6_p0.3.json",
    "paperA_lncache_CICIoT_s5_r15_m0_p0.3.json",
    "paperA_lncache_CICIoT_s5_r15_m6_p0.3.json",
    "paperA_cache_CICIoT_bal_s5_r15_m0_p0.3.json",
    "paperA_cache_CICIoT_bal_s5_r15_m6_p0.3.json",
    "paperA_cache_CICIoMT_s5_r15_m0_p0.3.json",
    "paperA_cache_CICIoMT_s5_r15_m6_p0.3.json",
    "paperA_cache_CICIoT_s5_r15_m0_p0.3.json",
    "paperA_cache_CICIoT_s5_r15_m6_p0.3.json",
    "paperA_cache_CICIoT_bal_s10_r15_m0_p0.3.json",
    "paperA_cache_CICIoT_bal_s10_r15_m6_p0.3.json",
    "paperA_cache_CICIoMT_s10_r15_m0_p0.3.json",
    "paperA_cache_CICIoMT_s10_r15_m6_p0.3.json",
    "paperA_g4cache_CICIoT_bal_m0.json",
    "paperA_g4cache_CICIoT_bal_m6.json",
    "paperA_revcache_CICIoT_bal_s5_r15_m6_p0.3.json",
    "paperA_revcache_CICIoT_s5_r15_m6_p0.3.json",
    "paperA_rev10cache_CICIoT_m0.json",
    "paperA_rev10cache_CICIoT_m6rev.json",
]

# drivers, in the order the paper's claims depend on them
DRIVERS = [
    "run_grid_paperA_ln.py",     # corrected protocol, RQ5
    "run_grid_paperA.py",        # stage 1, the headline FPR comparison
    "run_g4_bal10.py",           # balanced benchmark at 10 seeds
    "run_grid_paperA10.py",      # 10-seed escalation
    "run_grid_paperA_rev.py",    # reverse flip direction
    "run_grid_paperA_rev10.py",  # reverse flip at 10 seeds
]


def log(msg):
    sys.stdout.write("[rerun] " + msg + "\n")
    sys.stdout.flush()


def strip():
    if not os.path.isdir(BACKUP):
        os.makedirs(BACKUP)
    removed_cells = removed_runs = 0

    for name in GRIDS:
        p = os.path.join(RESULTS, name)
        if not os.path.exists(p):
            log("MISSING grid " + name)
            continue
        shutil.copy2(p, os.path.join(BACKUP, name))
        d = json.load(io.open(p, encoding="utf-8"))

        def walk(o):
            global_n = 0
            if isinstance(o, dict):
                for k in list(o.keys()):
                    if k in FIXED:
                        del o[k]
                        global_n += 1
                    else:
                        global_n += walk(o[k])
            elif isinstance(o, list):
                for v in o:
                    global_n += walk(v)
            return global_n

        n = walk(d)
        removed_cells += n
        json.dump(d, io.open(p, "w", encoding="utf-8"), indent=2, default=float)
        log("%-28s stripped %2d cells" % (name, n))

    for name in CACHES:
        p = os.path.join(RESULTS, name)
        if not os.path.exists(p):
            log("MISSING cache " + name)
            continue
        shutil.copy2(p, os.path.join(BACKUP, name))
        d = json.load(io.open(p, encoding="utf-8"))
        keys = [k for k in d if isinstance(k, str) and k.split("__")[0] in FIXED]
        for k in keys:
            del d[k]
        removed_runs += len(keys)
        json.dump(d, io.open(p, "w", encoding="utf-8"), indent=2, default=float)
        log("%-52s stripped %2d runs" % (name, len(keys)))

    log("TOTAL %d grid cells, %d per-seed runs to recompute" %
        (removed_cells, removed_runs))
    log("superseded copies in " + BACKUP)


def run():
    t0 = time.time()
    for i, drv in enumerate(DRIVERS, 1):
        p = os.path.join(PROJ, drv)
        if not os.path.exists(p):
            log("MISSING driver " + drv)
            continue
        log("=" * 62)
        log("[%d/%d] %s  (elapsed %.1f min)" %
            (i, len(DRIVERS), drv, (time.time() - t0) / 60.0))
        rc = subprocess.call([sys.executable, p], cwd=PROJ)
        log("%s finished rc=%d  (elapsed %.1f min)" %
            (drv, rc, (time.time() - t0) / 60.0))
    log("ALL DONE in %.1f min" % ((time.time() - t0) / 60.0))


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--run" not in args:
        strip()
    if "--strip" not in args:
        run()
