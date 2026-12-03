# -*- coding: utf-8 -*-
"""Run named grid drivers in sequence, for parallelising the re-run.

rerun_fixed_defenses.py walks its six drivers one at a time, which leaves the
GPU at about a third of its capacity. Each driver writes its own grid file and
its own per-seed caches, and every (method, seed) run reseeds torch and numpy
at the start, so two drivers can run side by side without touching each
other's state. This script takes the driver names to run, so a second and
third process can pick up the drivers the first has not reached yet. A driver
whose cells are already cached finishes in seconds, so overlapping work is
wasted time and never a wrong result.

Usage:  python run_drivers.py run_grid_paperA10.py run_grid_paperA_rev.py
"""
import os
import subprocess
import sys
import time

PROJ = os.path.dirname(os.path.abspath(__file__))


def main():
    names = sys.argv[1:]
    if not names:
        print("usage: python run_drivers.py <driver.py> [driver.py ...]")
        return 2
    t0 = time.time()
    for i, drv in enumerate(names, 1):
        p = os.path.join(PROJ, drv)
        if not os.path.exists(p):
            print("[drivers] MISSING " + drv)
            continue
        print("[drivers] [%d/%d] %s  (elapsed %.1f min)"
              % (i, len(names), drv, (time.time() - t0) / 60.0))
        sys.stdout.flush()
        rc = subprocess.call([sys.executable, p], cwd=PROJ)
        print("[drivers] %s rc=%d  (elapsed %.1f min)"
              % (drv, rc, (time.time() - t0) / 60.0))
        sys.stdout.flush()
    print("[drivers] done in %.1f min" % ((time.time() - t0) / 60.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
