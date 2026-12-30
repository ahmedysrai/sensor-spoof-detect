"""Wheel speed scale as a filter state: clean rate and along-track drags.

wheel_slip.py found that a wheel radius 1 % off makes every clean run
alarm, all on the along-track column. `spoofdet detect --wheel-scale-std`
adds the scale error k as a filter state. This compares the filter
without it and with a 0.05 prior, each with its own
CUSUM threshold: the lowest on a 0.25 grid with at most BUDGET_PER_H
clean alarms an hour on calibration seeds 2000-2199 (radius exact).

Clean rate on test seeds 0-99 with the radius exact, 2 % fast or slow
and 5 % fast. Attacks from 60 s on seeds 0-99, radius exact unless the
name says otherwise: along-track drags (the fixes run ahead of the
vehicle, which to the wheels reads like a small radius), a sideways
drag and a 5 m jump. The simulated speed wanders (white acceleration),
so a constant-rate drag and a scale error are not the same thing over a
run; how far apart they stay is what this measures.

Data: `spoofdet simulate` defaults, 10 Hz, white GNSS 1.5 m, 1 deg/s
gyro offset, magnetometer, 600 s. CUSUM drift 0.5 on every column.

    pip install -e .
    python experiments/wheel_scale_state.py

Uses all cores; about 11 min on 4.
"""

import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from drift_1hz import alarms_by_threshold

from spoofdet.cli import build_parser, detect, main, read_log

CALIB_SEEDS = range(2000, 2200)
TEST_SEEDS = range(100)
ONSET_S = 60.0
START_S = 5.0
BUDGET_PER_H = 1.0
DRIFT = np.full(4, 0.5)
GRID = np.arange(6.0, 60.01, 0.25)
FILTERS = [
    ("no scale state", ["--wheel-scale-std", "0"]),
    ("scale sd 0.05", ["--wheel-scale-std", "0.05"]),
]
RADII = [0.0, 0.02, -0.02, 0.05]
# (attack, size, radius error)
ATTACKS = [
    ("drag-along", 0.05, 0.0),
    ("drag-along", 0.1, 0.0),
    ("drag-along", 0.2, 0.0),
    ("drag-along", 0.1, 0.02),
    ("drag-across", 0.1, 0.0),
    ("jump", 5.0, 0.0),
]


def innovations(det_extra, seed, attack="none", size=0.0, radius=0.0):
    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "log.csv")
        args = ["--seed", str(seed), "--attack", attack, "--size", str(size)]
        args += ["--attack-start-s", str(ONSET_S), "--wheel-scale-error", str(radius)]
        main(["simulate", log_path, *args])
        log = read_log(log_path)
    _, nu_track, _ = detect(
        log,
        build_parser().parse_args(["detect", "x", "--accel-std", "0.2", *det_extra]),
    )
    return log["t_s"], nu_track


def clean_counts(job):
    det_extra, seed, radius = job
    t_s, nu = innovations(det_extra, seed, radius=radius)
    return alarms_by_threshold(nu, DRIFT, GRID).sum(0), (t_s[-1] - START_S) / 3600


def attack_delay(job):
    det_extra, seed, (attack, size, radius), h = job
    t_s, nu = innovations(det_extra, seed, attack, size, radius)
    k = np.flatnonzero(alarms_by_threshold(nu, DRIFT, [h])[:, 0])
    after = t_s[k][t_s[k] >= ONSET_S]
    return after[0] - ONSET_S if len(after) else np.nan


def rate(pool, det_extra, seeds, radius):
    res = pool.map(clean_counts, [(det_extra, s, radius) for s in seeds], chunksize=4)
    hours = sum(r[1] for r in res)
    return sum(r[0] for r in res) / hours, hours


def main_():
    rows = []
    with Pool() as pool:
        for name, det_extra in FILTERS:
            calib, calib_h = rate(pool, det_extra, CALIB_SEEDS, 0.0)
            i = int(np.flatnonzero(calib <= BUDGET_PER_H)[0])
            if i in (0, len(GRID) - 1):
                raise RuntimeError(f"{name}: threshold at the grid edge")
            h = GRID[i]
            clean = [rate(pool, det_extra, TEST_SEEDS, r)[0][i] for r in RADII]
            cells = []
            for a in ATTACKS:
                jobs = [(det_extra, s, a, h) for s in TEST_SEEDS]
                dl = np.array(pool.map(attack_delay, jobs, chunksize=4))
                found = np.isfinite(dl)
                med = np.median(dl[found]) if found.any() else np.nan
                cells.append(f"{found.mean():.2f} ({med:.0f})")
            rows.append((name, h, clean, cells))

    print(f"budget {BUDGET_PER_H:g}/h on {calib_h:.0f} h of calibration logs")
    print("clean alarms/h by radius error " + " / ".join(f"{r:+.0%}" for r in RADII))
    for name, h, clean, _ in rows:
        cells = " / ".join(f"{c:.1f}" for c in clean)
        print(f"{name:<15} | threshold {h:5.2f} | {cells}")
    print("found from 60 s, fraction of 100 runs (median delay s)")
    for (a, s, r), *cells in zip(ATTACKS, *[row[3] for row in rows]):
        label = f"{a} {s:g}" + (f" radius {r:+.0%}" if r else "")
        print(f"{label:<26} | " + " | ".join(cells))


if __name__ == "__main__":
    main_()
