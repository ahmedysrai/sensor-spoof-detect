"""A CUSUM threshold for each GNSS rate, set to the same clean budget.

gnss_rate.py ran `spoofdet detect` with one threshold, 10.5, at
10, 5 and 1 Hz fixes. The lower rates alarmed less on clean logs
(0.73/h and 0.61/h against 0.97/h) and found the attacks later. This
script sets one threshold per rate instead: the budget is the 10 Hz
rate at 10.5 on clean calibration logs (seeds 2000-2499), and each rate
gets the lowest threshold on a 0.25 grid whose clean rate on the same
seeds is within it. The clean rate at that threshold is then counted on
500 test logs (seeds 0-99 and 3000-3399) and the attacks are run on
seeds 0-99 as in gnss_rate.py, so the 10.5 rows can be compared.

Logs are 600 s from `spoofdet simulate` with attacks from 60 s. Hours
are counted after the start window (5 s, or 10 fix intervals at 1 Hz).

    pip install -e .
    python experiments/gnss_rate_threshold.py

Uses all cores; about 27 min on 4.
"""

import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spoofdet.cli import build_parser, detect, main, read_log
from spoofdet.cusum import cusum

RATES_HZ = [10, 5, 1]
DEFAULT_THRESHOLD = 10.5
# drift and threshold are set below
DETECT = ["--wheel-scale-std", "0", "--accel-std", "0.2"]
GRID = np.arange(8.0, 12.01, 0.25)
CALIB_SEEDS = range(2000, 2500)
CLEAN_TEST_SEEDS = [*range(100), *range(3000, 3400)]
ATTACK_SEEDS = range(100)
ONSET_S = 60.0
ATTACKS = [
    ("drag-across", 0.02),
    ("drag-across", 0.05),
    ("drag-across", 0.1),
    ("jump", 5.0),
]


def innovations(rate_hz, attack, size, seed):
    """Track-frame innovations and times of one simulated log."""
    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "log.csv")
        args = ["--seed", str(seed), "--gnss-hz", str(rate_hz)]
        args += ["--attack", attack, "--size", str(size)]
        main(["simulate", log_path, *args, "--attack-start-s", str(ONSET_S)])
        log = read_log(log_path)
    _, nu_track, _ = detect(log, build_parser().parse_args(["detect", "x", *DETECT]))
    return log["t_s"], nu_track


def hours(t_s, rate_hz):
    return (t_s[-1] - max(5.0, 10.0 / rate_hz)) / 3600.0


def clean_counts(job):
    """Alarm count at every threshold on the grid, and hours, for one log."""
    rate_hz, seed = job
    t_s, nu = innovations(rate_hz, "none", 0.0, seed)
    counts = [cusum(nu, 0.5, h)[0].any(axis=1).sum() for h in GRID]
    return np.array(counts), hours(t_s, rate_hz)


def attack_delays(job):
    """Detection delay after onset at each threshold given, NaN if missed."""
    rate_hz, (attack, size), seed, thresholds = job
    t_s, nu = innovations(rate_hz, attack, size, seed)
    out = []
    for h in thresholds:
        k = np.flatnonzero(cusum(nu, 0.5, h)[0].any(axis=1))
        after = t_s[k][t_s[k] >= ONSET_S]
        out.append(after[0] - ONSET_S if len(after) else np.nan)
    return out


def rates(pool, seeds):
    """Clean alarms per hour at every grid threshold, per GNSS rate."""
    jobs = [(r, s) for r in RATES_HZ for s in seeds]
    res = dict(zip(jobs, pool.map(clean_counts, jobs, chunksize=4)))
    out = {}
    for r in RATES_HZ:
        counts = sum(res[(r, s)][0] for s in seeds)
        out[r] = counts / sum(res[(r, s)][1] for s in seeds)
    return out, sum(res[(RATES_HZ[0], s)][1] for s in seeds)


def main_():
    i_default = int(np.argmin(np.abs(GRID - DEFAULT_THRESHOLD)))
    with Pool() as pool:
        calib, calib_h = rates(pool, CALIB_SEEDS)
        budget = calib[10][i_default]
        chosen = {r: GRID[np.flatnonzero(calib[r] <= budget)[0]] for r in RATES_HZ}
        test, test_h = rates(pool, CLEAN_TEST_SEEDS)
        jobs = [
            (r, a, s, (DEFAULT_THRESHOLD, chosen[r]))
            for r in RATES_HZ
            for a in ATTACKS
            for s in ATTACK_SEEDS
        ]
        delays = dict(
            zip(
                [j[:3] for j in jobs],
                pool.map(attack_delays, jobs, chunksize=4),
            )
        )

    print(f"budget {budget:.2f}/h: 10 Hz at {DEFAULT_THRESHOLD} on {calib_h:.0f} h")
    print("clean alarms/h by threshold, calibration seeds")
    print("threshold | " + " | ".join(f"{r:>2} Hz" for r in RATES_HZ))
    for i, h in enumerate(GRID):
        print(f"{h:9.2f} | " + " | ".join(f"{calib[r][i]:5.2f}" for r in RATES_HZ))
    print()
    print(f"test: clean on {test_h:.0f} h per rate, attacks on 100 seeds from 60 s")
    names = [f"{a} {s:g}" for a, s in ATTACKS]
    print("rate  | threshold | clean/h | found (median delay s): " + " | ".join(names))
    for r in RATES_HZ:
        for j, h in enumerate((DEFAULT_THRESHOLD, chosen[r])):
            if j == 1 and h == DEFAULT_THRESHOLD:
                continue
            i = int(np.argmin(np.abs(GRID - h)))
            cells = []
            for a in ATTACKS:
                d = np.array([delays[(r, a, s)][j] for s in ATTACK_SEEDS])
                found = np.isfinite(d)
                med = np.median(d[found]) if found.any() else np.nan
                cells.append(f"{found.mean():.2f} ({med:.1f})")
            row = f"{r:>2} Hz | {h:9.2f} | {test[r][i]:7.2f} | "
            print(row + " | ".join(cells))


if __name__ == "__main__":
    main_()
