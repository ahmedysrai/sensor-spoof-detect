"""A smaller CUSUM drift on the position columns with 1 Hz GNSS.

gnss_rate_threshold.py found that a lower threshold buys back little of
the 1 Hz delay: 0.1 m/s sideways takes 41 s at 1 Hz against 17 s at
10 Hz. A 1 Hz fix carries a larger lean than a 10 Hz one (0.62 against
0.52 sd over the first 100 s of a 0.1 m/s drag, NOTES 2026-12-05), and a
drift of 0.5 throws most of it away. This script lowers the drift on the
along and across columns to 0.35 and 0.25 (speed and magnetometer stay
at 0.5) and sets a threshold for each the same way as before: the budget
is the 10 Hz clean rate at drift 0.5, threshold 10.5 on calibration logs
(seeds 2000-2499), and each drift gets the lowest threshold on a 0.25
grid within it on 1 Hz logs from the same seeds. Clean rate at that
threshold on 500 test logs (seeds 0-99 and 3000-3399), attacks on seeds
0-99 from 60 s, all as in gnss_rate_threshold.py, so the drift 0.5 row
can be compared with it.

The CUSUM is run for every threshold on the grid in one pass over each
log; alarms_by_threshold restarts each threshold's statistics on its own
alarms, the same as spoofdet.cusum.cusum.

    pip install -e .
    python experiments/drift_1hz.py
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gnss_rate_threshold import (
    ATTACK_SEEDS,
    ATTACKS,
    CALIB_SEEDS,
    CLEAN_TEST_SEEDS,
    ONSET_S,
    hours,
    innovations,
)

DRIFTS = [0.5, 0.35, 0.25]  # along and across columns
OTHER_DRIFT = 0.5  # speed and magnetometer columns
BUDGET_THRESHOLD = 10.5
GRID = np.arange(8.0, 22.01, 0.25)


def drift_vector(d):
    return np.array([d, d, OTHER_DRIFT, OTHER_DRIFT])


def alarms_by_threshold(nu, drift, thresholds):
    """(n, len(thresholds)) bool: any column alarmed at that threshold.

    Two-sided CUSUM per column; NaN samples hold the statistics.
    """
    h = np.asarray(thresholds, dtype=float)[:, None]
    g_hi = np.zeros((len(h), nu.shape[1]))
    g_lo = np.zeros_like(g_hi)
    out = np.zeros((len(nu), len(h)), dtype=bool)
    for k, yk in enumerate(nu):
        ok = ~np.isnan(yk)
        y = np.where(ok, yk, 0.0)
        d = np.where(ok, drift, 0.0)
        g_hi = np.maximum(0.0, g_hi + y - d)
        g_lo = np.maximum(0.0, g_lo - y - d)
        a = (g_hi > h) | (g_lo > h)
        out[k] = a.any(axis=1)
        g_hi[a] = 0.0
        g_lo[a] = 0.0
    return out


def clean_counts(job):
    """Alarm counts on the grid for each drift, and hours, for one log."""
    rate_hz, drifts, seed = job
    t_s, nu = innovations(rate_hz, "none", 0.0, seed)
    counts = [alarms_by_threshold(nu, drift_vector(d), GRID).sum(0) for d in drifts]
    return np.array(counts), hours(t_s, rate_hz)


def attack_delays(job):
    """Delay after onset for each (drift, threshold) pair, NaN if missed."""
    (attack, size), seed, pairs = job
    t_s, nu = innovations(1, attack, size, seed)
    out = []
    for d, h in pairs:
        k = np.flatnonzero(alarms_by_threshold(nu, drift_vector(d), [h])[:, 0])
        after = t_s[k][t_s[k] >= ONSET_S]
        out.append(after[0] - ONSET_S if len(after) else np.nan)
    return out


def rates(pool, rate_hz, drifts, seeds):
    """Clean alarms per hour, (len(drifts), len(GRID)), and total hours."""
    res = pool.map(clean_counts, [(rate_hz, drifts, s) for s in seeds], chunksize=4)
    total_h = sum(r[1] for r in res)
    return sum(r[0] for r in res) / total_h, total_h


def main():
    i_budget = int(np.argmin(np.abs(GRID - BUDGET_THRESHOLD)))
    with Pool() as pool:
        calib10, calib_h = rates(pool, 10, [0.5], CALIB_SEEDS)
        budget = calib10[0][i_budget]
        calib, _ = rates(pool, 1, DRIFTS, CALIB_SEEDS)
        idx = [np.flatnonzero(c <= budget)[0] for c in calib]
        if any(i in (0, len(GRID) - 1) for i in idx):
            raise RuntimeError("a chosen threshold is at the edge of the grid")
        chosen = [(d, GRID[i]) for d, i in zip(DRIFTS, idx)]
        test, test_h = rates(pool, 1, DRIFTS, CLEAN_TEST_SEEDS)
        jobs = [(a, s, chosen) for a in ATTACKS for s in ATTACK_SEEDS]
        delays = dict(
            zip([j[:2] for j in jobs], pool.map(attack_delays, jobs, chunksize=4))
        )

    print(f"budget {budget:.2f}/h: 10 Hz, drift 0.5, threshold 10.5, {calib_h:.0f} h")
    print("1 Hz clean alarms/h on calibration seeds, by threshold")
    print("threshold | " + " | ".join(f"drift {d:<4}" for d in DRIFTS))
    for i, h in enumerate(GRID):
        if all(abs(i - j) > 3 for j in idx):
            continue
        print(f"{h:9.2f} | " + " | ".join(f"{c[i]:10.2f}" for c in calib))
    print()
    print(f"1 Hz test: clean on {test_h:.0f} h, attacks on 100 seeds from 60 s")
    names = [f"{a} {s:g}" for a, s in ATTACKS]
    print("drift | threshold | clean/h | found (median delay s): " + " | ".join(names))
    for j, ((d, h), i) in enumerate(zip(chosen, idx)):
        cells = []
        for a in ATTACKS:
            dl = np.array([delays[(a, s)][j] for s in ATTACK_SEEDS])
            found = np.isfinite(dl)
            med = np.median(dl[found]) if found.any() else np.nan
            cells.append(f"{found.mean():.2f} ({med:.1f})")
        print(f"{d:5.2f} | {h:9.2f} | {test[j][i]:7.2f} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
