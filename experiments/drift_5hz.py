"""The smaller position-column drift from drift_1hz.py, at 5 Hz GNSS.

drift_1hz.py and drift_10hz.py found that drift 0.25 on the along and
across columns, with a higher threshold, finds more of the slow sideways
drags at the same clean rate at both ends of the rate range: 13.5 at
1 Hz, 18.25 at 10 Hz. This script fills in the 5 Hz row, so the
threshold for a rate-dependent default is measured rather than
interpolated. The budget is the 10 Hz clean rate at drift 0.5, threshold
10.5 on calibration seeds 2000-2499, as in drift_1hz.py; each drift gets
the lowest threshold on a 0.25 grid within it on 5 Hz logs from the
same seeds. Clean rate on test seeds 0-99 and 3000-3399, attacks on
seeds 0-99 from 60 s. The drift 0.5 row should pick 10.25 and match the
5 Hz, 10.25 row of gnss_rate_threshold.py.

    pip install -e .
    python experiments/drift_5hz.py
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from drift_1hz import (
    BUDGET_THRESHOLD,
    DRIFTS,
    GRID,
    alarms_by_threshold,
    drift_vector,
    rates,
)
from gnss_rate_threshold import (
    ATTACK_SEEDS,
    ATTACKS,
    CALIB_SEEDS,
    CLEAN_TEST_SEEDS,
    ONSET_S,
    innovations,
)

RATE_HZ = 5


def attack_delays(job):
    """Delay after onset for each (drift, threshold) pair, NaN if missed."""
    (attack, size), seed, pairs = job
    t_s, nu = innovations(RATE_HZ, attack, size, seed)
    out = []
    for d, h in pairs:
        k = np.flatnonzero(alarms_by_threshold(nu, drift_vector(d), [h])[:, 0])
        after = t_s[k][t_s[k] >= ONSET_S]
        out.append(after[0] - ONSET_S if len(after) else np.nan)
    return out


def main():
    i_budget = int(np.argmin(np.abs(GRID - BUDGET_THRESHOLD)))
    with Pool() as pool:
        calib10, calib_h = rates(pool, 10, [0.5], CALIB_SEEDS)
        budget = calib10[0][i_budget]
        calib, _ = rates(pool, RATE_HZ, DRIFTS, CALIB_SEEDS)
        idx = [np.flatnonzero(c <= budget)[0] for c in calib]
        if any(i in (0, len(GRID) - 1) for i in idx):
            raise RuntimeError("a chosen threshold is at the edge of the grid")
        chosen = [(d, GRID[i]) for d, i in zip(DRIFTS, idx)]
        test, test_h = rates(pool, RATE_HZ, DRIFTS, CLEAN_TEST_SEEDS)
        jobs = [(a, s, chosen) for a in ATTACKS for s in ATTACK_SEEDS]
        delays = dict(
            zip([j[:2] for j in jobs], pool.map(attack_delays, jobs, chunksize=4))
        )

    print(f"budget {budget:.2f}/h: 10 Hz, drift 0.5, threshold 10.5, {calib_h:.0f} h")
    print("5 Hz clean alarms/h on calibration seeds, by threshold")
    print("threshold | " + " | ".join(f"drift {d:<4}" for d in DRIFTS))
    for i, h in enumerate(GRID):
        if all(abs(i - j) > 3 for j in idx):
            continue
        print(f"{h:9.2f} | " + " | ".join(f"{c[i]:10.2f}" for c in calib))
    print()
    print(f"5 Hz test: clean on {test_h:.0f} h, attacks on 100 seeds from 60 s")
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
