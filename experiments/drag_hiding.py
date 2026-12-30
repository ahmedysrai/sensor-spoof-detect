"""Where a slow sideways drag hides once the GNSS error is modelled.

gnss_error_states.py found that the Gauss-Markov error states bring the
clean rate back to about 1.4/h but leave 0.05 and 0.1 m/s sideways drags
near chance. A first look (10 seeds, NOTES 2026-12-13) found the across
innovation leans by only 0.01 to 0.04 sd during a drag, so a smaller
CUSUM drift has nothing to add up, while the forward hard-iron estimate
has moved by about 0.4 uT per 0.05 m/s of drag by
the end of the run. On a straight run a forward
offset reads as a turned heading, so the filter turns its heading onto
the spoofed track and pays for it with the offset, not with the GNSS
error states.

This script sets the hard-iron prior sd to 2 uT (detect default), 0.5 uT
and 0 (no offset states: the offset is taken as calibrated out), and
for each runs the CUSUM with drift 0.5, 0.25 and 0.1 on the along and
across columns (0.5 on speed and heading). Each (prior, drift) pair gets
the lowest threshold on a 0.25 grid with at most BUDGET_PER_H clean
alarms an hour on calibration seeds 2000-2199. The last case is a
calibration that is off: 0.5 uT forward offset in the data, filter
without offset states, thresholds from the prior 0 case. No wheel scale
state.

Data: 0.5 m white plus 2.06 m Gauss-Markov GNSS error at 60 s, filter
told the same (as the 60 / 60 row of gnss_error_states.py), 10 Hz, 600 s,
no hard-iron offset in the data except in the last case. Clean rate on
test seeds 0-99, attacks on seeds 0-99 from 60 s.

    pip install -e .
    python experiments/drag_hiding.py

Uses all cores; about 15 min on 4.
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
GNSS = ["--gnss-std", "0.5", "--gnss-corr-std", "2.06", "--gnss-corr-time-s", "60"]
DRIFTS = [0.5, 0.25, 0.1]  # along and across columns
OTHER_DRIFT = 0.5
GRID = np.arange(6.0, 60.01, 0.25)
CASES = [
    # name, filter hard-iron prior uT, forward offset in the data uT,
    # case whose calibration logs set the thresholds
    ("prior 2", 2.0, 0.0, "prior 2"),
    ("prior 0.5", 0.5, 0.0, "prior 0.5"),
    ("prior 0", 0.0, 0.0, "prior 0"),
    ("prior 0, 0.5 in data", 0.0, 0.5, "prior 0"),
]
ATTACKS = [("drag-across", 0.05), ("drag-across", 0.1), ("jump", 5.0)]


def drift_vector(d):
    return np.array([d, d, OTHER_DRIFT, OTHER_DRIFT])


def innovations(case, attack, size, seed):
    _, prior, offset, _ = case
    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "log.csv")
        args = ["--seed", str(seed), "--attack", attack, "--size", str(size)]
        args += ["--hard-iron-ut", str(offset), "--attack-start-s", str(ONSET_S)]
        main(["simulate", log_path, *args, *GNSS])
        log = read_log(log_path)
    det = ["detect", "x", *GNSS, "--hard-iron-std-ut", str(prior)]
    det += ["--wheel-scale-std", "0", "--accel-std", "0.2"]
    _, nu_track, _ = detect(log, build_parser().parse_args(det))
    return log["t_s"], nu_track


def clean_counts(job):
    """Alarm counts on the grid for each drift, and hours, for one log."""
    case, seed = job
    t_s, nu = innovations(case, "none", 0.0, seed)
    counts = [alarms_by_threshold(nu, drift_vector(d), GRID).sum(0) for d in DRIFTS]
    return np.array(counts), (t_s[-1] - START_S) / 3600.0


def attack_delays(job):
    """Delay after onset for each (drift, threshold) pair, NaN if missed."""
    case, (attack, size), seed, pairs = job
    t_s, nu = innovations(case, attack, size, seed)
    out = []
    for d, h in pairs:
        k = np.flatnonzero(alarms_by_threshold(nu, drift_vector(d), [h])[:, 0])
        after = t_s[k][t_s[k] >= ONSET_S]
        out.append(after[0] - ONSET_S if len(after) else np.nan)
    return out


def rates(pool, case, seeds):
    """Clean alarms per hour, (len(DRIFTS), len(GRID)), and total hours."""
    res = pool.map(clean_counts, [(case, s) for s in seeds], chunksize=4)
    total_h = sum(r[1] for r in res)
    return sum(r[0] for r in res) / total_h, total_h


def main_():
    chosen = {}
    rows = []
    with Pool() as pool:
        for case in CASES:
            name, _, _, calib_from = case
            if calib_from == name:
                calib, calib_h = rates(pool, case, CALIB_SEEDS)
                idx = [np.flatnonzero(c <= BUDGET_PER_H)[0] for c in calib]
                if any(i in (0, len(GRID) - 1) for i in idx):
                    raise RuntimeError(f"{name}: a threshold is at the grid edge")
                chosen[name] = [(d, GRID[i]) for d, i in zip(DRIFTS, idx)]
            pairs = chosen[calib_from]
            test, test_h = rates(pool, case, TEST_SEEDS)
            jobs = [(case, a, s, pairs) for a in ATTACKS for s in TEST_SEEDS]
            out = pool.map(attack_delays, jobs, chunksize=4)
            delays = dict(zip([(j[1], j[2]) for j in jobs], out))
            for j, (d, h) in enumerate(pairs):
                i = int(np.argmin(np.abs(GRID - h)))
                cells = []
                for a in ATTACKS:
                    dl = np.array([delays[(a, s)][j] for s in TEST_SEEDS])
                    found = np.isfinite(dl)
                    med = np.median(dl[found]) if found.any() else np.nan
                    cells.append(f"{found.mean():.2f} ({med:.1f})")
                rows.append((name, d, h, test[j][i], cells))

    print(f"budget {BUDGET_PER_H:g}/h on {calib_h:.0f} h of calibration logs")
    print(f"test: clean on {test_h:.0f} h, attacks on 100 seeds from 60 s")
    names = [f"{a} {s:g}" for a, s in ATTACKS]
    head = "hard-iron prior uT    | drift | threshold | clean/h | found (median s): "
    print(head + " | ".join(names))
    for name, d, h, clean, cells in rows:
        print(f"{name:<21} | {d:5.2f} | {h:9.2f} | {clean:7.2f} | " + " | ".join(cells))


if __name__ == "__main__":
    main_()
