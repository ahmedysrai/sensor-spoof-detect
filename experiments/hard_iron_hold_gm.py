"""Hold the learned hard-iron offset with the GNSS error states on.

drag_hiding.py found that with the Gauss-Markov GNSS error modelled, a
slow sideways drag goes into the forward hard-iron estimate, and that
the drag comes back (0.97 of 0.05 m/s runs at drift 0.25) only when the
offset is taken as known. hard_iron_hold.py (white GNSS, 2026-11-29)
held the offset after it had been learned and found the drag stopped
pulling it, at the price of clean heading alarms from the error left in
the held value. This runs the hold through `spoofdet detect
--hard-iron-hold-s` on the same correlated-error data as drag_hiding.py.

The data now has a real 2 uT forward offset (as hard_iron_hold.py), so
the filter has something to learn before the hold. Hold: none (the
detect default), 60 s, 120 s. Attacks start at 60 s, so a hold at 120 s
lets the drag pull the offset for a minute first. For each hold three
drift settings are tried on (along, across, speed, heading): position
0.5 with heading 0.5, position 0.25 with heading 0.5,
and position 0.25 with heading 1.0, the last to let the CUSUM live with
the constant lean of a held offset error. Each (hold, drift) gets the
lowest threshold on a 0.25 grid with at most BUDGET_PER_H clean alarms
an hour on calibration seeds 2000-2199.

The last column is the cost of trusting the offset: no attack, and the
real forward offset steps from 2 to 3 uT at 300 s. It gives the
fraction of those runs with an alarm after 300 s and the alarms per
hour after 300 s.

Data: 0.5 m white plus 2.06 m Gauss-Markov GNSS error at 60 s, filter
told the same, 10 Hz, 600 s, no wheel scale state, acceleration sd
0.2 m/s^2, detect defaults otherwise. Clean rate on test seeds 0-99,
attacks and steps on seeds 0-99.

    pip install -e .
    python experiments/hard_iron_hold_gm.py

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
STEP_S = 300.0
STEP_UT = 1.0
OFFSET_UT = 2.0
START_S = 5.0
BUDGET_PER_H = 1.0
GNSS = ["--gnss-std", "0.5", "--gnss-corr-std", "2.06", "--gnss-corr-time-s", "60"]
HOLDS = [None, 60.0, 120.0]
# (along and across, heading); speed always 0.5
DRIFTS = [(0.5, 0.5), (0.25, 0.5), (0.25, 1.0)]
GRID = np.arange(6.0, 100.01, 0.25)
ATTACKS = [("drag-across", 0.05), ("drag-across", 0.1), ("jump", 5.0)]


def drift_vector(d):
    pos, hdg = d
    return np.array([pos, pos, 0.5, hdg])


def innovations(hold, attack, size, seed, step_ut=0.0):
    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "log.csv")
        args = ["--seed", str(seed), "--attack", attack, "--size", str(size)]
        args += ["--hard-iron-ut", str(OFFSET_UT), "--attack-start-s", str(ONSET_S)]
        main(["simulate", log_path, *args, *GNSS])
        log = read_log(log_path)
    log["mag_fwd_ut"][log["t_s"] >= STEP_S] += step_ut
    det = ["detect", "x", *GNSS, "--wheel-scale-std", "0"]
    det += ["--accel-std", "0.2"]
    if hold is not None:
        det += ["--hard-iron-hold-s", str(hold)]
    _, nu_track, _ = detect(log, build_parser().parse_args(det))
    return log["t_s"], nu_track


def clean_counts(job):
    """Alarm counts on the grid for each drift, and hours, for one log."""
    hold, seed = job
    t_s, nu = innovations(hold, "none", 0.0, seed)
    counts = [alarms_by_threshold(nu, drift_vector(d), GRID).sum(0) for d in DRIFTS]
    return np.array(counts), (t_s[-1] - START_S) / 3600.0


def first_alarm_after(t_s, nu, d, h, t0_s):
    k = np.flatnonzero(alarms_by_threshold(nu, drift_vector(d), [h])[:, 0])
    after = t_s[k][t_s[k] >= t0_s]
    return after


def attack_delays(job):
    """Delay after onset for each (drift, threshold) pair, NaN if missed."""
    hold, (attack, size), seed, pairs = job
    t_s, nu = innovations(hold, attack, size, seed)
    out = []
    for d, h in pairs:
        after = first_alarm_after(t_s, nu, d, h, ONSET_S)
        out.append(after[0] - ONSET_S if len(after) else np.nan)
    return out


def step_alarms(job):
    """Alarm count after the offset step for each (drift, threshold) pair."""
    hold, seed, pairs = job
    t_s, nu = innovations(hold, "none", 0.0, seed, STEP_UT)
    return [len(first_alarm_after(t_s, nu, d, h, STEP_S)) for d, h in pairs]


def rates(pool, hold, seeds):
    """Clean alarms per hour, (len(DRIFTS), len(GRID)), and total hours."""
    res = pool.map(clean_counts, [(hold, s) for s in seeds], chunksize=4)
    total_h = sum(r[1] for r in res)
    return sum(r[0] for r in res) / total_h, total_h


def main_():
    rows = []
    with Pool() as pool:
        for hold in HOLDS:
            calib, calib_h = rates(pool, hold, CALIB_SEEDS)
            idx = [np.flatnonzero(c <= BUDGET_PER_H)[0] for c in calib]
            if any(i in (0, len(GRID) - 1) for i in idx):
                raise RuntimeError(f"hold {hold}: a threshold is at the grid edge")
            pairs = [(d, GRID[i]) for d, i in zip(DRIFTS, idx)]
            test, test_h = rates(pool, hold, TEST_SEEDS)
            jobs = [(hold, a, s, pairs) for a in ATTACKS for s in TEST_SEEDS]
            out = pool.map(attack_delays, jobs, chunksize=4)
            delays = dict(zip([(j[1], j[2]) for j in jobs], out))
            steps = pool.map(
                step_alarms, [(hold, s, pairs) for s in TEST_SEEDS], chunksize=4
            )
            step_h = len(TEST_SEEDS) * (600.0 - STEP_S) / 3600.0
            for j, (d, h) in enumerate(pairs):
                i = int(np.argmin(np.abs(GRID - h)))
                cells = []
                for a in ATTACKS:
                    dl = np.array([delays[(a, s)][j] for s in TEST_SEEDS])
                    found = np.isfinite(dl)
                    med = np.median(dl[found]) if found.any() else np.nan
                    cells.append(f"{found.mean():.2f} ({med:.1f})")
                n_step = np.array([s[j] for s in steps])
                cells.append(
                    f"{(n_step > 0).mean():.2f} ({n_step.sum() / step_h:.1f}/h)"
                )
                name = "none" if hold is None else f"{hold:g} s"
                rows.append((name, d, h, test[j][i], cells))

    print(f"budget {BUDGET_PER_H:g}/h on {calib_h:.0f} h of calibration logs")
    print(f"test: clean on {test_h:.0f} h, attacks on 100 seeds from 60 s")
    names = [f"{a} {s:g}" for a, s in ATTACKS] + ["step 1 uT at 300 s"]
    head = "hold   | drift pos/hdg | threshold | clean/h | found (median s): "
    print(head + " | ".join(names))
    for name, (dp, dh), h, clean, cells in rows:
        print(
            f"{name:<6} | {dp:5.2f} / {dh:4.2f}  | {h:9.2f} | {clean:7.2f} | "
            + " | ".join(cells)
        )


if __name__ == "__main__":
    main_()
