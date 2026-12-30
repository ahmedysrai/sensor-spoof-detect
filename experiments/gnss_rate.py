"""The command line tool on logs with GNSS at 10, 5 and 1 Hz.

Logs come from `spoofdet simulate` (10 Hz wheel, gyro and magnetometer,
1 deg/s gyro offset, no hard-iron offset) with fixes kept on every row,
every second row or every tenth row, and go through `spoofdet detect`
with CUSUM drift 0.5 on every column, threshold 10.5, which was set for
10 Hz, no wheel scale state, and a start window of 5 s or 10 fix
intervals. Each attacked log starts the
attack at 60 s; an attack counts as found if an alarm comes after that.
600 s logs, seeds 0-99, so 16.5 h of clean data per rate after the start
window.

    pip install -e .
    python experiments/gnss_rate.py

Uses all cores; about 6 min on 4.
"""

import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spoofdet.cli import build_parser, detect, main, read_log

SEEDS = range(100)
DETECT = ["--drift", "0.5", "--threshold", "10.5", "--wheel-scale-std", "0"]
DETECT += ["--accel-std", "0.2"]
RATES_HZ = [10, 5, 1]
ONSET_S = 60.0
ATTACKS = [
    ("none", 0.0),
    ("drag-across", 0.02),
    ("drag-across", 0.05),
    ("drag-across", 0.1),
    ("jump", 5.0),
]


def run(job):
    rate_hz, (attack, size), seed = job
    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "log.csv")
        args = ["--seed", str(seed), "--gnss-hz", str(rate_hz)]
        args += ["--attack", attack, "--size", str(size)]
        main(["simulate", log_path, *args, "--attack-start-s", str(ONSET_S)])
        log = read_log(log_path)
    _, _, alarms = detect(log, build_parser().parse_args(["detect", "x", *DETECT]))
    t_s = log["t_s"]
    k = np.flatnonzero(alarms.any(axis=1))
    start_s = max(5.0, 10.0 / rate_hz)
    after = t_s[k][t_s[k] >= ONSET_S]
    delay_s = after[0] - ONSET_S if len(after) else np.nan
    return len(k), t_s[-1] - start_s, delay_s


def main_():
    jobs = [(r, a, s) for r in RATES_HZ for a in ATTACKS for s in SEEDS]
    with Pool() as pool:
        out = pool.map(run, jobs, chunksize=4)
    res = dict(zip(jobs, out))
    print("GNSS rate | clean alarms/h | found (median delay s) per attack")
    names = [f"{a} {s:g}" for a, s in ATTACKS[1:]]
    print("          |                | " + " | ".join(names))
    for r in RATES_HZ:
        # alarm counts and hours are only used from the clean logs
        clean = [res[(r, ATTACKS[0], s)] for s in SEEDS]
        hours = sum(c[1] for c in clean) / 3600.0
        fa_h = sum(c[0] for c in clean) / hours
        cells = []
        for a in ATTACKS[1:]:
            d = np.array([res[(r, a, s)][2] for s in SEEDS])
            found = np.isfinite(d)
            med = np.median(d[found]) if found.any() else np.nan
            cells.append(f"{found.mean():.2f} ({med:.1f})")
        print(f"{r:>6} Hz | {fa_h:5.2f} ({hours:.1f} h) | " + " | ".join(cells))


if __name__ == "__main__":
    main_()
