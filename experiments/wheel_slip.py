"""Clean-run false alarms when the wheel speed is wrong.

Logs come from `spoofdet simulate` (10 Hz, 1 deg/s gyro offset,
magnetometer, white GNSS, no attack) with a constant wheel radius error
or with slip episodes, and go through `spoofdet detect` with CUSUM drift
0.5, threshold 10.5 and --wheel-scale-std 0, so the filter assumes the
wheel speed has only white noise. Slip
episodes come once a minute on average and last 2 s. 600 s logs, seeds
0-99, so 16.5 h per case after the 5 s start window.

    pip install -e .
    python experiments/wheel_slip.py

Uses all cores; about 3 min on 4.
"""

import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spoofdet.cli import INNOVATION_NAMES, build_parser, detect, main, read_log

SEEDS = range(100)
DETECT = ["--drift", "0.5", "--threshold", "10.5", "--wheel-scale-std", "0"]
DETECT += ["--accel-std", "0.2"]
CASES = [
    ("none", []),
    ("radius +1 %", ["--wheel-scale-error", "0.01"]),
    ("radius +2 %", ["--wheel-scale-error", "0.02"]),
    ("radius -2 %", ["--wheel-scale-error", "-0.02"]),
    ("radius +5 %", ["--wheel-scale-error", "0.05"]),
    ("slip 10 %", ["--slip-per-min", "1", "--slip", "0.1"]),
    ("slip 20 %", ["--slip-per-min", "1", "--slip", "0.2"]),
    ("slip 50 %", ["--slip-per-min", "1", "--slip", "0.5"]),
    ("skid 20 %", ["--slip-per-min", "1", "--slip", "-0.2"]),
]


def run(job):
    (_, extra), seed = job
    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "log.csv")
        main(["simulate", log_path, "--seed", str(seed), *extra])
        log = read_log(log_path)
    _, _, alarms = detect(log, build_parser().parse_args(["detect", "x", *DETECT]))
    return alarms.sum(axis=0), log["t_s"][-1] - 5.0


def main_():
    jobs = [(c, s) for c in CASES for s in SEEDS]
    with Pool() as pool:
        out = pool.map(run, jobs, chunksize=4)
    names = " / ".join(INNOVATION_NAMES)
    print(f"case         | alarms/h | runs with an alarm | share {names}")
    for i, (name, _) in enumerate(CASES):
        rows = out[i * len(SEEDS) : (i + 1) * len(SEEDS)]
        per_col = np.sum([r[0] for r in rows], axis=0)
        hours = sum(r[1] for r in rows) / 3600.0
        any_alarm = np.mean([r[0].sum() > 0 for r in rows])
        share = per_col / max(per_col.sum(), 1)
        cells = " / ".join(f"{v:.2f}" for v in share)
        print(
            f"{name:<12} | {per_col.sum() / hours:8.1f} | {any_alarm:18.2f} | {cells}"
        )


if __name__ == "__main__":
    main_()
