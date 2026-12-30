"""Logs with stops in mid-drive: what braking does to the clean rate.

The filter expects white along-track acceleration of `--accel-std`. Its
0.2 m/s^2 is what `spoofdet simulate` drives with, but a vehicle that
brakes for a stop holds a larger acceleration for seconds, and the speed
innovations lean the same way all through it. That made 2.0 the default
of `spoofdet detect`. This runs it on logs with a 10 s stop about once a
minute, for three braking rates and several values of `--accel-std`, and
counts alarms per innovation column.
The second table is what a larger value costs: clean rate and attacks from
60 s, with and without stops.

    pip install -e .
    python experiments/stop_and_go.py

Uses all cores; about 9 min on 4.
"""

import os

# four processes with four BLAS threads each only get in each other's way
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spoofdet.cli import build_parser, detect, main, read_log

ONSET_S = 60.0
BRAKE_SEEDS = range(40)
CLEAN_SEEDS = range(1000, 1200)
SEEDS = range(100)
STOPS = ["--stops-per-min", "1", "--stop-accel"]
ATTACKS = [("drag-across", "0.05"), ("drag-along", "0.05"), ("jump", "5")]


def run(job):
    """Alarm steps per column, alarm times and checked hours of one log."""
    seed, accel_std, sim = job
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "log.csv")
        main(["simulate", path, "--seed", str(seed), *sim])
        log = read_log(path)
    args = build_parser().parse_args(["detect", "x", "--accel-std", str(accel_std)])
    nis_vals, _, alarms = detect(log, args)
    t_s = log["t_s"]
    hours = (t_s[-1] - t_s[np.isfinite(nis_vals)][0]) / 3600.0
    return alarms.sum(axis=0), t_s[alarms.any(axis=1)], hours


def clean_row(runs):
    hours = sum(h for *_, h in runs)
    n = sum(len(t) for _, t, _ in runs)
    return f"{n / hours:.2f} ({n}, {hours:.0f} h)"


def found(runs):
    first = [t[t >= ONSET_S][0] - ONSET_S for _, t, _ in runs if (t >= ONSET_S).any()]
    return f"{len(first) / len(runs):.2f} ({np.median(first):.1f})"


def main_():
    with Pool() as pool:
        print("GNSS  | braking | accel sd | alarms/h along, across, speed, heading")
        for hz in ("10", "1"):
            for brake in ("0.5", "1", "3"):
                for accel_std in (0.2, 0.5, 1.0, 2.0):
                    sim = ["--gnss-hz", hz, *STOPS, brake]
                    jobs = [(s, accel_std, sim) for s in BRAKE_SEEDS]
                    runs = pool.map(run, jobs, chunksize=2)
                    rate = sum(c for c, *_ in runs) / sum(h for *_, h in runs)
                    cols = ", ".join(f"{r:.1f}" for r in rate)
                    print(f"{hz:>2} Hz | {brake:>3} | {accel_std} | {cols}", flush=True)
        names = " | ".join(f"{a} {s}" for a, s in ATTACKS)
        print(f"GNSS  | accel sd | stops | clean/h | found (delay s): {names}")
        for hz in ("10", "1"):
            for accel_std in (0.2, 2.0):
                for name, stops in (("no", []), ("yes", [*STOPS, "1"])):
                    if stops and accel_std == 0.2:
                        continue  # alarms at every stop, attack or not
                    sim = ["--gnss-hz", hz, *stops]
                    jobs = [(s, accel_std, sim) for s in CLEAN_SEEDS]
                    cells = [clean_row(pool.map(run, jobs, chunksize=4))]
                    for a, size in ATTACKS:
                        extra = ["--attack", a, "--size", size]
                        extra += ["--attack-start-s", str(ONSET_S)]
                        jobs = [(s, accel_std, [*sim, *extra]) for s in SEEDS]
                        cells.append(found(pool.map(run, jobs, chunksize=4)))
                    row = " | ".join(cells)
                    print(f"{hz:>2} Hz | {accel_std} | {name} | {row}", flush=True)


if __name__ == "__main__":
    main_()
