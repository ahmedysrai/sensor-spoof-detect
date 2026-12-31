"""Logs with missing rows: clean rate, and attacks found, by gap length.

Every log loses stretches of rows, two a minute at random times. `spoofdet
detect` puts the rows back empty and lets the heading and speed spread over
the gap by as much as the vehicle may have turned and braked. The first
table takes that spread away, so the filter believes the straight line
between the yaw rates on either side of the gap. The attacks in the second
one start at 60 s.

    pip install -e .
    python experiments/missing_rows.py

Uses all cores; about 9 min on 4.
"""

import os
import tempfile
from multiprocessing import Pool
from pathlib import Path

# one BLAS thread per process: four processes with four each are slower
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from spoofdet import cli

ONSET_S = 60.0
CLEAN_SEEDS = range(200)
SEEDS = range(100)
NO_NOISE_SEEDS = range(40)
GAPS_S = ["0", "0.1", "1", "3"]
ATTACKS = [("drag-across", "0.05"), ("drag-along", "0.05"), ("jump", "5")]
gap_noise = cli.gap_noise


def no_gap_noise(log, args):
    n = len(log["t_s"])
    return np.full(n, args.accel_std), np.full(n, args.gyro_std)


def run(job):
    """Alarm steps per column, alarm times and checked hours of one log."""
    seed, with_noise, sim = job
    cli.gap_noise = gap_noise if with_noise else no_gap_noise
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "log.csv")
        cli.main(["simulate", path, "--seed", str(seed), *sim])
        log = cli.read_log(path)
    nis_vals, _, alarms = cli.detect(
        log, cli.build_parser().parse_args(["detect", "x"])
    )
    t_s = log["t_s"]
    hours = (t_s[-1] - t_s[np.isfinite(nis_vals)][0]) / 3600.0
    return alarms.sum(axis=0), t_s[alarms.any(axis=1)], hours


def clean_cell(runs):
    n, hours = sum(len(t) for _, t, _ in runs), sum(h for *_, h in runs)
    return f"{n / hours:.2f} ({n}, {hours:.0f} h)"


def found_cell(runs):
    first = [t[t >= ONSET_S][0] - ONSET_S for _, t, _ in runs if (t >= ONSET_S).any()]
    return f"{len(first) / len(runs):.2f} ({np.median(first):.1f})"


def main():
    with Pool() as pool:
        print("gap   | no spread, alarms/h along, across, speed, heading")
        for gap_s in GAPS_S[1:]:
            sim = ["--gaps-per-min", "2", "--gap-s", gap_s]
            runs = pool.map(run, [(s, False, sim) for s in NO_NOISE_SEEDS])
            rate = sum(c for c, *_ in runs) / sum(h for *_, h in runs)
            cols = ", ".join(f"{r:.1f}" for r in rate)
            print(f"{gap_s:>3} s | {cols}", flush=True)
        names = " | ".join(f"{a} {s}" for a, s in ATTACKS)
        print(f"GNSS  | gap   | clean/h (alarms, h) | found (delay s): {names}")
        for hz in ("10", "1"):
            for gap_s in GAPS_S:
                sim = ["--gnss-hz", hz]
                if gap_s != "0":
                    sim += ["--gaps-per-min", "2", "--gap-s", gap_s]
                jobs = [(s, True, sim) for s in CLEAN_SEEDS]
                cells = [clean_cell(pool.map(run, jobs, chunksize=4))]
                for attack, size in ATTACKS:
                    extra = ["--attack", attack, "--size", size]
                    jobs = [(s, True, [*sim, *extra]) for s in SEEDS]
                    cells.append(found_cell(pool.map(run, jobs, chunksize=4)))
                print(f"{hz:>2} Hz | {gap_s:>3} s | {' | '.join(cells)}", flush=True)


if __name__ == "__main__":
    main()
