"""Magnetic declination that `spoofdet detect` is not told about.

The magnetometer points to magnetic north and the fixes are in a frame that
points to true (or grid) north. The angle between the two turns every
magnetometer heading by the same amount. Clean logs at 10 Hz with that
angle at 0 to 20 deg, run on the detect defaults, and once with
`--declination-deg` set to the angle of the log.

    pip install -e .
    python experiments/declination.py

Uses all cores; about 2.5 min on 4.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spoofdet.cli import build_parser, detect, main, read_log

SEEDS = range(100)
DURATION_S = 600.0
# declination of the log, declination detect is told, deg
ROWS = [(0, 0), (1, 0), (2, 0), (5, 0), (10, 0), (20, 0), (20, 20), (20, 19)]


def run(job):
    """Number of alarms per innovation column on one clean log."""
    seed, log_deg, told_deg = job
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "log.csv")
        length = ["--duration-s", str(DURATION_S)]
        site = ["--declination-deg", str(log_deg)]
        main(["simulate", path, "--seed", str(seed), *length, *site])
        log = read_log(path)
    told = ["--declination-deg", str(told_deg)]
    _, _, alarms = detect(log, build_parser().parse_args(["detect", "x", *told]))
    return alarms.sum(axis=0)


def main_():
    hours = len(SEEDS) * DURATION_S / 3600.0
    print("declination | told | alarms/h along, across, speed, heading | logs alarmed")
    with Pool() as pool:
        for log_deg, told_deg in ROWS:
            jobs = [(s, log_deg, told_deg) for s in SEEDS]
            counts = np.array(pool.map(run, jobs, chunksize=4))
            rates = ", ".join(f"{r:.1f}" for r in counts.sum(axis=0) / hours)
            print(
                f"{log_deg:>7} deg | {told_deg:>2} | {rates} | "
                f"{counts.any(axis=1).mean():.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main_()
