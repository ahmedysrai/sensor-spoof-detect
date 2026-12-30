"""Logs with uneven time stamps: clean rate and slow drags.

Two loggers give the same uneven stamps for different reasons. In one the
samples really are taken up to 5 or 20 ms early or late. In the other the
sensors sample evenly at 10 Hz and only the stamps are off by that much.
Both go through `spoofdet detect`, which steps by the stamps, or by the
mean step with --fixed-step. The attack is 0.05 m/s sideways from 60 s.

    pip install -e .
    python experiments/uneven_steps.py

Uses all cores; about 6 min on 4.
"""

import os
import tempfile
from multiprocessing import Pool
from pathlib import Path

# one BLAS thread per process: four processes with four each are slower
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from spoofdet.cli import build_parser, detect, main, read_log

CLEAN_SEEDS = range(200)
SEEDS = range(100)
ONSET_S = 60.0
DRAG = ["--attack", "drag-across", "--size", "0.05", "--attack-start-s", str(ONSET_S)]


# (off by in s, samples taken at the stamped times, detect options)
ROWS = [
    (0.0, True, []),
    (0.005, True, []),
    (0.02, True, []),
    (0.005, True, ["--fixed-step"]),
    (0.02, True, ["--fixed-step"]),
    (0.005, False, []),
    (0.02, False, []),
]


def run(job):
    """Alarm times in s of one log."""
    (off_s, sampled, options), seed, extra = job
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "log.csv")
        jitter = ["--jitter-s", str(off_s)] if sampled else []
        main(["simulate", path, "--seed", str(seed), *jitter, *extra])
        log = read_log(path)
    if not sampled:
        rng = np.random.default_rng(seed)
        log["t_s"] += rng.uniform(-off_s, off_s, len(log["t_s"]))
    args = build_parser().parse_args(["detect", "x", *options])
    _, _, alarms = detect(log, args)
    return log["t_s"][alarms.any(axis=1)]


def main_():
    print(
        "off by | what is off | filter step | clean/h (alarms) | drag found (delay s)"
    )
    hours = len(CLEAN_SEEDS) * 595.0 / 3600.0  # checked after the 5 s start window
    with Pool() as pool:
        for row in ROWS:
            off_s, sampled, options = row
            clean = pool.map(run, [(row, s, []) for s in CLEAN_SEEDS], chunksize=4)
            n = sum(map(len, clean))
            drags = pool.map(run, [(row, s, DRAG) for s in SEEDS], chunksize=4)
            first = [t[t >= ONSET_S] for t in drags]
            delay_s = [t[0] - ONSET_S for t in first if len(t)]
            print(
                f"{1000 * off_s:>3.0f} ms | {'samples' if sampled else 'stamps'} | "
                f"{'mean' if options else 'stamps'} | {n / hours:.2f} ({n}) | "
                f"{len(delay_s) / len(drags):.2f} ({np.median(delay_s):.1f})",
                flush=True,
            )


if __name__ == "__main__":
    main_()
