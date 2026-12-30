"""Logs that start with the vehicle parked: clean rate and slow drags.

`spoofdet detect` opens its start window where the vehicle moves off. Each
log here stands still for 60 s and then drives like the logs of
detect_options.py, with the same options, seeds and attack: 0.05 m/s
sideways, starting 60 s after the pull-away. So the rows compare with the
10 Hz and 1 Hz rows there, which start on the move.

    pip install -e .
    python experiments/parked_start.py

Uses all cores; about 3 min on 4.
"""

import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spoofdet.cli import build_parser, detect, main, read_log, start_rows

PARKED_S = 60.0
PULL_AWAY_S = 4.1  # 2.06 m/s at 0.5 m/s^2
CLEAN_SEEDS = range(200)
SEEDS = range(100)
ONSET_S = PARKED_S + PULL_AWAY_S + 60.0
DRAG = ["--attack", "drag-across", "--size", "0.05", "--attack-start-s", str(ONSET_S)]


def run(job):
    """Alarm times in s, first checked time and first moving time of one log."""
    gnss_hz, seed, extra = job
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "log.csv")
        length = ["--duration-s", str(600.0 + PARKED_S + PULL_AWAY_S)]
        sim = ["--seed", str(seed), "--gnss-hz", str(gnss_hz), *length, *extra]
        main(["simulate", path, "--parked-s", str(PARKED_S), *sim])
        log = read_log(path)
    args = build_parser().parse_args(["detect", "x", "--accel-std", "0.2"])
    nis_vals, _, alarms = detect(log, args)
    t_s = log["t_s"]
    checked_s = t_s[np.isfinite(nis_vals)][0]
    moving_s = t_s[start_rows(log, args)[1]]
    return t_s[alarms.any(axis=1)], checked_s, moving_s, t_s[-1]


def main_():
    print("GNSS  | start found (s) | clean/h (alarms, h) | drag 0.05 found (delay s)")
    with Pool() as pool:
        for hz in (10, 1):
            jobs = [(hz, s, []) for s in CLEAN_SEEDS]
            clean = pool.map(run, jobs, chunksize=4)
            n = sum(len(t) for t, *_ in clean)
            hours = sum(end - checked for _, checked, _, end in clean) / 3600.0
            moving_s = [m for _, _, m, _ in clean]
            drags = pool.map(run, [(hz, s, DRAG) for s in SEEDS], chunksize=4)
            first = [t[t >= ONSET_S] for t, *_ in drags]
            delay_s = [t[0] - ONSET_S for t in first if len(t)]
            print(
                f"{hz:>2} Hz | {min(moving_s):.1f} to {max(moving_s):.1f} | "
                f"{n / hours:.2f} ({n}, {hours:.0f}) | "
                f"{len(delay_s) / len(drags):.2f} ({np.median(delay_s):.1f})",
                flush=True,
            )


if __name__ == "__main__":
    main_()
