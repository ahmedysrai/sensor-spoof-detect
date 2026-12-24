"""One set of detect options for every log: clean rate and drags.

The position drift 0.25 (drift_1hz.py, drift_5hz.py, drift_10hz.py), the
heading drift 1.0 (hard_iron_hold_gm.py) and the learned wheel scale
(wheel_scale_state.py) were each measured with the others left alone.
This runs `spoofdet detect` with all three on:

    --position-drift 0.25 --heading-drift 1.0 --wheel-scale-std 0.05

and the threshold the position drift was given at each GNSS rate, 13.5 at
1 Hz, 17.0 at 5 Hz and 18.25 at 10 Hz. Nothing is tuned here, so every
seed is a test seed. 2 Hz was not measured before: its threshold is
interpolated between 1 and 5 Hz on the log of the rate, to see whether
that is good enough for the rates in between.

Clean rate on 500 logs per GNSS rate (seeds 0-99 and 3000-3399, 83 h),
attacks from 60 s on seeds 0-99. Clean logs at 10 Hz with one thing
different at a time, 100 seeds each, and the attacks with a GNSS error
that wanders over a minute and a filter that models it. Logs are 600 s from `spoofdet
simulate`: white GNSS 1.5 m, 1 deg/s gyro offset, magnetometer.

    pip install -e .
    python experiments/detect_options.py

Uses all cores; about 24 min on 4.
"""

import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spoofdet.cli import build_parser, detect, main, read_log

OPTIONS = ["--position-drift", "0.25", "--heading-drift", "1.0"]
OPTIONS += ["--wheel-scale-std", "0.05"]
MEASURED_HZ = [1, 5, 10]
MEASURED_THRESHOLD = [13.5, 17.0, 18.25]
RATES_HZ = [10, 5, 2, 1]
CLEAN_SEEDS = [*range(100), *range(3000, 3400)]
SEEDS = range(100)
ONSET_S = 60.0
ATTACKS = [
    ("drag-across", 0.05),
    ("drag-across", 0.1),
    ("drag-along", 0.05),
    ("jump", 5.0),
]
WANDER = ["--gnss-std", "0.5", "--gnss-corr-std", "2.06"]
# name, extra simulate options, extra detect options
OTHER_CLEAN = [
    ("radius +2 %", ["--wheel-scale-error", "0.02"], []),
    ("radius -5 %", ["--wheel-scale-error", "-0.05"], []),
    ("no magnetometer", ["--no-mag"], []),
    ("2 uT hard iron", ["--hard-iron-ut", "2"], []),
    ("slip 20 %, 2 s a minute", ["--slip-per-min", "1", "--slip", "0.2"], []),
    ("2.06 m GNSS wander, modelled", WANDER, WANDER),
    ("same, taken as 2.12 m white", WANDER, ["--gnss-std", "2.12"]),
]


def start_s(gnss_hz):
    return 5.0 if gnss_hz >= 5 else 10.0


def threshold(gnss_hz):
    return float(np.interp(np.log(gnss_hz), np.log(MEASURED_HZ), MEASURED_THRESHOLD))


def alarm_times(job):
    """Alarm times in s, and hours after the start window, of one log."""
    gnss_hz, seed, sim_extra, det_extra = job
    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "log.csv")
        sim = ["--seed", str(seed), "--gnss-hz", str(gnss_hz), *sim_extra]
        main(["simulate", log_path, *sim])
        log = read_log(log_path)
    det = [*OPTIONS, "--threshold", str(threshold(gnss_hz)), *det_extra]
    _, _, alarms = detect(log, build_parser().parse_args(["detect", "x", *det]))
    t_s = log["t_s"]
    return t_s[alarms.any(axis=1)], (t_s[-1] - start_s(gnss_hz)) / 3600.0


def attack_options(attack, size):
    start = ["--attack-start-s", str(ONSET_S)]
    return ["--attack", attack, "--size", str(size), *start]


def clean_rate(runs):
    n = sum(len(t) for t, _ in runs)
    hours = sum(h for _, h in runs)
    return n / hours, n, hours


def found(runs):
    first = [t[t >= ONSET_S][0] - ONSET_S for t, _ in runs if (t >= ONSET_S).any()]
    med = np.median(first) if first else np.nan
    return f"{len(first) / len(runs):.2f} ({med:.1f})"


def main_():
    names = " | ".join(f"{a} {s:g}" for a, s in ATTACKS)
    with Pool() as pool:
        print("clean at 10 Hz with")
        for name, sim, det in OTHER_CLEAN:
            jobs = [(10, s, sim, det) for s in SEEDS]
            rate, count, hours = clean_rate(pool.map(alarm_times, jobs, chunksize=4))
            print(f"{name:<29} | {rate:.2f}/h ({count}, {hours:.0f} h)", flush=True)
        print(f"found with the wander modelled (delay s): {names}")
        cells = []
        for a in ATTACKS:
            jobs = [(10, s, [*WANDER, *attack_options(*a)], WANDER) for s in SEEDS]
            cells.append(found(pool.map(alarm_times, jobs, chunksize=4)))
        print(" | ".join(cells), flush=True)
        print(f"GNSS  | threshold | clean/h (alarms, h) | found (delay s): {names}")
        for r in RATES_HZ:
            jobs = [(r, s, [], []) for s in CLEAN_SEEDS]
            rate, count, hours = clean_rate(pool.map(alarm_times, jobs, chunksize=4))
            cells = []
            for a in ATTACKS:
                jobs = [(r, s, attack_options(*a), []) for s in SEEDS]
                cells.append(found(pool.map(alarm_times, jobs, chunksize=4)))
            row = (
                f"{r:>2} Hz | {threshold(r):.2f} | {rate:.2f} ({count}, {hours:.0f}) | "
            )
            print(row + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main_()
