"""The command line tool when the GNSS error is correlated in time.

Every earlier experiment used white GNSS noise of 1.5 m per axis. The
NEO-M8 data sheet gives 2.5 m CEP (UBX-15031086 R14, table 1), which is
2.12 m per axis, and a real receiver's error wanders over seconds to
minutes. A slow wander is what a drag-off looks like, so this checks how
the clean alarm rate holds up.

Noise cases, all at 10 Hz:
- white 1.5 m (the old model, as gnss_rate.py)
- white 2.12 m (the data sheet total, still white)
- 0.5 m white plus 2.06 m Gauss-Markov (2.12 m total) with a correlation
  time of 10, 60 or 300 s. The split and the times are assumptions; the
  data sheet gives neither.

`spoofdet detect` runs with CUSUM drift 0.5, threshold 10.5, no wheel
scale state, --accel-std 0.2 and --gnss-std set to the total sd of the
case, so the filter knows the size of the error but models it as white.
600 s logs, seeds 0-99, attacks from 60 s.

    pip install -e .
    python experiments/gnss_correlated.py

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
ONSET_S = 60.0
START_S = 5.0
CASES = [
    # name, white sd, correlated sd, correlation time s
    ("white 1.5", 1.5, 0.0, 60.0),
    ("white 2.12", 2.12, 0.0, 60.0),
    ("GM 10 s", 0.5, 2.06, 10.0),
    ("GM 60 s", 0.5, 2.06, 60.0),
    ("GM 300 s", 0.5, 2.06, 300.0),
]
ATTACKS = [
    ("none", 0.0),
    ("drag-across", 0.05),
    ("drag-across", 0.1),
    ("jump", 5.0),
]
COLUMNS = ["along", "across", "speed", "heading"]


def run(job):
    (_, white, corr, tau), (attack, size), seed = job
    total = float(np.hypot(white, corr))
    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "log.csv")
        args = ["--seed", str(seed), "--attack", attack, "--size", str(size)]
        args += ["--gnss-std", str(white), "--gnss-corr-std", str(corr)]
        args += ["--gnss-corr-time-s", str(tau)]
        main(["simulate", log_path, *args, "--attack-start-s", str(ONSET_S)])
        log = read_log(log_path)
    det = ["detect", "x", *DETECT, "--gnss-std", f"{total:.4g}"]
    _, _, alarms = detect(log, build_parser().parse_args(det))
    t_s = log["t_s"]
    k = np.flatnonzero(alarms.any(axis=1))
    after = t_s[k][t_s[k] >= ONSET_S]
    delay_s = after[0] - ONSET_S if len(after) else np.nan
    return len(k), alarms.sum(axis=0), t_s[-1] - START_S, delay_s


def main_():
    jobs = [(c, a, s) for c in CASES for a in ATTACKS for s in SEEDS]
    with Pool() as pool:
        out = pool.map(run, jobs, chunksize=4)
    res = dict(zip([(c[0], a, s) for c, a, s in jobs], out))
    names = [f"{a} {s:g}" for a, s in ATTACKS[1:]]
    print("noise      | clean alarms/h | by column | found (median delay s): ", end="")
    print(" | ".join(names))
    for c in CASES:
        clean = [res[(c[0], ATTACKS[0], s)] for s in SEEDS]
        hours = sum(r[2] for r in clean) / 3600.0
        fa_h = sum(r[0] for r in clean) / hours
        cols = sum(r[1] for r in clean)
        by_col = " ".join(f"{n} {v}" for n, v in zip(COLUMNS, cols))
        cells = []
        for a in ATTACKS[1:]:
            d = np.array([res[(c[0], a, s)][3] for s in SEEDS])
            found = np.isfinite(d)
            med = np.median(d[found]) if found.any() else np.nan
            cells.append(f"{found.mean():.2f} ({med:.1f})")
        row = f"{c[0]:<10} | {fa_h:6.2f} ({hours:.1f} h) | {by_col} | "
        print(row + " | ".join(cells))


if __name__ == "__main__":
    main_()
