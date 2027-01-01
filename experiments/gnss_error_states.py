"""The detector with the slow GNSS error modelled as filter states.

gnss_correlated.py showed that a Gauss-Markov GNSS error, taken by the
filter as white noise, makes the position columns alarm hundreds of
times an hour. Here `spoofdet detect` gets --gnss-corr-std and
--gnss-corr-time-s, so the filter carries the error as two states.

Data: 0.5 m white plus 2.06 m Gauss-Markov (2.12 m total, the NEO-M8
figure) at a correlation time of 10, 60 or 300 s, 10 Hz. The filter's
correlation time is either the true one or 60 s whatever the data, to
see what a wrong guess costs. White 2.12 m data with the white filter is
the reference row (as in gnss_correlated.py). CUSUM drift 0.5, threshold
10.5, no wheel scale state, --accel-std 0.2, detect defaults otherwise.
600 s logs, seeds 0-99, attacks from 60 s.

    pip install -e .
    python experiments/gnss_error_states.py

Uses all cores; about 10 min on 4.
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
WHITE_M, CORR_M = 0.5, 2.06
CASES = [
    # name, data correlation time s (None: white 2.12 m), filter time s
    ("white ref", None, None),
    ("10 / 10", 10.0, 10.0),
    ("60 / 60", 60.0, 60.0),
    ("300 / 300", 300.0, 300.0),
    ("10 / 60", 10.0, 60.0),
    ("300 / 60", 300.0, 60.0),
]
ATTACKS = [
    ("none", 0.0),
    ("drag-across", 0.05),
    ("drag-across", 0.1),
    ("jump", 5.0),
]
COLUMNS = ["along", "across", "speed", "heading"]


def run(job):
    (_, tau_data, tau_filter), (attack, size), seed = job
    total = f"{np.hypot(WHITE_M, CORR_M):.4g}"
    if tau_data is None:
        noise = ["--gnss-std", total]
        model = ["--gnss-std", total]
    else:
        noise = ["--gnss-std", str(WHITE_M), "--gnss-corr-std", str(CORR_M)]
        noise += ["--gnss-corr-time-s", str(tau_data)]
        model = ["--gnss-std", str(WHITE_M), "--gnss-corr-std", str(CORR_M)]
        model += ["--gnss-corr-time-s", str(tau_filter)]
    with tempfile.TemporaryDirectory() as tmp:
        log_path = str(Path(tmp) / "log.csv")
        args = ["--seed", str(seed), "--attack", attack, "--size", str(size)]
        main(["simulate", log_path, *args, *noise, "--attack-start-s", str(ONSET_S)])
        log = read_log(log_path)
    det = build_parser().parse_args(["detect", "x", *DETECT, *model])
    _, _, alarms = detect(log, det)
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
    print(
        "data / filter tau | clean alarms/h | by column | found (median delay s): ",
        end="",
    )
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
        row = f"{c[0]:<17} | {fa_h:6.2f} ({hours:.1f} h) | {by_col} | "
        print(row + " | ".join(cells))


if __name__ == "__main__":
    main_()
