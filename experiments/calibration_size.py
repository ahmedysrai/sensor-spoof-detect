"""Thresholds set on 100 and on 500 clean calibration seeds.

Every Gaussian threshold so far alarmed more on the test seeds than on
the 100 calibration seeds (2000-2099) it was set on: the 30 s Gaussian
0.9/h and the 60 s one 1.8/h against a 0.79/h budget. Picking the lowest
threshold that meets the budget on a finite sample lands where that
sample's tail happens to be thin, and the test rates themselves rest on
8 to 30 alarms in 16.5 h. This experiment sets each threshold twice, on
the first 100 calibration seeds and on 500 (2000-2499), and measures the
clean rate on 500 test seeds (0-99 and 3000-3399, 82.5 h) instead of 100.

The budget is, as before, the rate of the CUSUM at its fixed threshold
on the same calibration seeds. Detectors: the CUSUM, the clean Gaussian
on 30 s and on 60 s window means (fitted on clean seeds 1000-1099 as in
clean_gaussian.py), and the CUSUM and 30 s Gaussian with the budget
split half and half as in either_alarm.py, here on a 0.25 CUSUM grid.
The attack table uses the 500-seed thresholds and test seeds 0-99, so it
is comparable with the earlier tables.

    python experiments/calibration_size.py

Uses all cores; about 8 min on 4.
"""

from multiprocessing import Pool

import numpy as np
from clean_gaussian import lowest_threshold
from either_alarm import cusum_alarms
from learned_vs_cusum import (
    CUSUM_THRESHOLD,
    DT_S,
    N_STEPS,
    SETTLE_S,
    T_ATTACK_S,
    TEST_ATTACKS,
    TEST_SEEDS,
    TRAIN_EVERY,
    TRAIN_SEEDS,
    batch,
    found_and_delay,
    rate_per_hour,
)

from spoofdet.learned import alarm_onsets, fit_clean_gaussian, window_features

CALIB_SEEDS = range(2000, 2500)
N_CALIB_SMALL = 100  # the first 100 are the seeds used so far
EXTRA_CLEAN_TEST_SEEDS = range(3000, 3400)
WINDOWS = {"G 30s": 300, "G 60s": 600}
CUSUM_GRID = np.arange(CUSUM_THRESHOLD, 14.0, 0.25)
GAUSS_GRID = np.arange(0.0, 300.0, 0.1)
SHARE = 0.5


def means(nu, n_win):
    return window_features(nu, n_win)[:, : nu.shape[1]]


def calibrate(cusum_runs, scores, settled):
    """Thresholds for every detector from one calibration set.

    `cusum_runs[h]` holds the CUSUM alarms of the calibration runs at
    threshold h and `scores[name]` their Gaussian scores. Returns the
    budget and a dict of name -> (CUSUM threshold or None, {window name:
    threshold}).
    """
    budget = rate_per_hour(cusum_runs[CUSUM_THRESHOLD], settled)
    out = {"CUSUM": (CUSUM_THRESHOLD, {})}
    for name in WINDOWS:
        out[name] = (
            None,
            {name: lowest_threshold(scores[name], settled, budget, GAUSS_GRID)},
        )
    h = next(
        h for h in CUSUM_GRID if rate_per_hour(cusum_runs[h], settled) <= SHARE * budget
    )
    g = lowest_threshold(scores["G 30s"], settled, (1 - SHARE) * budget, GAUSS_GRID)
    out[f"either {SHARE:g}"] = (h, {"G 30s": g})
    return budget, out


def alarms_for(pool, nus, scores, h, gs):
    runs = [np.zeros(N_STEPS, dtype=bool) for _ in nus]
    if h is not None:
        c = pool.starmap(cusum_alarms, [(nu, h) for nu in nus])
        runs = [a | b for a, b in zip(runs, c)]
    for name, g in gs.items():
        runs = [a | alarm_onsets(s, g) for a, s in zip(runs, scores[name])]
    return runs


def describe(h, gs):
    parts = [] if h is None else [f"CUSUM {h:.2f}"]
    parts += [f"{name} {g:.1f}" for name, g in gs.items()]
    return ", ".join(parts)


def main():
    t_s = np.arange(N_STEPS) * DT_S
    k0 = round(T_ATTACK_S / DT_S)
    settled = t_s >= SETTLE_S
    clean = [("clean", 0.0)]
    with Pool() as pool:
        clean_train = batch(pool, TRAIN_SEEDS, clean)[("clean", 0.0)]
        calib = batch(pool, CALIB_SEEDS, clean)[("clean", 0.0)]
        test = batch(pool, TEST_SEEDS, TEST_ATTACKS)
        extra = batch(pool, EXTRA_CLEAN_TEST_SEEDS, clean)[("clean", 0.0)]
        flat = pool.starmap(cusum_alarms, [(nu, h) for h in CUSUM_GRID for nu in calib])
    n = len(calib)
    calib_cusum = {h: flat[i * n : (i + 1) * n] for i, h in enumerate(CUSUM_GRID)}

    models = {}
    for name, n_win in WINDOWS.items():
        rows = np.arange(round(SETTLE_S / DT_S) + n_win, N_STEPS, TRAIN_EVERY)
        X = np.vstack([means(nu, n_win)[rows] for nu in clean_train])
        models[name] = fit_clean_gaussian(X)

    def score_all(nus):
        return {
            name: [m.score(means(nu, WINDOWS[name])) for nu in nus]
            for name, m in models.items()
        }

    calib_scores = score_all(calib)
    sets = {}
    for label, m in (("100", N_CALIB_SMALL), ("500", n)):
        cusum_m = {h: runs[:m] for h, runs in calib_cusum.items()}
        scores_m = {name: s[:m] for name, s in calib_scores.items()}
        sets[label] = calibrate(cusum_m, scores_m, settled)

    clean_test = test[("clean", 0.0)] + extra
    clean_scores = score_all(clean_test)
    hours = len(clean_test) * settled.sum() * DT_S / 3600
    print(f"clean test: {len(clean_test)} seeds, {hours:.1f} h after the 5 s start")
    print()
    print(
        f"{'calib seeds':<12}{'detector':<11}{'thresholds':<28}"
        f"{'budget':>8}{'calib':>8}{'test':>8}{'alarms':>8}"
    )
    with Pool() as pool:
        for label, (budget, dets) in sets.items():
            m = int(label)
            for name, (h, gs) in dets.items():
                cal = alarms_for(
                    pool,
                    calib[:m],
                    {k: v[:m] for k, v in calib_scores.items()},
                    h,
                    gs,
                )
                tst = alarms_for(pool, clean_test, clean_scores, h, gs)
                n_alarms = sum(a[settled].sum() for a in tst)
                print(
                    f"{label:<12}{name:<11}{describe(h, gs):<28}"
                    f"{budget:>6.2f}/h{rate_per_hour(cal, settled):>6.2f}/h"
                    f"{rate_per_hour(tst, settled):>6.2f}/h{n_alarms:>8d}"
                )
        print()

        dets = sets["500"][1]
        print("attacks, thresholds from 500 calibration seeds, test seeds 0-99")
        print(f"{'':<15}" + "".join(f"{d:>15}" for d in dets))
        print(f"{'attack':<15}" + f"{'found  delay':>15}" * len(dets))
        for (kind, size), nus in test.items():
            if kind == "clean":
                continue
            scores = score_all(nus)
            cols = []
            for h, gs in dets.values():
                found, delay = found_and_delay(alarms_for(pool, nus, scores, h, gs), k0)
                cols.append(f"{found:6.2f} {delay:6.1f}")
            unit = "m" if kind == "jump" else "m/s"
            print(
                f"{f'{kind} {size:g} {unit}':<15}" + "".join(f"{c:>15}" for c in cols)
            )


if __name__ == "__main__":
    main()
