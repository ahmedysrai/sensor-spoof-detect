"""CUSUM and clean Gaussian together: alarm when either one alarms.

clean_gaussian.py found the Gaussian on 30 s window means better than
the CUSUM on slow drags and slower on a 5 m jump (2.7 s against 0.3 s).
Running both and alarming on either should keep the best of each, but
two detectors that each spend the whole alarm budget spend about twice
it together. So the budget the CUSUM alone spends on the clean
calibration seeds is split: a share of it goes to the CUSUM, whose
threshold is raised until its own rate fits, and the rest to the
Gaussian, the same way. The combined rate on the calibration seeds is
printed to check that the alarms of the two seldom coincide (if they
did, the union would come in under budget and the split would waste
some of it).

Same filter, seeds, attacks and Gaussian fit as clean_gaussian.py; the
first two columns repeat its CUSUM and "G means 30s" columns. A combined
alarm is a step where either detector alarms, so a step where both do
counts once.

    python experiments/either_alarm.py

Uses all cores; about 4 min on 4.
"""

from multiprocessing import Pool

import numpy as np
from clean_gaussian import lowest_threshold
from learned_vs_cusum import (
    CALIB_SEEDS,
    CUSUM_DRIFT,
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

from spoofdet.cusum import cusum
from spoofdet.learned import alarm_onsets, fit_clean_gaussian, window_features

N_WIN = 300  # 30 s window means, the best set in clean_gaussian.py
CUSUM_SHARES = [0.25, 0.5, 0.75]
CUSUM_GRID = np.arange(CUSUM_THRESHOLD, 30.0, 0.5)
GAUSS_GRID = np.arange(0.0, 300.0, 0.1)


def cusum_alarms(nu, threshold):
    return cusum(nu, CUSUM_DRIFT, threshold)[0].any(axis=1)


def means(nu):
    return window_features(nu, N_WIN)[:, : nu.shape[1]]


def main():
    t_s = np.arange(N_STEPS) * DT_S
    k0 = round(T_ATTACK_S / DT_S)
    settled = t_s >= SETTLE_S
    with Pool() as pool:
        clean_train = batch(pool, TRAIN_SEEDS, [("clean", 0.0)])[("clean", 0.0)]
        calib = batch(pool, CALIB_SEEDS, [("clean", 0.0)])[("clean", 0.0)]
        test = batch(pool, TEST_SEEDS, TEST_ATTACKS)
        jobs = [(nu, h) for h in CUSUM_GRID for nu in calib]
        flat = pool.starmap(cusum_alarms, jobs)
    n = len(calib)
    calib_cusum = {h: flat[i * n : (i + 1) * n] for i, h in enumerate(CUSUM_GRID)}

    rows = np.arange(round(SETTLE_S / DT_S) + N_WIN, N_STEPS, TRAIN_EVERY)
    model = fit_clean_gaussian(np.vstack([means(nu)[rows] for nu in clean_train]))
    calib_scores = [model.score(means(nu)) for nu in calib]

    budget = rate_per_hour(calib_cusum[CUSUM_THRESHOLD], settled)
    g_alone = lowest_threshold(calib_scores, settled, budget, GAUSS_GRID)
    print(f"calibration budget {budget:.2f} alarms/h (CUSUM at {CUSUM_THRESHOLD})")
    print(f"G alone: threshold {g_alone:.1f}")

    # (name, CUSUM threshold or None, Gaussian threshold or None)
    detectors = [("CUSUM", CUSUM_THRESHOLD, None), ("G 30s", None, g_alone)]
    for share in CUSUM_SHARES:
        h = next(
            h
            for h in CUSUM_GRID
            if rate_per_hour(calib_cusum[h], settled) <= share * budget
        )
        g = lowest_threshold(calib_scores, settled, (1 - share) * budget, GAUSS_GRID)
        both = [a | alarm_onsets(s, g) for a, s in zip(calib_cusum[h], calib_scores)]
        print(
            f"either, CUSUM share {share:g}: CUSUM threshold {h:.1f}, "
            f"G threshold {g:.1f}, calibration rate {rate_per_hour(both, settled):.2f}/h"
        )
        detectors.append((f"either {share:g}", h, g))
    print()

    print(f"{'':<15}" + "".join(f"{d[0]:>15}" for d in detectors))
    print(f"{'attack':<15}" + f"{'found  delay':>15}" * len(detectors))
    with Pool() as pool:
        for (kind, size), nus in test.items():
            scores = [model.score(means(nu)) for nu in nus]
            cols = []
            for _, h, g in detectors:
                alarms = [np.zeros(N_STEPS, dtype=bool) for _ in nus]
                if h is not None:
                    jobs = [(nu, h) for nu in nus]
                    alarms = [
                        a | c for a, c in zip(alarms, pool.starmap(cusum_alarms, jobs))
                    ]
                if g is not None:
                    alarms = [a | alarm_onsets(s, g) for a, s in zip(alarms, scores)]
                found, delay = found_and_delay(alarms, k0)
                if kind == "clean":
                    rate = rate_per_hour(alarms, settled)
                    cols.append(f"{rate:6.1f}/h {found:5.2f}")
                else:
                    cols.append(f"{found:6.2f} {delay:6.1f}")
            unit = "m" if kind == "jump" else "m/s"
            label = "none (FA, fnd)" if kind == "clean" else f"{kind} {size:g} {unit}"
            print(f"{label:<15}" + "".join(f"{c:>15}" for c in cols))


if __name__ == "__main__":
    main()
