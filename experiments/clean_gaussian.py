"""Clean-only Gaussian window detector against the CUSUM and the logistic model.

learned_vs_cusum.py found the logistic regression worse than the CUSUM on
every attack and put that down to the fit: it separates the bulk of the
clean and attack windows, while the alarm threshold sits in the far tail
of the clean scores. This experiment fits a Gaussian to the window
features of clean runs only (spoofdet.learned.fit_clean_gaussian) and
alarms on the squared Mahalanobis distance, so no attack is ever seen in
training and the signed means keep left and right apart.

Same filter, seeds, attacks, alarm budget and threshold rule as
learned_vs_cusum.py, whose innovations and helpers are reused; the CUSUM
and logistic columns repeat its table. The Gaussian is fitted on the
clean training seeds (1000-1099) from 5 s + one window on, every 10th
step. Three feature sets: window means of the four track-frame columns
over 30 s, means and mean squares over 30 s, and means over 60 s.

    python experiments/clean_gaussian.py

Uses all cores; about 4 min on 4.
"""

from multiprocessing import Pool

import numpy as np
from learned_vs_cusum import (
    CALIB_SEEDS,
    DT_S,
    N_STEPS,
    N_WIN,
    SETTLE_S,
    T_ATTACK_S,
    TEST_ATTACKS,
    TEST_SEEDS,
    TRAIN_ATTACKS,
    TRAIN_EVERY,
    TRAIN_SEEDS,
    batch,
    cusum_alarms,
    found_and_delay,
    rate_per_hour,
)

from spoofdet.learned import (
    alarm_onsets,
    fit_clean_gaussian,
    fit_logistic,
    window_features,
)

# name, window steps, use mean squares too
GAUSSIANS = [
    ("G means 30s", 300, False),
    ("G m+sq 30s", 300, True),
    ("G means 60s", 600, False),
]


def features(nu, n_win, squares):
    f = window_features(nu, n_win)
    return f if squares else f[:, : nu.shape[1]]


def lowest_threshold(score_runs, settled, budget, grid):
    for threshold in grid:
        onsets = [alarm_onsets(s, threshold) for s in score_runs]
        if rate_per_hour(onsets, settled) <= budget:
            return threshold
    raise RuntimeError("no threshold on the grid meets the budget")


def main():
    t_s = np.arange(N_STEPS) * DT_S
    k0 = round(T_ATTACK_S / DT_S)
    settled = t_s >= SETTLE_S
    with Pool() as pool:
        train = batch(pool, TRAIN_SEEDS, TRAIN_ATTACKS)
        calib = batch(pool, CALIB_SEEDS, [("clean", 0.0)])[("clean", 0.0)]
        test = batch(pool, TEST_SEEDS, TEST_ATTACKS)
    budget = rate_per_hour([cusum_alarms(nu) for nu in calib], settled)

    # logistic model exactly as in learned_vs_cusum.py
    X, y = [], []
    for (kind, _), nus in train.items():
        for nu in nus:
            f = window_features(nu, N_WIN)
            rows = np.arange(0, N_STEPS, TRAIN_EVERY)
            if kind != "clean":
                rows = rows[rows >= k0 + N_WIN]
            X.append(f[rows])
            y.append(np.full(len(rows), kind != "clean"))
    logistic = fit_logistic(np.vstack(X), np.concatenate(y))

    def logistic_scores(nus):
        return [logistic.logit(window_features(nu, N_WIN)) for nu in nus]

    detectors = [
        ("logistic", logistic_scores, np.arange(0.0, 40.0, 0.05)),
    ]
    clean_train = train[("clean", 0.0)]
    for name, n_win, squares in GAUSSIANS:
        rows = np.arange(round(SETTLE_S / DT_S) + n_win, N_STEPS, TRAIN_EVERY)
        model = fit_clean_gaussian(
            np.vstack([features(nu, n_win, squares)[rows] for nu in clean_train])
        )

        def scores(nus, model=model, n_win=n_win, squares=squares):
            return [model.score(features(nu, n_win, squares)) for nu in nus]

        detectors.append((name, scores, np.arange(0.0, 300.0, 0.1)))

    thresholds = []
    for name, scores, grid in detectors:
        thresholds.append(lowest_threshold(scores(calib), settled, budget, grid))
    print(f"calibration budget {budget:.2f} alarms/h (CUSUM on clean seeds)")
    for (name, _, _), threshold in zip(detectors, thresholds):
        print(f"{name:<12} threshold {threshold:.2f}")
    print()
    names = ["CUSUM"] + [d[0] for d in detectors]
    print(f"{'':<15}" + "".join(f"{n:>15}" for n in names))
    print(f"{'attack':<15}" + f"{'found  delay':>15}" * len(names))
    for (kind, size), nus in test.items():
        runs = [[cusum_alarms(nu) for nu in nus]]
        for (_, scores, _), threshold in zip(detectors, thresholds):
            runs.append([alarm_onsets(s, threshold) for s in scores(nus)])
        cols = []
        for alarms in runs:
            found, delay = found_and_delay(alarms, k0)
            if kind == "clean":
                cols.append(f"{rate_per_hour(alarms, settled):6.1f}/h {found:5.2f}")
            else:
                cols.append(f"{found:6.2f} {delay:6.1f}")
        unit = "m" if kind == "jump" else "m/s"
        label = "none (FA, fnd)" if kind == "clean" else f"{kind} {size:g} {unit}"
        print(f"{label:<15}" + "".join(f"{c:>15}" for c in cols))


if __name__ == "__main__":
    main()
