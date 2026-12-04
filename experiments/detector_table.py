"""All detectors on the hard-iron filter in one table, and a figure.

The per-step chi-square gate on the NIS (4 dof with the magnetometer
row), the CUSUM, the clean Gaussian on 30 s and on 60 s window means, and
the CUSUM and 30 s Gaussian with the budget split half and half. Every
threshold is set on the 500 clean calibration seeds 2000-2499 to the
CUSUM's rate there, as in calibration_size.py; the gate's threshold is
set the same way, counting one alarm per excursion of the NIS above it.
Clean false alarms are counted on 500 test seeds (0-99 and 3000-3399),
attacks on test seeds 0-99. Filter, attacks and Gaussian fits are those
of learned_vs_cusum.py and clean_gaussian.py.

The figure shows, for the two slowest sideways drags, the fraction of
the 100 attacked runs with an alarm by each time after onset, and the
fraction that false alarms alone would give at the budget rate.

    pip install -e ".[plot]"
    python experiments/detector_table.py

Writes figures/detection_by_time.png. Uses all cores; about 6 min on 4.
"""

from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from calibration_size import (
    CALIB_SEEDS,
    CUSUM_GRID,
    EXTRA_CLEAN_TEST_SEEDS,
    WINDOWS,
    alarms_for,
    calibrate,
    describe,
    means,
)
from clean_gaussian import lowest_threshold
from either_alarm import cusum_alarms
from learned_vs_cusum import (
    DT_S,
    N_STEPS,
    SETTLE_S,
    T_ATTACK_S,
    TEST_ATTACKS,
    TEST_SEEDS,
    TRAIN_EVERY,
    TRAIN_SEEDS,
    filter_run,
    found_and_delay,
    rate_per_hour,
)
from scipy.stats import chi2

from spoofdet.learned import alarm_onsets, fit_clean_gaussian

GATE_GRID = np.arange(9.0, 80.0, 0.1)
NIS_DOF = 4
FIGURE = Path(__file__).resolve().parent.parent / "figures" / "detection_by_time.png"
PLOTTED = [("left", 0.02), ("left", 0.05)]


def batch(pool, seeds, attacks):
    """{attack: (nis runs, innovation runs)} over `seeds`."""
    jobs = [(s, kind, size) for kind, size in attacks for s in seeds]
    out = pool.starmap(filter_run, jobs)
    n = len(seeds)
    return {
        a: (
            [o[0] for o in out[i * n : (i + 1) * n]],
            [o[1] for o in out[i * n : (i + 1) * n]],
        )
        for i, a in enumerate(attacks)
    }


def first_alarm_s(alarm_runs, k0):
    """Time from onset to the first alarm per run, inf where there is none."""
    out = []
    for a in alarm_runs:
        after = np.flatnonzero(a[k0:])
        out.append(after[0] * DT_S if len(after) else np.inf)
    return np.array(out)


def main():
    t_s = np.arange(N_STEPS) * DT_S
    k0 = round(T_ATTACK_S / DT_S)
    settled = t_s >= SETTLE_S
    clean = [("clean", 0.0)]
    with Pool() as pool:
        _, clean_train = batch(pool, TRAIN_SEEDS, clean)[clean[0]]
        calib_nis, calib = batch(pool, CALIB_SEEDS, clean)[clean[0]]
        test = batch(pool, TEST_SEEDS, TEST_ATTACKS)
        extra_nis, extra = batch(pool, EXTRA_CLEAN_TEST_SEEDS, clean)[clean[0]]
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

    budget, dets = calibrate(calib_cusum, score_all(calib), settled)
    gate = lowest_threshold(calib_nis, settled, budget, GATE_GRID)

    def alarms(name, nis_runs, nus, pool):
        if name == "gate":
            return [alarm_onsets(s, gate) for s in nis_runs]
        h, gs = dets[name]
        return alarms_for(pool, nus, score_all(nus), h, gs)

    names = ["gate", *dets]
    print(f"budget {budget:.2f}/h, set on {n} clean calibration seeds")
    print(
        f"gate: NIS {gate:.1f} ({NIS_DOF} dof, "
        f"per-step P_fa {chi2.sf(gate, NIS_DOF):.1e})"
    )
    for name in dets:
        print(f"{name}: {describe(*dets[name])}")
    print()

    clean_nis = test[clean[0]][0] + extra_nis
    clean_nus = test[clean[0]][1] + extra
    hours = len(clean_nus) * settled.sum() * DT_S / 3600
    print(f"{'':<15}" + "".join(f"{d:>15}" for d in names))
    with Pool() as pool:
        cols = []
        for name in names:
            a = alarms(name, clean_nis, clean_nus, pool)
            cols.append(
                f"{rate_per_hour(a, settled):6.2f}/h {sum(x[settled].sum() for x in a):4d}"
            )
        print(f"{f'clean, {hours:.0f} h':<15}" + "".join(f"{c:>15}" for c in cols))
        print(f"{'attack':<15}" + f"{'found  delay':>15}" * len(names))
        curves = {}
        for (kind, size), (nis_runs, nus) in test.items():
            if kind == "clean":
                continue
            cols = []
            for name in names:
                a = alarms(name, nis_runs, nus, pool)
                found, delay = found_and_delay(a, k0)
                cols.append(f"{found:6.2f} {delay:6.1f}")
                if (kind, size) in PLOTTED:
                    curves[(kind, size, name)] = first_alarm_s(a, k0)
            unit = "m" if kind == "jump" else "m/s"
            print(
                f"{f'{kind} {size:g} {unit}':<15}" + "".join(f"{c:>15}" for c in cols)
            )

    t_after = np.arange(0.0, (N_STEPS - k0) * DT_S + DT_S, 1.0)
    fig, axes = plt.subplots(1, len(PLOTTED), figsize=(6, 4), sharey=True)
    for ax, (kind, size) in zip(axes, PLOTTED):
        for name in names:
            first = curves[(kind, size, name)]
            ax.plot(t_after, [(first <= t).mean() for t in t_after], label=name)
        chance = 1 - np.exp(-budget * t_after / 3600)
        ax.plot(t_after, chance, "k--", lw=1, label="false alarms alone")
        ax.set_title(f"drag {size:g} m/s to the {kind}")
        ax.set_xlabel("time after onset (s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction of runs alarmed")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"all detectors at {budget:.2f} false alarms/h (calibration)")
    fig.tight_layout()
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=150)
    print(f"\nwrote {FIGURE.relative_to(FIGURE.parent.parent)}")


if __name__ == "__main__":
    main()
