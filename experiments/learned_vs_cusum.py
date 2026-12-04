"""Learned window detector against the CUSUM, same filter, same alarm budget.

The filter is the hard-iron case from hard_iron.py, where the CUSUM is
weakest: 2 uT forward offset, offset estimated as two free states with a
2 uT prior, 1 deg/s gyro offset with the assumed 1.1e-4 rad/s per sqrt(s)
walk, BMM150 regular preset noise (0.6 uT), 25 uT horizontal field
(assumed), 600 s at 10 Hz, attack from 60 s.

The learned detector (spoofdet.learned) takes the window mean and mean
square of the four track-frame innovations over the last 30 s and scores
them with a logistic regression. It is trained on seeds 1000-1099: clean
runs, and sideways drags to the left at 0.05 and 0.1 m/s, labelled as
attack from 30 s after onset (a full window). Its threshold is the lowest
one whose alarm rate on 100 clean calibration seeds (2000-2099) is no
higher than the CUSUM's on the same seeds. Test seeds are 0-99, as in the
other experiments, so the CUSUM rows repeat hard_iron.py.

The test also has attacks the model never saw: the drag to the right,
a drag along the track and a 5 m sideways jump. A learned alarm is one
excursion of the score above the threshold; a CUSUM alarm is one crossing
of its threshold, after which it restarts. For the clean rows, FA/h is
alarms per hour after the 5 s start and "found" is the fraction of seeds
with an alarm after 60 s; otherwise "found" is the fraction of seeds with
an alarm after onset and the delay is the median to the first one.

    python experiments/learned_vs_cusum.py

Uses all cores; about 4 min on 4.
"""

from multiprocessing import Pool

import numpy as np

from spoofdet.attacks import drag_across_track, drag_off, jump
from spoofdet.cusum import cusum
from spoofdet.kf import mag_heading, run_gnss_odo_gyro_filter
from spoofdet.learned import alarm_onsets, fit_logistic, window_features
from spoofdet.sim import (
    gnss_fixes,
    gyro_yaw_rate,
    magnetometer,
    simulate_trajectory,
    wheel_speed,
)

DT_S = 0.1
N_STEPS = 6000
ACC_STD_MPS2 = 0.2
GNSS_STD_M = 1.5
SPEED_STD_MPS = 0.05
GYRO_STD_RADPS = 5.5e-4  # BMI088, see sim.gyro_yaw_rate
OFFSET_RADPS = np.deg2rad(1.0)
WALK_RADPS = 1.1e-4  # per sqrt(s), assumed, see gyro_offset.py
FIELD_UT = 25.0  # assumed
MAG_NOISE_UT = 0.6  # BMM150 regular preset
HARD_IRON_UT = 2.0
T_ATTACK_S = 60.0
SETTLE_S = 5.0
CUSUM_DRIFT = 0.5
CUSUM_THRESHOLD = 10.5
N_WIN = 300  # 30 s
TRAIN_EVERY = 10  # windows 1 s apart are plenty; neighbours share 99 %

TRAIN_SEEDS = range(1000, 1100)
CALIB_SEEDS = range(2000, 2100)
TEST_SEEDS = range(100)
TRAIN_ATTACKS = [("clean", 0.0), ("left", 0.05), ("left", 0.1)]
TEST_ATTACKS = [
    ("clean", 0.0),
    ("left", 0.02),
    ("left", 0.05),
    ("left", 0.1),
    ("right", 0.05),
    ("along", 0.1),
    ("jump", 5.0),
]


def innovations(seed, kind, size):
    return filter_run(seed, kind, size)[1]


def filter_run(seed, kind, size):
    """NIS per step and track-frame innovations for one seed and attack."""
    rng = np.random.default_rng(seed)
    traj = simulate_trajectory(rng, N_STEPS, DT_S, ACC_STD_MPS2)
    speed = wheel_speed(rng, traj, SPEED_STD_MPS)
    z = gnss_fixes(rng, traj, GNSS_STD_M)
    t = traj.t_s
    if kind == "left":
        z = drag_across_track(z, t, T_ATTACK_S, size, traj.vel_mps)
    elif kind == "right":
        z = drag_across_track(z, t, T_ATTACK_S, -size, traj.vel_mps)
    elif kind == "along":
        # the trajectory starts heading (2, 0.5) and wanders slowly
        z = drag_off(z, t, T_ATTACK_S, size, direction=(2.0, 0.5))
    elif kind == "jump":
        z = jump(z, t, T_ATTACK_S, np.array([-0.5, 2.0]) / np.hypot(0.5, 2) * size)
    yaw = gyro_yaw_rate(rng, traj, GYRO_STD_RADPS, bias_radps=OFFSET_RADPS)
    mag = magnetometer(rng, traj, FIELD_UT, MAG_NOISE_UT, (HARD_IRON_UT, 0.0))
    _, nis, nu = run_gnss_odo_gyro_filter(
        z,
        speed,
        yaw,
        DT_S,
        ACC_STD_MPS2,
        GNSS_STD_M,
        SPEED_STD_MPS,
        GYRO_STD_RADPS,
        bias_std_radps=OFFSET_RADPS,
        bias_rw_radps=WALK_RADPS,
        mag_psi_rad=mag_heading(mag),
        mag_std_rad=MAG_NOISE_UT / FIELD_UT,
        hard_iron_std_ut=HARD_IRON_UT,
        field_ut=FIELD_UT,
    )
    return nis, nu


def batch(pool, seeds, attacks):
    jobs = [(s, kind, size) for kind, size in attacks for s in seeds]
    nus = pool.starmap(innovations, jobs)
    n = len(seeds)
    return {a: nus[i * n : (i + 1) * n] for i, a in enumerate(attacks)}


def cusum_alarms(nu):
    return cusum(nu, CUSUM_DRIFT, CUSUM_THRESHOLD)[0].any(axis=1)


def rate_per_hour(alarm_runs, settled):
    hours = len(alarm_runs) * settled.sum() * DT_S / 3600
    return sum(a[settled].sum() for a in alarm_runs) / hours


def found_and_delay(alarm_runs, k0):
    delays = []
    for a in alarm_runs:
        after = np.flatnonzero(a[k0:])
        if len(after):
            delays.append(after[0] * DT_S)
    med = np.median(delays) if delays else np.nan
    return len(delays) / len(alarm_runs), med


def main():
    t_s = np.arange(N_STEPS) * DT_S
    k0 = round(T_ATTACK_S / DT_S)
    settled = t_s >= SETTLE_S
    with Pool() as pool:
        train = batch(pool, TRAIN_SEEDS, TRAIN_ATTACKS)
        calib = batch(pool, CALIB_SEEDS, [("clean", 0.0)])[("clean", 0.0)]
        test = batch(pool, TEST_SEEDS, TEST_ATTACKS)

    X, y = [], []
    for (kind, _), nus in train.items():
        for nu in nus:
            f = window_features(nu, N_WIN)
            rows = np.arange(0, N_STEPS, TRAIN_EVERY)
            if kind != "clean":
                rows = rows[rows >= k0 + N_WIN]
            X.append(f[rows])
            y.append(np.full(len(rows), kind != "clean"))
    model = fit_logistic(np.vstack(X), np.concatenate(y))

    def scores(nus):
        return [model.logit(window_features(nu, N_WIN)) for nu in nus]

    budget = rate_per_hour([cusum_alarms(nu) for nu in calib], settled)
    calib_scores = scores(calib)
    for threshold in np.arange(0.0, 40.0, 0.05):
        onsets = [alarm_onsets(s, threshold) for s in calib_scores]
        if rate_per_hour(onsets, settled) <= budget:
            break

    names = ["along", "across", "speed", "heading"]
    w = "  ".join(f"{n} {v:+.2f}" for n, v in zip(names, model.w[:4]))
    print(f"weights on window means:   {w}")
    w = "  ".join(f"{n} {v:+.2f}" for n, v in zip(names, model.w[4:]))
    print(f"weights on mean squares:   {w}")
    print(f"intercept {model.b:+.2f}, threshold {threshold:.2f}")
    print(f"calibration budget {budget:.2f} alarms/h (CUSUM on clean seeds)")
    print()
    print(f"{'attack':<14}{'CUSUM':>23}{'learned':>25}")
    sub = f"{'FA/h':>7}{'found':>7}{'delay s':>9}"
    print(f"{'':<14}{sub}  {sub}")
    for (kind, size), nus in test.items():
        cols = []
        for alarms in (
            [cusum_alarms(nu) for nu in nus],
            [alarm_onsets(s, threshold) for s in scores(nus)],
        ):
            found, delay = found_and_delay(alarms, k0)
            if kind == "clean":
                cols.append(f"{rate_per_hour(alarms, settled):7.1f}{found:7.2f}{'':9}")
            else:
                cols.append(f"{'':7}{found:7.2f}{delay:9.1f}")
        unit = "m" if kind == "jump" else "m/s"
        label = "none" if kind == "clean" else f"{kind} {size:g} {unit}"
        print(f"{label:<14}{cols[0]}  {cols[1]}")


if __name__ == "__main__":
    main()
