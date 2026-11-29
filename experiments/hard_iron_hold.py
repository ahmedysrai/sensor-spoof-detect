"""Hold the hard-iron offset estimate once it has been learned.

Follows hard_iron_prior.py, which found that the prior makes no
difference: by 60 s the turns have taught the offset, and what lets a
slow sideways drag in is that the offset state is still free to move
after that. Here the offset estimate is held from a set time
(hard_iron_hold_s, a Schmidt-Kalman update that keeps its covariance).
The attack starts at 60 s as before, so a hold at 60 s meets it with a
settled offset and a hold at 120 s lets it pull the offset for a minute
first. The last two cases are the cost: no attack, and the real forward
offset steps from 2 to 3 uT at 300 s (a new magnet near the sensor, say).

Everything else as hard_iron_prior.py: 2 uT forward offset, 2 uT prior
per axis, 1 deg/s gyro offset with the assumed 1.1e-4 rad/s per sqrt(s)
walk, BMM150 regular preset noise (0.6 uT), 25 uT horizontal field
(assumed), 600 s at 10 Hz, 100 seeds, CUSUM drift 0.5, threshold 10.5
on all innovation columns. For rate 0 the table gives CUSUM false alarms
per hour, all columns and the heading column alone, and under "found"
the fraction of seeds with any alarm after 60 s: what an attack would
score by chance. Otherwise the fraction of seeds found and the median
delay. The last column is the
forward offset estimate minus the true offset at the end of the run.

    python experiments/hard_iron_hold.py
"""

import sys

import numpy as np

from spoofdet.attacks import drag_across_track
from spoofdet.cusum import cusum
from spoofdet.kf import mag_heading, run_gnss_odo_gyro_filter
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
MAG_STD_RAD = MAG_NOISE_UT / FIELD_UT
HARD_IRON_UT = 2.0
PRIOR_UT = 2.0
T_ATTACK_S = 60.0
T_STEP_S = 300.0
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SETTLE_S = 5.0
STEPS_PER_HOUR = 3600 / DT_S
CUSUM_DRIFT = 0.5
CUSUM_THRESHOLD = 10.5

# name, hold time (s) or None, forward offset step at T_STEP_S (uT), rates
CASES = [
    ("free", None, 0.0, [0.0, 0.02, 0.05, 0.1]),
    ("hold 60 s", 60.0, 0.0, [0.0, 0.02, 0.05, 0.1]),
    ("hold 120 s", 120.0, 0.0, [0.0, 0.02, 0.05, 0.1]),
    ("free, step 1 uT", None, 1.0, [0.0]),
    ("hold 60 s, step 1 uT", 60.0, 1.0, [0.0]),
]


def run(seed, rate_mps, hold_s, step_ut):
    rng = np.random.default_rng(seed)
    traj = simulate_trajectory(rng, N_STEPS, DT_S, ACC_STD_MPS2)
    speed = wheel_speed(rng, traj, SPEED_STD_MPS)
    z = gnss_fixes(rng, traj, GNSS_STD_M)
    z = drag_across_track(z, traj.t_s, T_ATTACK_S, rate_mps, traj.vel_mps)
    yaw = gyro_yaw_rate(rng, traj, GYRO_STD_RADPS, bias_radps=OFFSET_RADPS)
    mag = magnetometer(rng, traj, FIELD_UT, MAG_NOISE_UT, (HARD_IRON_UT, 0.0))
    late = traj.t_s >= T_STEP_S
    mag[late, 0] += step_ut
    xs, _, nu_track = run_gnss_odo_gyro_filter(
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
        mag_std_rad=MAG_STD_RAD,
        hard_iron_std_ut=PRIOR_UT,
        field_ut=FIELD_UT,
        hard_iron_hold_s=hold_s,
    )
    alarms, _ = cusum(nu_track, CUSUM_DRIFT, CUSUM_THRESHOLD)
    return alarms, xs[-1, -2] - HARD_IRON_UT - step_ut


def main():
    t_s = np.arange(N_STEPS) * DT_S
    k0 = round(T_ATTACK_S / DT_S)
    settled = t_s >= SETTLE_S
    hours = N_SEEDS * settled.sum() / STEPS_PER_HOUR
    print(
        f"{'case':<22}{'rate m/s':>9}{'FA/h':>8}{'hdg FA/h':>9}{'found':>7}"
        f"{'delay s':>9}{'fwd err uT':>16}"
    )
    for name, hold_s, step_ut, rates in CASES:
        for rate in rates:
            n_alarm, n_hdg, delays, errs = 0, 0, [], []
            for seed in range(N_SEEDS):
                alarms, err = run(seed, rate, hold_s, step_ut)
                errs.append(err)
                alarm = alarms.any(axis=1)
                if rate == 0.0:
                    n_alarm += alarm[settled].sum()
                    n_hdg += alarms[settled, 3].sum()
                after = np.flatnonzero(alarm[k0:])
                if len(after):
                    delays.append(after[0] * DT_S)
            e = f"{np.mean(errs):+8.2f} +- {np.std(errs):.2f}"
            found = len(delays) / N_SEEDS
            if rate == 0.0:
                fa = f"{n_alarm / hours:8.1f}{n_hdg / hours:9.1f}"
                print(f"{name:<22}{'none':>9}{fa}{found:7.2f}{'':9}{e}")
            else:
                d = f"{np.median(delays):9.1f}" if delays else f"{'-':>9}"
                print(f"{name:<22}{rate:9.2f}{'':17}{found:7.2f}{d}{e}")


if __name__ == "__main__":
    main()
