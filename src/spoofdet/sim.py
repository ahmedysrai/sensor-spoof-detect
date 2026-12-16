"""Planar vehicle trajectory and GNSS position fixes, ENU frame (east, north).

The motion model is a near-constant-velocity random walk: white acceleration
noise of `accel_std_mps2` per axis, held over each step. GNSS fixes are the
true position plus independent Gaussian noise of `gnss_std_m` per axis, with
an optional time-correlated part (see `gnss_fixes`). The acceleration noise
is an assumption.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Trajectory:
    t_s: np.ndarray  # (n,)
    pos_m: np.ndarray  # (n, 2) east, north
    vel_mps: np.ndarray  # (n, 2)


def simulate_trajectory(
    rng, n_steps, dt_s=0.1, accel_std_mps2=0.2, vel0_mps=(2.0, 0.5)
):
    t_s = np.arange(n_steps) * dt_s
    acc = rng.normal(0.0, accel_std_mps2, size=(n_steps, 2))
    acc[0] = 0.0
    vel = np.asarray(vel0_mps, dtype=float) + np.cumsum(acc * dt_s, axis=0)
    # position from the velocity at the start of each step plus the
    # acceleration term, the same discretisation the filter assumes
    pos = np.zeros((n_steps, 2))
    for k in range(1, n_steps):
        pos[k] = pos[k - 1] + vel[k - 1] * dt_s + 0.5 * acc[k] * dt_s**2
    return Trajectory(t_s, pos, vel)


def gnss_fixes(rng, traj, gnss_std_m=1.5, corr_std_m=0.0, corr_time_s=60.0):
    """Noisy GNSS position fixes, one per trajectory sample, (n, 2) in m.

    The error per axis is white noise of `gnss_std_m` plus, when
    `corr_std_m` > 0, a first-order Gauss-Markov term: stationary sd
    `corr_std_m` and correlation time `corr_time_s`, so its correlation
    between fixes dt apart is exp(-dt / corr_time_s). It starts from its
    stationary distribution. With `corr_std_m` = 0 no extra random numbers
    are drawn, so the fixes match the white-only model draw for draw.

    For scale: the u-blox NEO-M8 data sheet (UBX-15031086, R14, table 1)
    gives a horizontal accuracy of 2.5 m CEP for GPS and GLONASS without
    SBAS, measured as 50 % over 24 h static at -130 dBm with more than 6
    satellites. For a circular Gaussian error CEP = 1.1774 sd, so that is
    2.12 m per axis in total, sqrt(gnss_std_m**2 + corr_std_m**2). The
    sheet does not split the error into white and correlated parts or give
    a correlation time; both are assumptions here.
    """
    err = rng.normal(0.0, gnss_std_m, size=traj.pos_m.shape)
    if corr_std_m > 0:
        err += gnss_correlated_error(rng, traj.t_s, corr_std_m, corr_time_s)
    return traj.pos_m + err


def gnss_correlated_error(rng, t_s, corr_std_m, corr_time_s):
    """First-order Gauss-Markov error per axis, (n, 2) in m (see gnss_fixes).

    Starts from its stationary distribution, sd `corr_std_m`.
    """
    a = np.exp(-(t_s[1] - t_s[0]) / corr_time_s)
    w = rng.normal(0.0, corr_std_m, size=(len(t_s), 2))
    w[1:] *= np.sqrt(1.0 - a * a)
    err = np.empty_like(w)
    err[0] = w[0]
    for k in range(1, len(w)):
        err[k] = a * err[k - 1] + w[k]
    return err


def wheel_speed(rng, traj, speed_std_mps=0.05, scale_error=0.0):
    """Wheel odometry speed |v| per sample, (n,) in m/s.

    White Gaussian noise of `speed_std_mps` (assumed). `scale_error` is a
    constant fractional error from a wrong wheel radius: 0.02 reads 2 %
    fast. It draws no random numbers, so any value gives the same noise.
    Slip episodes come from `wheel_slip`.
    """
    speed = np.linalg.norm(traj.vel_mps, axis=1) * (1.0 + scale_error)
    return speed + rng.normal(0.0, speed_std_mps, size=speed.shape)


def wheel_slip(rng, traj, per_min, duration_s=2.0, slip=0.2):
    """Extra wheel speed from slip episodes, (n,) in m/s, to add to the reading.

    Episodes start at random (a Poisson process, `per_min` a minute on
    average) and last `duration_s`. During one the wheels read
    (1 + `slip`) times the true speed: a positive `slip` is wheel spin, a
    negative one a skid while braking. Episodes that overlap merge. The
    rate, length and size are assumptions, and the step on and off is
    sharper than a real tyre's.
    """
    t_s = traj.t_s
    on = np.zeros(len(t_s), dtype=bool)
    n_ep = rng.poisson(per_min * (t_s[-1] - t_s[0]) / 60.0)
    for t0 in rng.uniform(t_s[0], t_s[-1], size=n_ep):
        on |= (t_s >= t0) & (t_s < t0 + duration_s)
    return np.where(on, slip * np.linalg.norm(traj.vel_mps, axis=1), 0.0)


def gyro_yaw_rate(rng, traj, gyro_std_radps=5.5e-4, bias_radps=0.0):
    """Gyro yaw rate per sample, (n,) in rad/s, counterclockwise positive.

    The heading is the direction of the velocity (a wheeled vehicle with no
    sideslip). Sample k is the mean rate over the step from k - 1 to k, so
    heading[k] = heading[k - 1] + rate[k] * dt; sample 0 is zero.

    The noise is white, `gyro_std_radps` per sample. The default is the
    Bosch BMI088 gyro noise density, 0.014 deg/s/sqrt(Hz) typ. (datasheet
    BST-BMI088-DS000-19, rev. 1.9, table 5), averaged over a 0.1 s sample:
    0.014 * sqrt(1 / (2 * 0.1 s)) = 0.031 deg/s = 5.5e-4 rad/s. That reads
    the density as one-sided, which matches the same table's 0.1 deg/s rms
    in 47 Hz (0.014 * sqrt(47) = 0.096).

    `bias_radps` is a constant zero-rate offset added to every sample. The
    same table gives +-1 deg/s typ. (0.017 rad/s) at 25 C with offset
    cancellation off, and a change over temperature of +-0.015 deg/s per K.
    The offset is held constant over a run here; temperature drift is not
    modelled.
    """
    psi = np.unwrap(np.arctan2(traj.vel_mps[:, 1], traj.vel_mps[:, 0]))
    dt_s = traj.t_s[1] - traj.t_s[0]
    rate = np.r_[0.0, np.diff(psi) / dt_s]
    return rate + bias_radps + rng.normal(0.0, gyro_std_radps, size=rate.shape)


def magnetometer(rng, traj, field_ut=25.0, noise_ut=0.6, offset_ut=(0.0, 0.0)):
    """Horizontal magnetometer reading per sample, (n, 2) in uT, body frame.

    Columns are forward and left. The vehicle is level and the field points
    north in ENU (magnetic declination zero), so a vehicle heading psi from
    east reads field * [sin(psi), cos(psi)]. `field_ut` is the horizontal
    component of the Earth's field at the site, 25 uT assumed here; it is
    site dependent, read it from a field model such as the WMM.

    Noise is white per axis. The default is the Bosch BMM150 x/y output
    noise in the regular preset, 0.6 uT rms at its 10 Hz recommended ODR
    (datasheet BST-BMM150-DS001-05, rev. 1.4, April 2020, page 8).
    `offset_ut` is a constant body-frame offset, the hard-iron error left
    after calibration. The same page gives a zero-B offset of +-2 uT after
    Bosch's eCompass calibration. Soft iron (a scale and cross-axis error)
    is not modelled.
    """
    psi = np.arctan2(traj.vel_mps[:, 1], traj.vel_mps[:, 0])
    m = field_ut * np.column_stack([np.sin(psi), np.cos(psi)])
    m += np.asarray(offset_ut, dtype=float)
    return m + rng.normal(0.0, noise_ut, size=m.shape)
