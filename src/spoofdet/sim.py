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


def start_parked(traj, parked_s, accel_mps2=0.5):
    """`traj` with a standstill of `parked_s` and a pull-away put in front.

    The vehicle stands facing the way it will go, then speeds up at
    `accel_mps2` (assumed) in a straight line to the first velocity of
    `traj`, and reaches its first position as `traj` begins. The heading is
    taken from the velocity in this module, so the parked rows keep 1 nm/s
    along it instead of zero.
    """
    dt_s = traj.t_s[1] - traj.t_s[0]
    speed0_mps = np.linalg.norm(traj.vel_mps[0])
    ramp_mps = np.arange(1, np.ceil(speed0_mps / (accel_mps2 * dt_s))) * accel_mps2
    speed = np.r_[np.full(round(parked_s / dt_s), 1e-9), ramp_mps * dt_s]
    vel = speed[:, None] * traj.vel_mps[0] / speed0_mps
    pos = traj.pos_m[0] - np.cumsum(vel[::-1], axis=0)[::-1] * dt_s
    n = len(vel) + len(traj.t_s)
    return Trajectory(
        traj.t_s[0] + np.arange(n) * dt_s,
        np.vstack([pos, traj.pos_m]),
        np.vstack([vel, traj.vel_mps]),
    )


def add_stops(rng, traj, per_min, stop_s=10.0, accel_mps2=0.5):
    """`traj` driven with stops: the same path, covered more slowly.

    The drive between two stops lasts a random time (exponential, mean
    60 / `per_min` s). The vehicle then brakes to rest, stands for `stop_s`
    and pulls away to the speed `traj` has there. Speed changes at
    `accel_mps2`, exactly so where the speed in `traj` is constant. The
    rate, length and acceleration are assumptions. The result has as many
    samples as `traj` and ends earlier on its path. Standing rows keep
    1 nm/s along the heading, as in start_parked.
    """
    dt_s = traj.t_s[1] - traj.t_s[0]
    n = len(traj.t_s)
    speed_mps = np.linalg.norm(traj.vel_mps, axis=1)
    frac = np.ones(n)  # speed as a fraction of the one in `traj`
    row = np.zeros(n)  # where on the path, in rows of `traj`
    brake_in_s = rng.exponential(60.0 / per_min)
    stand_s = 0.0
    for k in range(1, n):
        df = accel_mps2 * dt_s / max(speed_mps[int(row[k - 1])], 1e-9)
        if brake_in_s > 0:
            frac[k] = min(1.0, frac[k - 1] + df)
            if frac[k] == 1.0:
                brake_in_s -= dt_s
                stand_s = stop_s
        else:
            frac[k] = max(0.0, frac[k - 1] - df)
            if frac[k] == 0.0:
                stand_s -= dt_s
                if stand_s <= 0:
                    brake_in_s = rng.exponential(60.0 / per_min)
        row[k] = row[k - 1] + 0.5 * (frac[k - 1] + frac[k])
    rows = np.arange(n)
    pos = np.column_stack([np.interp(row, rows, p) for p in traj.pos_m.T])
    vel = np.column_stack([np.interp(row, rows, v) for v in traj.vel_mps.T])
    speed = np.linalg.norm(vel, axis=1)
    vel *= np.maximum(frac, 1e-9 / speed)[:, None]
    return Trajectory(traj.t_s, pos, vel)


def jitter_times(rng, traj, jitter_s):
    """`traj` sampled up to `jitter_s` early or late, uniformly, per sample.

    The stamps are the true sample times, as opposed to even sampling with
    noisy stamps. Position and velocity are interpolated.
    """
    t_s = traj.t_s + rng.uniform(-jitter_s, jitter_s, size=len(traj.t_s))
    t_s = np.clip(t_s, traj.t_s[0], traj.t_s[-1])
    pos = np.column_stack([np.interp(t_s, traj.t_s, p) for p in traj.pos_m.T])
    vel = np.column_stack([np.interp(t_s, traj.t_s, v) for v in traj.vel_mps.T])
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


def missing_rows(rng, t_s, per_min, gap_s=1.0):
    """Rows a logger lost, (n,) bool.

    Gaps start at random (a Poisson process, `per_min` a minute on average)
    and take every row in the next `gap_s`, so 0.1 s at 10 Hz is one row.
    Gaps that overlap merge. The first row is always kept. The rate and
    length are assumptions.
    """
    lost = np.zeros(len(t_s), dtype=bool)
    n_gaps = rng.poisson(per_min * (t_s[-1] - t_s[0]) / 60.0)
    for t0 in rng.uniform(t_s[0], t_s[-1], size=n_gaps):
        lost |= (t_s >= t0) & (t_s < t0 + gap_s)
    lost[0] = False
    return lost


def gyro_yaw_rate(rng, traj, gyro_std_radps=5.5e-4, bias_radps=0.0):
    """Gyro yaw rate per sample, (n,) in rad/s, counterclockwise positive.

    The heading is the direction of the velocity (a wheeled vehicle with no
    sideslip). Sample k is the mean rate over the step from k - 1 to k, so
    heading[k] = heading[k - 1] + rate[k] * (t[k] - t[k - 1]); sample 0 is
    zero.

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
    rate = np.r_[0.0, np.diff(psi) / np.diff(traj.t_s)]
    return rate + bias_radps + rng.normal(0.0, gyro_std_radps, size=rate.shape)


def magnetometer(
    rng,
    traj,
    field_ut=25.0,
    noise_ut=0.6,
    offset_ut=(0.0, 0.0),
    declination_rad=0.0,
):
    """Horizontal magnetometer reading per sample, (n, 2) in uT, body frame.

    Columns are forward and left. The vehicle is level and the field points
    `declination_rad` clockwise (east) of the ENU north axis, so a vehicle
    heading psi from east reads field * [sin(psi + declination),
    cos(psi + declination)]. `field_ut` is the horizontal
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
    psi = np.arctan2(traj.vel_mps[:, 1], traj.vel_mps[:, 0]) + declination_rad
    m = field_ut * np.column_stack([np.sin(psi), np.cos(psi)])
    m += np.asarray(offset_ut, dtype=float)
    return m + rng.normal(0.0, noise_ut, size=m.shape)


def simulate_in_room(
    rng,
    n_steps,
    bounds_m,
    dt_s=0.1,
    speed_mps=1.5,
    speed_std_mps=0.3,
    speed_time_s=20.0,
    turn_std_radps=0.15,
    turn_time_s=3.0,
    margin_m=2.5,
    lookahead_s=3.0,
    slow_mps=0.8,
    max_accel_mps2=1.0,
    max_turn_radps=0.8,
):
    """A vehicle that wanders inside a rectangular area without leaving it.

    `bounds_m` is (e_min, n_min, e_max, n_max), as for lidar.box_walls.
    simulate_trajectory drifts off without limit, which is no use against
    a LiDAR map, so here the motion is steered. Speed and turn rate are
    each a first-order Gauss-Markov process (sd and correlation time as
    given, speed around `speed_mps`). When the point `lookahead_s` ahead
    falls within `margin_m` of a wall, the vehicle slows towards
    `slow_mps` and adds a turn towards the centre of the area,
    proportional to the heading error. Speed changes by at most
    `max_accel_mps2` and the turn rate is limited to `max_turn_radps`
    (0.8 rad/s is a 1 m turn radius at 0.8 m/s). Speed stays above
    0.2 m/s so the heading, taken from the velocity as elsewhere in this
    module, is always defined. All the figures are assumptions for a small
    indoor robot.

    The heading starts at random and the vehicle at the centre. Returns a
    Trajectory with the same step convention as simulate_trajectory.
    """
    e_min, n_min, e_max, n_max = bounds_m
    centre = np.array([(e_min + e_max) / 2, (n_min + n_max) / 2])
    a_v = np.exp(-dt_s / speed_time_s)
    a_r = np.exp(-dt_s / turn_time_s)
    w_v = rng.normal(0.0, speed_std_mps * np.sqrt(1 - a_v * a_v), size=n_steps)
    w_r = rng.normal(0.0, turn_std_radps * np.sqrt(1 - a_r * a_r), size=n_steps)
    pos = np.zeros((n_steps, 2))
    vel = np.zeros((n_steps, 2))
    pos[0] = centre
    psi = rng.uniform(-np.pi, np.pi)
    speed = speed_mps
    dv = 0.0  # speed deviation from speed_mps
    r = 0.0  # random part of the turn rate
    dv_max = max_accel_mps2 * dt_s
    for k in range(n_steps):
        if k > 0:
            dv = a_v * dv + w_v[k]
            r = a_r * r + w_r[k]
            ahead = pos[k - 1] + lookahead_s * speed * np.array(
                [np.cos(psi), np.sin(psi)]
            )
            near = (
                ahead[0] < e_min + margin_m
                or ahead[0] > e_max - margin_m
                or ahead[1] < n_min + margin_m
                or ahead[1] > n_max - margin_m
            )
            want = max(min(speed_mps + dv, slow_mps) if near else speed_mps + dv, 0.2)
            turn = r
            if near:
                d = centre - pos[k - 1]
                to_c = np.arctan2(d[1], d[0])
                turn += 2.0 * np.angle(np.exp(1j * (to_c - psi)))
            psi += np.clip(turn, -max_turn_radps, max_turn_radps) * dt_s
            pos[k] = pos[k - 1] + vel[k - 1] * dt_s
            speed = float(np.clip(want, speed - dv_max, speed + dv_max))
        vel[k] = speed * np.array([np.cos(psi), np.sin(psi)])
    return Trajectory(np.arange(n_steps) * dt_s, pos, vel)
