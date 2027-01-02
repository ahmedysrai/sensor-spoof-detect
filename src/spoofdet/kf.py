"""Kalman filters with GNSS position updates, ENU frame.

The constant-velocity filters use x = [east_m, north_m, ve_mps, vn_mps].
The gyro filter uses a unicycle state x = [east_m, north_m, psi_rad,
speed_mps], with heading psi counterclockwise from east, optionally
followed by the gyro zero-rate offset b_radps, the magnetometer
hard-iron offset [fwd_ut, left_ut], the slow GNSS error [e_m, n_m] and
the wheel speed scale error k, each set present only when asked for.
The usual tracking notation: F, Q for the model, H, R for the
measurement, nu = z - h(x_pred) and S = H P_pred H^T + R for the
innovation.
"""

import numpy as np

from spoofdet.nis import nis

# start heading sd over which run_gnss_odo_gyro_filter refuses to start
MAX_START_HEADING_STD_RAD = 0.2


def cv_model(dt_s, accel_std_mps2):
    """F and Q for white acceleration held constant over each step."""
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt_s
    G = np.array([[0.5 * dt_s**2, 0.0], [0.0, 0.5 * dt_s**2], [dt_s, 0.0], [0.0, dt_s]])
    Q = accel_std_mps2**2 * G @ G.T
    return F, Q


def _update(x, P, nu, H, R, held=None):
    """Kalman update for innovation nu; returns x, P and the NIS of nu.

    `held` (index or slice) names states that the update must not move:
    their gain rows are zeroed, which is the Schmidt-Kalman (consider)
    update. Their uncertainty stays in P and so in S.
    """
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T  # P H^T S^-1, S symmetric
    if held is not None:
        K[held] = 0.0
    x = x + K @ nu
    # Joseph form keeps P symmetric and positive definite, and is the right
    # covariance for any gain, including one with held rows
    A = np.eye(len(x)) - K @ H
    P = A @ P @ A.T + K @ R @ K.T
    return x, P, nis(nu, S)


def run_gnss_filter(fixes_m, dt_s, accel_std_mps2, gnss_std_m):
    """Filter the fixes and return the state track and NIS per step.

    The first fix initialises the position with zero velocity and a loose
    velocity variance, so the first NIS value is NaN (no prediction yet).
    """
    F, Q = cv_model(dt_s, accel_std_mps2)
    H = np.hstack([np.eye(2), np.zeros((2, 2))])
    R = gnss_std_m**2 * np.eye(2)

    n = len(fixes_m)
    x = np.r_[fixes_m[0], 0.0, 0.0]
    P = np.diag([gnss_std_m**2, gnss_std_m**2, 25.0, 25.0])
    xs = np.zeros((n, 4))
    nis_vals = np.full(n, np.nan)
    xs[0] = x
    for k in range(1, n):
        x = F @ x
        P = F @ P @ F.T + Q
        x, P, nis_vals[k] = _update(x, P, fixes_m[k] - H @ x, H, R)
        xs[k] = x
    return xs, nis_vals


def run_gnss_odo_filter(
    fixes_m,
    speed_mps,
    dt_s,
    accel_std_mps2,
    gnss_std_m,
    speed_std_mps,
    max_heading_std_rad=0.2,
):
    """GNSS filter with a wheel odometry speed measurement at every step.

    Wheel odometry gives the speed |v| but not its direction, so the
    measurement is z = [east_m, north_m, speed_mps] with h(x) = [e, n, |v|].
    The speed row is nonlinear and is linearised at the prediction (an EKF
    update), with d|v|/dv = v / |v|. That linearisation is only good when
    the direction of v is already known: the speed row is used once the
    velocity standard deviation (largest axis of P_vv) is under
    `max_heading_std_rad` times the predicted speed, which is the small-angle
    heading uncertainty. Before that (start-up, or a vehicle close to
    standing still) the step updates on GNSS alone and its NIS is NaN.
    Otherwise the NIS is the joint 3-dof value.
    """
    F, Q = cv_model(dt_s, accel_std_mps2)
    H_gnss = np.hstack([np.eye(2), np.zeros((2, 2))])
    R_gnss = gnss_std_m**2 * np.eye(2)
    R = np.diag([gnss_std_m**2, gnss_std_m**2, speed_std_mps**2])

    n = len(fixes_m)
    x = np.r_[fixes_m[0], 0.0, 0.0]
    P = np.diag([gnss_std_m**2, gnss_std_m**2, 25.0, 25.0])
    xs = np.zeros((n, 4))
    nis_vals = np.full(n, np.nan)
    xs[0] = x
    for k in range(1, n):
        x = F @ x
        P = F @ P @ F.T + Q
        speed_pred = np.hypot(x[2], x[3])
        vel_std_mps = np.sqrt(np.linalg.eigvalsh(P[2:, 2:])[-1])
        if vel_std_mps > max_heading_std_rad * speed_pred:
            x, P, _ = _update(x, P, fixes_m[k] - H_gnss @ x, H_gnss, R_gnss)
        else:
            H = np.vstack([H_gnss, np.r_[0.0, 0.0, x[2:] / speed_pred]])
            nu = np.r_[fixes_m[k] - x[:2], speed_mps[k] - speed_pred]
            x, P, nis_vals[k] = _update(x, P, nu, H, R)
        xs[k] = x
    return xs, nis_vals


def unicycle_predict(
    x,
    P,
    yaw_rate_radps,
    dt_s,
    accel_std_mps2,
    gyro_std_radps,
    bias_rw_radps=0.0,
    has_bias=None,
):
    """Propagate the unicycle state over one step with the gyro as input.

    The heading turns by the measured yaw rate, so gyro noise is process
    noise on psi; white along-track acceleration is process noise on the
    speed. The vehicle moves along its heading (no sideslip), which is what
    lets the gyro hold the direction of travel against the GNSS fixes.

    With a fifth state, the gyro zero-rate offset b_radps, the heading turns
    by (rate - b) instead, and b is a random walk of `bias_rw_radps` per
    sqrt(s). `has_bias` says whether x[4] is that offset; left as None it
    is taken to be when x has five entries. Entries after the first four
    (or five) are held constant with no process noise.
    """
    e, n, psi, s = x[:4]
    c, sn = np.cos(psi), np.sin(psi)
    m = len(x)
    if has_bias is None:
        has_bias = m == 5
    rate = yaw_rate_radps - (x[4] if has_bias else 0.0)
    x = x.copy()
    x[:4] = [e + s * dt_s * c, n + s * dt_s * sn, psi + rate * dt_s, s]
    F = np.eye(m)
    F[0, 2], F[0, 3] = -s * dt_s * sn, dt_s * c
    F[1, 2], F[1, 3] = s * dt_s * c, dt_s * sn
    # noise inputs [along-track accel, gyro noise]
    G = np.zeros((m, 2))
    G[:4] = [
        [0.5 * dt_s**2 * c, 0.0],
        [0.5 * dt_s**2 * sn, 0.0],
        [0.0, dt_s],
        [dt_s, 0.0],
    ]
    Q = G @ np.diag([accel_std_mps2**2, gyro_std_radps**2]) @ G.T
    if has_bias:
        F[2, 4] = -dt_s
        Q[4, 4] = bias_rw_radps**2 * dt_s
    return x, F @ P @ F.T + Q


def mag_heading(mag_ut, declination_rad=0.0):
    """Heading psi in rad from horizontal magnetometer readings, (n, 2) in uT.

    Columns forward and left, as from spoofdet.sim.magnetometer: the field
    points to magnetic north, `declination_rad` clockwise of the ENU north
    axis, so a vehicle heading psi from east reads it at [sin(psi + decl),
    cos(psi + decl)]. Tilt is taken as zero. Taking the declination off here
    also suits mag_heading_model: it turns the hard-iron offset by the same
    constant angle, and the filter's prior on that is the same in both axes.
    """
    return np.arctan2(mag_ut[:, 0], mag_ut[:, 1]) - declination_rad


def mag_heading_model(psi_rad, offset_ut, field_ut):
    """Heading that mag_heading reads with a hard-iron offset, and its slopes.

    The reading is field * [sin(psi), cos(psi)] + [fwd_ut, left_ut], so the
    heading it gives is atan2(field sin(psi) + fwd, field cos(psi) + left).
    Returns that heading and its derivatives by psi, fwd and left. With zero
    offset the heading is psi and the slopes are 1, cos(psi) / field and
    -sin(psi) / field: a forward offset shows most heading east or west.
    """
    u = field_ut * np.sin(psi_rad) + offset_ut[0]
    w = field_ut * np.cos(psi_rad) + offset_ut[1]
    r2 = u * u + w * w
    d_psi = field_ut * (w * np.cos(psi_rad) + u * np.sin(psi_rad)) / r2
    return float(np.arctan2(u, w)), np.array([d_psi, w / r2, -u / r2])


def fit_start_heading(fixes_m, speed_mps, yaw_rate_radps, dt_s, gnss_std_m):
    """Position and heading at the last of `fixes_m`, from dead reckoning.

    Wheel speed and gyro give the path over the window up to a rotation by
    the unknown final heading psi. With c = cos(psi), s = sin(psi) each fix
    is linear in (east, north, c, s), so one least-squares solve gives them,
    and turns inside the window cost nothing, which a straight-line fit to
    the fixes would not allow. Returns pos_m (2,), psi_rad, its variance
    and |(c, s)|, which should be close to 1 if the wheel speed scale is
    right. `dt_s` is as in run_gnss_odo_gyro_filter.

    Rows of `fixes_m` that are NaN (no fix on that sample, for a receiver
    slower than the wheel and gyro rate) are left out of the solve; the
    dead reckoning still uses every sample. Raises ValueError with fewer
    than two fixes, or no motion between them, which leave the four unknowns
    underdetermined.
    """
    n = len(fixes_m)
    dt_s = np.broadcast_to(dt_s, n)
    have = np.isfinite(fixes_m).all(axis=1)
    if have.sum() < 2:
        raise ValueError(
            f"{have.sum()} GNSS fix(es) in the {n}-sample start window, need 2"
        )
    # heading of each step relative to the final heading, and the
    # dead-reckoned position of each fix relative to the final fix
    rel_psi = -np.r_[np.cumsum((yaw_rate_radps[1:] * dt_s[1:])[::-1])[::-1], 0.0]
    step = (
        speed_mps[:-1, None]
        * dt_s[1:, None]
        * np.column_stack([np.cos(rel_psi[:-1]), np.sin(rel_psi[:-1])])
    )
    d = -np.r_[np.cumsum(step[::-1], axis=0)[::-1], np.zeros((1, 2))]
    if not np.ptp(d[have], axis=0).any():
        raise ValueError(
            f"wheel speed is zero through the {n}-sample start window; the "
            "vehicle has to move there to fit a heading"
        )
    A = np.zeros((2 * n, 4))
    A[0::2] = np.column_stack([np.ones(n), np.zeros(n), d[:, 0], -d[:, 1]])
    A[1::2] = np.column_stack([np.zeros(n), np.ones(n), d[:, 1], d[:, 0]])
    rows = np.repeat(have, 2)
    A = A[rows]
    coef, *_ = np.linalg.lstsq(A, fixes_m.reshape(-1)[rows], rcond=None)
    cov = gnss_std_m**2 * np.linalg.inv(A.T @ A)
    c, sn = coef[2:]
    scale = np.hypot(c, sn)
    # heading variance: (c, s) covariance projected across (c, s)
    u = np.array([-sn, c]) / scale
    psi_var = u @ cov[2:, 2:] @ u / scale**2
    return coef[:2], float(np.arctan2(sn, c)), float(psi_var), float(scale)


def run_gnss_odo_gyro_filter(
    fixes_m,
    speed_mps,
    yaw_rate_radps,
    dt_s,
    accel_std_mps2,
    gnss_std_m,
    speed_std_mps,
    gyro_std_radps,
    n_init=50,
    max_heading_std_rad=MAX_START_HEADING_STD_RAD,
    bias_std_radps=None,
    bias_rw_radps=0.0,
    mag_psi_rad=None,
    mag_std_rad=None,
    hard_iron_std_ut=None,
    field_ut=None,
    hard_iron_hold_s=None,
    gnss_corr_std_m=None,
    gnss_corr_time_s=None,
    wheel_scale_std=None,
):
    """GNSS, wheel speed and gyro yaw rate in a unicycle EKF.

    z = [east_m, north_m, speed_mps] is linear in this state, so only the
    prediction is linearised. The heading has to come from somewhere at the
    start: fit_start_heading over the first `n_init` samples gives position
    and heading at sample n_init - 1, where the filter starts. NIS is NaN up
    to there and 3-dof after it. Once started, the heading is carried by the
    gyro, so unlike run_gnss_odo_filter this needs no heading check. Raises
    ValueError if the start heading sd is over `max_heading_std_rad`, which
    happens when the vehicle barely moves in the start window.

    `dt_s` is one step for the whole run, or an array (n,) with the time from
    sample k - 1 to sample k at k; its first entry is not used. The two
    process noise sds, `accel_std_mps2` and `gyro_std_radps`, take one value
    or an array the same way.

    Returns the state track, the NIS per step and the innovations in the
    track frame, (n, 3): position along and across the predicted heading
    (across positive to the left) and speed, each divided by its standard
    deviation from S, so they are N(0, 1) when the filter matches the data.
    They are for the CUSUM in spoofdet.cusum, which needs a signed value per
    direction. The correlation between the three is ignored there.

    With `bias_std_radps` set, the state gets a fifth entry, the gyro
    zero-rate offset b_radps, with a zero-mean prior of that sd and a random
    walk of `bias_rw_radps` per sqrt(s) (see unicycle_predict). The start
    fit dead-reckons with the raw rates, so an offset b turns the fitted path
    and puts the start heading off by about b * T / 2 for a window of T
    seconds; the start covariance carries that term and its correlation
    with b.

    With `mag_psi_rad` (n,) set, a magnetometer heading (see mag_heading) is
    a fourth measurement row with sd `mag_std_rad`, its innovation wrapped
    to +-pi. NIS is then 4-dof and the track-frame innovations get a fourth
    column, the heading innovation over its sd. Unlike the gyro this says
    where the heading is, not how it changes, so the GNSS fixes cannot turn
    it onto a spoofed track without a heading innovation to match.

    With `hard_iron_std_ut` set as well, the state ends with the
    magnetometer hard-iron offset [fwd_ut, left_ut], a constant with a
    zero-mean prior of that sd per axis, and the heading row is
    mag_heading_model with the horizontal field `field_ut`. The offset is
    only told apart from a heading error by turning: on a straight run a
    forward offset and a turned heading read the same.

    With `hard_iron_hold_s` set too, the offset estimate stops moving at
    that time (seconds from the first sample) and is held for the rest of
    the run. Its covariance, and its correlation with the other states,
    stays in P and keeps propagating (a Schmidt-Kalman or consider
    update), so S still allows for the error of the held offset. A free
    offset state can be pulled by a slow sideways drag (NOTES.md,
    2026-11-26); a held one cannot, but it also cannot follow an offset
    that really changes later.

    With `gnss_corr_std_m` set, the state ends with the slow part of the
    GNSS error per axis, a first-order Gauss-Markov process with stationary
    sd `gnss_corr_std_m` and correlation time `gnss_corr_time_s` (the model
    of spoofdet.sim.gnss_correlated_error). A fix then reads position plus
    that error plus white noise of `gnss_std_m`, so `gnss_std_m` is only
    the white part. The start fit cannot tell the error from the position,
    so the start covariance has them anticorrelated: their sum is known to
    the white sd, each alone only to the total. The start heading variance
    takes the total sd as if it were white, since a wander inside the
    window turns the fitted path.

    With `wheel_scale_std` set, the state ends with the wheel speed scale
    error k, a constant with a zero-mean prior of that sd: the wheels read
    (1 + k) times the true speed, as from a wrong wheel radius (the model
    of spoofdet.sim.wheel_speed). The speed row becomes h = (1 + k) s.
    The start speed is the measured one, which is off by about s k, so
    the start covariance has the speed and k anticorrelated. Only GNSS
    tells k apart from the speed, so a drag along the track can be taken
    up into k.

    A NaN in `fixes_m` (either axis), `speed_mps` or `mag_psi_rad` means no
    such measurement on that step: the update uses only the rows that are
    there, the NIS then has that many degrees of freedom, and the missing
    columns of the track-frame innovations are NaN (which the CUSUM skips).
    A step with nothing to update on is a prediction only, with NaN NIS.
    The gyro drives the prediction, so it is needed on every step.
    """
    n = len(fixes_m)
    k0 = n_init - 1
    dt_s = np.broadcast_to(dt_s, n)
    accel_std_mps2 = np.broadcast_to(accel_std_mps2, n)
    gyro_std_radps = np.broadcast_to(gyro_std_radps, n)
    t_s = np.cumsum(dt_s) - dt_s[0]
    gm = gnss_corr_std_m is not None
    if gm and gnss_corr_time_s is None:
        raise ValueError("gnss_corr_std_m needs gnss_corr_time_s")
    fit_std_m = np.hypot(gnss_std_m, gnss_corr_std_m) if gm else gnss_std_m
    pos0, psi0, psi_var, _ = fit_start_heading(
        fixes_m[:n_init],
        speed_mps[:n_init],
        yaw_rate_radps[:n_init],
        dt_s[:n_init],
        fit_std_m,
    )
    if psi_var > max_heading_std_rad**2:
        raise ValueError(
            f"start heading sd is {np.sqrt(psi_var):.2f} rad after {n_init} "
            "samples; the vehicle has not moved far enough to fit a heading"
        )
    x = np.array([pos0[0], pos0[1], psi0, speed_mps[k0]])
    # position variance: about the fix noise averaged over the window. The
    # exact value matters little, the first GNSS updates settle it.
    P = np.diag([gnss_std_m**2, gnss_std_m**2, psi_var, speed_std_mps**2])
    if bias_std_radps is not None:
        half_window_s = 0.5 * t_s[k0]
        x = np.r_[x, 0.0]
        P = np.pad(P, (0, 1))
        P[4, 4] = bias_std_radps**2
        P[2, 2] += (bias_std_radps * half_window_s) ** 2
        # heading error +b * T / 2 against offset error -b
        P[2, 4] = P[4, 2] = -(bias_std_radps**2) * half_window_s
    hard_iron = hard_iron_std_ut is not None
    if hard_iron:
        if mag_psi_rad is None or field_ut is None:
            raise ValueError("a hard-iron offset needs mag_psi_rad and field_ut")
        x = np.r_[x, 0.0, 0.0]
        P = np.pad(P, (0, 2))
        P[-2, -2] = P[-1, -1] = hard_iron_std_ut**2
    i_hi = len(x) - 2
    if gm:
        i_gm = len(x)
        x = np.r_[x, 0.0, 0.0]
        P = np.pad(P, (0, 2))
        c2 = gnss_corr_std_m**2
        for i in range(2):
            P[i, i] += c2
            P[i_gm + i, i_gm + i] = c2
            P[i, i_gm + i] = P[i_gm + i, i] = -c2
    ws = wheel_scale_std is not None
    if ws:
        i_ws = len(x)
        x = np.r_[x, 0.0]
        P = np.pad(P, (0, 1))
        P[i_ws, i_ws] = wheel_scale_std**2
        # speed error +s k against scale error -k
        P[3, 3] += (x[3] * wheel_scale_std) ** 2
        P[3, i_ws] = P[i_ws, 3] = -x[3] * wheel_scale_std**2
    if hard_iron_hold_s is not None and not hard_iron:
        raise ValueError("hard_iron_hold_s needs the hard-iron offset states")
    hold_s = np.inf if hard_iron_hold_s is None else hard_iron_hold_s

    m = len(x)
    r = [gnss_std_m**2, gnss_std_m**2, speed_std_mps**2]
    if mag_psi_rad is not None:
        r.append(mag_std_rad**2)
    H = np.zeros((len(r), m))
    H[0, 0] = H[1, 1] = H[2, 3] = 1.0
    if gm:
        H[0, i_gm] = H[1, i_gm + 1] = 1.0
    if mag_psi_rad is not None:
        H[3, 2] = 1.0
    R = np.diag(r)

    xs = np.full((n, m), np.nan)
    nis_vals = np.full(n, np.nan)
    nu_track = np.full((n, len(r)), np.nan)
    xs[k0] = x
    for k in range(k0 + 1, n):
        x, P = unicycle_predict(
            x,
            P,
            yaw_rate_radps[k],
            dt_s[k],
            accel_std_mps2[k],
            gyro_std_radps[k],
            bias_rw_radps,
            has_bias=bias_std_radps is not None,
        )
        if gm:
            # unicycle_predict leaves these with F = 1 and no noise
            a_gm = np.exp(-dt_s[k] / gnss_corr_time_s)
            q_gm = c2 * (1.0 - a_gm**2)
            g = slice(i_gm, i_gm + 2)
            x[g] *= a_gm
            P[g, :] *= a_gm
            P[:, g] *= a_gm
            P[g, g] += q_gm * np.eye(2)
        z = np.r_[fixes_m[k], speed_mps[k]]
        if mag_psi_rad is not None:
            z = np.r_[z, mag_psi_rad[k]]
        have = np.isfinite(z)
        have[:2] = have[:2].all()
        if ws:
            H[2, 3], H[2, i_ws] = 1.0 + x[i_ws], x[3]
        nu = z - H @ x
        if ws:
            # the row is (1 + k) s, not linear in the state like the others
            nu[2] = speed_mps[k] - (1.0 + x[i_ws]) * x[3]
        if hard_iron:
            hi = [i_hi, i_hi + 1]
            h_psi, H[3, [2, *hi]] = mag_heading_model(x[2], x[hi], field_ut)
            nu[3] = mag_psi_rad[k] - h_psi
        if mag_psi_rad is not None:
            nu[3] = np.angle(np.exp(1j * nu[3]))
        nu[~have] = 0.0
        c, sn = np.cos(x[2]), np.sin(x[2])
        T = np.eye(len(r))
        T[:2, :2] = [[c, sn], [-sn, c]]
        S_track = T @ (H @ P @ H.T + R) @ T.T
        nu_track[k] = np.where(have, T @ nu / np.sqrt(np.diag(S_track)), np.nan)
        if have.any():
            # half a step early, so rounding in t_s does not move it by a sample
            held = slice(i_hi, i_hi + 2) if t_s[k] >= hold_s - 0.5 * dt_s[k] else None
            x, P, nis_vals[k] = _update(
                x, P, nu[have], H[have], R[np.ix_(have, have)], held
            )
        xs[k] = x
    return xs, nis_vals, nu_track
