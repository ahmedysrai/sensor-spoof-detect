"""2D LiDAR range scans against a map of straight walls, ENU frame.

A wall is a segment (x1, y1, x2, y2) in m. A scan has `n_beams` beams
spread evenly over a full turn; beam i points 2 pi i / n_beams
counterclockwise from the vehicle's forward direction, so beam 0 looks
straight ahead. Each beam returns the distance to the nearest wall it
hits, or NaN when nothing is within range.

Sensor figures are from the Slamtec RPLIDAR A1M8 data sheet (LD108, rev.
3.0, 2020-10-15, figure 2-1): range 0.15 to 12 m on white objects,
angular resolution 1 degree or better at the 5.5 Hz scan rate with 360
samples a turn, distance resolution under 1 % of the distance. The sheet
gives no noise or accuracy figure, so the default noise of 1 % of the
range is that resolution figure read as a standard deviation, an
assumption. The vehicle is taken as still during a scan (at 2 m/s it
moves 0.36 m in one 5.5 Hz turn), and walls are perfect reflectors.
"""

import numpy as np

from spoofdet.cusum import cusum


def beam_angles(n_beams):
    """Beam directions in rad, counterclockwise from forward, (n_beams,)."""
    return 2.0 * np.pi * np.arange(n_beams) / n_beams


def box_walls(e_min, n_min, e_max, n_max):
    """The four walls of an axis-aligned rectangular room, (4, 4) in m."""
    return np.array(
        [
            [e_min, n_min, e_max, n_min],
            [e_max, n_min, e_max, n_max],
            [e_max, n_max, e_min, n_max],
            [e_min, n_max, e_min, n_min],
        ],
        dtype=float,
    )


def scan_ranges(
    pos_m, heading_rad, walls_m, n_beams=360, max_range_m=12.0, min_range_m=0.15
):
    """Noise-free ranges from `pos_m` (east, north), (n_beams,) in m.

    `heading_rad` is the forward direction, counterclockwise from east.
    Beams that hit nothing between `min_range_m` and `max_range_m` read NaN.
    """
    walls = np.asarray(walls_m, dtype=float).reshape(-1, 4)
    ang = heading_rad + beam_angles(n_beams)
    d = np.column_stack([np.cos(ang), np.sin(ang)])  # (b, 2)
    a = walls[:, :2] - np.asarray(pos_m, dtype=float)  # (w, 2)
    s = walls[:, 2:] - walls[:, :2]  # (w, 2)
    # solve t d = a + u s for t (along the beam) and u (along the wall)
    den = d[:, None, 0] * s[None, :, 1] - d[:, None, 1] * s[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a[None, :, 0] * s[None, :, 1] - a[None, :, 1] * s[None, :, 0]) / den
        u = (a[None, :, 0] * d[:, None, 1] - a[None, :, 1] * d[:, None, 0]) / den
    hit = (den != 0) & (u >= 0) & (u <= 1) & (t >= min_range_m) & (t <= max_range_m)
    r = np.where(hit, t, np.inf).min(axis=1)
    return np.where(np.isfinite(r), r, np.nan)


def lidar_scans(
    rng,
    traj,
    walls_m,
    every=2,
    n_beams=360,
    noise_frac=0.01,
    max_range_m=12.0,
    min_range_m=0.15,
):
    """Noisy scans at every `every`-th trajectory sample.

    Returns the sample indices, (m,), and the ranges, (m, n_beams) in m,
    NaN where a beam has no return. With the simulator's 0.1 s step the
    default `every` = 2 gives 5 scans a second, close to the A1M8's 5.5 Hz.
    The heading is the direction of the velocity, as in `gyro_yaw_rate`.
    Noise is Gaussian with sd `noise_frac` times the true range; a reading
    that the noise takes outside the sensor's range is kept.
    """
    idx = np.arange(0, len(traj.t_s), every)
    psi = np.arctan2(traj.vel_mps[idx, 1], traj.vel_mps[idx, 0])
    r = np.array(
        [
            scan_ranges(traj.pos_m[k], h, walls_m, n_beams, max_range_m, min_range_m)
            for k, h in zip(idx, psi)
        ]
    ).reshape(len(idx), n_beams)
    noise = rng.normal(0.0, 1.0, size=r.shape)
    return idx, r + noise_frac * r * noise


def scan_residuals(
    ranges_m,
    pos_m,
    heading_rad,
    walls_m,
    noise_frac=0.01,
    max_range_m=12.0,
    min_range_m=0.15,
):
    """Measured minus expected range per beam, over the expected noise sd.

    The expected scan is the one the map gives from the pose (`pos_m`,
    `heading_rad`), usually the filter's estimate, so the residuals carry
    the pose error as well as the sensor noise; nothing here allows for
    the first. `ranges_m` is one scan, (n_beams,). Returns (n_beams,),
    NaN where the measured or the expected beam has no return.
    """
    r = np.asarray(ranges_m, dtype=float)
    expected = scan_ranges(
        pos_m, heading_rad, walls_m, len(r), max_range_m, min_range_m
    )
    return (r - expected) / (noise_frac * expected)


def fit_scan(
    ranges_m,
    pos_m,
    heading_rad,
    walls_m,
    noise_frac=0.01,
    max_range_m=12.0,
    min_range_m=0.15,
    n_iter=3,
    drop_below_z=None,
):
    """Fit a pose correction and a common range shift to one scan.

    Model: measured range = map range from (pos + dpos, heading + dpsi)
    + shift + noise with sd `noise_frac` times the map range. Solved by
    weighted Gauss-Newton from the given pose, `n_iter` steps, with the
    range derivatives taken by central differences on `scan_ranges` (a
    beam that changes wall between the two sides of a corner gets a
    wrong derivative; with steps of 1e-4 m and 1e-5 rad that is rare).
    In a closed room no pose change lengthens every beam, so the shift
    and the pose are separable. Facing a single wall they are only
    weakly so (moving towards it shortens beam i by 1 / cos of its angle
    to the wall normal, close to a constant near the normal), and the fit
    returns a larger `shift_sd_m`.

    With `drop_below_z` set (e.g. -10), beams whose residual is below it,
    i.e. much shorter than the map, are left out: first those short from
    the given pose, then, after the fit, the set is made again from the
    fitted pose and the fit runs `n_iter` more steps if it changed.
    Something in front of the sensor that the map lacks (a fake object,
    or a real box) then stops pulling the shift negative and the pose
    towards it, and real beams that read short only because the start
    pose was off come back. Dropping only after a first full pass does
    not work for a large object near the sensor: it pulls the pose so
    far that real beams read short too. Only short beams are dropped: an
    object in the way can only shorten a beam, and dropping long beams
    too would hide part of a range shift instead of reporting it. Beams
    are not dropped if fewer than 10 would remain.

    Beams with no measured or no map return do not enter the fit. A beam
    that has a return where the map has none within range still gets a
    residual, against `max_range_m`: the wall it should have hit is at
    least that far, so the residual is an upper bound, and an object in
    front of open space counts as short like any other. Without that its
    beams join the fit as soon as the pose moves a far wall into range,
    and pull it.

    Returns
    (dpos_m (2,), dpsi_rad, shift_m, shift_sd_m, z), where `z` is the
    residual per beam after the fit over the noise sd, (n_beams,), NaN for
    beams with no measured return (dropped short beams keep theirs, so
    they can still be counted), and `shift_sd_m` comes from the fit's
    covariance.
    """
    r = np.asarray(ranges_m, dtype=float)
    p = np.array(pos_m, dtype=float)
    psi = float(heading_rad)
    n = len(r)

    def ranges(q, h):
        return scan_ranges(q, h, walls_m, n, max_range_m, min_range_m)

    def residuals(theta):
        expected = ranges(p + theta[:2], psi + theta[2])
        on_map = np.isfinite(expected)
        expected = np.where(on_map, expected, max_range_m)
        return (r - expected - theta[3]) / (noise_frac * expected), on_map

    theta = np.zeros(4)  # de, dn, dpsi, shift
    use = np.isfinite(r)
    if drop_below_z is not None:
        use = _drop_short(use, *residuals(theta), drop_below_z)
    theta, A = _gauss_newton(r, use, theta, p, psi, ranges, noise_frac, n_iter)
    z, on_map = residuals(theta)
    if drop_below_z is not None:
        keep = _drop_short(np.isfinite(r), z, on_map, drop_below_z)
        if not np.array_equal(keep, use):
            theta, A = _gauss_newton(r, keep, theta, p, psi, ranges, noise_frac, n_iter)
            z, _ = residuals(theta)
    cov = np.linalg.pinv(A.T @ A)
    return theta[:2], theta[2], theta[3], float(np.sqrt(cov[3, 3])), z


def _drop_short(use, z, on_map, below):
    """`use` without the beams whose `z` is under `below`.

    Unchanged if fewer than 10 beams with a map return would remain.
    """
    keep = use & ~(z < below)
    return keep if np.sum(keep & on_map) >= 10 else use


def _gauss_newton(r, use, theta, p, psi, ranges, noise_frac, n_iter):
    """`n_iter` weighted Gauss-Newton steps for fit_scan on beams `use`.

    Returns the updated (de, dn, dpsi, shift) and the last weighted
    Jacobian, for the covariance.
    """
    theta = theta.copy()
    n = len(r)
    for _ in range(n_iter):
        q, h = p + theta[:2], psi + theta[2]
        expected = ranges(q, h)
        cols = []
        for k, step in ((0, 1e-4), (1, 1e-4), (2, 1e-5)):
            dq = np.zeros(2)
            if k < 2:
                dq[k] = step
                plus, minus = ranges(q + dq, h), ranges(q - dq, h)
            else:
                plus, minus = ranges(q, h + step), ranges(q, h - step)
            cols.append((plus - minus) / (2.0 * step))
        J = np.column_stack(cols + [np.ones(n)])
        ok = use & np.isfinite(expected) & np.isfinite(J).all(axis=1)
        w = 1.0 / (noise_frac * expected[ok])
        A = J[ok] * w[:, None]
        e = (r[ok] - expected[ok] - theta[3]) * w
        delta, *_ = np.linalg.lstsq(A, e, rcond=None)
        theta += delta
    return theta, A


def scan_alarms(shift_z, n_short, drift=0.5, threshold=10.0, min_beams=2, in_a_row=2):
    """Range shift and fake object alarms from the per-scan fit numbers.

    `shift_z` is the fitted shift over its sd and `n_short` the number of
    beams far short of the map, one value per scan in time order, both
    from `fit_scan` with short beams dropped. NaN in `shift_z` marks a
    scan with no fit.

    A shift can be too small to show in one scan but it stays, so its z
    goes through the two-sided CUSUM, which adds it up. An object in the
    scan is there or not, so it alarms on every scan where at least
    `min_beams` beams read short for the `in_a_row`-th scan running or
    more. Returns two bool arrays, (n_scans,): shift alarms, object alarms.
    """
    shift_alarms, _ = cusum(shift_z, drift, threshold)
    n_short = np.asarray(n_short)
    object_alarms = np.zeros(len(n_short), dtype=bool)
    run = 0
    for k, n in enumerate(n_short):
        run = run + 1 if n >= min_beams else 0
        object_alarms[k] = run >= in_a_row
    return shift_alarms, object_alarms
