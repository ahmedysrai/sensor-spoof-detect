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
