"""Spoofing profiles applied to logged GNSS fixes and LiDAR scans.

These change the values a sensor reports. They do not model the RF or
optical side of spoofing.
"""

import numpy as np

from spoofdet.lidar import beam_angles


def jump(fixes_m, t_s, t_start_s, offset_m):
    """Add a constant offset (east, north) to every fix from `t_start_s` on."""
    out = fixes_m.copy()
    out[t_s >= t_start_s] += np.asarray(offset_m, dtype=float)
    return out


def drag_off(fixes_m, t_s, t_start_s, rate_mps, direction=(1.0, 0.0)):
    """Pull the fixes away at `rate_mps` along `direction`, from `t_start_s` on.

    The offset grows linearly from zero, so no single fix looks out of place.
    """
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    elapsed = np.clip(t_s - t_start_s, 0.0, None)
    return fixes_m + np.outer(rate_mps * elapsed, d)


def drag_across_track(fixes_m, t_s, t_start_s, rate_mps, vel_mps):
    """Pull the fixes sideways at `rate_mps`, to the left of the true track.

    Unlike drag_off, the direction turns with the vehicle: each step adds
    rate * dt along the left normal of `vel_mps[k]`, (n, 2) in m/s, so the
    pull stays across the track however long it runs. This is the attacker
    who knows the route. A negative rate pulls to the right.
    """
    v = np.asarray(vel_mps, dtype=float)
    left = np.column_stack([-v[:, 1], v[:, 0]])
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    step_s = np.diff(np.clip(t_s - t_start_s, 0.0, None), prepend=0.0)
    return fixes_m + np.cumsum(rate_mps * step_s[:, None] * left, axis=0)


def drag_along_track(fixes_m, t_s, t_start_s, rate_mps, vel_mps):
    """Pull the fixes ahead along the true track at `rate_mps`.

    As drag_across_track, but each step adds rate * dt along the direction
    of travel of `vel_mps[k]`, so the fixes run ahead of the vehicle
    whichever way it turns. To wheel odometry this reads like a wheel
    radius that is too small. A negative rate pulls them behind.
    """
    v = np.asarray(vel_mps, dtype=float)
    # the left normal of (vn, -ve) is (ve, vn)
    return drag_across_track(
        fixes_m, t_s, t_start_s, rate_mps, np.column_stack([v[:, 1], -v[:, 0]])
    )


def lidar_range_shift(ranges_m, scan_t_s, t_start_s, shift_m):
    """Add `shift_m` to every return in scans from `t_start_s` on.

    `ranges_m` is (m, n_beams) as from lidar.lidar_scans, NaN for no
    return, and `scan_t_s` the scan times, (m,). A positive shift is what
    a relay that sends the sensor's own pulses back late would cause:
    every surface reads farther away. Beams with no return stay NaN.
    """
    out = np.array(ranges_m, dtype=float)
    out[np.asarray(scan_t_s) >= t_start_s] += shift_m
    return out


def lidar_fake_object(ranges_m, scan_t_s, t_start_s, bearing_rad, width_rad, range_m):
    """Put a fake object `range_m` away in scans from `t_start_s` on.

    The object covers the beams within `width_rad` / 2 of `bearing_rad`,
    counterclockwise from the vehicle's forward direction, so it stays at
    the same place relative to the sensor however the vehicle moves (an
    attacker aiming at the sensor, not placing something in the world).
    The sensor keeps the first return, so a beam reads `range_m` only
    where that is shorter than its real reading or it had no return.
    """
    out = np.array(ranges_m, dtype=float)
    ang = beam_angles(out.shape[1])
    off = np.angle(np.exp(1j * (ang - bearing_rad)))  # wrapped to +-pi
    beams = np.abs(off) <= width_rad / 2
    rows = np.asarray(scan_t_s) >= t_start_s
    sub = out[np.ix_(rows, beams)]
    out[np.ix_(rows, beams)] = np.where(np.isnan(sub) | (sub > range_m), range_m, sub)
    return out
