"""LiDAR scan check with a per-scan pose and range shift fit.

Same runs as experiments/lidar_residuals.py (20 x 15 m room, 600 s at
10 Hz, white GNSS, wheel speed and gyro, gyro filter with acceleration
sd 0.5 m/s^2, scans at 5 Hz, 360 beams, 1 % range noise, attacks from
300 s), but each scan is first fitted with lidar.fit_scan from the
filter's pose: a pose correction (east, north, heading) and a common
range shift. Two numbers per scan: the fitted shift over its sd, and
the count of beams more than 10 sd short of the map after the fit.
"Flagged" is against the largest clean value from 30 s on over all
seeds, as before. Also prints the pose error before and after the
fit's correction, and per attack the rms position error after it.
Each table is printed twice: one fit pass, then with
drop_below_z = -10 (beams that read short left out of the fit).

    pip install -e .
    python experiments/lidar_scan_fit.py

Seeds 0-19, about 6 min on 4 cores.
"""

from multiprocessing import Pool

import numpy as np

from spoofdet.attacks import lidar_fake_object, lidar_range_shift
from spoofdet.kf import run_gnss_odo_gyro_filter
from spoofdet.lidar import box_walls, fit_scan, lidar_scans
from spoofdet.sim import gnss_fixes, gyro_yaw_rate, simulate_in_room, wheel_speed

DT_S = 0.1
N = 6000
WALLS = box_walls(0.0, 0.0, 20.0, 15.0)
SHORT_Z = -10.0
ATTACKS = [
    ("none", None),
    ("shift 0.05 m", ("shift", 0.05)),
    ("shift 0.1 m", ("shift", 0.1)),
    ("shift 0.3 m", ("shift", 0.3)),
    ("object 1.5 m 20 deg", ("object", 20.0, 1.5)),
    ("object 4 m 5 deg", ("object", 5.0, 4.0)),
]


def stats(scans, idx, pos, psi, pos_true, psi_true, drop):
    """Per scan: shift / sd, short count, pose error before and after."""
    out = np.full((len(idx), 6), np.nan)
    for j, k in enumerate(idx):
        if np.isnan(psi[k]):  # filter not started yet
            continue
        dpos, dpsi, shift, shift_sd, z = fit_scan(
            scans[j], pos[k], psi[k], WALLS, drop_below_z=drop
        )
        out[j, :2] = shift / shift_sd, np.sum(z < SHORT_Z)
        out[j, 2] = np.linalg.norm(pos[k] - pos_true[k])
        out[j, 3] = np.linalg.norm(pos[k] + dpos - pos_true[k])
        out[j, 4] = np.angle(np.exp(1j * (psi[k] - psi_true[k])))
        out[j, 5] = np.angle(np.exp(1j * (psi[k] + dpsi - psi_true[k])))
    return out


def run(seed):
    rng = np.random.default_rng(seed)
    traj = simulate_in_room(rng, N, (0.0, 0.0, 20.0, 15.0))
    z = gnss_fixes(rng, traj)
    speed = wheel_speed(rng, traj)
    rate = gyro_yaw_rate(rng, traj)
    idx, scans = lidar_scans(rng, traj, WALLS)
    xs, _, _ = run_gnss_odo_gyro_filter(z, speed, rate, DT_S, 0.5, 1.5, 0.05, 5.5e-4)
    psi_true = np.arctan2(traj.vel_mps[:, 1], traj.vel_mps[:, 0])
    t = traj.t_s[idx]
    res = {}
    for name, att in ATTACKS:
        s = scans
        if att and att[0] == "shift":
            s = lidar_range_shift(scans, t, 300.0, att[1])
        elif att:
            s = lidar_fake_object(scans, t, 300.0, 0.0, np.deg2rad(att[1]), att[2])
        for drop in (None, SHORT_Z):
            res[name, drop] = stats(
                s, idx, xs[:, :2], xs[:, 2], traj.pos_m, psi_true, drop
            )
    return t, res


def main():
    with Pool() as pool:
        out = pool.map(run, range(20))
    t = out[0][0]
    pre = (t >= 30.0) & (t < 300.0)
    post = t >= 300.0
    for drop in (None, SHORT_Z):
        print("one fit pass" if drop is None else f"short beams dropped, z < {drop:g}")
        table(out, t, pre, post, drop)


def table(out, t, pre, post, drop):
    """Print the clean figures and the per-attack table for one fit mode."""
    clean = np.concatenate([o[1]["none", drop][t >= 30.0] for o in out])
    rms = np.sqrt(np.mean(clean[:, 2:] ** 2, axis=0))
    print(
        f"clean pose error from 30 s, rms: filter {rms[0]:.3f} m "
        f"{np.degrees(rms[2]):.2f} deg, after fit {rms[1]:.3f} m "
        f"{np.degrees(rms[3]):.2f} deg"
    )
    hi_shift = np.max(np.abs(clean[:, 0]))
    hi_cnt = np.max(clean[:, 1])
    q = np.percentile(np.abs(clean[:, 0]), [50, 99, 99.9])
    print(
        f"clean |shift z| p50/p99/p99.9/max: {q[0]:.2f} {q[1]:.2f} {q[2]:.2f} "
        f"{hi_shift:.2f}; short count max {hi_cnt:.0f}"
    )
    print(
        "attack               | shift z after | flagged | short after | flagged "
        "| pose err m"
    )
    for name, _ in ATTACKS:
        a = np.concatenate([o[1][name, drop][post] for o in out])
        b = np.concatenate([o[1][name, drop][pre] for o in out])
        assert np.allclose(b, np.concatenate([o[1]["none", drop][pre] for o in out]))
        f_shift = np.mean(np.abs(a[:, 0]) > hi_shift)
        f_cnt = np.mean(a[:, 1] > hi_cnt)
        print(
            f"{name:<20} | {np.median(a[:, 0]):13.2f} | {f_shift:7.3f} "
            f"| {np.median(a[:, 1]):11.0f} | {f_cnt:7.3f} "
            f"| {np.sqrt(np.mean(a[:, 3] ** 2)):10.3f}"
        )


if __name__ == "__main__":
    main()
