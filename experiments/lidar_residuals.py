"""First look at LiDAR scan residuals against the map, clean and attacked.

A vehicle wanders in a 20 m x 15 m room (sim.simulate_in_room) for
600 s at 10 Hz with white GNSS, wheel speed and gyro, no gyro offset.
The gyro filter gives the pose; its acceleration sd is 0.5 m/s^2
because the default 0.2 is too small for the slowing and turning in the
room (mean NIS about 3.9 instead of 3 in a 30 m x 20 m room). Scans at
5 Hz, 360 beams, 1 % range noise. For each scan two numbers: the median
residual over the beams (a range shift moves every beam) and the count
of beams more than 10 sd short of the map (a fake object). Both are computed from the true
pose and from the filter's pose, to see what the pose error costs.
Attacks start at 300 s; the threshold for "flagged" is the largest
clean value over all seeds and scans from 30 s on, so it is a per-scan
false alarm rate of about 1 in 57 000.

    pip install -e .
    python experiments/lidar_residuals.py

Seeds 0-19, about 30 s on 4 cores.
"""

from multiprocessing import Pool

import numpy as np

from spoofdet.attacks import lidar_fake_object, lidar_range_shift
from spoofdet.kf import run_gnss_odo_gyro_filter
from spoofdet.lidar import box_walls, lidar_scans, scan_residuals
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
    ("object 1.5 m 20 deg", ("object", 1.5)),
    ("object 4 m 5 deg", ("object4", 4.0)),
]


def stats(scans, idx, pos, psi):
    out = np.empty((len(idx), 2))
    for j, k in enumerate(idx):
        if np.isnan(psi[k]):  # filter not started yet
            out[j] = np.nan
            continue
        z = scan_residuals(scans[j], pos[k], psi[k], WALLS)
        out[j] = np.nanmedian(z), np.sum(z < SHORT_Z)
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
        elif att and att[0] == "object":
            s = lidar_fake_object(scans, t, 300.0, 0.0, np.deg2rad(20.0), att[1])
        elif att:
            s = lidar_fake_object(scans, t, 300.0, 0.0, np.deg2rad(5.0), att[1])
        res[name] = (
            stats(s, idx, traj.pos_m, psi_true),
            stats(s, idx, xs[:, :2], xs[:, 2]),
        )
    pos_err = np.linalg.norm(xs[300:, :2] - traj.pos_m[300:], axis=1)
    psi_err = np.angle(np.exp(1j * (xs[300:, 2] - psi_true[300:])))
    return t, res, np.sqrt(np.mean(pos_err**2)), np.sqrt(np.mean(psi_err**2))


def main():
    with Pool() as pool:
        out = pool.map(run, range(20))
    t = out[0][0]
    pre = (t >= 30.0) & (t < 300.0)
    post = t >= 300.0
    print(
        f"pose error from 30 s, rms: {np.mean([o[2] for o in out]):.3f} m, "
        f"{np.degrees(np.mean([o[3] for o in out])):.2f} deg"
    )
    for p, pose in enumerate(["true pose", "filter pose"]):
        clean = np.concatenate([o[1]["none"][p][t >= 30.0] for o in out])
        hi_med = np.max(np.abs(clean[:, 0]))
        hi_cnt = np.max(clean[:, 1])
        print(
            f"\n{pose}: clean |median z| max {hi_med:.2f}, short count max {hi_cnt:.0f}"
        )
        q = np.percentile(clean, [50, 99, 99.9], axis=0)
        print(
            f"  clean median z p50/p99/p99.9: {q[0, 0]:.2f} {q[1, 0]:.2f} {q[2, 0]:.2f}"
        )
        print(
            f"  clean short count p50/p99/p99.9: {q[0, 1]:.0f} {q[1, 1]:.0f} {q[2, 1]:.0f}"
        )
        print(
            "  attack               | median z after | flagged | short after | flagged"
        )
        for name, _ in ATTACKS:
            a = np.concatenate([o[1][name][p][post] for o in out])
            b = np.concatenate([o[1][name][p][pre] for o in out])
            assert np.allclose(b, np.concatenate([o[1]["none"][p][pre] for o in out]))
            f_med = np.mean(np.abs(a[:, 0]) > hi_med)
            f_cnt = np.mean(a[:, 1] > hi_cnt)
            print(
                f"  {name:<20} | {np.median(a[:, 0]):14.2f} | {f_med:7.3f} "
                f"| {np.median(a[:, 1]):11.0f} | {f_cnt:7.3f}"
            )


if __name__ == "__main__":
    main()
