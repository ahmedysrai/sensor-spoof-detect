"""Range shift and fake object alarms from the per-scan LiDAR fit.

Same room, route, filter and scans as experiments/lidar_scan_fit.py
(20 x 15 m, 10 min, scans at 5 Hz, attacks from 300 s), always with
drop_below_z = -10. The fitted shift over its sd goes through a CUSUM
(drift 0.5) and the count of short beams through a two-scans-in-a-row
rule, both in lidar.scan_alarms. The CUSUM is compared with a gate on
the shift z of single scans.

Both shift thresholds are set on 100 clean runs (seeds 100-199) to
about one false alarm an hour, then the clean rate and the attacks are
measured on other runs (seeds 0-49). "Found" is the fraction of runs
with an alarm after the onset, "delay" the median over those runs.

Scans count from 10 s. The filter starts at 5 s with a position up to
about 2 m off, and until GNSS has pulled it in, real beams can read so
short from it that they are dropped and reported as an object; the
last lines count the runs where that happens.

    pip install -e .
    python experiments/lidar_alarms.py

About 8 min on 4 cores.
"""

from multiprocessing import Pool

import numpy as np

from spoofdet.attacks import lidar_fake_object, lidar_range_shift
from spoofdet.cusum import cusum
from spoofdet.kf import run_gnss_odo_gyro_filter
from spoofdet.lidar import box_walls, fit_scan, lidar_scans, scan_alarms
from spoofdet.sim import gnss_fixes, gyro_yaw_rate, simulate_in_room, wheel_speed

DT_S = 0.1
N = 6000
SCAN_DT_S = 0.2
ONSET_S = 300.0
FIRST_SCAN_S = 10.0
WALLS = box_walls(0.0, 0.0, 20.0, 15.0)
SHORT_Z = -10.0
CAL_SEEDS = range(100, 200)
TEST_SEEDS = range(50)
ATTACKS = [
    ("shift 0.005 m", ("shift", 0.005)),
    ("shift 0.01 m", ("shift", 0.01)),
    ("shift 0.02 m", ("shift", 0.02)),
    ("shift -0.02 m", ("shift", -0.02)),
    ("shift 0.05 m", ("shift", 0.05)),
    ("object 1.5 m 20 deg", ("object", 20.0, 1.5)),
    ("object 4 m 5 deg", ("object", 5.0, 4.0)),
    ("object 4 m 2 deg", ("object", 2.0, 4.0)),
]


def fit_all(scans, idx, xs):
    """Shift over its sd and short beam count for each scan, (m, 2)."""
    out = np.full((len(idx), 2), np.nan)
    for j, k in enumerate(idx):
        if np.isnan(xs[k, 2]):  # filter not started yet
            continue
        *_, shift, shift_sd, z = fit_scan(
            scans[j], xs[k, :2], xs[k, 2], WALLS, drop_below_z=SHORT_Z
        )
        out[j] = shift / shift_sd, np.sum(z < SHORT_Z)
    return out


def run(seed):
    """Per-scan numbers for the clean run, and for the attacks if a test seed."""
    rng = np.random.default_rng(seed)
    traj = simulate_in_room(rng, N, (0.0, 0.0, 20.0, 15.0))
    z = gnss_fixes(rng, traj)
    speed = wheel_speed(rng, traj)
    rate = gyro_yaw_rate(rng, traj)
    idx, scans = lidar_scans(rng, traj, WALLS)
    xs, _, _ = run_gnss_odo_gyro_filter(z, speed, rate, DT_S, 0.5, 1.5, 0.05, 5.5e-4)
    t = traj.t_s[idx]
    early = fit_all(scans, idx, xs)
    clean = np.where((t >= FIRST_SCAN_S)[:, None], early, np.nan)
    res = {"early": early, "none": clean}
    if seed in TEST_SEEDS:
        post = t >= ONSET_S
        for name, att in ATTACKS:
            if att[0] == "shift":
                s = lidar_range_shift(scans, t, ONSET_S, att[1])
            else:
                s = lidar_fake_object(
                    scans, t, ONSET_S, 0.0, np.deg2rad(att[1]), att[2]
                )
            # scans before the onset are the clean ones
            res[name] = clean.copy()
            res[name][post] = fit_all(s[post], idx[post], xs)
    return t, res


def hours(runs):
    return sum(np.sum(np.isfinite(r[:, 0])) for r in runs) * SCAN_DT_S / 3600.0


def lowest_threshold(count, grid, target):
    """First value in `grid` with at most `target` alarms, `count(h)` of them."""
    return next(h for h in grid if count(h) <= target)


def found(t, alarms):
    """Fraction of runs with an alarm after the onset, and the median delay."""
    first = [t[a & (t >= ONSET_S)] for a in alarms]
    delay = [f[0] - ONSET_S for f in first if len(f)]
    return len(delay) / len(alarms), np.median(delay) if delay else np.nan


def main():
    with Pool() as pool:
        out_cal = pool.map(run, CAL_SEEDS, chunksize=1)
        out = pool.map(run, TEST_SEEDS, chunksize=1)
    t = out[0][0]
    cal = [r["none"] for _, r in out_cal]
    clean = [r["none"] for _, r in out]

    h_cal = hours(cal)
    h_cusum = lowest_threshold(
        lambda h: sum(cusum(r[:, 0], 0.5, h)[0].sum() for r in cal),
        np.arange(3.0, 100.0, 0.25),
        h_cal,
    )
    h_gate = lowest_threshold(
        lambda h: sum(np.sum(np.abs(r[:, 0]) > h) for r in cal),
        np.arange(3.0, 100.0, 0.05),
        h_cal,
    )
    print(
        f"set on {h_cal:.1f} h clean: CUSUM threshold {h_cusum:.2f}, "
        f"single scan |z| > {h_gate:.2f}"
    )

    def alarms(runs):
        both = [scan_alarms(r[:, 0], r[:, 1], 0.5, h_cusum) for r in runs]
        gate = [np.abs(r[:, 0]) > h_gate for r in runs]
        return [b[0] for b in both], gate, [b[1] for b in both]

    for name, runs in (("calibration", cal), ("test", clean)):
        c, g, o = (sum(a.sum() for a in kind) for kind in alarms(runs))
        most = max(np.nanmax(r[:, 1]) for r in runs)
        print(
            f"clean {name} runs, {hours(runs):.1f} h: CUSUM {c}, single scan {g}, "
            f"object {o} alarms; most short beams in a scan {most:.0f}"
        )
    print("                    | shift CUSUM   | single scan   | object")
    print("attack              | found delay s | found delay s | found delay s")
    for name, _ in ATTACKS:
        cols = [found(t, a) for a in alarms([r[name] for _, r in out])]
        print(f"{name:<19} | " + " | ".join(f"{f:5.2f} {d:7.1f}" for f, d in cols))
    # what one alarm type does under the other attack
    for name in ("object 1.5 m 20 deg", "object 4 m 5 deg"):
        c, _, o = alarms([r[name] for _, r in out])
        post = t >= ONSET_S
        print(
            f"{name}: {sum(a[post].sum() for a in c)} shift alarms in "
            f"{len(out) * post.sum() * SCAN_DT_S / 3600:.1f} h, object alarm on "
            f"{np.mean([a[post].mean() for a in o]):.3f} of scans"
        )
    every = [r["early"] for _, r in out_cal + out]
    o = [np.flatnonzero(a) for a in alarms(every)[2]]
    last = max((t[a[-1]] for a in o if len(a)), default=np.nan)
    print(
        f"counting scans before {FIRST_SCAN_S:g} s: object alarm on "
        f"{sum(len(a) > 0 for a in o)} of {len(o)} clean runs, the last at {last:.1f} s"
    )


if __name__ == "__main__":
    main()
