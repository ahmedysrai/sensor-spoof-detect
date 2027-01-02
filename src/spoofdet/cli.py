"""Command line: run the gyro filter and CUSUM on a CSV sensor log.

    spoofdet detect log.csv [--out steps.csv]
    spoofdet simulate log.csv [--attack drag-across --size 0.1]

A log has a header row and one row per sample:

    t_s, east_m, north_m, speed_mps, yaw_rate_radps[, mag_fwd_ut, mag_left_ut]

Positions are GNSS fixes in a local ENU frame, speed is wheel odometry,
yaw rate is the gyro z axis (counterclockwise positive), and the optional
magnetometer columns are the horizontal body-frame reading, forward and
left. The rows come at the wheel and gyro rate, which need a value on
every row. GNSS and magnetometer cells may be empty on rows where that
sensor had no new reading, so a 1 Hz receiver goes in as is, without
holding or interpolating its fixes. Rows the logger lost can stay lost, up
to 10 s of them in a row. Other columns are ignored.
"""

import argparse
import os
import sys

import numpy as np

from spoofdet.attacks import drag_across_track, drag_along_track, drag_off, jump
from spoofdet.cusum import cusum
from spoofdet.kf import (
    MAX_START_HEADING_STD_RAD,
    fit_start_heading,
    mag_heading,
    run_gnss_odo_gyro_filter,
)
from spoofdet.sim import (
    Trajectory,
    add_stops,
    gnss_correlated_error,
    gnss_fixes,
    gyro_yaw_rate,
    jitter_times,
    magnetometer,
    missing_rows,
    simulate_trajectory,
    start_parked,
    wheel_slip,
    wheel_speed,
)

REQUIRED = ["t_s", "east_m", "north_m", "speed_mps", "yaw_rate_radps"]
MAG = ["mag_fwd_ut", "mag_left_ut"]
INNOVATION_NAMES = ["along", "across", "speed", "heading"]
# CUSUM drift per innovation column, and the threshold that keeps clean logs
# near one alarm an hour with it, by GNSS rate (drift_1hz.py, drift_5hz.py,
# drift_10hz.py and detect_options.py in experiments/)
DRIFTS = [0.25, 0.25, 0.5, 1.0]
THRESHOLD_GNSS_HZ = [1.0, 5.0, 10.0]
THRESHOLDS = [13.5, 17.0, 18.25]
# largest departure of one step from the median step, as a fraction: lets
# jittery stamps through (uneven_steps.py); a longer step means missing rows
MAX_STEP_ERROR = 0.5
# longest gap bridged. A choice: false alarms stay down with 20 s gaps too, but
# whatever the fixes did in the gap is unseen
MAX_GAP_S = 10.0


def split_header(lines):
    """Column names and data lines from the (number, text) lines of a log.

    Lines starting with # are comments, except that numpy.savetxt puts one in
    front of the header too: the header is the first line that names t_s,
    with or without it, or else the first line that is not a comment.
    """

    def names(ln):
        return [h.strip().strip('"') for h in ln.lstrip("# ").split(",")]

    def comment(ln):
        return ln.lstrip().startswith("#")

    for i, (_, ln) in enumerate(lines):
        if not comment(ln) or REQUIRED[0] in names(ln):
            return names(ln), [row for row in lines[i + 1 :] if not comment(row[1])]
    return [], []


def read_log(path):
    """The columns detect uses from a CSV log, as a dict of float arrays.

    Raises ValueError for a missing column, no rows, a row with more or
    fewer cells than the header, a non-numeric cell, an empty cell in a
    column that needs a value on every row (time, speed, yaw rate), a fix
    or magnetometer reading with only one of its two cells filled, no GNSS
    fixes at all, or sample times that fill_gaps cannot use. Empty GNSS and
    magnetometer cells stay NaN. The rows fill_gaps puts in are True in the
    "filled" column.
    """
    # utf-8-sig: spreadsheets put a byte order mark before the first name
    with open(path, encoding="utf-8-sig") as f:
        lines = [(no, ln) for no, ln in enumerate(f, 1) if ln.strip()]
    header, lines = split_header(lines)
    missing = [c for c in REQUIRED if c not in header]
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
    has_mag = [c in header for c in MAG]
    if any(has_mag) and not all(has_mag):
        raise ValueError(f"{path}: need both {MAG[0]} and {MAG[1]}, or neither")
    if not lines:
        raise ValueError(f"{path}: no rows after the header")
    names = [c for c in REQUIRED + MAG if c in header]
    use = [header.index(c) for c in names]
    for no, ln in lines:
        n_cells = ln.count(",") + 1
        if n_cells != len(header):
            raise ValueError(
                f"{path}: {n_cells} values on line {no}, header has {len(header)}"
            )
    line_no, rows = zip(*lines)
    # genfromtxt reads empty and non-numeric cells as NaN; the text tells them
    # apart, since only empty ones are allowed, and only in some columns
    data = np.genfromtxt(rows, delimiter=",", comments=None, ndmin=2)
    text = np.genfromtxt(
        rows, delimiter=",", comments=None, ndmin=2, dtype=str, autostrip=True
    )
    data, text = data[:, use], text[:, use]
    sparse = [c in ("east_m", "north_m", *MAG) for c in names]
    empty = (text == "") & sparse
    bad = np.flatnonzero((~np.isfinite(data) & ~empty).any(axis=1))
    if len(bad):
        raise ValueError(f"{path}: empty or non-finite value on line {line_no[bad[0]]}")
    log = {name: data[:, i] for i, name in enumerate(names)}
    for pair in (["east_m", "north_m"], MAG):
        if pair[0] not in log:
            continue
        half = np.flatnonzero(np.isnan(log[pair[0]]) != np.isnan(log[pair[1]]))
        if len(half):
            raise ValueError(
                f"{path}: line {line_no[half[0]]} has only one of {pair[0]}, {pair[1]}"
            )
    if np.isnan(log["east_m"]).all():
        raise ValueError(f"{path}: no GNSS fixes")
    if len(log["t_s"]) < 2:
        raise ValueError(f"{path}: need more than one sample")
    return fill_gaps(path, log)


def fill_gaps(path, log):
    """`log` with the missing rows put back, marked True in a "filled" column.

    A step of more than 1.5 median steps is a gap. Its rows get evenly
    spaced times and a yaw rate and speed on the line between the readings
    on either side, no fix and no magnetometer reading. Raises ValueError
    for a step under half the median or a gap over MAX_GAP_S.
    """
    t_s = log["t_s"]
    steps = np.diff(t_s)
    # median here: a gap would stretch the mean that sample_step_s takes
    dt_s = float(np.median(steps))
    short = np.argmin(steps)
    if dt_s <= 0 or steps[short] < (1.0 - MAX_STEP_ERROR) * dt_s:
        raise ValueError(
            f"{path}: sample step {steps[short]:.4g} s at t = {t_s[short]:.4g} s, "
            f"median step {dt_s:.4g} s; its time is wrong or a row is there twice"
        )
    long = np.argmax(steps)
    if steps[long] > max(MAX_GAP_S, (1.0 + MAX_STEP_ERROR) * dt_s):
        raise ValueError(
            f"{path}: no rows for {steps[long]:.4g} s after t = {t_s[long]:.4g} s, "
            f"over the {MAX_GAP_S:g} s that detect can bridge; split the log there"
        )
    gap = steps > (1.0 + MAX_STEP_ERROR) * dt_s
    n_steps = np.where(gap, np.round(steps / dt_s), 1).astype(int)
    row = np.r_[0, np.cumsum(n_steps)]  # where each row of the file goes
    rows = np.arange(row[-1] + 1)
    out = {"filled": np.ones(len(rows), dtype=bool)}
    out["filled"][row] = False
    for name, col in log.items():
        if name in ("t_s", "speed_mps", "yaw_rate_radps"):
            out[name] = np.interp(rows, row, col)
        else:
            out[name] = np.full(len(rows), np.nan)
            out[name][row] = col
    return out


def sample_step_s(log):
    """Mean time between rows. The median would be off when stamps are
    rounded: 64 Hz in whole ms has steps of 15 and 16 ms and a median of 16,
    which is 2.4 % long."""
    t_s = log["t_s"]
    return float((t_s[-1] - t_s[0]) / (len(t_s) - 1))


def step_lengths(log, args):
    """Time from the row before to each row in s, 0 for the first: from the
    stamps, or the mean step on every row with `--fixed-step`."""
    t_s = log["t_s"]
    if args.fixed_step:
        return np.r_[0.0, np.full(len(t_s) - 1, sample_step_s(log))]
    return np.diff(t_s, prepend=t_s[0])


def alarm_intervals(t_s, alarms, merge_gap_s):
    """Group alarm steps into (first_s, last_s, n_alarms) intervals.

    `alarms` is a bool array per step. Alarms less than `merge_gap_s` apart
    go in the same interval: a CUSUM restarts after each alarm, so a lasting
    attack gives a train of alarms, not one long run of True.
    """
    k = np.flatnonzero(alarms)
    if len(k) == 0:
        return []
    breaks = np.flatnonzero(np.diff(t_s[k]) >= merge_gap_s)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(k) - 1]
    return [(t_s[k[a]], t_s[k[b]], b - a + 1) for a, b in zip(starts, ends)]


def fix_interval_s(log):
    """Median time between GNSS fixes in the log."""
    t_fix = log["t_s"][np.isfinite(log["east_m"])]
    if len(t_fix) < 2:
        return sample_step_s(log)
    return float(np.median(np.diff(t_fix)))


def start_window_s(log):
    """Default start-up window: 5 s, or 10 s and at least 10 fixes when the
    GNSS is slower than 5 Hz. At 2 Hz, 5 s holds 10 fixes over half the
    distance 1 Hz has in 10 s, and the start heading is often too poor for
    the filter to accept."""
    interval_s = fix_interval_s(log)
    # 0.25, not 0.2: the interval of a 5 Hz log carries rounding
    return max(10.0, 10.0 * interval_s) if interval_s > 0.25 else 5.0


def first_movement(speed_mps, dt_s, speed_std_mps):
    """First sample from which the wheel speed averages clearly above zero
    over 1 s: over 5 sd of that mean, so the noise of a parked vehicle's
    reading does not pass for movement. None if it never does."""
    n = min(max(1, round(1.0 / dt_s)), len(speed_mps))
    mean_mps = np.convolve(speed_mps, np.ones(n) / n, "valid")
    moving = np.abs(mean_mps) > 5.0 * speed_std_mps / np.sqrt(n)
    return int(np.argmax(moving)) if moving.any() else None


def start_rows(log, args):
    """Row of the first GNSS fix, the row where the start window opens, and
    the window's length in rows.

    It opens at the first fix, or where the vehicle moves off after it. A
    slow pull-away, or a nudge before the real one, can leave too little
    distance in the window for a heading; it then opens later, 1 s at a
    time, at the first place that is good enough.
    """
    dt_s = sample_step_s(log)
    start_s = args.start_s if args.start_s is not None else start_window_s(log)
    n_init = max(2, round(start_s / dt_s))
    k_fix = int(np.argmax(np.isfinite(log["east_m"])))
    k_move = first_movement(log["speed_mps"][k_fix:], dt_s, args.speed_std)
    if k_move is None:
        raise ValueError(
            "the wheel speed never shows the vehicle moving after the first "
            "GNSS fix; it has to move to fit a heading"
        )
    fixes_m = np.column_stack([log["east_m"], log["north_m"]])
    fit_std_m = np.hypot(args.gnss_std, args.gnss_corr_std)
    steps_s = step_lengths(log, args)
    step = max(1, round(1.0 / dt_s))
    for k in range(k_fix + k_move, len(fixes_m) - n_init, step):
        rows = slice(k, k + n_init)
        if log["filled"][k + n_init - 1]:  # the filter starts from this speed
            continue
        speed, yaw_rate = log["speed_mps"][rows], log["yaw_rate_radps"][rows]
        try:
            _, _, psi_var, _ = fit_start_heading(
                fixes_m[rows], speed, yaw_rate, steps_s[rows], fit_std_m
            )
        except ValueError:  # under two fixes, or stopped again
            continue
        if psi_var <= MAX_START_HEADING_STD_RAD**2:
            return k_fix, k, n_init
    # nowhere: the filter says what is wrong with the first try
    return k_fix, k_fix + k_move, n_init


def column_drifts(args, n_cols):
    """CUSUM drift per innovation column: DRIFTS, or `--drift` on every column
    when given, with `--position-drift` (along and across) and
    `--heading-drift` over either."""
    drift = np.array(DRIFTS[:n_cols])
    if args.drift is not None:
        drift[:] = args.drift
    if args.position_drift is not None:
        drift[:2] = args.position_drift
    if args.heading_drift is not None:
        drift[3:] = args.heading_drift
    return drift


def gap_noise(log, args):
    """Acceleration and yaw rate sd per row for the filter's prediction.

    Rows of the log have `--accel-std` and `--gyro-std`. Over a gap the
    vehicle may brake or turn all the way through, so the m filled rows get
    sqrt(m) times the acceleration sd, which adds up to m rows of steady
    braking. The turn that a line between the yaw rates on either side
    misses depends on how the vehicle steers. It is measured on the log
    itself, as the rms of what the same line would have missed across every
    m rows that are there.
    """
    n = len(log["t_s"])
    accel_std, gyro_std = np.full(n, args.accel_std), np.full(n, args.gyro_std)
    filled, rate = log["filled"], log["yaw_rate_radps"]
    edges = np.flatnonzero(np.diff(np.r_[False, filled, False].astype(int)))
    starts, ends = edges[::2], edges[1::2]
    for m in np.unique(ends - starts):
        there = np.convolve(filled, np.ones(m + 2), "valid") < 0.5
        turn = np.convolve(rate, np.r_[-m / 2, np.ones(m), -m / 2], "valid")
        if not there.any():
            raise ValueError(f"too many missing rows, never {m + 2} in a row without")
        missed = np.sqrt(np.mean(turn[there] ** 2) / m)
        for k in starts[ends - starts == m]:
            accel_std[k : k + m] *= np.sqrt(m)
            gyro_std[k : k + m] = np.hypot(args.gyro_std, missed)
    return accel_std, gyro_std


def cusum_threshold(log, args):
    """`--threshold`, or the one for the log's GNSS rate: THRESHOLDS,
    interpolated on log(rate) and held constant outside 1 to 10 Hz."""
    if args.threshold is not None:
        return args.threshold
    gnss_hz = 1.0 / fix_interval_s(log)
    return float(np.interp(np.log(gnss_hz), np.log(THRESHOLD_GNSS_HZ), THRESHOLDS))


def detect(log, args):
    """Filter the log; returns the NIS, track-frame innovations and alarms.

    The start-up window needs fixes and a moving vehicle to fit a heading,
    so it opens where start_rows finds both. The rows before are NaN in the
    NIS and innovations, with no alarms: fixes that come in while the vehicle
    is parked are not checked.
    """
    dt_s = sample_step_s(log)
    _, k_start, n_init = start_rows(log, args)
    accel_std, gyro_std = gap_noise(log, args)
    log = {name: col[k_start:] for name, col in log.items()}
    t_s = log["t_s"]
    if len(t_s) <= n_init:
        raise ValueError(
            f"{len(t_s)} samples with GNSS running and the vehicle moving, the "
            f"{n_init * dt_s:.3g} s start-up window alone needs {n_init}"
        )
    kwargs = {}
    if args.gnss_corr_std > 0:
        kwargs["gnss_corr_std_m"] = args.gnss_corr_std
        kwargs["gnss_corr_time_s"] = args.gnss_corr_time_s
    if args.wheel_scale_std > 0:
        kwargs["wheel_scale_std"] = args.wheel_scale_std
    if args.gyro_offset_std_dps > 0:
        kwargs["bias_std_radps"] = np.deg2rad(args.gyro_offset_std_dps)
        kwargs["bias_rw_radps"] = args.gyro_offset_walk
    if MAG[0] in log:
        mag_ut = np.column_stack([log[MAG[0]], log[MAG[1]]])
        kwargs["mag_psi_rad"] = mag_heading(mag_ut, np.deg2rad(args.declination_deg))
        kwargs["mag_std_rad"] = args.mag_noise_ut / args.field_ut
        if args.hard_iron_std_ut > 0:
            kwargs["hard_iron_std_ut"] = args.hard_iron_std_ut
            kwargs["field_ut"] = args.field_ut
            if args.hard_iron_hold_s is not None:
                # the option counts from the start of the log
                hold_s = args.hard_iron_hold_s - k_start * dt_s
                kwargs["hard_iron_hold_s"] = max(0.0, hold_s)
    if args.hard_iron_hold_s is not None and "hard_iron_hold_s" not in kwargs:
        raise ValueError(
            "--hard-iron-hold-s needs the magnetometer columns and "
            "--hard-iron-std-ut above 0"
        )
    # the start fit dead-reckons over a gap, the filter takes no speed from it
    speed_mps = log["speed_mps"].copy()
    speed_mps[n_init:][log["filled"][n_init:]] = np.nan
    _, nis_vals, nu_track = run_gnss_odo_gyro_filter(
        np.column_stack([log["east_m"], log["north_m"]]),
        speed_mps,
        log["yaw_rate_radps"],
        step_lengths(log, args),
        accel_std[k_start:],
        args.gnss_std,
        args.speed_std,
        gyro_std[k_start:],
        n_init=n_init,
        **kwargs,
    )
    drifts = column_drifts(args, nu_track.shape[1])
    alarms, _ = cusum(nu_track, drifts, cusum_threshold(log, args))
    if k_start:
        before = np.full((k_start, nu_track.shape[1]), np.nan)
        nis_vals = np.r_[before[:, 0], nis_vals]
        nu_track = np.vstack([before, nu_track])
        alarms = np.vstack([np.zeros(before.shape, dtype=bool), alarms])
    return nis_vals, nu_track, alarms


def write_steps(path, log, nis_vals, nu_track, alarms):
    """Write `detect --out`: one line per row of the log, filled rows left out."""
    names = INNOVATION_NAMES[: nu_track.shape[1]]
    cols = np.column_stack([log["t_s"], nis_vals, nu_track, alarms.any(axis=1)])
    header = ",".join(["t_s", "nis"] + [f"nu_{c}" for c in names] + ["alarm"])
    # 6 digits would write every Unix time in a log as the same number
    fmt = ["%.15g"] + ["%.6g"] * (cols.shape[1] - 1)
    cols = cols[~log["filled"]]
    np.savetxt(path, cols, delimiter=",", header=header, comments="", fmt=fmt)


def cmd_detect(args):
    # an uncaught error would exit with 1, which means alarms
    try:
        log = read_log(args.log)
        out_exists = args.out and os.path.exists(args.out)
        if out_exists and os.path.samefile(args.log, args.out):
            raise ValueError(f"--out {args.out} would overwrite the log")
        nis_vals, nu_track, alarms = detect(log, args)
        if args.out:
            write_steps(args.out, log, nis_vals, nu_track, alarms)
    except (OSError, ValueError) as e:
        print(f"spoofdet: {e}", file=sys.stderr)
        return 2
    t_s = log["t_s"]
    names = INNOVATION_NAMES[: nu_track.shape[1]]
    there = ~log["filled"]

    any_alarm = alarms.any(axis=1)
    intervals = alarm_intervals(t_s, any_alarm, args.merge_gap_s)
    gnss_hz = 1.0 / fix_interval_s(log)
    sensors = f"GNSS {gnss_hz:.3g} Hz, wheel speed, gyro" + (
        ", magnetometer" if MAG[0] in log else ""
    )
    print(
        f"{args.log}: {there.sum()} samples, {t_s[-1] - t_s[0]:.1f} s, {sensors}; "
        f"threshold {cusum_threshold(log, args):.4g}"
    )
    if not there.all():
        steps_s = np.diff(t_s[there])
        n_gaps = np.count_nonzero(np.diff(np.flatnonzero(there)) > 1)
        print(
            f"{len(t_s) - there.sum()} rows missing in {n_gaps} gap(s), "
            f"up to {steps_s.max():.3g} s between rows"
        )
    k_fix, k_start, _ = start_rows(log, args)
    if k_start:
        why = "no GNSS fix in the first row"
        if k_start > k_fix:
            why = f"vehicle not moving enough for a heading until {t_s[k_start]:.1f} s"
        checked = t_s[np.isfinite(nis_vals)]
        print(f"{why}; fixes checked from {checked[0]:.1f} s")
    if not intervals:
        print("no alarms")
        return 0
    for first, last, count in intervals:
        inside = (t_s >= first) & (t_s <= last)
        per_col = alarms[inside].sum(axis=0)
        which = ", ".join(f"{c} {n}" for c, n in zip(names, per_col) if n)
        print(f"alarms {first:.1f} s to {last:.1f} s: {count} ({which})")
    return 1


def cmd_simulate(args):
    rng = np.random.default_rng(args.seed)
    dt_s = 0.1
    n = round(args.duration_s / dt_s)
    if n < 2:
        print(
            f"spoofdet: --duration-s {args.duration_s:g} is under two samples at 10 Hz",
            file=sys.stderr,
        )
        return 2
    if args.jitter_s >= dt_s / 2:
        print(
            f"spoofdet: --jitter-s {args.jitter_s:g} can put samples out of order, "
            f"keep it below {dt_s / 2:g}",
            file=sys.stderr,
        )
        return 2
    traj = simulate_trajectory(rng, n, dt_s)
    if args.stops_per_min > 0:
        traj = add_stops(rng, traj, args.stops_per_min, args.stop_s, args.stop_accel)
    if args.parked_s > 0:
        traj = start_parked(traj, args.parked_s)
        traj = Trajectory(traj.t_s[:n], traj.pos_m[:n], traj.vel_mps[:n])
    if args.jitter_s > 0:
        traj = jitter_times(rng, traj, args.jitter_s)
    z = gnss_fixes(rng, traj, args.gnss_std)
    every = round(1.0 / (args.gnss_hz * dt_s))
    if every < 1 or abs(every * args.gnss_hz * dt_s - 1.0) > 1e-9:
        print(
            f"spoofdet: --gnss-hz {args.gnss_hz:g} does not divide the 10 Hz rate",
            file=sys.stderr,
        )
        return 2
    speed = wheel_speed(rng, traj, scale_error=args.wheel_scale_error)
    yaw_rate = gyro_yaw_rate(rng, traj, bias_radps=np.deg2rad(args.gyro_offset_dps))
    if not args.no_mag:
        mag = magnetometer(
            rng,
            traj,
            offset_ut=(args.hard_iron_ut, 0.0),
            declination_rad=np.deg2rad(args.declination_deg),
        )
    # from here on drawn last, so the other sensors match a log without them
    if args.gnss_corr_std > 0:
        z += gnss_correlated_error(
            rng, traj.t_s, args.gnss_corr_std, args.gnss_corr_time_s
        )
    if args.slip_per_min > 0:
        speed += wheel_slip(rng, traj, args.slip_per_min, args.slip_s, args.slip)
    if args.attack == "jump":
        z = jump(z, traj.t_s, args.attack_start_s, (args.size, 0.0))
    elif args.attack == "drag":
        z = drag_off(z, traj.t_s, args.attack_start_s, args.size)
    elif args.attack == "drag-across":
        z = drag_across_track(z, traj.t_s, args.attack_start_s, args.size, traj.vel_mps)
    elif args.attack == "drag-along":
        z = drag_along_track(z, traj.t_s, args.attack_start_s, args.size, traj.vel_mps)
    z[np.arange(len(z)) % every != 0] = np.nan
    cols = [traj.t_s, z[:, 0], z[:, 1], speed, yaw_rate]
    names = list(REQUIRED)
    if not args.no_mag:
        cols += [mag[:, 0], mag[:, 1]]
        names += MAG
    rows = np.column_stack(cols)
    if args.gaps_per_min > 0:
        rows = rows[~missing_rows(rng, traj.t_s, args.gaps_per_min, args.gap_s)]
    try:
        with open(args.log, "w") as f:
            f.write(",".join(names) + "\n")
            # 6 digits would round jittered times to 10 ms from 1000 s on;
            # empty cell, not "nan", for a row without a fix
            f.writelines(
                f"{row[0]:.10g},"
                + ",".join("" if np.isnan(v) else f"{v:.6g}" for v in row[1:])
                + "\n"
                for row in rows
            )
    except OSError as e:
        print(f"spoofdet: {e}", file=sys.stderr)
        return 2
    return 0


def positive(text):
    v = float(text)
    if not 0 < v < np.inf:
        raise argparse.ArgumentTypeError(f"{text} is not a finite number above 0")
    return v


def non_negative(text):
    v = float(text)
    if not 0 <= v < np.inf:
        raise argparse.ArgumentTypeError(f"{text} is not a finite number, 0 or more")
    return v


def angle(text):
    v = float(text)
    if not -180 <= v <= 180:
        raise argparse.ArgumentTypeError(f"{text} is not an angle from -180 to 180")
    return v


def build_parser():
    p = argparse.ArgumentParser(
        prog="spoofdet", description="Find spoofed GNSS fixes in a sensor log."
    )
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser(
        "detect",
        help="flag spoofed intervals in a CSV log",
        description="Columns: t_s, east_m, north_m, speed_mps, yaw_rate_radps, "
        "and optionally mag_fwd_ut, mag_left_ut. One row per sample; up to 10 s of "
        "rows may be missing, and GNSS and magnetometer cells may be empty on "
        "rows without a new reading. Exit status 0 with no alarms, 1 with "
        "alarms, 2 on a bad log.",
    )
    d.add_argument("log", help="CSV log with a header row")
    d.add_argument("--out", help="write per-step NIS, innovations and alarms here")
    d.add_argument(
        "--gnss-std",
        type=positive,
        default=1.5,
        metavar="M",
        help="GNSS position sd per axis in m, the white part only when "
        "--gnss-corr-std is set (default 1.5)",
    )
    d.add_argument(
        "--gnss-corr-std",
        type=non_negative,
        default=0.0,
        metavar="M",
        help="sd per axis of a slow (Gauss-Markov) GNSS error in m, estimated "
        "as two more filter states; 0 to model the error as white (default 0)",
    )
    d.add_argument(
        "--gnss-corr-time-s",
        type=positive,
        default=60.0,
        metavar="S",
        help="correlation time of that error in s (default 60)",
    )
    d.add_argument(
        "--speed-std",
        type=positive,
        default=0.05,
        metavar="MPS",
        help="wheel speed sd in m/s (default 0.05)",
    )
    d.add_argument(
        "--wheel-scale-std",
        type=non_negative,
        default=0.05,
        metavar="F",
        help="prior sd of a constant wheel speed scale error (a wrong wheel "
        "radius), 0.02 for 2 %%, estimated as one more filter state; 0 to "
        "take the scale as exact (default 0.05)",
    )
    d.add_argument(
        "--gyro-std",
        type=non_negative,
        default=5.5e-4,
        metavar="RADPS",
        help="gyro sd per sample in rad/s (default 5.5e-4, BMI088 at 10 Hz)",
    )
    d.add_argument(
        "--accel-std",
        type=non_negative,
        default=2.0,
        metavar="MPS2",
        help="along-track acceleration sd in m/s^2; keep it near the hardest "
        "braking, or stops raise false alarms on the speed column (default 2.0)",
    )
    d.add_argument(
        "--gyro-offset-std-dps",
        type=non_negative,
        default=1.0,
        metavar="DPS",
        help="prior sd of the gyro zero-rate offset in deg/s, 0 to "
        "not estimate it (default 1.0)",
    )
    d.add_argument(
        "--gyro-offset-walk",
        type=non_negative,
        default=1.1e-4,
        metavar="W",
        help="offset random walk in rad/s per sqrt(s) (default 1.1e-4)",
    )
    d.add_argument(
        "--mag-noise-ut",
        type=positive,
        default=0.6,
        metavar="UT",
        help="magnetometer noise per axis in uT (default 0.6, BMM150)",
    )
    d.add_argument(
        "--field-ut",
        type=positive,
        default=25.0,
        metavar="UT",
        help="horizontal field at the site in uT (default 25)",
    )
    d.add_argument(
        "--declination-deg",
        type=angle,
        default=0.0,
        metavar="DEG",
        help="magnetic declination at the site, positive when compass north is "
        "east of the log's north axis; subtract the angle the magnetometer is "
        "turned clockwise on the vehicle, if any (default 0)",
    )
    d.add_argument(
        "--hard-iron-std-ut",
        type=non_negative,
        default=2.0,
        metavar="UT",
        help="prior sd of the hard-iron offset in uT, 0 to not "
        "estimate it (default 2.0)",
    )
    d.add_argument(
        "--hard-iron-hold-s",
        type=non_negative,
        metavar="S",
        help="stop learning the hard-iron offset this many s after the first "
        "sample and keep the estimate for the rest of the log; the drive "
        "before then needs turns to teach it (default: learn all the way)",
    )
    d.add_argument(
        "--fixed-step",
        action="store_true",
        help="ignore the unevenness of the time stamps, for sensors sampled on "
        "a steady clock and stamped late or roughly by the logger",
    )
    d.add_argument(
        "--start-s",
        type=positive,
        metavar="S",
        help="start-up window for the heading fit in s, from the first fix "
        "with the vehicle moving (default 5, or 10 and at least 10 fixes with "
        "GNSS slower than 5 Hz)",
    )
    d.add_argument(
        "--drift",
        type=non_negative,
        help="CUSUM drift in innovation sd, on every column (default: 0.25 on "
        "along and across, 0.5 on speed, 1.0 on heading)",
    )
    d.add_argument(
        "--position-drift",
        type=non_negative,
        metavar="DRIFT",
        help="CUSUM drift on the along and across columns only",
    )
    d.add_argument(
        "--heading-drift",
        type=non_negative,
        metavar="DRIFT",
        help="CUSUM drift on the magnetometer heading column only",
    )
    d.add_argument(
        "--threshold",
        type=positive,
        help="CUSUM threshold (default: 13.5 with 1 Hz GNSS, 17 with 5 Hz, "
        "18.25 with 10 Hz, about 1 false alarm an hour with the default "
        "drifts and the other sensors at 10 Hz; other drifts need their own)",
    )
    d.add_argument(
        "--merge-gap-s",
        type=non_negative,
        default=30.0,
        metavar="S",
        help="alarms closer than this go in one interval (default 30)",
    )
    d.set_defaults(func=cmd_detect)

    s = sub.add_parser("simulate", help="write a simulated log, 10 Hz")
    s.add_argument("log", help="CSV file to write")
    s.add_argument(
        "--duration-s",
        type=positive,
        default=600.0,
        metavar="S",
        help="length in s (default 600)",
    )
    s.add_argument(
        "--parked-s",
        type=non_negative,
        default=0.0,
        metavar="S",
        help="stand still this long before pulling away (default 0)",
    )
    s.add_argument(
        "--jitter-s",
        type=non_negative,
        default=0.0,
        metavar="S",
        help="take each sample up to this much early or late, under 0.05 (default 0)",
    )
    s.add_argument(
        "--stops-per-min",
        type=non_negative,
        default=0.0,
        metavar="N",
        help="stops per minute of driving on average, at random times (default 0)",
    )
    s.add_argument(
        "--stop-s",
        type=non_negative,
        default=10.0,
        metavar="S",
        help="time standing still at each stop in s (default 10)",
    )
    s.add_argument(
        "--stop-accel",
        type=positive,
        default=0.5,
        metavar="MPS2",
        help="braking and pull-away acceleration at a stop in m/s^2 (default 0.5)",
    )
    s.add_argument("--seed", type=int, default=0)
    s.add_argument(
        "--gnss-hz",
        type=positive,
        default=10.0,
        metavar="HZ",
        help="GNSS fix rate, a divisor of 10 Hz; rows between fixes get empty "
        "GNSS cells (default 10)",
    )
    s.add_argument(
        "--gnss-std",
        type=non_negative,
        default=1.5,
        metavar="M",
        help="white GNSS error sd per axis in m (default 1.5)",
    )
    s.add_argument(
        "--gnss-corr-std",
        type=non_negative,
        default=0.0,
        metavar="M",
        help="sd per axis of a time-correlated (Gauss-Markov) GNSS error in m, "
        "added to the white part (default 0)",
    )
    s.add_argument(
        "--gnss-corr-time-s",
        type=positive,
        default=60.0,
        metavar="S",
        help="correlation time of that error in s (default 60)",
    )
    s.add_argument(
        "--attack",
        choices=["none", "jump", "drag", "drag-across", "drag-along"],
        default="none",
        help="GNSS spoofing profile (default none)",
    )
    s.add_argument(
        "--size",
        type=float,
        default=0.1,
        help="jump in m east, or drag rate in m/s (default 0.1)",
    )
    s.add_argument(
        "--attack-start-s",
        type=float,
        default=60.0,
        metavar="S",
        help="attack start in s (default 60)",
    )
    s.add_argument(
        "--gyro-offset-dps",
        type=float,
        default=1.0,
        metavar="DPS",
        help="gyro zero-rate offset in deg/s (default 1.0)",
    )
    s.add_argument(
        "--hard-iron-ut",
        type=float,
        default=0.0,
        metavar="UT",
        help="forward hard-iron offset in uT (default 0)",
    )
    s.add_argument(
        "--declination-deg",
        type=angle,
        default=0.0,
        metavar="DEG",
        help="angle of magnetic north east of the north axis (default 0)",
    )
    s.add_argument(
        "--wheel-scale-error",
        type=float,
        default=0.0,
        metavar="F",
        help="fractional wheel speed error from a wrong wheel radius, "
        "0.02 reads 2 %% fast (default 0)",
    )
    s.add_argument(
        "--slip-per-min",
        type=non_negative,
        default=0.0,
        metavar="N",
        help="wheel slip episodes a minute on average, at random times (default 0)",
    )
    s.add_argument(
        "--slip-s",
        type=non_negative,
        default=2.0,
        metavar="S",
        help="length of one slip episode in s (default 2)",
    )
    s.add_argument(
        "--slip",
        type=float,
        default=0.2,
        metavar="F",
        help="fraction the wheels read fast during an episode, negative "
        "for a skid (default 0.2)",
    )
    s.add_argument(
        "--gaps-per-min",
        type=non_negative,
        default=0.0,
        metavar="N",
        help="stretches of missing rows a minute on average, at random times "
        "(default 0)",
    )
    s.add_argument(
        "--gap-s",
        type=positive,
        default=1.0,
        metavar="S",
        help="length of one such stretch in s (default 1)",
    )
    s.add_argument("--no-mag", action="store_true", help="leave out the magnetometer")
    s.set_defaults(func=cmd_simulate)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
