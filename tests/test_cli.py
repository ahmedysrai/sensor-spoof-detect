import re

import numpy as np
import pytest

from spoofdet import cli
from spoofdet.cli import (
    alarm_intervals,
    build_parser,
    column_drifts,
    cusum_threshold,
    detect,
    first_movement,
    gap_noise,
    main,
    read_log,
    sample_step_s,
    start_rows,
)

HEADER = "t_s,east_m,north_m,speed_mps,yaw_rate_radps"


def write(path, header, rows):
    path.write_text(header + "\n" + "\n".join(",".join(map(str, r)) for r in rows))
    return path


def test_read_log_rejects_missing_column(tmp_path):
    p = write(tmp_path / "a.csv", "t_s,east_m,north_m,speed_mps", [[0, 0, 0, 1]] * 3)
    with pytest.raises(ValueError, match="missing column.*yaw_rate_radps"):
        read_log(p)


def test_read_log_rejects_header_without_rows(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(HEADER + "\n\n")
    with pytest.raises(ValueError, match="no rows after the header"):
        read_log(p)


def test_read_log_rejects_one_magnetometer_column(tmp_path):
    rows = [[0.1 * k, 0, 0, 1, 0, 20] for k in range(3)]
    p = write(tmp_path / "a.csv", HEADER + ",mag_fwd_ut", rows)
    with pytest.raises(ValueError, match="need both"):
        read_log(p)


def test_read_log_puts_missing_rows_back(tmp_path):
    # two samples dropped after t = 0.2 s, stamps 10 ms off on either side
    rows = [[0.0, 0, 0, 1, 0], [0.1, 0, 0, 1, 0], [0.21, 7, 7, 1, 0.3]]
    rows += [[0.49, 9, 9, 4, 0], [0.6, 0, 0, 4, 0], [0.7, 0, 0, 4, 0]]
    log = read_log(write(tmp_path / "a.csv", HEADER, rows))
    assert np.flatnonzero(log["filled"]).tolist() == [3, 4]
    np.testing.assert_allclose(log["t_s"][2:6], [0.21, 0.303, 0.397, 0.49], atol=1e-3)
    np.testing.assert_allclose(log["speed_mps"][2:6], [1, 2, 3, 4])
    np.testing.assert_allclose(log["yaw_rate_radps"][2:6], [0.3, 0.2, 0.1, 0])
    assert np.isnan(log["east_m"]).tolist() == log["filled"].tolist()


@pytest.mark.parametrize(
    "t_s, message",
    [
        ((0.0, 0.1, 0.2, 0.2, 0.3, 0.4), "sample step 0 s at t = 0.2 s"),
        ((0.0, 0.1, 0.2, 10.4, 10.5, 10.6), "no rows for 10.2 s after t = 0.2 s"),
    ],
)
def test_read_log_rejects_doubled_rows_and_long_gaps(tmp_path, t_s, message):
    p = write(tmp_path / "a.csv", HEADER, [[t, 0, 0, 1, 0] for t in t_s])
    with pytest.raises(ValueError, match=message):
        read_log(p)


def test_read_log_accepts_jittered_steps(tmp_path):
    rows = [[t, 0, 0, 1, 0] for t in (0.0, 0.11, 0.2, 0.28, 0.4)]
    p = write(tmp_path / "a.csv", HEADER, rows)
    assert sample_step_s(read_log(p)) == pytest.approx(0.1)


def test_read_log_rejects_empty_cell(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(HEADER + "\n0,0,0,1,0\n0.1,0,,1,0\n0.2,0,0,1,0\n")
    with pytest.raises(ValueError, match="line 3"):
        read_log(p)


def test_alarm_intervals_merges_alarms_closer_than_gap():
    t_s = np.arange(100) * 1.0
    alarms = np.zeros(100, dtype=bool)
    alarms[[10, 30, 45, 80]] = True
    # 10 -> 30 -> 45 are 20 and 15 s apart, 45 -> 80 is 35 s
    assert alarm_intervals(t_s, alarms, 30.0) == [(10.0, 45.0, 3), (80.0, 80.0, 1)]
    assert alarm_intervals(t_s, alarms, 15.0) == [
        (10.0, 10.0, 1),
        (30.0, 30.0, 1),
        (45.0, 45.0, 1),
        (80.0, 80.0, 1),
    ]
    assert alarm_intervals(t_s, np.zeros(100, dtype=bool), 30.0) == []


def test_detect_finds_sideways_drag_in_simulated_log(tmp_path, capsys):
    log = str(tmp_path / "log.csv")
    common = ["--duration-s", "300", "--seed", "1"]
    attack = ["--attack", "drag-across", "--size", "0.2"]
    main(["simulate", log, *common])
    assert main(["detect", log]) == 0
    main(["simulate", log, *common, *attack])
    capsys.readouterr()
    assert main(["detect", log]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert "magnetometer" in lines[0]
    # the attack starts at 60 s; CUSUM needs about 10 s at 0.2 m/s
    first_s = float(lines[1].split()[1])
    assert 60.0 < first_s < 90.0
    assert "across" in lines[1]


def test_detect_out_has_one_row_per_sample(tmp_path):
    log, out = tmp_path / "log.csv", tmp_path / "steps.csv"
    main(["simulate", str(log), "--duration-s", "30", "--no-mag"])
    main(["detect", str(log), "--out", str(out)])
    header = out.read_text().splitlines()[0]
    assert header == "t_s,nis,nu_along,nu_across,nu_speed,alarm"
    steps = np.loadtxt(out, delimiter=",", skiprows=1)
    assert steps.shape == (300, 6)
    # filter starts at the end of the 5 s heading fit
    assert np.isnan(steps[:50, 1]).all() and np.isfinite(steps[50:, 1]).all()


def test_detect_exits_2_when_out_cannot_be_written(tmp_path, capsys):
    log = tmp_path / "log.csv"
    main(["simulate", str(log), "--duration-s", "30"])
    before = log.read_text()
    assert main(["detect", str(log), "--out", str(tmp_path / "no" / "o.csv")]) == 2
    assert "No such file" in capsys.readouterr().err
    assert main(["detect", str(log), "--out", str(log)]) == 2
    assert "overwrite the log" in capsys.readouterr().err
    assert log.read_text() == before


def test_detect_out_keeps_unix_times_apart(tmp_path):
    log, out = tmp_path / "log.csv", tmp_path / "steps.csv"
    main(["simulate", str(log), "--duration-s", "30"])
    head, *rows = [r.split(",") for r in log.read_text().splitlines()]
    for r in rows:
        r[0] = f"{1766700000 + float(r[0]):.1f}"
    write(log, ",".join(head), rows)
    main(["detect", str(log), "--out", str(out)])
    lines = out.read_text().splitlines()[1:]
    assert [ln.split(",")[0] for ln in lines] == [r[0].removesuffix(".0") for r in rows]


def test_detect_reports_bad_log_with_status_2(tmp_path, capsys):
    p = write(tmp_path / "a.csv", "t_s,east_m", [[0, 0]])
    assert main(["detect", str(p)]) == 2
    assert "missing column" in capsys.readouterr().err


def test_read_log_keeps_empty_gnss_cells_as_nan(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(HEADER + "\n0,1,2,1,0\n0.1,,,1,0\n0.2,3,4,1,0\n")
    log = read_log(p)
    np.testing.assert_array_equal(log["east_m"], [1.0, np.nan, 3.0])
    np.testing.assert_array_equal(log["north_m"], [2.0, np.nan, 4.0])


def test_read_log_rejects_empty_speed_cell(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(HEADER + "\n0,1,2,1,0\n0.1,,,,0\n0.2,3,4,1,0\n")
    with pytest.raises(ValueError, match="line 3"):
        read_log(p)


def test_read_log_rejects_half_a_magnetometer_reading(tmp_path):
    p = tmp_path / "a.csv"
    head = HEADER + ",mag_fwd_ut,mag_left_ut"
    p.write_text(head + "\n0,1,2,1,0,3,20\n0.1,,,1,0,,20\n0.2,3,4,1,0,,\n")
    with pytest.raises(ValueError, match="line 3 has only one of mag_fwd_ut"):
        read_log(p)


def test_read_log_ignores_other_columns(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("mode," + HEADER + ",hdop\nauto,0,1,2,1,0,\nauto,0.1,3,4,1,0,0.9\n")
    log = read_log(p)
    assert set(log) == {"filled", *HEADER.split(",")}
    np.testing.assert_array_equal(log["t_s"], [0.0, 0.1])
    np.testing.assert_array_equal(log["north_m"], [2.0, 4.0])


def test_read_log_accepts_byte_order_mark(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(HEADER + "\n0,1,2,1,0\n0.1,3,4,1,0\n", encoding="utf-8-sig")
    np.testing.assert_array_equal(read_log(p)["t_s"], [0.0, 0.1])


def test_read_log_skips_comments_and_blank_lines(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(f"# run 12\n\n{HEADER}\n0,1,2,1,0\n# pull starts\n0.1,3,4,1,0\n")
    np.testing.assert_array_equal(read_log(p)["east_m"], [1.0, 3.0])


@pytest.mark.parametrize("header", ["# " + HEADER, HEADER.replace("t_s", '"t_s"')])
def test_read_log_takes_header_as_numpy_or_a_spreadsheet_writes_it(tmp_path, header):
    p = write(tmp_path / "a.csv", header, [[0, 1, 2, 1, 0], [0.1, 3, 4, 1, 0]])
    np.testing.assert_array_equal(read_log(p)["t_s"], [0.0, 0.1])


@pytest.mark.parametrize(
    "row, message",
    [
        ("0.2,x,0,1,0", "non-finite value on line 6"),
        ("0.2,,0,1,0", "line 6 has only one of east_m, north_m"),
        ("0.2,0,0,1", "4 values on line 6, header has 5"),
    ],
)
def test_bad_row_is_named_by_its_line_in_the_file(tmp_path, row, message):
    p = tmp_path / "a.csv"
    p.write_text(f"# run 12\n{HEADER}\n0,0,0,1,0\n\n0.1,0,0,1,0\n{row}\n")
    with pytest.raises(ValueError, match=message):
        read_log(p)


def test_read_log_keeps_a_hash_inside_a_text_column(tmp_path):
    rows = [["bay #2", 0.1 * k, 0, 0, 1, 0] for k in range(3)]
    p = write(tmp_path / "a.csv", "place," + HEADER, rows)
    assert len(read_log(p)["t_s"]) == 3


def test_read_log_rejects_log_without_fixes(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(HEADER + "\n0,,,1,0\n0.1,,,1,0\n")
    with pytest.raises(ValueError, match="no GNSS fixes"):
        read_log(p)


def test_detect_finds_sideways_drag_with_one_hz_fixes(tmp_path, capsys):
    log = str(tmp_path / "log.csv")
    common = ["--duration-s", "300", "--seed", "1", "--gnss-hz", "1"]
    main(["simulate", log, *common])
    rows = (tmp_path / "log.csv").read_text().splitlines()[1:]
    assert sum(r.split(",")[1] == "" for r in rows) == 2700
    assert main(["detect", log]) == 0
    main(["simulate", log, *common, "--attack", "drag-across", "--size", "0.2"])
    capsys.readouterr()
    assert main(["detect", log]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert "GNSS 1 Hz" in lines[0]
    first_s = float(lines[1].split()[1])
    assert 60.0 < first_s < 120.0


@pytest.mark.parametrize("seed", ["3", "29"])
def test_detect_starts_on_two_hz_fixes(tmp_path, seed):
    # with a 5 s window the start heading sd was over the filter's 0.2 rad
    # on these seeds and detect gave up with status 2
    log = str(tmp_path / "log.csv")
    main(["simulate", log, "--duration-s", "60", "--seed", seed, "--gnss-hz", "2"])
    assert main(["detect", log]) == 0


def blank_first_fixes(path, until_s):
    head, *rows = [r.split(",") for r in path.read_text().splitlines()]
    for r in rows:
        if float(r[0]) < until_s:
            r[1] = r[2] = ""
    return write(path, ",".join(head), rows)


def test_detect_starts_at_the_first_fix(tmp_path, capsys):
    p = tmp_path / "log.csv"
    attack = ["--attack", "drag-across", "--size", "0.2"]
    main(["simulate", str(p), "--duration-s", "120", "--seed", "1", *attack])
    late = read_log(blank_first_fixes(p, 12.0))
    args = build_parser().parse_args(["detect", str(p)])
    nis_late, nu_late, alarms_late = detect(late, args)
    # same as a log that was only switched on at 12 s, up to the rounding of
    # the median sample step
    cut = {name: col[120:] for name, col in late.items()}
    nis_cut, nu_cut, alarms_cut = detect(cut, args)
    assert len(nis_late) == 1200 and alarms_cut.any()
    np.testing.assert_allclose(nis_late[120:], nis_cut, atol=1e-6)
    np.testing.assert_allclose(nu_late[120:], nu_cut, atol=1e-6)
    np.testing.assert_array_equal(alarms_late[120:], alarms_cut)
    assert np.isnan(nis_late[:120]).all() and not alarms_late[:120].any()
    capsys.readouterr()
    assert main(["detect", str(p)]) == 1
    assert "fixes checked from 17.0 s" in capsys.readouterr().out.splitlines()[1]


def test_hard_iron_hold_time_counts_from_the_log_start_with_a_late_fix(tmp_path):
    p = tmp_path / "log.csv"
    main(["simulate", str(p), "--duration-s", "60", "--seed", "3"])
    log = read_log(blank_first_fixes(p, 12.0))
    _, free, _ = detect(log, build_parser().parse_args(["detect", "a"]))
    hold = ["--hard-iron-hold-s", "30"]
    _, held, _ = detect(log, build_parser().parse_args(["detect", "a", *hold]))
    before = log["t_s"] <= 30.0 + 1e-9
    np.testing.assert_array_equal(free[before], held[before])
    # 1 s later the held offset shows; 12 s later would be a hold at 42 s
    soon = ~before & (log["t_s"] < 31.0)
    assert not np.allclose(free[soon], held[soon])


def test_detect_refuses_log_whose_only_fix_is_the_last_row(tmp_path, capsys):
    p = tmp_path / "log.csv"
    main(["simulate", str(p), "--duration-s", "30"])
    blank_first_fixes(p, 29.85)
    assert main(["detect", str(p)]) == 2
    assert "1 samples with GNSS running" in capsys.readouterr().err


def test_detect_waits_for_a_parked_vehicle_to_move(tmp_path, capsys):
    p = str(tmp_path / "log.csv")
    drag = ["--attack", "drag-across", "--size", "0.2", "--attack-start-s", "100"]
    common = ["--duration-s", "200", "--parked-s", "40", "--seed", "1"]
    main(["simulate", p, *common])
    assert main(["detect", p]) == 0
    line = capsys.readouterr().out.splitlines()[1]
    # up to 1 s early: the first 1 s of wheel speed that averages above noise
    parked_s, checked_s = (float(w) for w in re.findall(r"[\d.]+(?= s)", line))
    assert 39.0 < parked_s <= 40.0
    assert checked_s == pytest.approx(parked_s + 5.0, abs=0.11)
    main(["simulate", p, *common, *drag])
    assert main(["detect", p]) == 1


def test_start_window_skips_a_nudge_before_the_real_pull_away(tmp_path):
    p = str(tmp_path / "log.csv")
    main(["simulate", p, "--duration-s", "120", "--parked-s", "40", "--seed", "1"])
    log = read_log(p)
    args = build_parser().parse_args(["detect", p])
    _, k_plain, _ = start_rows(log, args)
    # 0.5 m/s for 2 s from 10 s on: movement, but 1 m of it
    log["speed_mps"][100:120] += 0.5
    assert first_movement(log["speed_mps"], 0.1, 0.05) < 100
    _, k_nudged, _ = start_rows(log, args)
    assert abs(k_nudged - k_plain) <= 20
    assert np.isfinite(detect(log, args)[0][k_nudged + 50 :]).all()


def test_simulate_writes_stops(tmp_path):
    p = str(tmp_path / "log.csv")
    sim = ["simulate", p, "--duration-s", "300", "--seed", "1"]
    main([*sim, "--stops-per-min", "2", "--stop-s", "20"])
    speed_mps = read_log(p)["speed_mps"]
    # the mean over 1 s has sd 0.016 m/s, and this seed drives at over 1 m/s
    mean_mps = np.convolve(speed_mps, np.ones(10) / 10, "valid")
    assert len(speed_mps) == 3000
    assert (np.abs(mean_mps) < 0.08).sum() > 2 * 150
    main(sim)
    assert (read_log(p)["speed_mps"] > 0.5).all()


@pytest.mark.parametrize("gnss_hz", ["10", "1"])
def test_braking_for_stops_does_not_alarm(tmp_path, gnss_hz):
    p = str(tmp_path / "log.csv")
    stops = ["--stops-per-min", "1", "--stop-accel", "2"]
    main(["simulate", p, "--seed", "2", "--gnss-hz", gnss_hz, *stops])
    log = read_log(p)
    _, _, alarms = detect(log, build_parser().parse_args(["detect", p]))
    assert not alarms.any()
    # the sd that fits driving without stops
    tight = build_parser().parse_args(["detect", p, "--accel-std", "0.2"])
    assert detect(log, tight)[2][:, 2].sum() > 10


def test_samples_taken_unevenly_do_not_alarm(tmp_path):
    # with one step length for every row the gyro turns the heading by the
    # wrong angle whenever a sample is early or late
    p = tmp_path / "log.csv"
    main(["simulate", str(p), "--seed", "2", "--jitter-s", "0.02"])
    log = read_log(p)
    parse = build_parser().parse_args
    assert not detect(log, parse(["detect", str(p)]))[2].any()
    assert detect(log, parse(["detect", str(p), "--fixed-step"]))[2].any()


def test_fixed_step_ignores_noise_on_the_stamps(tmp_path):
    p = tmp_path / "log.csv"
    main(["simulate", str(p), "--duration-s", "60"])
    log = read_log(p)
    args = build_parser().parse_args(["detect", str(p), "--fixed-step"])
    even = detect(log, args)[1]
    noise = np.random.default_rng(0).uniform(-0.02, 0.02, len(log["t_s"]))
    noise[[0, -1]] = 0.0
    noisy = detect({**log, "t_s": log["t_s"] + noise}, args)[1]
    np.testing.assert_allclose(noisy, even, rtol=1e-9)


def gap_log(rate, lost):
    n = len(rate)
    filled = np.zeros(n, dtype=bool)
    filled[lost] = True
    return {"t_s": 0.1 * np.arange(n), "yaw_rate_radps": rate, "filled": filled}


def test_gap_noise_is_what_the_line_misses_elsewhere_in_the_log():
    args = build_parser().parse_args(["detect", "x", "--gyro-std", "0"])
    lost = [100, 200, 201, 202, 203]
    # a line misses nothing of a steadily tightening turn
    accel_std, gyro_std = gap_noise(gap_log(np.linspace(0, 0.5, 1000), lost), args)
    assert np.max(gyro_std) < 1e-12
    np.testing.assert_allclose(accel_std[99:102], [2, 2, 2])
    np.testing.assert_allclose(accel_std[199:205], [2, 4, 4, 4, 4, 2])
    # white rates: m of them minus m times the mean of two, variance
    # m + m^2 / 2, spread over m rows
    rate = np.random.default_rng(0).normal(0.0, 0.1, 50_000)
    _, gyro_std = gap_noise(gap_log(rate, lost), args)
    assert gyro_std[100] == pytest.approx(0.1 * np.sqrt(1.5), rel=0.03)
    assert gyro_std[201] == pytest.approx(0.1 * np.sqrt(3.0), rel=0.03)
    assert gyro_std[99] == 0.0


def test_missing_rows_do_not_alarm_or_hide_a_drag(tmp_path, monkeypatch):
    p = str(tmp_path / "log.csv")
    sim = ["simulate", p, "--seed", "2", "--gaps-per-min", "2", "--gap-s", "2"]
    args = build_parser().parse_args(["detect", p])
    main([*sim, "--attack", "drag-across"])
    log = read_log(p)
    alarm_s = log["t_s"][detect(log, args)[2].any(axis=1)]
    assert 60.0 < alarm_s[0] < 100.0
    main(sim)
    log = read_log(p)
    # a clean log has one false alarm in 6 (10 min at about one an hour)
    assert detect(log, args)[2].sum() <= 1
    # the turns lost in the gaps, taken as known
    even = np.ones(len(log["t_s"]))
    monkeypatch.setattr(cli, "gap_noise", lambda *_: (2.0 * even, 5.5e-4 * even))
    assert detect(log, args)[2].sum() > 10


def test_detect_out_leaves_out_the_rows_it_filled(tmp_path, capsys):
    log, out = tmp_path / "log.csv", tmp_path / "steps.csv"
    main(["simulate", str(log), "--duration-s", "60"])
    head, *lines = log.read_text().splitlines()
    del lines[300:320], lines[100]
    log.write_text("\n".join([head, *lines]))
    main(["detect", str(log), "--out", str(out)])
    said = capsys.readouterr().out.splitlines()
    assert "579 samples, 59.9 s" in said[0]
    assert said[1] == "21 rows missing in 2 gap(s), up to 2.1 s between rows"
    steps = np.loadtxt(out, delimiter=",", skiprows=1)
    np.testing.assert_allclose(steps[:, 0], [float(ln.split(",")[0]) for ln in lines])
    assert np.isfinite(steps[50:, 1]).all()


def test_detect_says_when_the_vehicle_never_moves(tmp_path, capsys):
    p = str(tmp_path / "log.csv")
    main(["simulate", p, "--duration-s", "60", "--parked-s", "60"])
    assert main(["detect", p]) == 2
    assert "never shows the vehicle moving" in capsys.readouterr().err


def test_wheel_noise_of_a_parked_vehicle_is_not_movement():
    rng = np.random.default_rng(0)
    # 10 h at 10 Hz; the mean over 1 s has sd 0.05 / sqrt(10)
    noise_mps = rng.normal(0.0, 0.05, size=360_000)
    assert first_movement(noise_mps, 0.1, 0.05) is None
    # reversing out of a bay counts as movement
    noise_mps[1000:] -= 0.3
    assert 990 < first_movement(noise_mps, 0.1, 0.05) <= 1000
    # an encoder that counts no ticks reads exactly zero
    ticks_mps = np.r_[np.zeros(500), np.full(100, 0.3)]
    assert 490 < first_movement(ticks_mps, 0.1, 0.05) <= 500


def test_simulate_refuses_jitter_that_can_reorder_samples(tmp_path, capsys):
    assert main(["simulate", str(tmp_path / "a.csv"), "--jitter-s", "0.05"]) == 2
    assert "out of order" in capsys.readouterr().err


def test_simulate_keeps_jittered_times_in_long_logs(tmp_path):
    p = tmp_path / "log.csv"
    main(["simulate", str(p), "--duration-s", "1100", "--jitter-s", "0.02"])
    t_s = np.genfromtxt(p, delimiter=",", names=True)["t_s"]
    off_10ms = np.abs(t_s * 100 - np.round(t_s * 100))
    # uniform between two 10 ms marks, so 0.25 on average; 0 if rounded
    assert np.mean(off_10ms[t_s > 1000]) == pytest.approx(0.25, abs=0.03)


def test_simulate_exits_2_on_a_length_or_path_it_cannot_write(tmp_path, capsys):
    assert main(["simulate", str(tmp_path / "a.csv"), "--duration-s", "0.05"]) == 2
    assert "under two samples" in capsys.readouterr().err
    assert main(["simulate", str(tmp_path / "no" / "a.csv"), "--duration-s", "5"]) == 2
    assert "No such file" in capsys.readouterr().err


def test_simulate_gaps_only_take_rows_out(tmp_path):
    full, gaps = tmp_path / "full.csv", tmp_path / "gaps.csv"
    common = ["--duration-s", "300", "--slip-per-min", "1"]
    main(["simulate", str(full), *common])
    main(["simulate", str(gaps), *common, "--gaps-per-min", "2", "--gap-s", "0.5"])
    full, gaps = full.read_text().splitlines(), gaps.read_text().splitlines()
    assert set(gaps) < set(full)
    assert gaps[:2] == full[:2]
    lost = [ln not in set(gaps) for ln in full]
    # every stretch is 5 rows, or more where two overlap or 1 to 4 at the end
    runs = [len(r) for r in re.findall("1+", "".join("01"[b] for b in lost))]
    assert 4 <= len(runs) <= 18 and min(runs[:-1]) == 5


def test_simulate_refuses_gnss_rate_that_does_not_divide_10_hz(tmp_path, capsys):
    assert main(["simulate", str(tmp_path / "a.csv"), "--gnss-hz", "3"]) == 2
    assert "does not divide" in capsys.readouterr().err


@pytest.mark.parametrize(
    "option",
    [
        ["detect", "--field-ut", "0"],
        ["detect", "--gnss-corr-time-s", "0"],
        ["detect", "--gnss-std", "nan"],
        ["detect", "--threshold", "-5"],
        ["detect", "--drift", "-0.1"],
        ["detect", "--hard-iron-hold-s", "inf"],
        ["detect", "--declination-deg", "181"],
        ["simulate", "--declination-deg", "nan"],
        ["simulate", "--gnss-hz", "0"],
    ],
)
def test_sensor_options_out_of_range_name_the_option(option, capsys):
    with pytest.raises(SystemExit) as e:
        main([option[0], "a.csv", *option[1:]])
    assert e.value.code == 2
    assert f"argument {option[1]}: {option[2]} is not" in capsys.readouterr().err


def test_zero_switches_off_the_optional_filter_states():
    off = ["--wheel-scale-std", "--gyro-offset-std-dps", "--hard-iron-std-ut"]
    args = build_parser().parse_args(["detect", "a.csv", *(f"{o}=0" for o in off)])
    assert args.wheel_scale_std == args.gyro_offset_std_dps == 0
    assert args.hard_iron_std_ut == 0


def test_declination_alarms_a_clean_log_until_detect_is_told(tmp_path, capsys):
    p = str(tmp_path / "log.csv")
    site = ["--declination-deg", "-12"]
    main(["simulate", p, "--seed", "1", "--hard-iron-ut", "2", *site])
    assert main(["detect", p]) == 1
    assert main(["detect", p, *site]) == 0
    # the right size with the wrong sign is worse than nothing
    assert main(["detect", p, "--declination-deg", "12"]) == 1


def test_position_drift_sets_only_along_and_across():
    args = build_parser().parse_args(["detect", "a.csv", "--drift", "0.6"])
    np.testing.assert_array_equal(column_drifts(args, 4), [0.6, 0.6, 0.6, 0.6])
    small = ["--drift", "0.6", "--position-drift", "0.3"]
    args = build_parser().parse_args(["detect", "a.csv", *small])
    np.testing.assert_array_equal(column_drifts(args, 3), [0.3, 0.3, 0.6])


def test_heading_drift_sets_only_the_heading_column():
    large = ["--drift", "0.6", "--heading-drift", "1.2"]
    args = build_parser().parse_args(["detect", "a.csv", *large])
    np.testing.assert_array_equal(column_drifts(args, 4), [0.6, 0.6, 0.6, 1.2])
    # no magnetometer, no heading column
    np.testing.assert_array_equal(column_drifts(args, 3), [0.6, 0.6, 0.6])


def test_default_threshold_follows_the_gnss_rate_of_the_log():
    def threshold(every, *extra):
        # 0.1 s rows with a fix on every `every`-th one
        t_s = np.arange(200) * 0.1
        east_m = np.where(np.arange(200) % every == 0, 0.0, np.nan)
        args = build_parser().parse_args(["detect", "a.csv", *extra])
        return cusum_threshold({"t_s": t_s, "east_m": east_m}, args)

    assert threshold(1) == pytest.approx(18.25)
    assert threshold(2) == pytest.approx(17.0)
    assert threshold(10) == pytest.approx(13.5)
    # 2 Hz: 13.5 + 3.5 * log(2) / log(5)
    assert threshold(5) == pytest.approx(15.007, abs=1e-3)
    # 0.5 Hz is outside the measured range and takes the 1 Hz value
    assert threshold(20) == pytest.approx(13.5)
    assert threshold(10, "--threshold", "9") == 9.0


def test_default_drift_finds_slow_drag_that_half_an_sd_misses(tmp_path, capsys):
    log = str(tmp_path / "log.csv")
    common = ["--duration-s", "300", "--seed", "1", "--gnss-hz", "1"]
    half = ["--drift", "0.5", "--threshold", "10.5"]
    main(["simulate", log, *common])
    assert main(["detect", log]) == 0
    main(["simulate", log, *common, "--attack", "drag-across", "--size", "0.05"])
    assert main(["detect", log, *half]) == 0
    capsys.readouterr()
    assert main(["detect", log]) == 1
    assert "(across 1)" in capsys.readouterr().out.splitlines()[1]


def test_simulate_adds_correlated_gnss_error_to_the_fixes_only(tmp_path):
    a, b = str(tmp_path / "a.csv"), str(tmp_path / "b.csv")
    common = ["--duration-s", "60", "--seed", "4"]
    main(["simulate", a, *common])
    main(["simulate", b, *common, "--gnss-corr-std", "2", "--gnss-corr-time-s", "30"])
    la, lb = read_log(a), read_log(b)
    # the same white draws, so the difference is the slow error alone:
    # correlation exp(-0.1 / 30) between rows
    diff = lb["east_m"] - la["east_m"]
    assert np.std(diff) > 0.3
    assert np.corrcoef(diff[:-1], diff[1:])[0, 1] > 0.95
    for col in ("t_s", "speed_mps", "yaw_rate_radps", "mag_fwd_ut"):
        np.testing.assert_array_equal(la[col], lb[col])


def test_detect_models_correlated_gnss_error_when_told(tmp_path, capsys):
    log = str(tmp_path / "log.csv")
    wander = ["--gnss-std", "0.5", "--gnss-corr-std", "2.06"]
    main(["simulate", log, "--duration-s", "300", "--seed", "1", *wander])
    # taken as white noise of the 2.12 m total, the wander alarms. Seed 2
    # is not used: modelled, it has one ordinary heading alarm at 110 s
    assert main(["detect", log, "--gnss-std", "2.12"]) == 1
    capsys.readouterr()
    assert main(["detect", log, *wander]) == 0
    assert capsys.readouterr().out.splitlines()[1] == "no alarms"


def test_hard_iron_hold_changes_innovations_only_after_hold_time(tmp_path):
    log = str(tmp_path / "log.csv")
    main(["simulate", log, "--duration-s", "60", "--seed", "3"])
    data = read_log(log)
    _, free, _ = detect(data, build_parser().parse_args(["detect", log]))
    held_args = build_parser().parse_args(["detect", log, "--hard-iron-hold-s", "30"])
    _, held, _ = detect(data, held_args)
    # the innovation at a step comes before its update, so the first one
    # that can differ is the step after the hold
    before = data["t_s"] <= 30.0 + 1e-9
    np.testing.assert_array_equal(free[before], held[before])
    assert not np.allclose(free[~before], held[~before])


def test_hard_iron_hold_needs_offset_states(tmp_path, capsys):
    log = str(tmp_path / "log.csv")
    main(["simulate", log, "--duration-s", "30", "--no-mag"])
    assert main(["detect", log, "--hard-iron-hold-s", "20"]) == 2
    assert "--hard-iron-hold-s needs" in capsys.readouterr().err
    main(["simulate", log, "--duration-s", "30"])
    hold = ["--hard-iron-hold-s", "20", "--hard-iron-std-ut", "0"]
    assert main(["detect", log, *hold]) == 2


def test_simulated_wheel_slip_changes_only_the_speed_column(tmp_path):
    common = ["--duration-s", "120", "--seed", "4"]
    main(["simulate", str(tmp_path / "a.csv"), *common])
    main(["simulate", str(tmp_path / "b.csv"), *common, "--slip-per-min", "0"])
    main(["simulate", str(tmp_path / "c.csv"), *common, "--slip-per-min", "3"])
    a, b, c = (read_log(tmp_path / f"{n}.csv") for n in "abc")
    for col in a:
        np.testing.assert_array_equal(a[col], b[col])
        if col != "speed_mps":
            np.testing.assert_array_equal(a[col], c[col])
    ratio = c["speed_mps"] / a["speed_mps"]
    slipping = ~np.isclose(ratio, 1.0)
    # 0.2 of the true speed on a reading with 0.05 m/s noise
    assert 0.03 < slipping.mean() < 0.4
    assert np.all(np.abs(ratio[slipping] - 1.2) < 0.06)


def test_detect_learns_wrong_wheel_radius(tmp_path, capsys):
    log = str(tmp_path / "log.csv")
    main(["simulate", log, "--duration-s", "300", "--wheel-scale-error", "0.02"])
    assert main(["detect", log, "--wheel-scale-std", "0"]) == 1
    assert "along" in capsys.readouterr().out
    assert main(["detect", log]) == 0
