import numpy as np
import pytest

from spoofdet.attacks import drag_across_track, drag_off, jump
from spoofdet.kf import (
    fit_start_heading,
    mag_heading,
    mag_heading_model,
    run_gnss_filter,
    run_gnss_odo_filter,
    run_gnss_odo_gyro_filter,
    unicycle_predict,
)
from spoofdet.nis import nis_threshold
from spoofdet.sim import (
    Trajectory,
    add_stops,
    gnss_correlated_error,
    gnss_fixes,
    gyro_yaw_rate,
    jitter_times,
    magnetometer,
    simulate_in_room,
    simulate_trajectory,
    start_parked,
    wheel_slip,
    wheel_speed,
)

DT_S, ACC_STD, GNSS_STD = 0.1, 0.2, 1.5
SPEED_STD = 0.05
GYRO_STD = 5.5e-4
FIELD_UT, MAG_NOISE_UT = 25.0, 0.6
MAG_STD = MAG_NOISE_UT / FIELD_UT  # rad, small-angle


@pytest.fixture
def rng():
    return np.random.default_rng(3)


def test_mean_nis_of_matched_filter_is_measurement_dim(rng):
    traj = simulate_trajectory(rng, 5000, DT_S, ACC_STD)
    z = gnss_fixes(rng, traj, GNSS_STD)
    _, nis_vals = run_gnss_filter(z, DT_S, ACC_STD, GNSS_STD)
    # skip the start-up transient. A matched filter's innovations are white,
    # so 4800 chi-square(2) values (sd 2) give a standard error of about 0.03
    assert np.mean(nis_vals[200:]) == pytest.approx(2.0, abs=0.12)


def test_filter_tracks_position_better_than_raw_fixes(rng):
    traj = simulate_trajectory(rng, 3000, DT_S, ACC_STD)
    z = gnss_fixes(rng, traj, GNSS_STD)
    xs, _ = run_gnss_filter(z, DT_S, ACC_STD, GNSS_STD)
    err_kf = np.sqrt(np.mean((xs[200:, :2] - traj.pos_m[200:]) ** 2))
    err_raw = np.sqrt(np.mean((z[200:] - traj.pos_m[200:]) ** 2))
    assert err_kf < 0.6 * err_raw


def test_position_jump_trips_the_gate_on_the_step_it_lands(rng):
    traj = simulate_trajectory(rng, 600, DT_S, ACC_STD)
    z = jump(gnss_fixes(rng, traj, GNSS_STD), traj.t_s, 30.0, (15.0, 0.0))
    _, nis_vals = run_gnss_filter(z, DT_S, ACC_STD, GNSS_STD)
    k = int(np.argmax(traj.t_s >= 30.0))
    assert nis_vals[k] > nis_threshold(2, 0.01)


def test_drag_off_is_zero_before_start_and_linear_after():
    t_s = np.arange(0.0, 10.0, 1.0)
    z = drag_off(np.zeros((10, 2)), t_s, 4.0, 0.5, direction=(0.0, 2.0))
    np.testing.assert_allclose(z[:5], 0.0)
    np.testing.assert_allclose(z[:, 1], 0.5 * np.clip(t_s - 4.0, 0, None))
    np.testing.assert_allclose(z[:, 0], 0.0)


def test_trajectory_without_accel_noise_is_a_straight_line(rng):
    traj = simulate_trajectory(rng, 101, 0.1, 0.0, vel0_mps=(2.0, -1.0))
    np.testing.assert_allclose(traj.pos_m[-1], [20.0, -10.0], atol=1e-9)


def test_parked_start_runs_into_the_trajectory_behind_it(rng):
    traj = simulate_trajectory(rng, 200, DT_S, ACC_STD, vel0_mps=(-1.0, 1.0))
    full = start_parked(traj, 30.0, accel_mps2=0.5)
    n_new = len(full.t_s) - 200
    # sqrt(2) m/s at 0.5 m/s^2 is 2.83 s: 28 rows on the way, DT_S = 0.1
    assert n_new == 300 + 28
    np.testing.assert_array_equal(full.pos_m[n_new:], traj.pos_m)
    np.testing.assert_allclose(np.diff(full.t_s), DT_S)
    np.testing.assert_allclose(full.pos_m[:300], full.pos_m[[0]].repeat(300, 0))
    # v^2 / (2 a) = 2 m along (-1, 1), to one step
    moved_m = full.pos_m[n_new] - full.pos_m[0]
    np.testing.assert_allclose(moved_m, [-np.sqrt(2), np.sqrt(2)], atol=0.1)
    # facing the way it leaves, so no yaw rate at the pull-away
    yaw_rate = gyro_yaw_rate(rng, full, gyro_std_radps=0.0)
    np.testing.assert_allclose(yaw_rate[: n_new + 1], 0.0, atol=1e-9)


def test_stops_brake_stand_and_pull_away_at_the_given_rates(rng):
    traj = simulate_trajectory(rng, 6000, DT_S, 0.0, vel0_mps=(1.2, 1.6))
    full = add_stops(rng, traj, per_min=1.0, stop_s=10.0, accel_mps2=0.5)
    speed = np.linalg.norm(full.vel_mps, axis=1)
    np.testing.assert_allclose(np.abs(np.diff(speed)).max(), 0.5 * DT_S)
    standing = speed < 1e-6
    first = np.flatnonzero(np.diff(standing.astype(int)) == 1) + 1
    last = np.flatnonzero(np.diff(standing.astype(int)) == -1)
    n_done = len(last)
    # about 600 / (60 + 10 + 2 * 4) = 7.7 stops
    assert 3 <= n_done <= 14
    np.testing.assert_allclose(last - first[:n_done] + 1, 100, atol=1)
    # v^2 / (2 a) = 4 m to brake from 2 m/s, which takes 4 s
    braked_m = np.linalg.norm(full.pos_m[first] - full.pos_m[first - 40], axis=1)
    np.testing.assert_allclose(braked_m, 4.0, atol=0.1)


def test_stops_keep_the_path_and_the_heading(rng):
    traj = simulate_trajectory(rng, 3000, DT_S, ACC_STD)
    full = add_stops(rng, traj, per_min=2.0)
    np.testing.assert_array_equal(full.t_s, traj.t_s)
    # every position lies on the old path: within half a step of an old row
    gap_m = [np.linalg.norm(traj.pos_m - p, axis=1).min() for p in full.pos_m]
    step_m = np.linalg.norm(np.diff(traj.pos_m, axis=0), axis=1).max()
    assert max(gap_m) < 0.51 * step_m
    # position is the integral of velocity
    dr_m = np.cumsum(0.5 * (full.vel_mps[1:] + full.vel_mps[:-1]) * DT_S, axis=0)
    np.testing.assert_allclose(full.pos_m[1:] - full.pos_m[0], dr_m, atol=0.05)
    # standing still does not turn the vehicle
    standing = np.linalg.norm(full.vel_mps, axis=1) < 1e-6
    yaw_rate = gyro_yaw_rate(rng, full, gyro_std_radps=0.0)
    both = standing[1:] & standing[:-1]
    assert both.sum() > 100
    np.testing.assert_allclose(yaw_rate[1:][both], 0.0, atol=1e-6)


def test_mean_nis_of_matched_gnss_odo_filter_is_three(rng):
    traj = simulate_trajectory(rng, 5000, DT_S, ACC_STD)
    speed = wheel_speed(rng, traj, SPEED_STD)
    z = gnss_fixes(rng, traj, GNSS_STD)
    _, nis_vals = run_gnss_odo_filter(z, speed, DT_S, ACC_STD, GNSS_STD, SPEED_STD)
    # from 5 s on, the same settle time the experiments use. Without the
    # heading check the start-up error lasts about 30 s and this fails.
    # 4950 chi-square(3) values (sd 2.45): standard error about 0.035
    assert np.mean(nis_vals[50:]) == pytest.approx(3.0, abs=0.15)


def test_odometry_waits_until_heading_is_known(rng):
    traj = simulate_trajectory(rng, 100, DT_S, ACC_STD)
    speed = wheel_speed(rng, traj, SPEED_STD)
    z = gnss_fixes(rng, traj, GNSS_STD)
    _, nis_vals = run_gnss_odo_filter(z, speed, DT_S, ACC_STD, GNSS_STD, SPEED_STD)
    # the filter starts with zero velocity and 5 m/s sd, so the first steps
    # cannot have a heading
    assert np.all(np.isnan(nis_vals[:5]))
    assert not np.any(np.isnan(nis_vals[60:]))


def test_wheel_speed_exposes_drag_off_that_gnss_alone_misses(rng):
    traj = simulate_trajectory(rng, 900, DT_S, ACC_STD)
    speed = wheel_speed(rng, traj, SPEED_STD)
    k0 = 300
    z = drag_off(gnss_fixes(rng, traj, GNSS_STD), traj.t_s, 30.0, 1.0, traj.vel_mps[k0])
    _, nis_g = run_gnss_filter(z, DT_S, ACC_STD, GNSS_STD)
    _, nis_o = run_gnss_odo_filter(z, speed, DT_S, ACC_STD, GNSS_STD, SPEED_STD)
    late = slice(k0 + 100, None)  # from 10 s after onset
    assert np.mean(nis_g[late] > nis_threshold(2, 0.01)) < 0.05
    assert np.mean(nis_o[late] > nis_threshold(3, 0.01)) > 0.5


def test_noise_free_gyro_integrates_to_the_heading(rng):
    traj = simulate_trajectory(rng, 500, DT_S, ACC_STD)
    rate = gyro_yaw_rate(rng, traj, 0.0)
    psi = np.unwrap(np.arctan2(traj.vel_mps[:, 1], traj.vel_mps[:, 0]))
    np.testing.assert_allclose(psi[0] + np.cumsum(rate * DT_S), psi, atol=1e-9)


def test_start_heading_fit_is_exact_on_a_noise_free_turn():
    # 5 s at 1.5 m/s while turning 0.4 rad/s: two radians of turn, where a
    # straight-line fit to the fixes would be far off
    n, speed, rate = 50, 1.5, 0.4
    psi = 0.3 + rate * DT_S * np.arange(n)
    step = speed * DT_S * np.column_stack([np.cos(psi), np.sin(psi)])
    fixes = np.r_[np.zeros((1, 2)), np.cumsum(step[:-1], axis=0)] + (10.0, -4.0)
    pos, psi_end, _, scale = fit_start_heading(
        fixes, np.full(n, speed), np.r_[0.0, np.full(n - 1, rate)], DT_S, GNSS_STD
    )
    np.testing.assert_allclose(pos, fixes[-1], atol=1e-9)
    assert psi_end == pytest.approx(psi[-1], abs=1e-9)
    assert scale == pytest.approx(1.0, abs=1e-9)


def gnss_odo_gyro(rng, n_steps, attack=None):
    traj = simulate_trajectory(rng, n_steps, DT_S, ACC_STD)
    speed = wheel_speed(rng, traj, SPEED_STD)
    rate = gyro_yaw_rate(rng, traj, GYRO_STD)
    z = gnss_fixes(rng, traj, GNSS_STD)
    if attack is not None:
        z = attack(z, traj)
    return traj, z, speed, rate


def test_uneven_steps_keep_the_heading_when_the_filter_is_told(rng):
    traj = jitter_times(rng, simulate_trajectory(rng, 1500, DT_S, ACC_STD), 0.02)
    psi = np.unwrap(np.arctan2(traj.vel_mps[:, 1], traj.vel_mps[:, 0]))
    speed, rate = wheel_speed(rng, traj, 0.0), gyro_yaw_rate(rng, traj, 0.0)
    step_s = np.diff(traj.t_s, prepend=traj.t_s[0])
    # a loose GNSS sd leaves the heading after the start to the gyro
    err = {}
    for name, dt_s in (("stamps", step_s), ("mean", DT_S)):
        xs, _, _ = run_gnss_odo_gyro_filter(
            traj.pos_m, speed, rate, dt_s, ACC_STD, 1.0, SPEED_STD, GYRO_STD
        )
        err[name] = np.std(xs[50:, 2] - psi[50:])
    assert err["stamps"] < 1e-3
    assert err["mean"] > 5 * err["stamps"]


def test_mean_nis_of_matched_gnss_odo_gyro_filter_is_three(rng):
    _, z, speed, rate = gnss_odo_gyro(rng, 5000)
    _, nis_vals, _ = run_gnss_odo_gyro_filter(
        z, speed, rate, DT_S, ACC_STD, GNSS_STD, SPEED_STD, GYRO_STD
    )
    assert np.all(np.isnan(nis_vals[:50]))
    # 4950 chi-square(3) values from 5 s on: standard error about 0.035
    assert np.mean(nis_vals[50:]) == pytest.approx(3.0, abs=0.15)


def test_gyro_exposes_sideways_drag_off_that_speed_alone_misses(rng):
    k0 = 300

    def sideways(z, traj):
        v = traj.vel_mps[k0]
        return drag_off(z, traj.t_s, 30.0, 1.0, (-v[1], v[0]))

    _, z, speed, rate = gnss_odo_gyro(rng, 900, sideways)
    _, nis_o = run_gnss_odo_filter(z, speed, DT_S, ACC_STD, GNSS_STD, SPEED_STD)
    _, nis_y, _ = run_gnss_odo_gyro_filter(
        z, speed, rate, DT_S, ACC_STD, GNSS_STD, SPEED_STD, GYRO_STD
    )
    late = slice(k0 + 100, None)
    gate = nis_threshold(3, 0.01)
    assert np.mean(nis_o[late] > gate) < 0.5
    assert np.mean(nis_y[late] > gate) > 0.5


def test_gyro_filter_refuses_to_start_without_a_heading(rng):
    traj = simulate_trajectory(rng, 100, DT_S, 0.0, vel0_mps=(0.1, 0.0))
    z = gnss_fixes(rng, traj, GNSS_STD)
    speed = wheel_speed(rng, traj, SPEED_STD)
    rate = gyro_yaw_rate(rng, traj, GYRO_STD)
    with pytest.raises(ValueError, match="not moved far enough"):
        run_gnss_odo_gyro_filter(
            z, speed, rate, DT_S, 0.0, GNSS_STD, SPEED_STD, GYRO_STD
        )


def test_track_frame_innovations_are_standard_normal_when_matched(rng):
    _, z, speed, rate = gnss_odo_gyro(rng, 5000)
    _, _, y = run_gnss_odo_gyro_filter(
        z, speed, rate, DT_S, ACC_STD, GNSS_STD, SPEED_STD, GYRO_STD
    )
    assert np.all(np.isnan(y[:50]))
    # 4950 samples per column: standard error of the mean about 0.014
    np.testing.assert_allclose(np.mean(y[50:], axis=0), 0.0, atol=0.06)
    np.testing.assert_allclose(np.std(y[50:], axis=0), 1.0, atol=0.06)


def test_sideways_drag_off_leans_the_across_track_innovation(rng):
    k0 = 300

    def left(z, traj):
        v = traj.vel_mps[k0]
        return drag_off(z, traj.t_s, 30.0, 0.2, (-v[1], v[0]))

    _, z, speed, rate = gnss_odo_gyro(rng, 900, left)
    _, _, y = run_gnss_odo_gyro_filter(
        z, speed, rate, DT_S, ACC_STD, GNSS_STD, SPEED_STD, GYRO_STD
    )
    late = slice(k0 + 100, None)
    # fixes pulled to the left of travel give positive across-track values
    assert np.mean(y[late, 1]) > 0.5
    assert abs(np.mean(y[late, 0])) < 0.3


def test_gyro_offset_is_added_to_every_sample():
    traj = simulate_trajectory(np.random.default_rng(1), 200, DT_S, ACC_STD)
    rate0 = gyro_yaw_rate(np.random.default_rng(2), traj, GYRO_STD)
    rate1 = gyro_yaw_rate(np.random.default_rng(2), traj, GYRO_STD, bias_radps=0.02)
    np.testing.assert_allclose(rate1 - rate0, 0.02, atol=1e-12)


def test_start_fit_heading_is_off_by_half_the_window_offset():
    # straight noise-free run with a gyro reading a constant offset b: the
    # dead-reckoned path curves, and the fitted final heading lands near the
    # mid-window heading, b * T / 2 off. The filter's start covariance
    # assumes this.
    n, speed, psi, b = 50, 1.5, 0.3, 0.017
    fixes = speed * DT_S * np.arange(n)[:, None] * [np.cos(psi), np.sin(psi)]
    _, psi_end, _, _ = fit_start_heading(
        fixes, np.full(n, speed), np.full(n, b), DT_S, GNSS_STD
    )
    assert psi_end - psi == pytest.approx(b * (n - 1) * DT_S / 2, rel=0.05)


def test_gyro_offset_walk_does_not_depend_on_the_step_length():
    def offset_var_after_1_s(n_steps):
        x, P = np.array([0.0, 0.0, 0.3, 2.0, 0.0]), np.zeros((5, 5))
        for _ in range(n_steps):
            x, P = unicycle_predict(x, P, 0.0, 1.0 / n_steps, 0.0, 0.0, 1e-3)
        return P[4, 4]

    assert offset_var_after_1_s(10) == pytest.approx(1e-6)
    assert offset_var_after_1_s(100) == pytest.approx(1e-6)


def test_offset_state_learns_a_one_degree_per_second_offset(rng):
    b = np.deg2rad(1.0)
    traj = simulate_trajectory(rng, 3000, DT_S, ACC_STD)
    speed = wheel_speed(rng, traj, SPEED_STD)
    rate = gyro_yaw_rate(rng, traj, GYRO_STD, bias_radps=b)
    z = gnss_fixes(rng, traj, GNSS_STD)
    args = (z, speed, rate, DT_S, ACC_STD, GNSS_STD, SPEED_STD, GYRO_STD)
    _, _, y4 = run_gnss_odo_gyro_filter(*args)
    xs, nis_vals, y5 = run_gnss_odo_gyro_filter(*args, bias_std_radps=b)
    late = slice(1200, None)  # from 120 s
    # without the state the heading runs off at 1 deg/s and the GNSS fixes
    # keep pulling it back, so across-track innovations lean hard
    assert abs(np.mean(y4[late, 1])) > 1.0
    assert abs(np.mean(y5[late, 1])) < 0.1
    assert np.mean(nis_vals[late]) == pytest.approx(3.0, abs=0.2)
    assert xs[-1, 4] == pytest.approx(b, abs=np.deg2rad(0.02))


def test_start_correlation_lets_the_first_fixes_correct_the_offset():
    # The start heading is off by b * T / 2 for an unknown offset b, so the
    # first fixes that show the heading error say something about b too.
    # 10 s in, the estimate of a 1 deg/s offset is still short by about
    # 0.57 of it on average over 200 short runs; 0.72 with no start
    # correlation and 0.97 with its sign flipped (scratch runs).
    b = np.deg2rad(1.0)
    err = []
    for seed in range(200):
        rng = np.random.default_rng(100 + seed)
        traj = simulate_trajectory(rng, 100, DT_S, ACC_STD)
        speed = wheel_speed(rng, traj, SPEED_STD)
        rate = gyro_yaw_rate(rng, traj, GYRO_STD, bias_radps=b)
        z = gnss_fixes(rng, traj, GNSS_STD)
        xs, _, _ = run_gnss_odo_gyro_filter(
            z,
            speed,
            rate,
            DT_S,
            ACC_STD,
            GNSS_STD,
            SPEED_STD,
            GYRO_STD,
            bias_std_radps=b,
        )
        err.append(xs[-1, 4] - b)
    assert np.mean(err) / b > -0.65


def test_magnetometer_facing_north_reads_the_field_straight_ahead(rng):
    traj = simulate_trajectory(rng, 3, DT_S, 0.0, vel0_mps=(0.0, 1.0))
    m = magnetometer(rng, traj, FIELD_UT, 0.0)
    np.testing.assert_allclose(m, [[FIELD_UT, 0.0]] * 3, atol=1e-9)


def test_east_declination_puts_the_field_right_of_a_vehicle_facing_north(rng):
    traj = simulate_trajectory(rng, 3, DT_S, 0.0, vel0_mps=(0.0, 1.0))
    decl = np.deg2rad(10.0)
    m = magnetometer(rng, traj, FIELD_UT, 0.0, declination_rad=decl)
    right = -FIELD_UT * np.sin(decl)
    np.testing.assert_allclose(m, [[FIELD_UT * np.cos(decl), right]] * 3, atol=1e-9)
    np.testing.assert_allclose(mag_heading(m, decl), np.pi / 2, atol=1e-9)


def test_noise_free_magnetometer_heading_is_the_direction_of_travel(rng):
    traj = simulate_trajectory(rng, 2000, DT_S, 1.0)
    psi = mag_heading(magnetometer(rng, traj, FIELD_UT, 0.0))
    v = traj.vel_mps
    np.testing.assert_allclose(psi, np.arctan2(v[:, 1], v[:, 0]), atol=1e-9)


def test_mean_nis_with_magnetometer_is_four_when_heading_west(rng):
    # heading near +-pi, where the magnetometer heading wraps and the
    # filter's unwrapped heading does not
    traj = simulate_trajectory(rng, 5000, DT_S, ACC_STD, vel0_mps=(-2.0, 0.05))
    speed = wheel_speed(rng, traj, SPEED_STD)
    rate = gyro_yaw_rate(rng, traj, GYRO_STD)
    z = gnss_fixes(rng, traj, GNSS_STD)
    psi = mag_heading(magnetometer(rng, traj, FIELD_UT, MAG_NOISE_UT))
    _, nis_vals, y = run_gnss_odo_gyro_filter(
        z,
        speed,
        rate,
        DT_S,
        ACC_STD,
        GNSS_STD,
        SPEED_STD,
        GYRO_STD,
        mag_psi_rad=psi,
        mag_std_rad=MAG_STD,
    )
    # 4950 chi-square(4) values (sd 2.83): standard error about 0.04
    assert np.mean(nis_vals[50:]) == pytest.approx(4.0, abs=0.2)
    assert y.shape[1] == 4
    np.testing.assert_allclose(np.std(y[50:], axis=0), 1.0, atol=0.06)


def test_magnetometer_keeps_the_lean_of_a_slow_sideways_drag(rng):
    # 0.05 m/s for four minutes: with the gyro alone the filter's heading
    # turns onto the spoofed track and the lean fades to almost nothing
    # (notes 11-22); a heading reference holds it
    traj = simulate_trajectory(rng, 3000, DT_S, ACC_STD)
    speed = wheel_speed(rng, traj, SPEED_STD)
    rate = gyro_yaw_rate(rng, traj, GYRO_STD)
    z = gnss_fixes(rng, traj, GNSS_STD)
    z = drag_across_track(z, traj.t_s, 60.0, 0.05, traj.vel_mps)
    psi = mag_heading(magnetometer(rng, traj, FIELD_UT, MAG_NOISE_UT))
    args = (z, speed, rate, DT_S, ACC_STD, GNSS_STD, SPEED_STD, GYRO_STD)
    _, _, y_gyro = run_gnss_odo_gyro_filter(*args)
    _, _, y_mag = run_gnss_odo_gyro_filter(*args, mag_psi_rad=psi, mag_std_rad=MAG_STD)
    late = slice(1800, None)  # from 180 s
    assert abs(np.mean(y_gyro[late, 1])) < 0.2
    assert np.mean(y_mag[late, 1]) > 0.4


def test_hard_iron_heading_model_matches_the_reading_and_its_slopes(rng):
    traj = simulate_trajectory(rng, 200, DT_S, 1.0)
    offset = np.array([2.0, -1.5])
    psi_read = mag_heading(magnetometer(rng, traj, FIELD_UT, 0.0, offset))
    psi = np.arctan2(traj.vel_mps[:, 1], traj.vel_mps[:, 0])
    eps = 1e-6
    for k in range(0, 200, 20):
        h, J = mag_heading_model(psi[k], offset, FIELD_UT)
        assert np.angle(np.exp(1j * (h - psi_read[k]))) == pytest.approx(0, abs=1e-9)
        steps = [(eps, 0, 0), (0, eps, 0), (0, 0, eps)]
        num = [
            mag_heading_model(psi[k] + a, offset + [b, c], FIELD_UT)[0] - h
            for a, b, c in steps
        ]
        np.testing.assert_allclose(J, np.array(num) / eps, atol=1e-5)
    h, J = mag_heading_model(0.3, np.zeros(2), FIELD_UT)
    assert h == pytest.approx(0.3)
    np.testing.assert_allclose(
        J, [1.0, np.cos(0.3) / FIELD_UT, -np.sin(0.3) / FIELD_UT]
    )


def _mag_run(rng, offset_ut, **kwargs):
    traj = simulate_trajectory(rng, 3000, DT_S, ACC_STD)
    speed = wheel_speed(rng, traj, SPEED_STD)
    rate = gyro_yaw_rate(rng, traj, GYRO_STD)
    z = gnss_fixes(rng, traj, GNSS_STD)
    psi = mag_heading(magnetometer(rng, traj, FIELD_UT, MAG_NOISE_UT, offset_ut))
    return run_gnss_odo_gyro_filter(
        z,
        speed,
        rate,
        DT_S,
        ACC_STD,
        GNSS_STD,
        SPEED_STD,
        GYRO_STD,
        mag_psi_rad=psi,
        mag_std_rad=MAG_STD,
        **kwargs,
    )


def test_hard_iron_states_learn_a_two_microtesla_offset():
    # same seed for both runs, so the data are identical
    offset = (2.0, -1.0)
    _, nis_white, _ = _mag_run(np.random.default_rng(3), offset)
    xs, nis_vals, y = _mag_run(
        np.random.default_rng(3), offset, hard_iron_std_ut=2.0, field_ut=FIELD_UT
    )
    late = slice(1200, None)  # from 120 s
    assert np.mean(nis_white[late]) > 6.0
    assert np.mean(nis_vals[late]) == pytest.approx(4.0, abs=0.25)
    np.testing.assert_allclose(np.mean(y[late], axis=0), 0.0, atol=0.15)
    np.testing.assert_allclose(xs[-1, -2:], offset, atol=0.2)


def test_hard_iron_states_need_the_field_strength(rng):
    with pytest.raises(ValueError, match="field_ut"):
        _mag_run(rng, (0.0, 0.0), hard_iron_std_ut=2.0)


def test_held_hard_iron_offset_stops_moving_at_the_hold_time():
    offset = (2.0, -1.0)
    xs, nis_vals, _ = _mag_run(
        np.random.default_rng(3),
        offset,
        hard_iron_std_ut=2.0,
        field_ut=FIELD_UT,
        hard_iron_hold_s=10.0,
    )
    k = 100  # first held step
    assert np.all(np.diff(xs[k - 50 : k, -2:], axis=0) != 0.0)
    held = np.broadcast_to(xs[k - 1, -2:], (len(xs) - k, 2))
    np.testing.assert_array_equal(xs[k:, -2:], held)
    # held after 10 s the left offset is still 1.7 uT off. Its covariance
    # stays in S, which keeps the mean NIS on this run at 3.5; dropping it
    # at the hold (treating the offset as known) gives 5.0
    assert np.abs(xs[k - 1, -2:] - offset).max() > 1.0
    assert np.mean(nis_vals[k:]) < 4.5


def test_hard_iron_hold_needs_the_offset_states(rng):
    with pytest.raises(ValueError, match="hard-iron offset states"):
        _mag_run(rng, (0.0, 0.0), hard_iron_hold_s=30.0)


def one_hz(z):
    """Fixes on every tenth sample only, NaN between: a 1 Hz receiver."""
    sparse = np.full_like(z, np.nan)
    sparse[::10] = z[::10]
    return sparse


def test_start_fit_skips_missing_fixes():
    n, speed, rate = 50, 1.5, 0.4
    psi = 0.3 + rate * DT_S * np.arange(n)
    step = speed * DT_S * np.column_stack([np.cos(psi), np.sin(psi)])
    fixes = np.r_[np.zeros((1, 2)), np.cumsum(step[:-1], axis=0)]
    sparse = one_hz(fixes)
    _, psi_end, _, _ = fit_start_heading(
        sparse, np.full(n, speed), np.r_[0.0, np.full(n - 1, rate)], DT_S, GNSS_STD
    )
    assert psi_end == pytest.approx(psi[-1], abs=1e-9)
    sparse[10:] = np.nan
    with pytest.raises(ValueError, match="1 GNSS fix"):
        fit_start_heading(sparse, np.full(n, speed), np.zeros(n), DT_S, GNSS_STD)


def test_start_heading_refuses_a_window_without_motion(rng):
    fixes_m = rng.normal(0.0, GNSS_STD, size=(50, 2))
    with pytest.raises(ValueError, match="wheel speed is zero"):
        fit_start_heading(fixes_m, np.zeros(50), np.zeros(50), DT_S, GNSS_STD)


def test_one_hz_fixes_give_three_dof_on_fix_steps_and_one_between(rng):
    _, z, speed, rate = gnss_odo_gyro(rng, 5000)
    # five fixes in the usual 5 s start window leave the heading sd near
    # 0.3 rad, over the 0.2 limit, so start after 10 s
    _, nis_vals, y = run_gnss_odo_gyro_filter(
        one_hz(z), speed, rate, DT_S, ACC_STD, GNSS_STD, SPEED_STD, GYRO_STD, 100
    )
    fix = np.zeros(5000, dtype=bool)
    fix[::10] = True
    fix[:100] = False
    between = ~fix
    between[:100] = False
    # 490 chi-square(3) values: standard error about 0.11; 4410 chi-square(1)
    # values: about 0.02
    assert np.mean(nis_vals[fix]) == pytest.approx(3.0, abs=0.35)
    assert np.mean(nis_vals[between]) == pytest.approx(1.0, abs=0.1)
    assert np.isnan(y[between, :2]).all() and np.isfinite(y[between, 2]).all()
    np.testing.assert_allclose(np.std(y[fix], axis=0), 1.0, atol=0.1)


def test_step_without_any_measurement_is_a_prediction_only(rng):
    _, z, speed, rate = gnss_odo_gyro(rng, 200)
    z, speed = z.copy(), speed.copy()
    z[100:110] = np.nan
    speed[100:110] = np.nan
    xs, nis_vals, y = run_gnss_odo_gyro_filter(
        z, speed, rate, DT_S, ACC_STD, GNSS_STD, SPEED_STD, GYRO_STD
    )
    assert np.isnan(nis_vals[100:110]).all() and np.isnan(y[100:110]).all()
    assert np.isfinite(nis_vals[110:]).all()
    # dead reckoning: position moves by speed * dt along the heading
    step = xs[101, :2] - xs[100, :2]
    assert np.hypot(*step) == pytest.approx(xs[100, 3] * DT_S, rel=1e-6)


def test_fix_with_one_axis_missing_is_dropped_whole(rng):
    _, z, speed, rate = gnss_odo_gyro(rng, 200)
    z = z.copy()
    z[120, 1] = np.nan
    _, nis_vals, y = run_gnss_odo_gyro_filter(
        z, speed, rate, DT_S, ACC_STD, GNSS_STD, SPEED_STD, GYRO_STD
    )
    assert np.isnan(y[120, :2]).all() and np.isfinite(y[120, 2])
    assert np.isfinite(nis_vals[120])


def _still(n_steps, dt_s=DT_S):
    t_s = np.arange(n_steps) * dt_s
    return Trajectory(t_s, np.zeros((n_steps, 2)), np.zeros((n_steps, 2)))


def test_correlated_gnss_error_has_its_sd_and_correlation_time(rng):
    # 2 s correlation time at 0.1 s steps: lag 1 correlation exp(-0.05),
    # lag 20 exp(-1). About 2 x 2500 independent stretches, so the sample
    # correlations are within about 0.03
    err = gnss_fixes(rng, _still(100_000), 0.0, 2.0, 2.0)
    assert err.std(axis=0) == pytest.approx([2.0, 2.0], rel=0.06)
    for lag in (1, 20):
        r = [np.corrcoef(e[:-lag], e[lag:])[0, 1] for e in err.T]
        assert r == pytest.approx([np.exp(-lag * DT_S / 2.0)] * 2, abs=0.04)


def test_correlated_gnss_error_starts_stationary():
    first = np.array(
        [
            gnss_fixes(np.random.default_rng(s), _still(3), 0.0, 2.0, 60.0)[0]
            for s in range(2000)
        ]
    )
    assert first.std(axis=0) == pytest.approx([2.0, 2.0], rel=0.06)


def test_no_correlated_gnss_error_keeps_the_white_draws():
    # the later sensors in a simulated log must see the same random stream
    traj = _still(50)
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    fixes = gnss_fixes(rng_a, traj, 1.5, 0.0, 30.0)
    np.testing.assert_array_equal(fixes, rng_b.normal(0.0, 1.5, size=(50, 2)))
    assert rng_a.normal() == rng_b.normal()


def _gnss_wander(rng, n_steps, corr_std_m=2.0, corr_time_s=30.0, white_std_m=0.5):
    traj = simulate_trajectory(rng, n_steps, DT_S, ACC_STD)
    speed = wheel_speed(rng, traj, SPEED_STD)
    rate = gyro_yaw_rate(rng, traj, GYRO_STD)
    err = gnss_correlated_error(rng, traj.t_s, corr_std_m, corr_time_s)
    return err, gnss_fixes(rng, traj, white_std_m) + err, speed, rate


def _lag_corr(y, lag):
    return np.array([np.corrcoef(c[:-lag], c[lag:])[0, 1] for c in y.T])


def test_gnss_error_states_whiten_the_position_innovations(rng):
    _, z, speed, rate = _gnss_wander(rng, 5000)
    _, nis_vals, y = run_gnss_odo_gyro_filter(
        z,
        speed,
        rate,
        DT_S,
        ACC_STD,
        0.5,
        SPEED_STD,
        GYRO_STD,
        gnss_corr_std_m=2.0,
        gnss_corr_time_s=30.0,
    )
    # the same fixes taken as white noise of the total sd
    _, _, y_white = run_gnss_odo_gyro_filter(
        z, speed, rate, DT_S, ACC_STD, np.hypot(0.5, 2.0), SPEED_STD, GYRO_STD
    )
    late = slice(100, None)
    # lag 1 s. About 4900 samples, so a white sequence is within about 0.05
    assert np.abs(_lag_corr(y[late, :2], 10)).max() < 0.08
    assert _lag_corr(y_white[late, :2], 10).min() > 0.5
    np.testing.assert_allclose(np.std(y[late], axis=0), 1.0, atol=0.06)
    assert np.mean(nis_vals[late]) == pytest.approx(3.0, abs=0.15)


def test_gnss_error_states_follow_the_slow_error(rng):
    err, z, speed, rate = _gnss_wander(rng, 6000)
    xs, _, _ = run_gnss_odo_gyro_filter(
        z,
        speed,
        rate,
        DT_S,
        ACC_STD,
        0.5,
        SPEED_STD,
        GYRO_STD,
        gnss_corr_std_m=2.0,
        gnss_corr_time_s=30.0,
    )
    late = slice(100, None)
    # an estimate of zero would be 2 m off; dead reckoning holds the
    # position well enough to take about half of that out
    rms_m = np.sqrt(np.mean((xs[late, 4:6] - err[late]) ** 2))
    assert rms_m < 1.3
    assert (xs[late, 4:6] * err[late]).sum() > 0.5 * (err[late] ** 2).sum()


def test_gnss_error_states_need_a_correlation_time(rng):
    _, z, speed, rate = _gnss_wander(rng, 200)
    with pytest.raises(ValueError, match="gnss_corr_time_s"):
        run_gnss_odo_gyro_filter(
            z,
            speed,
            rate,
            DT_S,
            ACC_STD,
            0.5,
            SPEED_STD,
            GYRO_STD,
            gnss_corr_std_m=2.0,
        )


def test_held_hard_iron_offset_sits_before_the_gnss_error_states():
    # state [e, n, psi, speed, fwd, left, gnss e, gnss n]: the hold must
    # freeze the offset and leave the GNSS error free
    xs, _, _ = _mag_run(
        np.random.default_rng(3),
        (2.0, -1.0),
        hard_iron_std_ut=2.0,
        field_ut=FIELD_UT,
        hard_iron_hold_s=10.0,
        gnss_corr_std_m=1.0,
        gnss_corr_time_s=60.0,
    )
    k = 100
    assert xs.shape[1] == 8
    np.testing.assert_array_equal(
        xs[k:, 4:6], np.broadcast_to(xs[k - 1, 4:6], (len(xs) - k, 2))
    )
    assert np.all(np.diff(xs[k:, 6:8], axis=0) != 0.0)


def _straight(n_steps):
    # 2.06 m/s east-north-east, no turns
    return simulate_trajectory(np.random.default_rng(0), n_steps, DT_S, 0.0)


def test_wheel_scale_error_scales_the_speed_and_keeps_the_noise():
    traj = _straight(100)
    exact = wheel_speed(np.random.default_rng(5), traj, SPEED_STD)
    fast = wheel_speed(np.random.default_rng(5), traj, SPEED_STD, scale_error=0.02)
    true = np.linalg.norm(traj.vel_mps, axis=1)
    np.testing.assert_allclose(fast - exact, 0.02 * true, atol=1e-12)


def test_wheel_slip_reads_fast_inside_episodes_only(rng):
    traj = _straight(100_000)
    true = np.linalg.norm(traj.vel_mps, axis=1)
    extra = wheel_slip(rng, traj, per_min=6.0, duration_s=2.0, slip=0.3)
    on = extra > 0
    np.testing.assert_allclose(extra[on], 0.3 * true[on])
    # 0.1 starts a second, each 2 s long: a Poisson process covers
    # 1 - exp(-0.2) of the time. About 1000 episodes in 10000 s.
    assert on.mean() == pytest.approx(1.0 - np.exp(-0.2), abs=0.02)
    step = np.diff(np.r_[0, on.astype(int), 0])
    lengths = np.flatnonzero(step == -1) - np.flatnonzero(step == 1)
    # overlapping episodes merge, so no stretch is shorter than one
    # episode; the last one may be cut short by the end of the run
    assert lengths[:-1].min() == 20
    assert np.median(lengths) == 20


def test_negative_wheel_slip_is_a_skid(rng):
    traj = _straight(6000)
    extra = wheel_slip(rng, traj, per_min=2.0, duration_s=1.0, slip=-0.1)
    assert extra.max() == 0.0
    assert extra.min() == pytest.approx(-0.1 * np.linalg.norm(traj.vel_mps[0]))


def _radius_error_run(rng, n_steps, scale_error, **kwargs):
    traj = simulate_trajectory(rng, n_steps, DT_S, ACC_STD)
    z = gnss_fixes(rng, traj, GNSS_STD)
    speed = wheel_speed(rng, traj, SPEED_STD, scale_error=scale_error)
    rate = gyro_yaw_rate(rng, traj, GYRO_STD)
    return run_gnss_odo_gyro_filter(
        z, speed, rate, DT_S, ACC_STD, GNSS_STD, SPEED_STD, GYRO_STD, **kwargs
    )


def test_wheel_scale_state_learns_a_wrong_wheel_radius():
    xs, nis_vals, y = _radius_error_run(
        np.random.default_rng(3), 6000, 0.02, wheel_scale_std=0.05
    )
    _, _, y_plain = _radius_error_run(np.random.default_rng(3), 6000, 0.02)
    late = slice(600, None)
    assert xs.shape[1] == 5
    assert xs[-1, 4] == pytest.approx(0.02, abs=0.002)
    # without the state the wheels read fast and the fixes lag the
    # prediction along the track; 5400 samples, so a mean within 0.1
    assert np.mean(y_plain[late, 0]) < -0.5
    np.testing.assert_allclose(np.mean(y[late], axis=0), 0.0, atol=0.1)
    assert np.mean(nis_vals[late]) == pytest.approx(3.0, abs=0.15)


def test_wheel_scale_prior_leaves_the_first_speed_innovation_alone():
    # the start speed is a wheel reading, so whatever the scale is, it is in
    # both that and the next reading
    runs = [
        _radius_error_run(np.random.default_rng(3), 60, 0.02, **kw)[2]
        for kw in ({}, {"wheel_scale_std": 0.05})
    ]
    first = np.flatnonzero(np.isfinite(runs[0][:, 2]))[0]
    assert runs[1][first, 2] == pytest.approx(runs[0][first, 2], rel=1e-9)


def test_wheel_scale_state_sits_after_the_gnss_error_states():
    xs, _, y = _radius_error_run(
        np.random.default_rng(3),
        3000,
        -0.03,
        gnss_corr_std_m=0.5,
        gnss_corr_time_s=60.0,
        wheel_scale_std=0.05,
    )
    assert xs.shape[1] == 7
    assert xs[-1, 6] == pytest.approx(-0.03, abs=0.003)
    assert abs(np.mean(y[600:, 0])) < 0.15


def test_room_trajectory_stays_inside_and_keeps_moving():
    bounds = (0.0, 0.0, 10.0, 8.0)  # small: a 1.5 m/s vehicle has to slow to turn
    for seed in range(5):
        traj = simulate_in_room(np.random.default_rng(seed), 6000, bounds)
        e, n = traj.pos_m.T
        clearance = np.minimum.reduce([e, n, 10.0 - e, 8.0 - n])
        assert clearance.min() > 1.0
        speed = np.linalg.norm(traj.vel_mps, axis=1)
        assert speed.min() >= 0.2
        psi = np.unwrap(np.arctan2(traj.vel_mps[:, 1], traj.vel_mps[:, 0]))
        assert np.abs(np.diff(psi)).max() <= 0.8 * DT_S + 1e-9
        assert np.abs(np.diff(speed)).max() <= 1.0 * DT_S + 1e-9
