import numpy as np
import pytest

from spoofdet.attacks import lidar_fake_object, lidar_range_shift
from spoofdet.lidar import (
    beam_angles,
    box_walls,
    fit_scan,
    lidar_scans,
    scan_alarms,
    scan_ranges,
    scan_residuals,
)
from spoofdet.sim import Trajectory

ROOM = box_walls(-4.0, -3.0, 6.0, 5.0)


def test_beams_in_a_room_hit_the_walls_they_face():
    r = scan_ranges((0.0, 0.0), 0.0, ROOM, n_beams=8)
    # ahead east 6, left north 5, behind west 4, right south 3
    np.testing.assert_allclose(r[[0, 2, 4, 6]], [6.0, 5.0, 4.0, 3.0])
    # 45 degrees to the left meets the north wall first (5 < 6)
    np.testing.assert_allclose(r[1], 5.0 * np.sqrt(2.0))
    np.testing.assert_allclose(r[3], 4.0 * np.sqrt(2.0))


def test_beams_turn_with_the_heading():
    ahead = scan_ranges((1.0, 0.5), 0.0, ROOM, n_beams=360)
    turned = scan_ranges((1.0, 0.5), np.deg2rad(90.0), ROOM, n_beams=360)
    # beam i after a 90 degree left turn looks where beam i + 90 did
    np.testing.assert_allclose(turned, np.roll(ahead, -90))


def test_beyond_max_range_and_open_side_read_nan():
    wall = np.array([[5.0, -1.0, 5.0, 1.0]])  # one short wall ahead
    r = scan_ranges((0.0, 0.0), 0.0, wall, n_beams=4)
    assert r[0] == 5.0
    assert np.isnan(r[1:]).all()
    assert np.isnan(scan_ranges((0.0, 0.0), 0.0, wall, n_beams=4, max_range_m=4.0)[0])


def test_beam_past_the_end_of_a_wall_misses_it():
    # one wall ends 1 m short of beam 0, the other starts 1 m past it
    for wall in ([[5.0, -3.0, 5.0, -1.0]], [[5.0, 1.0, 5.0, 3.0]]):
        assert np.isnan(scan_ranges((0.0, 0.0), 0.0, wall, n_beams=4)[0])
    wall = np.array([[5.0, -3.0, 5.0, -1.0]])
    assert scan_ranges((0.0, -2.0), 0.0, wall, n_beams=4)[0] == 5.0


def test_beam_parallel_to_a_wall_misses_it():
    wall = np.array([[1.0, 0.0, 3.0, 0.0]])  # lies along beam 0's line
    assert np.isnan(scan_ranges((0.0, 0.0), 0.0, wall, n_beams=4)[0])


def test_scan_noise_scales_with_range():
    rng = np.random.default_rng(0)
    n = 4000
    # facing east at the centre of the room (the scan reads only the
    # velocity direction), one scan per sample
    traj = Trajectory(np.arange(n) * 0.1, np.zeros((n, 2)), np.tile([1.0, 0.0], (n, 1)))
    idx, r = lidar_scans(rng, traj, ROOM, every=1, n_beams=4, noise_frac=0.01)
    assert len(idx) == n
    true = np.array([6.0, 5.0, 4.0, 3.0])
    np.testing.assert_allclose(r.mean(axis=0), true, atol=0.005)
    np.testing.assert_allclose(r.std(axis=0) / true, 0.01, rtol=0.05)


def test_scans_follow_the_trajectory():
    t_s = np.arange(10) * 0.1
    pos = np.column_stack([t_s, np.zeros(10)])
    traj = Trajectory(t_s, pos, np.tile([1.0, 0.0], (10, 1)))
    idx, r = lidar_scans(
        np.random.default_rng(1), traj, ROOM, every=3, n_beams=4, noise_frac=0.0
    )
    np.testing.assert_array_equal(idx, [0, 3, 6, 9])
    np.testing.assert_allclose(r[:, 0], 6.0 - pos[idx, 0])
    assert beam_angles(4)[1] == np.pi / 2


def test_residuals_from_the_true_pose_are_the_scaled_noise():
    rng = np.random.default_rng(2)
    n = 2000
    pos = np.tile([1.0, 0.5], (n, 1))
    traj = Trajectory(np.arange(n) * 0.1, pos, np.tile([0.0, 1.0], (n, 1)))
    _, r = lidar_scans(rng, traj, ROOM, every=1, n_beams=36, noise_frac=0.01)
    z = np.array([scan_residuals(s, (1.0, 0.5), np.pi / 2, ROOM) for s in r])
    assert not np.isnan(z).any()
    assert abs(z.mean()) < 0.01
    assert z.std() == pytest.approx(1.0, rel=0.02)


def test_range_shift_and_fake_object_show_in_the_residuals():
    scan = scan_ranges((0.0, 0.0), 0.0, ROOM, n_beams=8)[None, :]
    shifted = lidar_range_shift(scan, [0.0], 0.0, 0.3)[0]
    z = scan_residuals(shifted, (0.0, 0.0), 0.0, ROOM)
    # 0.3 m on beam 0 (6 m away, sd 6 cm) and beam 6 (3 m, sd 3 cm)
    np.testing.assert_allclose(z[[0, 6]], [5.0, 10.0])
    faked = lidar_fake_object(scan, [0.0], 0.0, 0.0, 0.1, 1.5)[0]
    z = scan_residuals(faked, (0.0, 0.0), 0.0, ROOM)
    assert z[0] == pytest.approx((1.5 - 6.0) / 0.06)
    np.testing.assert_allclose(z[1:], 0.0, atol=1e-12)


def test_beam_without_a_return_has_no_residual():
    wall = np.array([[5.0, -1.0, 5.0, 1.0]])
    scan = scan_ranges((0.0, 0.0), 0.0, wall, n_beams=4)
    z = scan_residuals(scan, (0.0, 0.0), 0.0, wall)
    assert z[0] == 0.0 and np.isnan(z[1:]).all()
    # a return where the map has none, and the other way round
    scan[[0, 1]] = [np.nan, 2.0]
    assert np.isnan(scan_residuals(scan, (0.0, 0.0), 0.0, wall)[:2]).all()


def test_fit_recovers_pose_error_and_range_shift():
    true_pos, true_psi = np.array([1.0, 0.5]), 0.3
    scan = scan_ranges(true_pos, true_psi, ROOM) + 0.2
    dpos, dpsi, shift, shift_sd, z = fit_scan(
        scan, true_pos + [0.15, -0.1], true_psi - 0.01, ROOM
    )
    np.testing.assert_allclose(dpos, [-0.15, 0.1], atol=1e-4)
    assert dpsi == pytest.approx(0.01, abs=1e-5)
    assert shift == pytest.approx(0.2, abs=1e-4)
    # 360 beams 3 to 7 m away with 1 % noise pin the shift to a few mm
    assert 0.001 < shift_sd < 0.01
    np.testing.assert_allclose(z, 0.0, atol=0.01)


def test_fit_from_the_true_pose_gives_noise_sized_numbers():
    rng = np.random.default_rng(3)
    pos, psi = np.array([-1.0, 2.0]), -2.0
    shifts = []
    for _ in range(200):
        r = scan_ranges(pos, psi, ROOM, n_beams=90)
        dpos, _, shift, shift_sd, _ = fit_scan(
            r + 0.01 * r * rng.normal(size=r.shape), pos, psi, ROOM
        )
        assert np.abs(dpos).max() < 0.1
        shifts.append(shift / shift_sd)
    assert np.std(shifts) == pytest.approx(1.0, rel=0.15)
    assert abs(np.mean(shifts)) < 0.2


def test_shift_facing_one_wall_is_poorly_separated_from_pose():
    # facing a single long wall, moving towards it shortens the beams
    # near the wall normal by nearly the same amount, like a negative shift
    wall = np.array([[5.0, -20.0, 5.0, 20.0]])
    scan = scan_ranges((0.0, 0.0), 0.0, wall)
    *_, shift_sd, _ = fit_scan(scan, (0.0, 0.0), 0.0, wall)
    room = scan_ranges((0.0, 0.0), 0.0, ROOM)
    *_, room_sd, _ = fit_scan(room, (0.0, 0.0), 0.0, ROOM)
    assert shift_sd > 5 * room_sd


@pytest.mark.parametrize("width_deg, range_m", [(30.0, 1.5), (90.0, 1.0)])
def test_refit_without_short_beams_ignores_a_fake_object(width_deg, range_m):
    pos, psi = np.array([1.0, 0.5]), 0.3
    scan = scan_ranges(pos, psi, ROOM)
    fake = lidar_fake_object(
        scan[None], [1.0], 0.0, 0.0, np.deg2rad(width_deg), range_m
    )[0]
    n_fake = np.sum(fake < scan)
    start = pos + [0.1, -0.05], psi - 0.005
    # one pass: the fake beams drag the pose and the shift with them
    dpos, _, shift, _, z = fit_scan(fake, *start, ROOM)
    assert np.abs(dpos - [-0.1, 0.05]).max() > 0.3
    assert shift < -0.1
    # the wide object pulls a one-pass fit so far that dropping short beams
    # only after it would drop real ones too; they go before the first pass
    dpos, dpsi, shift, _, z = fit_scan(fake, *start, ROOM, drop_below_z=-10.0)
    np.testing.assert_allclose(dpos, [-0.1, 0.05], atol=1e-4)
    assert dpsi == pytest.approx(0.005, abs=1e-5)
    assert shift == pytest.approx(0.0, abs=1e-4)
    # the dropped beams still carry their residuals, so they can be counted
    assert np.sum(z < -10.0) == n_fake
    np.testing.assert_allclose(z[z > -10.0], 0.0, atol=0.01)


def test_refit_takes_back_beams_that_only_the_start_pose_made_short():
    # 0.6 m off at the start, the beams towards the near walls read well
    # over 10 sd short and are dropped before the first pass; once the
    # pose is fitted they agree with the map and go back into the fit
    pos, psi = np.array([1.0, 0.5]), 0.3
    scan = scan_ranges(pos, psi, ROOM)
    start = pos + [-0.6, 0.0], psi
    assert np.sum(scan_residuals(scan, *start, ROOM) < -10.0) > 30
    full = fit_scan(scan, *start, ROOM)
    dpos, _, _, shift_sd, z = fit_scan(scan, *start, ROOM, drop_below_z=-10.0)
    np.testing.assert_allclose(dpos, [0.6, 0.0], atol=1e-4)
    assert shift_sd == pytest.approx(full[3], rel=1e-6)
    np.testing.assert_allclose(z, 0.0, atol=0.01)


def test_object_in_front_of_open_space_is_short_and_left_out_of_the_fit():
    # the beams ahead look down a 20 m room, mostly past the 12 m range
    walls = box_walls(0.0, 0.0, 20.0, 15.0)
    pos, psi = np.array([8.01, 3.28]), np.deg2rad(-12.0)
    clean = scan_ranges(pos, psi, walls)[None]
    scan = lidar_fake_object(clean, [0.0], 0.0, 0.0, np.deg2rad(20.0), 1.5)[0]
    covered = scan == 1.5
    assert np.isnan(clean[0, covered]).sum() >= 10
    start = pos + [-0.07, 0.14]
    dpos, _, shift, _, z = fit_scan(scan, start, psi, walls, drop_below_z=-10.0)
    np.testing.assert_allclose(start + dpos, pos, atol=1e-3)
    assert abs(shift) < 1e-3
    np.testing.assert_array_equal(z < -10.0, covered)


def test_no_beam_is_dropped_when_too_few_on_the_map_would_remain():
    wall = np.array([[5.0, -2.0, 5.0, 2.0]])
    scan = np.full(360, 11.95)  # plausible where the map has no wall
    scan[np.isfinite(scan_ranges((0.0, 0.0), 0.0, wall))] = 1.0  # all short
    kept = fit_scan(scan, (0.0, 0.0), 0.0, wall, n_iter=1)
    drop = fit_scan(scan, (0.0, 0.0), 0.0, wall, n_iter=1, drop_below_z=-10.0)
    for a, b in zip(kept, drop):
        np.testing.assert_allclose(a, b)


def test_scan_alarms_add_up_a_shift_too_small_for_one_scan():
    z = np.zeros(40)
    z[10:] = -1.5  # grows the lower CUSUM by 1.0 a scan at drift 0.5
    shift, obj = scan_alarms(z, np.zeros(40), drift=0.5, threshold=9.5)
    np.testing.assert_array_equal(np.flatnonzero(shift), [19, 29, 39])
    assert not obj.any()


def test_object_alarm_needs_enough_beams_on_scans_in_a_row():
    #          one scan only | too few beams | long enough
    n_short = [0, 5, 0, 0, 2, 2, 2, 0, 3, 3, 4, 3, 0]
    shift, obj = scan_alarms(np.zeros(13), n_short, min_beams=3, in_a_row=2)
    np.testing.assert_array_equal(np.flatnonzero(obj), [9, 10, 11])
    assert not shift.any()
