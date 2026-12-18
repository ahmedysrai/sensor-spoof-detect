import numpy as np

from spoofdet.lidar import beam_angles, box_walls, lidar_scans, scan_ranges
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
