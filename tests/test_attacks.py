import numpy as np

from spoofdet.attacks import (
    drag_across_track,
    drag_along_track,
    drag_off,
    lidar_fake_object,
    lidar_range_shift,
)


def test_across_track_drag_on_a_straight_track_matches_drag_off():
    t_s = np.arange(50) * 0.1
    vel = np.tile([2.0, 0.5], (50, 1))
    z = np.zeros((50, 2))
    got = drag_across_track(z, t_s, 2.0, 0.3, vel)
    np.testing.assert_allclose(got, drag_off(z, t_s, 2.0, 0.3, (-0.5, 2.0)))


def test_across_track_drag_turns_with_the_vehicle():
    # a full circle at 1 rad/s: each step's pull is perpendicular to the
    # velocity, to its left, and rate * dt long
    t_s = np.arange(63) * 0.1
    vel = np.column_stack([np.cos(t_s), np.sin(t_s)])
    step = np.diff(drag_across_track(np.zeros((63, 2)), t_s, 0.0, 0.2, vel), axis=0)
    v = vel[1:]
    np.testing.assert_allclose(np.sum(step * v, axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(v[:, 0] * step[:, 1] - v[:, 1] * step[:, 0], 0.02)


def test_along_track_drag_pulls_ahead_as_the_vehicle_turns():
    t_s = np.arange(63) * 0.1
    vel = np.column_stack([np.cos(t_s), np.sin(t_s)])
    step = np.diff(drag_along_track(np.zeros((63, 2)), t_s, 0.0, 0.2, vel), axis=0)
    v = vel[1:]
    np.testing.assert_allclose(np.sum(step * v, axis=1), 0.02)
    np.testing.assert_allclose(
        v[:, 0] * step[:, 1] - v[:, 1] * step[:, 0], 0.0, atol=1e-12
    )


def test_lidar_range_shift_moves_returns_after_onset_only():
    r = np.array([[2.0, np.nan], [3.0, 4.0], [5.0, np.nan]])
    got = lidar_range_shift(r, np.array([0.0, 1.0, 2.0]), 1.0, 0.5)
    np.testing.assert_array_equal(got, [[2.0, np.nan], [3.5, 4.5], [5.5, np.nan]])


def test_lidar_fake_object_covers_its_sector_across_zero():
    # 8 beams 45 degrees apart; a 100 degree wide object straight ahead
    # covers beams 7, 0 and 1
    r = np.full((2, 8), 6.0)
    r[1, 7] = np.nan
    r[1, 1] = 1.0  # a real wall closer than the fake object
    got = lidar_fake_object(r, np.array([0.0, 1.0]), 0.5, 0.0, np.deg2rad(100), 2.0)
    np.testing.assert_array_equal(got[0], r[0])
    np.testing.assert_array_equal(got[1], [2.0, 1.0] + [6.0] * 5 + [2.0])
