"""The level frame and the sweep stack. No ROS."""

import math

import numpy as np

from syncai_object_detection import cloud_frames as cf


def rot(roll, pitch, yaw):
    cr, sr, cpi, sp, cy, sy = (
        math.cos(roll),
        math.sin(roll),
        math.cos(pitch),
        math.sin(pitch),
        math.cos(yaw),
        math.sin(yaw),
    )
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cpi, 0, sp], [0, 1, 0], [-sp, 0, cpi]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def test_quat_to_matrix():
    half = math.radians(30) / 2
    np.testing.assert_allclose(
        cf.quat_to_matrix(0, 0, math.sin(half), math.cos(half)),
        rot(0, 0, math.radians(30)),
        atol=1e-12,
    )


def test_ground_under_a_tilted_body_is_z_zero():
    # Body 0.5 m above the ground at (3, 4, 1.2) in odom, pitched and yawed.
    R_ob = rot(0.05, 0.2, math.radians(90))
    t_ob = np.array([3.0, 4.0, 1.2])
    R, t, yaw = cf.level_from_odom(R_ob, t_ob, 0.5)
    assert math.isclose(yaw, math.radians(90), abs_tol=1e-9)
    # A ground point 2 m ahead of the body along its heading (+y in odom).
    ground_odom = np.array([3.0, 6.0, 0.7])
    np.testing.assert_allclose(R @ ground_odom + t, [2.0, 0.0, 0.0], atol=1e-9)
    # The body itself sits lidar_height above the level origin.
    np.testing.assert_allclose(R @ t_ob + t, [0.0, 0.0, 0.5], atol=1e-9)


def test_boxes_round_trip():
    R, t, yaw = cf.level_from_odom(rot(0.0, 0.1, 0.7), np.array([1.0, -2.0, 0.6]), 0.48)
    boxes = np.array([[2.0, 1.0, 0.9, 0.8, 0.6, 1.7, 0.3, 0.9, 4.0]])
    odom = cf.boxes_to_odom(boxes, R, t, yaw)
    assert math.isclose(odom[0, 6], 0.3 + 0.7)
    np.testing.assert_allclose(R @ odom[0, :3] + t, boxes[0, :3], atol=1e-9)
    np.testing.assert_array_equal(odom[0, 7:], boxes[0, 7:])


def test_sweeps_stack_newest_first_with_time_lag():
    buf = cf.SweepBuffer(num_past_frames=2)
    eye = np.eye(3)
    # The body moves 1 m along x per scan; each scan sees one point 5 m ahead of a fixed wall.
    for i, stamp in enumerate([10.0, 10.1, 10.2]):
        buf.add(stamp, np.array([[5.0 - i, 0.0, -0.5]]), eye, np.array([float(i), 0.0, 0.5]))
    R, t, _ = cf.level_from_odom(eye, np.array([2.0, 0.0, 0.5]), 0.5)
    pts = buf.stacked(R, t)
    assert pts.dtype == np.float32 and pts.shape == (3, 4)
    np.testing.assert_allclose(pts[:, 3], [0.0, 0.1, 0.2], atol=1e-6)  # newest first
    np.testing.assert_allclose(pts[:, :3], [[3.0, 0.0, 0.0]] * 3, atol=1e-6)  # one wall point


def test_sweeps_drop_old_scans_and_high_points_and_reset_on_time_going_back():
    buf = cf.SweepBuffer(num_past_frames=3, max_age=1.0)
    eye, origin = np.eye(3), np.array([0.0, 0.0, 0.5])
    buf.add(1.0, np.array([[1.0, 0.0, 0.0]]), eye, origin)
    buf.add(5.0, np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 3.0]]), eye, origin)
    R, t, _ = cf.level_from_odom(eye, origin, 0.5)
    assert len(buf.stacked(R, t)) == 2  # the scan from 4 s ago is left out
    assert len(buf.stacked(R, t, max_height=2.5)) == 1  # 3.5 m above the ground goes
    buf.add(2.0, np.array([[1.0, 0.0, 0.0]]), eye, origin)  # a bag restarted
    assert len(buf.stacked(R, t)) == 1
    buf.clear()
    assert buf.stacked(R, t).shape == (0, 4)
