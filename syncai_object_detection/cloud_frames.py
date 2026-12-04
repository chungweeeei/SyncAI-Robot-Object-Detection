"""
The frame the detector's model wants, and the sweeps stacked in it. No ROS.

The model was trained on clouds in a car's base frame: x forward, level, z = 0
on the ground. Ours arrive in Point-LIO's body frame (the lidar's IMU, tilted
with the robot, `lidar_height` above the ground), so every scan is taken to the
odom frame with its own pose and from there to a "level" frame under the body
of the newest scan: the odom frame turned by the body's yaw, its origin on the
ground below the body. Odom is gravity aligned, so that frame is level.
"""

from collections import deque
import math

import numpy as np


def quat_to_matrix(x, y, z, w):
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def level_from_odom(R_odom_body, t_odom_body, lidar_height):
    """(R, t, yaw) with p_level = R @ p_odom + t; yaw is the body's in odom."""
    yaw = math.atan2(R_odom_body[1, 0], R_odom_body[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    ground = np.asarray(t_odom_body, dtype=np.float64) - [0.0, 0.0, lidar_height]
    return R, -R @ ground, yaw


def boxes_to_odom(boxes, R, t, yaw):
    """Box rows (x, y, z, ..., yaw at column 6) from the level frame back to odom."""
    out = np.array(boxes, dtype=np.float64)
    out[:, :3] = (out[:, :3] - t) @ R  # R.T @ (p - t), row-wise
    out[:, 6] += yaw
    return out


class SweepBuffer:
    """The newest scans, held in odom, handed out stacked in the newest one's level frame."""

    def __init__(self, num_past_frames, max_age=1.0):
        self._sweeps = deque(maxlen=num_past_frames + 1)
        self._max_age = max_age

    def clear(self):
        self._sweeps.clear()

    def add(self, stamp, points_body, R_odom_body, t_odom_body):
        """One scan [N, 3] in the body frame with the body's pose at its stamp (seconds)."""
        if self._sweeps and stamp <= self._sweeps[-1][0]:
            self._sweeps.clear()  # time went back: a bag restarted
        points_odom = np.asarray(points_body, dtype=np.float64) @ R_odom_body.T + t_odom_body
        self._sweeps.append((stamp, points_odom))

    def stacked(self, R, t, max_height=0.0):
        """
        All held scans as [M, 4] float32 x, y, z, time_lag in the level frame (R, t).

        Newest scan first (the voxeliser keeps a full pillar's first points);
        time_lag is seconds behind the newest, as the model was trained with.
        Scans older than max_age are left out, points above max_height (> 0)
        are dropped.
        """
        if not self._sweeps:
            return np.zeros((0, 4), np.float32)
        newest = self._sweeps[-1][0]
        parts = []
        for stamp, points_odom in reversed(self._sweeps):
            lag = newest - stamp
            if lag > self._max_age:
                break
            p = points_odom @ R.T + t
            if max_height > 0.0:
                p = p[p[:, 2] <= max_height]
            parts.append(np.column_stack([p, np.full(len(p), lag)]))
        return np.concatenate(parts).astype(np.float32)
