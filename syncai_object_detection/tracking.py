"""
Which detection is the same person as one before, and which way that person walks.
No ROS and no model in here: positions in, a track id and a heading out.

The model's own yaw for a person flips front to back between scans, so a
person's heading is the direction of their smoothed velocity instead. A
person standing still has none of their own: they keep the heading they last
walked with, and one who has not walked yet has no heading.

Detections are strong or weak (the caller's score threshold). A person's score
hovers around that threshold, so a weak detection continues the track it
matches; it never starts one, and not a track that has had no strong one
lately.

Positions must be in a frame that does not move with the robot (odom), or the
robot's own motion reads as everyone walking.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class TrackerSettings:
    # A detection further than this from where a track is expected starts a new track, m.
    match_distance: float = 0.6
    # The reach above grows by this per second a track goes undetected, m/s: a person comes
    # back from a 1 to 3 s gap up to ~0.6 m from where they were expected.
    match_distance_growth: float = 0.3
    # A track not detected for this long is dropped, s. A person close to the robot goes
    # undetected for 1 to 3 s at a time, and a new track starts without a heading.
    # Also how long past its last strong detection a track takes weak ones.
    max_missed_seconds: float = 3.0
    # Time constant of the velocity's smoothing, s: box centres jitter by centimetres.
    velocity_time_constant: float = 0.5
    # Under this smoothed speed a person is standing and keeps their last heading, m/s.
    moving_speed: float = 0.3
    # Where an undetected track is expected: its velocity carried forward, fading with this
    # time constant, s. People mostly vanish while turning or slowing down.
    prediction_time_constant: float = 1.0


@dataclass
class Track:
    track_id: int
    position: np.ndarray  # x, y
    velocity: np.ndarray  # x, y, smoothed
    seen: float  # stamp of the last detection, s
    confirmed: float  # stamp of the last strong detection, s
    heading: float  # rad, nan until the person has walked


class Tracker:
    """The tracks of one stream of detections."""

    def __init__(self, settings=TrackerSettings()):
        self._settings = settings
        self._tracks = []
        self._next_id = 1

    def clear(self):
        self._tracks = []

    def update(self, stamp, positions, strong=None):
        """
        (track ids [N] int, headings [N] rad, nan where there is none) for positions [N, 2].

        strong [N] bool says which detections are strong; None = all of them. A weak one
        that continues no track gets id 0: it is not a person.
        stamp is the detections' time in seconds; one going back drops every track.
        """
        s = self._settings
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        strong = np.ones(len(positions), bool) if strong is None else np.asarray(strong, bool)
        # Time went back: a bag restarted, and the old tracks are of another run.
        if self._tracks and stamp <= max(track.seen for track in self._tracks):
            self.clear()
        self._tracks = [t for t in self._tracks if stamp - t.seen <= s.max_missed_seconds]

        matched = self._match(stamp, positions, strong)
        ids = np.zeros(len(positions), dtype=np.int64)
        headings = np.full(len(positions), math.nan)
        for row, position in enumerate(positions):
            track = matched.get(row)
            if track is None:
                if not strong[row]:
                    continue
                track = Track(self._next_id, position, np.zeros(2), stamp, stamp, math.nan)
                self._next_id += 1
                self._tracks.append(track)
            else:
                self._move(track, stamp, position)
            if strong[row]:
                track.confirmed = stamp
            ids[row] = track.track_id
            headings[row] = track.heading
        return ids, headings

    def _match(self, stamp, positions, strong):
        """{detection row: track}, the closest pairs first, each track and row used once."""
        s = self._settings
        if not self._tracks or len(positions) == 0:
            return {}
        unseen = np.array([stamp - t.seen for t in self._tracks])
        tau = s.prediction_time_constant
        ahead = tau * (1.0 - np.exp(-unseen / tau))  # s of velocity carried forward
        expected = np.array([t.position + t.velocity * a for t, a in zip(self._tracks, ahead)])
        reach = s.match_distance + s.match_distance_growth * unseen
        distance = np.linalg.norm(expected[:, None, :] - positions[None, :, :], axis=2)
        matched, used_tracks = {}, set()
        for flat in np.argsort(distance, axis=None, kind="stable"):
            track_index, row = divmod(int(flat), len(positions))
            if distance[track_index, row] > reach[track_index]:
                continue  # reaches differ per track: a further pair may still be in another's
            if track_index in used_tracks or row in matched:
                continue
            track = self._tracks[track_index]
            # Weak detections alone would carry a track on, over clutter, once the person left.
            if not strong[row] and stamp - track.confirmed > s.max_missed_seconds:
                continue
            used_tracks.add(track_index)
            matched[row] = track
        return matched

    def _move(self, track, stamp, position):
        """Take a track to its new detection: velocity smoothed, heading when walking."""
        s = self._settings
        elapsed = stamp - track.seen
        blend = 1.0 - math.exp(-elapsed / s.velocity_time_constant)
        track.velocity = track.velocity + blend * (
            (position - track.position) / elapsed - track.velocity
        )
        track.position = position
        track.seen = stamp
        if np.hypot(*track.velocity) >= s.moving_speed:
            track.heading = math.atan2(track.velocity[1], track.velocity[0])
