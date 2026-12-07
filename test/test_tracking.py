"""The people tracker on walked, stood and crossing paths. No weights, no ROS."""

import math

import numpy as np

from syncai_object_detection import tracking

PERIOD = 0.1  # s between detections, the node's rate on robot01
JITTER = 0.03  # m, a standing person's box centre between two scans on robot01


def run(tracker, paths, start=100.0):
    """Feed paths [steps, people, 2]; the (ids, headings) of every step."""
    return [tracker.update(start + step * PERIOD, xy) for step, xy in enumerate(paths)]


def walk(origin, velocity, steps):
    """One person's positions [steps, 2] at a constant velocity."""
    return np.asarray(origin) + np.outer(np.arange(steps) * PERIOD, velocity)


def test_a_walker_gets_one_id_and_the_heading_they_walk():
    path = walk((2.0, 0.0), (0.0, 1.0), 20)  # along +y at 1 m/s
    out = run(tracking.Tracker(), path[:, None, :])
    assert {int(ids[0]) for ids, _ in out} == {1}
    assert math.isnan(out[0][1][0])  # no heading at the first sight
    assert math.isclose(out[-1][1][0], math.pi / 2, abs_tol=1e-6)


def test_a_person_standing_with_jitter_never_gets_a_heading():
    rng = np.random.default_rng(1)
    path = np.array([3.0, 1.0]) + rng.normal(0.0, JITTER, size=(300, 2))
    out = run(tracking.Tracker(), path[:, None, :])
    assert {int(ids[0]) for ids, _ in out} == {1}
    assert all(math.isnan(headings[0]) for _, headings in out)


def test_a_person_who_stops_keeps_the_heading_they_came_with():
    rng = np.random.default_rng(2)
    came = walk((0.0, 0.0), (-1.0, 0.0), 20)  # along -x
    stood = came[-1] + rng.normal(0.0, JITTER, size=(100, 2))
    out = run(tracking.Tracker(), np.concatenate([came, stood])[:, None, :])
    assert {int(ids[0]) for ids, _ in out} == {1}
    for _, headings in out[20:]:
        assert abs(abs(headings[0]) - math.pi) < math.radians(20)


def test_missed_scans_keep_the_id_and_a_long_gap_starts_a_new_one():
    path = walk((0.0, 0.0), (1.0, 0.0), 70)
    tracker = tracking.Tracker()
    seen = {}
    for step in list(range(10)) + list(range(13, 20)) + list(range(60, 70)):
        ids, _ = tracker.update(100.0 + step * PERIOD, path[step][None, :])
        seen[step] = int(ids[0])
    assert seen[13] == seen[9]  # three scans missed, 0.4 s
    assert seen[60] != seen[19]  # 4.1 s gone: over max_missed_seconds


def test_a_person_standing_unseen_for_two_seconds_keeps_id_and_heading():
    # What robot01 showed: a person close to the robot loses their box for 1 to 3 s.
    came = walk((0.0, 0.0), (0.0, 1.0), 20)
    tracker = tracking.Tracker()
    for step, xy in enumerate(came):
        ids, headings = tracker.update(100.0 + step * PERIOD, xy[None, :])
    for step in range(20, 30):  # stopped, the velocity dies away
        tracker.update(100.0 + step * PERIOD, came[-1][None, :])
    again, heading = tracker.update(100.0 + 50 * PERIOD, came[-1][None, :] + 0.05)
    assert again[0] == ids[0]
    assert math.isclose(heading[0], math.pi / 2, abs_tol=math.radians(5))


def test_a_weak_detection_continues_a_track_and_never_starts_one():
    path = walk((0.0, 0.0), (1.0, 0.0), 10)
    tracker = tracking.Tracker()
    ids, _ = tracker.update(100.0, path[0][None, :], [False])
    assert ids.tolist() == [0]  # weak, and no track to continue: not a person yet
    first, _ = tracker.update(100.1, path[1][None, :], [True])
    for step in range(2, 10):  # weak from here on, with a weak stranger 5 m away
        ids, headings = tracker.update(
            100.0 + step * PERIOD, [path[step], path[step] + [0.0, 5.0]], [False, False]
        )
        assert ids.tolist() == [first[0], 0]
    assert math.isclose(headings[0], 0.0, abs_tol=1e-6)  # and they still turn its heading
    assert math.isnan(headings[1])


def test_weak_detections_alone_do_not_carry_a_track_on():
    # Something that scores low stands where a person left: it must not inherit them for good.
    def weak_only(until):
        tracker = tracking.Tracker()
        first, _ = tracker.update(100.0, [[1.0, 1.0]])
        seen = {}
        for step in range(1, until):
            ids, _ = tracker.update(100.0 + step * PERIOD, [[1.0, 1.0]], [False])
            seen[step] = int(ids[0])
        return tracker, int(first[0]), seen

    tracker, first, seen = weak_only(40)
    assert seen[30] == first  # 3.0 s after the last strong one: max_missed_seconds
    assert seen[31] == 0 and seen[39] == 0
    # The track itself waits its max_missed_seconds from the last weak one it took: a strong
    # detection inside them is the same person, one after them a new one.
    ids, _ = tracker.update(100.0 + 55 * PERIOD, [[1.0, 1.0]])
    assert ids[0] == first
    tracker, first, _ = weak_only(70)
    ids, _ = tracker.update(100.0 + 70 * PERIOD, [[1.0, 1.0]])
    assert ids[0] != first
    # With a strong one now and then the weak ones go on: the person was there all along.
    tracker = tracking.Tracker()
    first, _ = tracker.update(100.0, [[1.0, 1.0]])
    for step in range(1, 80):
        ids, _ = tracker.update(100.0 + step * PERIOD, [[1.0, 1.0]], [step % 25 == 0])
        assert ids[0] == first[0]


def test_a_weak_detection_refused_leaves_the_track_to_a_strong_one():
    # A track too long without a strong detection, a weak box on it and a strong one beside it.
    tracker = tracking.Tracker()
    first, _ = tracker.update(100.0, [[1.0, 1.0]])
    for step in range(1, 31):
        tracker.update(100.0 + step * PERIOD, [[1.0, 1.0]], [False])
    ids, _ = tracker.update(100.0 + 35 * PERIOD, [[1.0, 1.0], [1.0, 1.5]], [False, True])
    assert ids.tolist() == [0, first[0]]


def test_a_walker_who_stops_while_unseen_keeps_their_id():
    # Lost at 1 m/s, found 2 s later where they stopped, 0.3 m on: at constant velocity they
    # would be expected 2 m on, outside any reach; the prediction fades instead.
    path = walk((0.0, 0.0), (1.0, 0.0), 20)
    tracker = tracking.Tracker()
    for step, xy in enumerate(path):
        ids, _ = tracker.update(100.0 + step * PERIOD, xy[None, :])
    again, _ = tracker.update(100.0 + 39 * PERIOD, path[-1][None, :] + [0.3, 0.0])
    assert again[0] == ids[0]


def test_the_reach_grows_while_a_track_is_unseen():
    # A person who turned while unseen comes back 1.0 m from where they were expected.
    tracker = tracking.Tracker()
    first, _ = tracker.update(100.0, [[0.0, 0.0]])
    soon, _ = tracker.update(100.1, [[1.0, 0.0]])
    assert soon[0] != first[0]  # 0.1 s on, 1.0 m away: someone else
    tracker = tracking.Tracker()
    first, _ = tracker.update(100.0, [[0.0, 0.0]])
    later, _ = tracker.update(102.0, [[1.0, 0.0]])
    assert later[0] == first[0]  # 2 s on: 0.6 + 2 x 0.3 = 1.2 m of reach


def test_two_people_side_by_side_keep_their_own_ids():
    a = walk((0.0, 0.0), (1.0, 0.0), 30)
    b = walk((0.0, 0.7), (1.0, 0.0), 30)
    out = run(tracking.Tracker(), np.stack([a, b], axis=1))
    assert all(ids.tolist() == [1, 2] for ids, _ in out)
    # The same two, listed the other way round, are still the same two.
    swapped = tracking.Tracker()
    run(swapped, np.stack([a, b], axis=1)[:10])
    ids, _ = swapped.update(100.0 + 10 * PERIOD, np.stack([b[10], a[10]]))
    assert ids.tolist() == [2, 1]


def test_people_passing_each_other_keep_their_ids():
    # 1.5 m/s towards each other on lanes 0.5 m apart: the expected positions tell them apart.
    a = walk((-3.0, 0.0), (1.5, 0.0), 40)
    b = walk((3.0, 0.5), (-1.5, 0.0), 40)
    out = run(tracking.Tracker(), np.stack([a, b], axis=1))
    assert all(ids.tolist() == [1, 2] for ids, _ in out)
    assert math.isclose(out[-1][1][0], 0.0, abs_tol=1e-6)
    assert math.isclose(abs(out[-1][1][1]), math.pi, abs_tol=1e-6)


def test_no_detections_and_time_going_back():
    tracker = tracking.Tracker()
    ids, headings = tracker.update(100.0, np.zeros((0, 2)))
    assert len(ids) == 0 and len(headings) == 0
    first, _ = tracker.update(100.1, [[1.0, 1.0]])
    again, headings = tracker.update(50.0, [[1.0, 1.0]])  # a bag restarted
    assert again[0] != first[0]
    assert math.isnan(headings[0])


def test_random_walkers_far_apart_never_swap_and_head_where_they_walk():
    rng = np.random.default_rng(3)
    for _ in range(50):
        people = int(rng.integers(1, 6))
        origins = np.column_stack([np.arange(people) * 10.0, rng.uniform(-1, 1, people)])
        angles = rng.uniform(-math.pi, math.pi, people)
        speeds = rng.uniform(0.6, 1.8, people)
        velocity = np.column_stack([speeds * np.cos(angles), speeds * np.sin(angles)])
        steps = np.arange(40)[:, None, None] * PERIOD
        paths = origins + steps * velocity + rng.normal(0.0, JITTER, size=(40, people, 2))
        # 10 m apart and at most 1.8 m/s for 1.5 s: no two come within reach of each other
        out = run(tracking.Tracker(), paths[:15])
        assert all(ids.tolist() == list(range(1, people + 1)) for ids, _ in out)
        error = np.abs((out[-1][1] - angles + math.pi) % (2 * math.pi) - math.pi)
        assert np.all(error < math.radians(45))
