"""voxelize / scatter / decode / circle_nms / class selection against hand-worked numbers.
No weights, no ROS."""

import math

import numpy as np
import pytest

from syncai_object_detection import centerpoint as cp

P9 = cp.ModelParams(
    class_names=("CAR", "PEDESTRIAN"),
    range_min=(-8.0, -8.0, -4.0),
    range_max=(8.0, 8.0, 6.0),
    voxel_size=(0.5, 0.5, 10.0),
    downsample=1,
    encoder_features=9,
    max_pillars=100,
    yaw_norm_thresholds=(0.3, 0.0),
)
P10 = cp.ModelParams(**{**P9.__dict__, "encoder_features": 10, "downsample": 2})


def test_voxelize_places_points_and_offsets():
    pts = np.array(
        [
            [0.1, 0.2, 1.0, 0.0],  # pillar ix 16, iy 16: centre (0.25, 0.25)
            [0.3, 0.4, 2.0, 0.1],  # same pillar
            [-7.9, 7.9, 0.5, 0.0],  # ix 0, iy 31
            [8.0, 0.0, 0.0, 0.0],  # x == range max: outside
            [0.0, 0.0, 6.5, 0.0],  # above the range
        ],
        np.float32,
    )
    features, coords = cp.voxelize(pts, P9)
    assert coords.tolist() == [[16, 16], [31, 0]]  # (iy, ix), sorted by iy then ix
    assert features.shape == (2, 32, 9)
    a, b = features[0, 0], features[0, 1]
    np.testing.assert_allclose(a[:4], [0.1, 0.2, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(a[4:7], [-0.1, -0.1, -0.5], atol=1e-6)  # minus the mean
    np.testing.assert_allclose(a[7:9], [-0.15, -0.05], atol=1e-6)  # minus the centre
    np.testing.assert_allclose(b[4:7], [0.1, 0.1, 0.5], atol=1e-6)
    assert b[3] == np.float32(0.1)
    assert not features[0, 2:].any() and not features[1, 1:].any()  # padding is zero


def test_voxelize_tenth_feature_and_cap():
    pts = np.zeros((40, 4), np.float32)
    pts[:, 2] = 2.0
    pts[:, 3] = np.arange(40)
    features, coords = cp.voxelize(pts, P10)
    assert features.shape == (1, 32, 10)
    assert features[0, :, 3].tolist() == list(range(32))  # the first 32, in input order
    np.testing.assert_allclose(features[0, :, 9], 2.0 - (10.0 / 2 - 4.0))  # z - pillar centre z


def test_voxelize_empty():
    features, coords = cp.voxelize(np.zeros((0, 4), np.float32), P9)
    assert features.shape == (0, 32, 9) and coords.shape == (0, 2)


def test_scatter_is_row_y_column_x():
    canvas = cp.scatter(np.array([[1.0, 2.0]], np.float32), np.array([[3, 5]]), P9)
    assert canvas.shape == (1, 2, 32, 32)
    assert canvas[0, :, 3, 5].tolist() == [1.0, 2.0]
    assert canvas.sum() == 3.0


def head(peaks, shape=(16, 16)):
    """Head outputs with the given cells set: (class, yi, xi, logit, sin, cos)."""
    heatmap = np.full((2, *shape), -10.0, np.float32)
    reg = np.zeros((2, *shape), np.float32)
    height = np.zeros((1, *shape), np.float32)
    dim = np.zeros((3, *shape), np.float32)
    rot = np.zeros((2, *shape), np.float32)
    for c, yi, xi, logit, s, co in peaks:
        heatmap[c, yi, xi] = logit
        reg[:, yi, xi] = (0.25, 0.75)
        height[0, yi, xi] = 0.9
        dim[:, yi, xi] = np.log([0.6, 0.8, 1.7])  # w, l, h
        rot[:, yi, xi] = (s, co)
    return heatmap, reg, height, dim, rot


def test_decode_one_peak():
    boxes = cp.decode(*head([(1, 4, 6, 2.0, 0.0, 1.0)]), P10, 0.35)
    assert boxes.shape == (1, 9)
    b = boxes[0]
    # cell = 0.5 m voxel x downsample 2
    assert math.isclose(b[cp.X], 1.0 * (6 + 0.25) - 8.0)
    assert math.isclose(b[cp.Y], 1.0 * (4 + 0.75) - 8.0)
    assert math.isclose(b[cp.Z], 0.9, rel_tol=1e-6)
    np.testing.assert_allclose(b[[cp.LENGTH, cp.WIDTH, cp.HEIGHT]], [0.8, 0.6, 1.7], rtol=1e-6)
    # atan2(0, 1) = 0 -> -0 - pi/2, in the head's float32
    assert math.isclose(b[cp.YAW], -math.pi / 2, abs_tol=1e-6)
    assert math.isclose(b[cp.SCORE], 1 / (1 + math.exp(-2.0)), rel_tol=1e-6)
    assert b[cp.LABEL] == 1


def test_decode_thresholds():
    peaks = [
        (0, 1, 1, -1.0, 0.0, 1.0),  # score 0.27: under the score threshold
        (0, 2, 2, 2.0, 0.1, 0.1),  # CAR with a yaw vector of norm 0.14 < 0.3
        (1, 3, 3, 2.0, 0.1, 0.1),  # PEDESTRIAN: its yaw threshold is 0
    ]
    boxes = cp.decode(*head(peaks), P9, 0.35)
    assert boxes[:, cp.LABEL].tolist() == [1.0]


def test_circle_nms_keeps_the_best_of_a_group():
    boxes = np.zeros((4, 9))
    boxes[:, cp.X] = [0.0, 0.3, 0.6, 5.0]
    boxes[:, cp.SCORE] = [0.5, 0.9, 0.4, 0.2]
    kept = cp.circle_nms(boxes)
    # 0.9 at x 0.3 takes 0.0 and 0.6 (both within 0.5 m); 5.0 stands alone
    assert kept[:, cp.X].tolist() == [0.3, 5.0]


MODEL_CLASSES = ("CAR", "TRUCK", "BUS", "BICYCLE", "PEDESTRIAN")  # both released bundles'


def box_rows(*labels):
    """Box rows that differ only in their label; the other columns do not matter here."""
    rows = np.zeros((len(labels), 9))
    rows[:, cp.LABEL] = labels
    return rows


def test_class_labels_number_names_as_the_model_does():
    assert cp.class_labels(MODEL_CLASSES, ["PEDESTRIAN"]) == (4,)
    assert cp.class_labels(MODEL_CLASSES, ["PEDESTRIAN", "CAR"]) == (4, 0)


def test_class_labels_refuses_a_name_the_model_does_not_have():
    with pytest.raises(ValueError, match="PEDESTRAIN"):
        cp.class_labels(MODEL_CLASSES, ["PEDESTRAIN"])


def test_class_labels_refuses_an_empty_list():
    with pytest.raises(ValueError, match="no class given"):
        cp.class_labels(MODEL_CLASSES, [])


def test_has_labels():
    pedestrian = cp.class_labels(MODEL_CLASSES, ["PEDESTRIAN"])
    assert cp.has_labels(box_rows(4, 0), pedestrian)  # a person and a car
    assert not cp.has_labels(box_rows(0, 3), pedestrian)  # a car and a bicycle
    assert not cp.has_labels(np.zeros((0, 9)), pedestrian)  # nothing detected
    assert cp.rows_with_labels(box_rows(4, 0, 4), pedestrian).tolist() == [0, 2]


def test_has_labels_matches_a_box_by_box_check_on_random_scans():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        labels = tuple(
            rng.choice(len(MODEL_CLASSES), size=rng.integers(1, 4), replace=False).tolist()
        )
        boxes = box_rows(*rng.integers(0, len(MODEL_CLASSES), size=rng.integers(0, 10)))
        expected = any(int(row[cp.LABEL]) in labels for row in boxes)
        assert cp.has_labels(boxes, labels) == expected


def test_within_range_measures_in_x_and_y_only():
    boxes = np.zeros((4, 9))
    boxes[:, :3] = [[3.0, 4.0, 9.0], [3.0, 4.1, 0.0], [-5.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert cp.within_range(boxes, 5.0).tolist() == [True, False, True, True]
    assert cp.within_range(np.zeros((0, 9)), 5.0).tolist() == []


def test_set_headings_turns_the_rows_and_squares_the_unknown():
    boxes = np.array(
        [
            [1.0, 0.0, 0.9, 0.6, 0.7, 1.7, 2.0, 0.9, 4.0],  # a person who walks
            [2.0, 0.0, 0.9, 4.5, 1.9, 1.5, 0.3, 0.8, 0.0],  # a car: not in rows
            [3.0, 0.0, 0.9, 0.6, 0.7, 1.7, -1.0, 0.7, 4.0],  # a person who never walked
        ]
    )
    out = cp.set_headings(boxes, [0, 2], [1.5, math.nan])
    assert out[0].tolist() == [1.0, 0.0, 0.9, 0.6, 0.7, 1.7, 1.5, 0.9, 4.0]
    assert out[1].tolist() == boxes[1].tolist()
    assert out[2].tolist() == [3.0, 0.0, 0.9, 0.7, 0.7, 1.7, 0.0, 0.7, 4.0]
    assert boxes[0, cp.YAW] == 2.0  # the input is not written to
    assert cp.set_headings(boxes, [], []).tolist() == boxes.tolist()


def test_set_headings_matches_a_row_by_row_rule_on_random_boxes():
    rng = np.random.default_rng(4)
    for _ in range(500):
        boxes = rng.uniform(0.1, 5.0, size=(rng.integers(0, 12), 9))
        rows = np.flatnonzero(rng.random(len(boxes)) < 0.5)
        headings = np.where(rng.random(len(rows)) < 0.5, math.nan, rng.uniform(-3, 3, len(rows)))
        out = cp.set_headings(boxes, rows, headings)
        for i, box in enumerate(boxes):
            expected = box.copy()
            if i in rows:
                heading = headings[list(rows).index(i)]
                if math.isnan(heading):
                    expected[cp.YAW] = 0.0
                    expected[cp.LENGTH] = expected[cp.WIDTH] = max(box[cp.LENGTH], box[cp.WIDTH])
                else:
                    expected[cp.YAW] = heading
            assert out[i].tolist() == expected.tolist()


def test_tensorrt_ranges_cover_every_pillar_count_and_the_whole_grid():
    wide = cp.ModelParams(
        **{**P9.__dict__, "range_min": (-8.0, -4.0, -4.0), "range_max": (8.0, 4.0, 6.0)}
    )
    encoder, head_range = cp.tensorrt_input_ranges(wide)
    assert encoder.input_name == "input_features"
    assert encoder.min == (1, 32, 9)
    assert encoder.opt == (100, 32, 9)  # the typical count, capped at max_pillars
    assert encoder.max == (100, 32, 9)
    # grid (nx, ny) = (32, 16): the canvas is rows y, columns x
    assert head_range.input_name == "spatial_features"
    assert head_range.min == head_range.opt == head_range.max == (1, 32, 16, 32)


def test_tensorrt_ranges_tune_for_the_typical_pillar_count():
    big = cp.ModelParams(**{**P10.__dict__, "max_pillars": 40000})
    encoder, _ = cp.tensorrt_input_ranges(big)
    assert encoder.opt == (cp.TYPICAL_PILLARS, 32, 10)
    assert encoder.max == (40000, 32, 10)


def test_box_corners_follow_yaw():
    box = np.array([1.0, 2.0, 0.0, 4.0, 2.0, 1.5, math.pi / 2, 0.9, 0.0])
    corners = cp.box_corners_bev(box)
    # length along +y after a quarter turn: front edge at y = 4
    np.testing.assert_allclose(corners[:2, 1], [4.0, 4.0], atol=1e-9)
    np.testing.assert_allclose(sorted(corners[:, 0]), [0.0, 0.0, 2.0, 2.0], atol=1e-9)
