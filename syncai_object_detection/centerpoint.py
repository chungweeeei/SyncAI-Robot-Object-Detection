"""
CenterPoint (pillars) on one point cloud, with onnxruntime. No ROS in here.

Runs the ONNX models Autoware releases (AutowareFoundation/lidar_centerpoint):
a pillar encoder and a backbone-neck-head, with the voxelisation before them
and the box decoding after them done here in numpy. Both follow Autoware's
autoware_lidar_centerpoint (Apache-2.0) formula for formula, because the
weights were trained against exactly that pre-processing.

The cloud must be in the frame the model was trained in: x forward, y left,
z up, level, with z = 0 on the ground (cloud_frames.py makes it).
"""

from dataclasses import dataclass
import math
import os

import numpy as np
import yaml

from syncai_object_detection import execution_providers as ep

# Fixed by the released models' training, not parameters of their yaml.
MAX_POINTS_PER_PILLAR = 32
PILLAR_CHANNELS = 32  # the encoder's output per pillar, the head's input channels
CIRCLE_NMS_DIST = 0.5  # m, Autoware's circle_nms_dist_threshold

# Pillars TensorRT tunes the encoder's kernels for; any count up to
# max_pillars still runs. A guess for three stacked MID360 sweeps: speed only.
TYPICAL_PILLARS = 6000

# Columns of a box row.
X, Y, Z, LENGTH, WIDTH, HEIGHT, YAW, SCORE, LABEL = range(9)


@dataclass(frozen=True)
class ModelParams:
    """What a model bundle's ml_package.param.yaml says about its grid."""

    class_names: tuple
    range_min: tuple  # x, y, z
    range_max: tuple
    voxel_size: tuple
    downsample: int
    encoder_features: int  # 9, or 10 with the z offset from the pillar centre
    max_pillars: int
    yaw_norm_thresholds: tuple

    @property
    def grid(self):
        """(nx, ny) pillars."""
        return (
            round((self.range_max[0] - self.range_min[0]) / self.voxel_size[0]),
            round((self.range_max[1] - self.range_min[1]) / self.voxel_size[1]),
        )

    @classmethod
    def load(cls, model_dir):
        path = os.path.join(model_dir, "ml_package.param.yaml")
        with open(path) as f:
            m = yaml.safe_load(f)["/**"]["ros__parameters"]["model_params"]
        if m["point_feature_size"] != 4 or m["has_variance"] or m["has_twist"]:
            raise ValueError(
                f"{path}: only x/y/z/time_lag models without variance or twist heads are "
                f"decoded here (point_feature_size {m['point_feature_size']}, has_variance "
                f"{m['has_variance']}, has_twist {m['has_twist']})"
            )
        if m["encoder_in_feature_size"] not in (9, 10):
            raise ValueError(
                f"{path}: encoder_in_feature_size {m['encoder_in_feature_size']} is not 9 or 10"
            )
        r = m["point_cloud_range"]
        return cls(
            class_names=tuple(m["class_names"]),
            range_min=tuple(r[:3]),
            range_max=tuple(r[3:]),
            voxel_size=tuple(m["voxel_size"]),
            downsample=int(m["downsample_factor"]),
            encoder_features=int(m["encoder_in_feature_size"]),
            max_pillars=int(m["max_voxel_size"]),
            yaw_norm_thresholds=tuple(m["yaw_norm_thresholds"]),
        )


def voxelize(points, p):
    """
    Group points into pillars.

    points: [N, 4] x, y, z, time_lag. Returns (features [P, 32, F] float32,
    coords [P, 2] int64 as (iy, ix)). Of a pillar's points the first 32 in input
    order are kept, so put the newest sweep first.
    """
    points = np.asarray(points, dtype=np.float32)
    lo = np.asarray(p.range_min, dtype=np.float32)
    hi = np.asarray(p.range_max, dtype=np.float32)
    vx, vy, vz = p.voxel_size
    nx, ny = p.grid

    pts = points[np.all((points[:, :3] >= lo) & (points[:, :3] < hi), axis=1)]
    if len(pts) == 0:
        return np.zeros((0, MAX_POINTS_PER_PILLAR, p.encoder_features), np.float32), np.zeros(
            (0, 2), np.int64
        )

    ix = np.clip(np.floor((pts[:, 0] - lo[0]) / vx).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((pts[:, 1] - lo[1]) / vy).astype(np.int64), 0, ny - 1)
    key = iy * nx + ix
    order = np.argsort(key, kind="stable")
    pts, key = pts[order], key[order]
    pillar_key, start, count = np.unique(key, return_index=True, return_counts=True)

    pillar = np.repeat(np.arange(len(pillar_key)), count)
    slot = np.arange(len(pts)) - np.repeat(start, count)
    # shortcut: over max_pillars the highest-y pillars go, Autoware drops arbitrary
    # ones; a MID360 scan fills a tenth of it, revisit for a denser lidar.
    keep = (slot < MAX_POINTS_PER_PILLAR) & (pillar < p.max_pillars)
    pts, pillar, slot = pts[keep], pillar[keep], slot[keep]
    n = min(len(pillar_key), p.max_pillars)
    pillar_key = pillar_key[:n]
    stored = np.minimum(count[:n], MAX_POINTS_PER_PILLAR)

    piy, pix = pillar_key // nx, pillar_key % nx
    mean = np.zeros((n, 3), np.float64)
    np.add.at(mean, pillar, pts[:, :3])
    mean = (mean / stored[:, None]).astype(np.float32)
    centre_x = ((pix + 0.5) * vx + lo[0]).astype(np.float32)
    centre_y = ((piy + 0.5) * vy + lo[1]).astype(np.float32)

    features = np.zeros((n, MAX_POINTS_PER_PILLAR, p.encoder_features), np.float32)
    features[pillar, slot, 0:4] = pts
    features[pillar, slot, 4:7] = pts[:, :3] - mean[pillar]
    features[pillar, slot, 7] = pts[:, 0] - centre_x[pillar]
    features[pillar, slot, 8] = pts[:, 1] - centre_y[pillar]
    if p.encoder_features == 10:
        features[pillar, slot, 9] = pts[:, 2] - (vz / 2 + lo[2])
    return features, np.stack([piy, pix], axis=1)


def scatter(pillar_features, coords, p):
    """Pillar features [P, C] onto the BEV canvas [1, C, ny, nx]."""
    nx, ny = p.grid
    canvas = np.zeros((1, pillar_features.shape[1], ny, nx), np.float32)
    canvas[0, :, coords[:, 0], coords[:, 1]] = pillar_features
    return canvas


def decode(heatmap, reg, height, dim, rot, p, score_threshold):
    """
    Head outputs ([C, H, W] each, raw) to boxes [M, 9], unsorted, before NMS.

    Yaw is the box's long axis from +x, counter-clockwise (ROS). The network's
    own angle is atan2(rot0, rot1) in mmdetection3d's legacy convention, which
    Autoware turns into this one with -yaw - pi/2.
    """
    score_all = 1.0 / (1.0 + np.exp(-heatmap.astype(np.float64)))
    label = np.argmax(score_all, axis=0)
    score = np.max(score_all, axis=0)
    yaw_norm = np.hypot(rot[0], rot[1])
    keep = (score >= score_threshold) & (yaw_norm >= np.asarray(p.yaw_norm_thresholds)[label])
    yi, xi = np.nonzero(keep)

    cell_x = p.voxel_size[0] * p.downsample
    cell_y = p.voxel_size[1] * p.downsample
    boxes = np.empty((len(yi), 9), np.float64)
    boxes[:, X] = cell_x * (xi + reg[0, yi, xi]) + p.range_min[0]
    boxes[:, Y] = cell_y * (yi + reg[1, yi, xi]) + p.range_min[1]
    boxes[:, Z] = height[0, yi, xi]
    boxes[:, WIDTH] = np.exp(dim[0, yi, xi])
    boxes[:, LENGTH] = np.exp(dim[1, yi, xi])
    boxes[:, HEIGHT] = np.exp(dim[2, yi, xi])
    boxes[:, YAW] = -np.arctan2(rot[0, yi, xi], rot[1, yi, xi]) - math.pi / 2
    boxes[:, SCORE] = score[yi, xi]
    boxes[:, LABEL] = label[yi, xi]
    return boxes


def circle_nms(boxes, dist=CIRCLE_NMS_DIST):
    """Keep the best box of every group whose centres are within dist; any class."""
    boxes = boxes[np.argsort(-boxes[:, SCORE], kind="stable")]
    dead = np.zeros(len(boxes), bool)
    kept = []
    for i in range(len(boxes)):
        if dead[i]:
            continue
        kept.append(i)
        d2 = (boxes[i + 1 :, X] - boxes[i, X]) ** 2 + (boxes[i + 1 :, Y] - boxes[i, Y]) ** 2
        dead[i + 1 :] |= d2 < dist * dist
    return boxes[kept]


def class_labels(class_names, wanted):
    """Each name in wanted as the label a box row carries for it, in the model's numbering."""
    # A misspelt or empty list would match no box and silence the output for good.
    if not wanted:
        raise ValueError(f"no class given; this model's classes are {list(class_names)}")
    unknown = [name for name in wanted if name not in class_names]
    if unknown:
        raise ValueError(f"no class {unknown} in this model; its classes are {list(class_names)}")
    return tuple(class_names.index(name) for name in wanted)


def rows_with_labels(boxes, labels):
    """The indices of the box rows that carry one of labels."""
    return np.flatnonzero(np.isin(boxes[:, LABEL], labels))


def has_labels(boxes, labels):
    """Whether any box row carries one of labels."""
    return len(rows_with_labels(boxes, labels)) > 0


def within_range(boxes, max_range):
    """Which box rows [M] have their centre within max_range of the frame's origin, in x and y."""
    return np.hypot(boxes[:, X], boxes[:, Y]) <= max_range


def set_headings(boxes, rows, headings):
    """
    A copy of boxes with rows' yaw replaced by headings (rad), one per row.

    A nan heading is "not known": the row's yaw becomes 0 and its length and
    width the larger of the two, a square, which is how a consumer tells.
    """
    out = np.array(boxes, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.int64)
    headings = np.asarray(headings, dtype=np.float64)
    unknown = rows[np.isnan(headings)]
    out[rows, YAW] = np.nan_to_num(headings, nan=0.0)
    out[unknown, LENGTH] = out[unknown, WIDTH] = np.maximum(
        boxes[unknown, LENGTH], boxes[unknown, WIDTH]
    )
    return out


def tensorrt_input_ranges(p):
    """(encoder, head) input shapes TensorRT builds for: every pillar count, one fixed grid."""
    nx, ny = p.grid
    per_pillar = (MAX_POINTS_PER_PILLAR, p.encoder_features)
    canvas = (1, PILLAR_CHANNELS, ny, nx)
    encoder = ep.ShapeRange(
        "input_features",
        (1, *per_pillar),
        (min(TYPICAL_PILLARS, p.max_pillars), *per_pillar),
        (p.max_pillars, *per_pillar),
    )
    return encoder, ep.ShapeRange("spatial_features", canvas, canvas, canvas)


class CenterPoint:
    """One model bundle (a directory with the two ONNX files and their yaml)."""

    def __init__(self, model_dir, providers=("CPUExecutionProvider",), tensorrt=None):
        """tensorrt: ep.TensorrtSettings, needed when providers name TensorRT."""
        import onnxruntime as ort  # here, so the numpy half imports without it

        self.params = ModelParams.load(model_dir)
        encoder_range, head_range = tensorrt_input_ranges(self.params)
        self._encoder = ort.InferenceSession(
            os.path.join(model_dir, "pts_voxel_encoder.onnx"),
            providers=ep.session_providers(providers, tensorrt, encoder_range),
        )
        self._head = ort.InferenceSession(
            os.path.join(model_dir, "pts_backbone_neck_head.onnx"),
            providers=ep.session_providers(providers, tensorrt, head_range),
        )
        self.providers = self._head.get_providers()

    def detect(self, points, score_threshold=0.35):
        """Boxes [M, 9] (see the column constants), best first, for points [N, 4]."""
        p = self.params
        features, coords = voxelize(points, p)
        if len(features) == 0:
            return np.zeros((0, 9))
        pillar_features = self._encoder.run(None, {"input_features": features})[0]
        canvas = scatter(pillar_features.reshape(len(features), -1), coords, p)
        heatmap, reg, height, dim, rot, _vel = (
            out[0] for out in self._head.run(None, {"spatial_features": canvas})
        )
        return circle_nms(decode(heatmap, reg, height, dim, rot, p, score_threshold))


def box_corners_bev(box):
    """The four BEV corners [4, 2] of a box row."""
    c, s = math.cos(box[YAW]), math.sin(box[YAW])
    half = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [box[LENGTH] / 2, box[WIDTH] / 2]
    return half @ np.array([[c, s], [-s, c]]) + box[[X, Y]]


def draw_bev(points, boxes, class_names, extent=30.0, px_per_m=16):
    """A top view (x up, y left) of points and boxes, as a BGR image. Needs OpenCV."""
    import cv2

    size = int(2 * extent * px_per_m)
    img = np.full((size, size, 3), 24, np.uint8)

    def to_px(xy):
        return np.stack([(extent - xy[:, 1]) * px_per_m, (extent - xy[:, 0]) * px_per_m], axis=1)

    uv = to_px(np.asarray(points)[:, :2]).astype(int)
    uv = uv[np.all((uv >= 0) & (uv < size), axis=1)]
    img[uv[:, 1], uv[:, 0]] = (200, 200, 200)
    palette = [(80, 200, 255), (80, 140, 255), (80, 80, 255), (255, 200, 80), (80, 255, 120)]
    for box in boxes:
        colour = palette[int(box[LABEL]) % len(palette)]
        corners = to_px(box_corners_bev(box)).astype(np.int32)
        cv2.polylines(img, [corners], True, colour, 2)
        # The front edge, so the heading reads.
        cv2.line(img, tuple(map(int, corners[0])), tuple(map(int, corners[1])), (255, 255, 255), 2)
        cv2.putText(
            img,
            f"{class_names[int(box[LABEL])][:3]} {box[SCORE]:.2f}",
            (int(corners[:, 0].min()), int(corners[:, 1].min()) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            colour,
            1,
        )
    cv2.drawMarker(img, (size // 2, size // 2), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
    return img


def main():
    """Run one .bin cloud (float32 x, y, z, intensity rows) and write its top view."""
    import argparse

    import cv2

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("bin", help="N x 4 float32 point file (KITTI / nuScenes style)")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--z-offset", type=float, default=0.0, help="sensor height above ground, m")
    ap.add_argument("--columns", type=int, default=4, help="floats per point in the file")
    ap.add_argument("--score", type=float, default=0.35)
    ap.add_argument("--out", default="bev.png")
    args = ap.parse_args()

    raw = np.fromfile(args.bin, dtype=np.float32).reshape(-1, args.columns)
    points = np.zeros((len(raw), 4), np.float32)  # time_lag 0: one sweep
    points[:, :3] = raw[:, :3]
    points[:, 2] += args.z_offset
    model = CenterPoint(args.model_dir)
    boxes = model.detect(points, args.score)
    for box in boxes:
        print(
            f"{model.params.class_names[int(box[LABEL])]:<10} {box[SCORE]:.2f}  "
            f"x {box[X]:7.2f} y {box[Y]:7.2f} z {box[Z]:5.2f}  "
            f"l {box[LENGTH]:.2f} w {box[WIDTH]:.2f} h {box[HEIGHT]:.2f}  "
            f"yaw {math.degrees(box[YAW]):7.1f}"
        )
    cv2.imwrite(args.out, draw_bev(points, boxes, model.params.class_names))
    print(f"{len(boxes)} boxes from {len(points)} points -> {args.out}")


if __name__ == "__main__":
    main()
