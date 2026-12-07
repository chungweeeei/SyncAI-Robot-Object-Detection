# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["onnxruntime", "numpy", "opencv-python-headless", "rosbags", "pyyaml"]
# ///
"""
Compare detector settings on one replayed run, offline: `uv run tools/eval_sweep.py -h`.

Reads the bag tools/replay_bag.sh recorded (dense scans, /tf, the node's boxes)
and the original bag it was replayed from (camera images, camera_info,
/tf_static), and runs the node's own core (centerpoint.py, cloud_frames.py) on
the scans for every combination of model x stacked frames x ceiling crop.

Writes, under --out: detections.csv (every box down to --csv-score),
frames/<config>/<stamp>.jpg (camera with the boxes projected, beside the top
view) for one scan every --every seconds, and clip_<config>.mp4 for every scan
of --clip. Prints per-config counts and how the node's recorded boxes compare
with this tool's for the node's settings.
"""

import argparse
import csv
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from syncai_object_detection import centerpoint as cp  # noqa: E402
from syncai_object_detection import cloud_frames as cf  # noqa: E402

# vision_msgs is not in rosbags' stock types, and a Humble bag carries no definitions.
VISION_MSGS = {
    "vision_msgs/msg/ObjectHypothesis": "string class_id\nfloat64 score\n",
    "vision_msgs/msg/ObjectHypothesisWithPose": (
        "vision_msgs/ObjectHypothesis hypothesis\ngeometry_msgs/PoseWithCovariance pose\n"
    ),
    "vision_msgs/msg/BoundingBox3D": "geometry_msgs/Pose center\ngeometry_msgs/Vector3 size\n",
    "vision_msgs/msg/Detection3D": (
        "std_msgs/Header header\nvision_msgs/ObjectHypothesisWithPose[] results\n"
        "vision_msgs/BoundingBox3D bbox\nstring id\n"
    ),
    "vision_msgs/msg/Detection3DArray": (
        "std_msgs/Header header\nvision_msgs/Detection3D[] detections\n"
    ),
}
PALETTE = [(80, 200, 255), (80, 140, 255), (80, 80, 255), (255, 200, 80), (80, 255, 120)]
BOX_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def transform_matrix(tf):
    q, v = tf.rotation, tf.translation
    T = np.eye(4)
    T[:3, :3] = cf.quat_to_matrix(q.x, q.y, q.z, q.w)
    T[:3, 3] = [v.x, v.y, v.z]
    return T


def cloud_xyz(msg):
    offsets = {f.name: f.offset for f in msg.fields}
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": ["<f4"] * 3,
            "offsets": [offsets[k] for k in "xyz"],
            "itemsize": msg.point_step,
        }
    )
    raw = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
    xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1)
    return xyz[np.isfinite(xyz).all(axis=1)]


class Camera:
    """camera_info's pinhole (plumb_bob) or fisheye (equidistant) model."""

    def __init__(self, info):
        self.K = np.array(info.k, dtype=np.float64).reshape(3, 3)
        self.D = np.array(info.d, dtype=np.float64)
        self.fisheye = info.distortion_model in ("equidistant", "fisheye")
        self.model = info.distortion_model

    def project(self, p_cam):
        p = np.asarray(p_cam, dtype=np.float64).reshape(-1, 1, 3)
        zero = np.zeros(3)
        if self.fisheye:
            uv, _ = cv2.fisheye.projectPoints(p, zero, zero, self.K, self.D[:4])
        else:
            uv, _ = cv2.projectPoints(p, zero, zero, self.K, self.D)
        return uv.reshape(-1, 2)


def static_chain(static_tfs, frame):
    """T with p_root = T @ p_frame, walking /tf_static up from frame; (root, T)."""
    T = np.eye(4)
    while frame in static_tfs:
        frame, T_parent_child = static_tfs[frame]
        T = T_parent_child @ T
    return frame, T


def read_original(bag_dir, typestore, body_link, camera_link):
    """camera_info and T_camera_body out of the bag the run was replayed from."""
    with AnyReader([Path(bag_dir)], default_typestore=typestore) as reader:
        static_tfs, info = {}, None
        conns = [
            c
            for c in reader.connections
            if c.topic == "/tf_static" or c.topic.endswith("/camera_info")
        ]
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            if conn.topic == "/tf_static":
                for tf in msg.transforms:
                    static_tfs[tf.child_frame_id] = (
                        tf.header.frame_id,
                        transform_matrix(tf.transform),
                    )
            else:
                info = msg
    if info is None or not static_tfs:
        sys.exit(f"{bag_dir}: needs /tf_static and camera_info (the bag's first file has them)")

    def find(link):
        names = [f for f in static_tfs if f == link or f.endswith("/" + link)]
        if len(names) != 1:
            sys.exit(f"{bag_dir}: {len(names)} frames named '{link}' in /tf_static")
        return names[0]

    root_c, T_root_cam = static_chain(static_tfs, find(camera_link))
    root_b, T_root_body = static_chain(static_tfs, find(body_link))
    if root_c != root_b:
        sys.exit(f"/tf_static: '{camera_link}' hangs off {root_c}, '{body_link}' off {root_b}")
    return Camera(info), np.linalg.inv(T_root_cam) @ T_root_body


def nearest_image(reader, conns, t_ns, window_ns=60_000_000):
    """The camera frame whose header stamp is nearest t_ns, decoded; None if none in reach."""
    best = None
    for conn, _, raw in reader.messages(
        connections=conns, start=t_ns - window_ns, stop=t_ns + 2 * window_ns
    ):
        msg = reader.deserialize(raw, conn.msgtype)
        gap = abs(stamp_ns(msg.header.stamp) - t_ns)
        if best is None or gap < best[0]:
            best = (gap, msg)
    if best is None or best[0] > window_ns:
        return None
    return cv2.imdecode(np.frombuffer(best[1].data, np.uint8), cv2.IMREAD_COLOR)


def box_corners(box):
    """The 8 corners [8, 3] of a box row; z is the box's centre."""
    bev = cp.box_corners_bev(box)
    half = box[cp.HEIGHT] / 2
    return np.concatenate(
        [
            np.column_stack([bev, np.full(4, box[cp.Z] - half)]),
            np.column_stack([bev, np.full(4, box[cp.Z] + half)]),
        ]
    )


def draw_camera(image, camera, T_cam_level, points, boxes, class_names):
    """The camera frame with the scan's points and the boxes projected onto it."""
    h, w = image.shape[:2]

    def to_cam(p):
        return p @ T_cam_level[:3, :3].T + T_cam_level[:3, 3]

    pc = to_cam(points[:, :3].astype(np.float64))
    pc = pc[pc[:, 2] > 0.3]
    if len(pc):
        uv = camera.project(pc).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        depth = np.clip(pc[ok, 2] / 15.0, 0, 1)
        colour = np.column_stack([255 * (1 - depth), 255 * depth, np.full(len(depth), 60)]).astype(
            np.uint8
        )
        for du in (0, 1, 2):  # 3 x 3 px dots: one pixel does not show at 1280 x 720
            for dv in (0, 1, 2):
                image[np.minimum(uv[ok, 1] + dv, h - 1), np.minimum(uv[ok, 0] + du, w - 1)] = colour
    for box in boxes:
        corners = to_cam(box_corners(box))
        if corners[:, 2].min() < 0.2:
            continue  # partly behind the lens
        uv = camera.project(corners)
        if not ((uv[:, 0] > -w) & (uv[:, 0] < 2 * w) & (uv[:, 1] > -h) & (uv[:, 1] < 2 * h)).all():
            continue
        colour = PALETTE[int(box[cp.LABEL]) % len(PALETTE)]
        for a, b in BOX_EDGES:
            cv2.line(image, tuple(map(int, uv[a])), tuple(map(int, uv[b])), colour, 2)
        cv2.putText(
            image,
            f"{class_names[int(box[cp.LABEL])][:3]} {box[cp.SCORE]:.2f}",
            (int(uv[:, 0].min()), int(uv[:, 1].min()) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            colour,
            2,
        )
    return image


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, help="bag recorded by tools/replay_bag.sh")
    ap.add_argument("--original", required=True, help="the (uncompressed) bag it replayed")
    ap.add_argument("--models", required=True, help="directory holding base/ and short_range/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", default=["base", "short_range"])
    ap.add_argument("--frames", nargs="+", type=int, default=[1, 3], help="scans stacked")
    ap.add_argument(
        "--crops",
        nargs="+",
        type=float,
        default=[0.0, 2.5],
        help="max_height values, m; 0 = keep every point",
    )
    ap.add_argument("--every", type=float, default=4.0, help="s between evaluated scans")
    ap.add_argument(
        "--clip",
        nargs=2,
        type=float,
        metavar=("START", "LENGTH"),
        help="s from the first scan: every scan of it, as a video",
    )
    ap.add_argument("--clip-configs", nargs="+", default=["base_f3_full"])
    ap.add_argument("--lidar-height", type=float, default=0.481, help="the G23's")
    ap.add_argument("--score", type=float, default=0.35, help="boxes drawn and counted")
    ap.add_argument("--csv-score", type=float, default=0.1, help="boxes written to the CSV")
    ap.add_argument(
        "--node-config",
        default="base_f3_full",
        help="the settings the node ran with, for the comparison with its boxes",
    )
    ap.add_argument("--check", type=int, default=20, help="node messages to compare")
    ap.add_argument(
        "--max-range", type=float, default=5.0, help="the node's publish_max_range in the run"
    )
    ap.add_argument("--body-link", default="lidar_top_imu", help="URDF link of the LIO body")
    ap.add_argument("--camera-link", default="camera_optical_frame")
    args = ap.parse_args()

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    for name, text in VISION_MSGS.items():
        typestore.register(get_types_from_msg(text, name))

    camera, T_cam_body = read_original(args.original, typestore, args.body_link, args.camera_link)
    print(
        f"camera model {camera.model}, fx {camera.K[0, 0]:.0f}; camera <- body translation "
        f"{np.round(T_cam_body[:3, 3], 3).tolist()}"
    )

    models = {v: cp.CenterPoint(str(Path(args.models) / v)) for v in args.variants}
    configs = {}  # name -> (variant, frames, crop)
    for v in args.variants:
        for n in args.frames:
            for crop in args.crops:
                configs[f"{v}_f{n}_{'crop' if crop > 0 else 'full'}"] = (v, n, crop)
    class_names = next(iter(models.values())).params.class_names

    out = Path(args.out)
    for name in configs:
        (out / "frames" / name).mkdir(parents=True, exist_ok=True)
    stats = {
        name: {
            "frames": 0,
            "seconds": 0.0,
            "boxes": np.zeros(len(class_names), int),
            "near": np.zeros(len(class_names), int),
        }
        for name in configs
    }
    videos, node_diffs, node_checked = {}, [], 0

    with (
        AnyReader([Path(args.run)], default_typestore=typestore) as run,
        AnyReader([Path(args.original)], default_typestore=typestore) as original,
        open(out / "detections.csv", "w", newline="") as csv_file,
    ):
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "stamp",
                "config",
                "class",
                "score",
                "x",
                "y",
                "z",
                "length",
                "width",
                "height",
                "yaw",
                "range",
            ]
        )
        image_conns = [c for c in original.connections if c.topic.endswith("/image_raw/compressed")]

        poses, node_boxes = {}, {}
        side = [
            c for c in run.connections if c.topic == "/tf" or c.topic.endswith("/detected_objects")
        ]
        for conn, _, raw in run.messages(connections=side):
            msg = run.deserialize(raw, conn.msgtype)
            if conn.topic == "/tf":
                for tf in msg.transforms:
                    if tf.child_frame_id.endswith("/pointlio_body"):
                        poses[stamp_ns(tf.header.stamp)] = transform_matrix(tf.transform)
            else:
                node_boxes[stamp_ns(msg.header.stamp)] = np.array(
                    [
                        [
                            d.bbox.center.position.x,
                            d.bbox.center.position.y,
                            d.results[0].hypothesis.score,
                        ]
                        for d in msg.detections
                    ]
                ).reshape(-1, 3)
        print(f"run: {len(poses)} body poses, {len(node_boxes)} detection messages from the node")

        sweeps = cf.SweepBuffer(max(args.frames) - 1)
        first = last_done = None
        clouds = [c for c in run.connections if c.topic.endswith("/pointlio/body_cloud_dense")]
        for conn, _, raw in run.messages(connections=clouds):
            msg = run.deserialize(raw, conn.msgtype)
            t_ns = stamp_ns(msg.header.stamp)
            if t_ns not in poses:
                continue  # the recorder missed this scan's transform
            T_odom_body = poses[t_ns]
            sweeps.add(t_ns * 1e-9, cloud_xyz(msg), T_odom_body[:3, :3], T_odom_body[:3, 3])
            first = first if first is not None else t_ns
            since = (t_ns - first) * 1e-9

            in_clip = args.clip is not None and args.clip[0] <= since < args.clip[0] + args.clip[1]
            sampled = last_done is None or (t_ns - last_done) * 1e-9 >= args.every
            check = t_ns in node_boxes and node_checked < args.check
            todo = set(configs) if sampled else set()
            if in_clip:
                todo |= set(args.clip_configs)
            if check:
                todo.add(args.node_config)
            if not todo:
                continue
            if sampled:
                last_done = t_ns

            R, t, yaw = cf.level_from_odom(
                T_odom_body[:3, :3], T_odom_body[:3, 3], args.lidar_height
            )
            T_level_odom = np.eye(4)
            T_level_odom[:3, :3], T_level_odom[:3, 3] = R, t
            T_cam_level = T_cam_body @ np.linalg.inv(T_odom_body) @ np.linalg.inv(T_level_odom)
            image = nearest_image(original, image_conns, t_ns) if (sampled or in_clip) else None

            for name in sorted(todo):
                variant, frames, crop = configs[name]
                points = sweeps.stacked(R, t, crop)
                # Stacked newest first; a stack of n scans is the lags under n lidar periods.
                points = points[points[:, 3] < (frames - 0.5) * 0.1]
                started = time.monotonic()
                boxes = models[variant].detect(points, args.csv_score)
                seconds = time.monotonic() - started
                shown = boxes[boxes[:, cp.SCORE] >= args.score]

                if check and name == args.node_config:
                    node_checked += 1
                    # The node publishes only the boxes within its publish_max_range.
                    mine = cf.boxes_to_odom(
                        shown[cp.within_range(shown, args.max_range)], R, t, yaw
                    )
                    # Over the threshold only: the node also sends a tracked person's weaker box.
                    theirs = node_boxes[t_ns][node_boxes[t_ns][:, 2] >= args.score]
                    if len(mine) != len(theirs):
                        node_diffs.append(math.inf)
                    elif len(mine):
                        d = np.linalg.norm(mine[:, None, :2] - theirs[None, :, :2], axis=2)
                        node_diffs.append(float(d.min(axis=1).max()))
                    else:
                        node_diffs.append(0.0)
                if not (sampled or (in_clip and name in args.clip_configs)):
                    continue

                for b in boxes:
                    writer.writerow(
                        [
                            f"{t_ns * 1e-9:.3f}",
                            name,
                            class_names[int(b[cp.LABEL])],
                            f"{b[cp.SCORE]:.3f}",
                            *(f"{v:.3f}" for v in b[:7]),
                            f"{math.hypot(b[cp.X], b[cp.Y]):.2f}",
                        ]
                    )
                if sampled:
                    s = stats[name]
                    s["frames"] += 1
                    s["seconds"] += seconds
                    labels = shown[:, cp.LABEL].astype(int)
                    s["boxes"] += np.bincount(labels, minlength=len(class_names))
                    near = np.hypot(shown[:, cp.X], shown[:, cp.Y]) < 10.0
                    s["near"] += np.bincount(labels[near], minlength=len(class_names))

                bev = cp.draw_bev(points, shown, class_names, extent=15.0, px_per_m=24)
                view = (
                    np.zeros((720, 1280, 3), np.uint8)
                    if image is None
                    else draw_camera(
                        cv2.resize(image.copy(), (1280, 720)),
                        camera,
                        T_cam_level,
                        points,
                        shown,
                        class_names,
                    )
                )
                frame = np.hstack([view, bev])
                cv2.putText(
                    frame,
                    f"{name}  t {since:6.1f} s  {len(points)} pts  {len(shown)} boxes "
                    f">= {args.score}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                if sampled:
                    cv2.imwrite(
                        str(out / "frames" / name / f"{since:07.1f}.jpg"),
                        frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 80],
                    )
                if in_clip and name in args.clip_configs:
                    if name not in videos:
                        videos[name] = cv2.VideoWriter(
                            str(out / f"clip_{name}.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            10.0,
                            (frame.shape[1], frame.shape[0]),
                        )
                    videos[name].write(frame)

    for video in videos.values():
        video.release()

    print(f"\nboxes >= {args.score} over the sampled scans (all ranges / within 10 m):")
    print(
        f"{'config':<24}{'scans':>6}{'ms':>7}  " + "  ".join(f"{c[:10]:>12}" for c in class_names)
    )
    for name, s in stats.items():
        if s["frames"]:
            cells = "  ".join(f"{a:>5} /{b:>5}" for a, b in zip(s["boxes"], s["near"]))
            print(f"{name:<24}{s['frames']:>6}{1000 * s['seconds'] / s['frames']:>7.0f}  {cells}")
    if node_diffs:
        same = [d for d in node_diffs if d < 0.05]
        print(
            f"\nnode vs this tool ({args.node_config}): {len(same)} of {len(node_diffs)} messages "
            f"agree within 5 cm (same boxes); the rest differ in count or position"
        )


if __name__ == "__main__":
    main()
