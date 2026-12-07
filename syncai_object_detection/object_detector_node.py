"""
object_detector: 3D boxes of people and vehicles from Point-LIO's dense scan.

Subscribes to the cloud, and loads the model, only while `detected_objects`
has a subscriber: the dense scan costs Point-LIO a deskew pass it otherwise
skips, and the network a GPU (or a CPU the LIO needs).

Scans are taken in by the subscription and detected on by a worker thread, on
the newest one only, so a network slower than the lidar still stacks every
sweep and drops detections, not sweeps.

Only the boxes within `publish_max_range` of the robot are published, and a
scan's only when one of them is of `publish_trigger_classes` (people). A scan
without one sends nothing, so a consumer clears what it shows by its age.

People are tracked from scan to scan (tracking.py): the model's own yaw for a
person flips front to back, so their box is turned the way they walk and
carries the track's id. A person's score hovers around `score_threshold`, so
a box under it is still published when it continues a person's track.
"""

from dataclasses import dataclass
import math
import os
import threading
import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
import tf2_ros
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

from syncai_object_detection import centerpoint as cp
from syncai_object_detection import cloud_frames as cf
from syncai_object_detection import execution_providers as ep
from syncai_object_detection import tracking

REPORT_PERIOD = 10.0  # s between "how it is going" log lines


@dataclass
class ReportWindow:
    """What the node did since its last "how it is going" line."""

    started: float  # time.monotonic()
    scans_in: int = 0
    detected: int = 0
    detect_seconds: float = 0.0
    boxes: int = 0
    published: int = 0


class ObjectDetector(Node):
    def __init__(self):
        super().__init__("object_detector")
        declare = self.declare_parameter
        self._cloud_topic = declare("cloud_topic", "pointlio/body_cloud_dense").value
        self._model_dir = declare("model_dir", "models/lidar_centerpoint/base").value
        self._providers = declare("execution_providers", ["CPUExecutionProvider"]).value
        self._tensorrt = ep.TensorrtSettings(
            fp16=declare("tensorrt_fp16", True).value,
            # Relative to the cwd, the workspace root, as model_dir is.
            cache_dir=os.path.abspath(declare("tensorrt_cache_dir", "models/tensorrt_cache").value),
            workspace_bytes=declare("tensorrt_workspace_mb", 4096).value << 20,
        )
        self._trigger_classes = declare("publish_trigger_classes", ["PEDESTRIAN"]).value
        self._max_range = declare("publish_max_range", 5.0).value
        tracker_settings = tracking.TrackerSettings(
            match_distance=declare("track_match_distance", 0.6).value,
            max_missed_seconds=declare("track_max_missed_seconds", 3.0).value,
            velocity_time_constant=declare("track_velocity_time_constant", 0.5).value,
            moving_speed=declare("track_moving_speed", 0.3).value,
            match_distance_growth=declare("track_match_distance_growth", 0.3).value,
            prediction_time_constant=declare("track_prediction_time_constant", 1.0).value,
        )
        self._score = declare("score_threshold", 0.35).value
        # At or over score_threshold switches it off: no box is weak.
        self._continue_score = declare("track_continue_score_threshold", 0.2).value
        self._max_height = declare("max_height", 0.0).value
        self._tf_timeout = declare("transform_tolerance", 0.2).value
        self._odom_frame = declare("odom_frame", "pointlio_odom").value
        num_past = declare("num_past_frames", 2).value
        # The robot model's, so no default: a wrong height shifts every point's z.
        self._lidar_height = declare("lidar_height", Parameter.Type.DOUBLE).value
        if self._lidar_height is None:
            raise RuntimeError(
                "lidar_height is not set: it comes from params/models/<robot_model>.yaml, "
                "which object_detector.launch.py loads"
            )

        self._tf = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        # Its subscriptions are in a reentrant group of their own, which main()'s
        # second executor thread serves while _on_cloud waits for a transform.
        self._tf_listener = tf2_ros.TransformListener(self._tf, self)
        self._pub = self.create_publisher(Detection3DArray, "detected_objects", 10)

        self._lock = threading.Condition()
        self._sweeps = cf.SweepBuffer(num_past)
        self._tracker = tracking.Tracker(tracker_settings)
        self._pending = None  # (stamp msg, R_odom_body, t_odom_body) of the newest scan
        self._model = None
        self._trigger_labels = None  # publish_trigger_classes in the model's numbering
        self._sub = None
        self._stats = ReportWindow(time.monotonic())

        self.create_timer(1.0, self._watch_subscribers)
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._detect_loop, daemon=True)
        self._worker.start()
        self.get_logger().info(
            f"idle until detected_objects has a subscriber (model '{self._model_dir}', "
            f"lidar_height {self._lidar_height} m, {num_past} past frames, "
            f"publishing scans with {self._trigger_classes} within {self._max_range} m, "
            f"boxes from score {self._score}, tracks continued from {self._continue_score}, "
            f"{tracker_settings})"
        )

    def _watch_subscribers(self):
        wanted = self._pub.get_subscription_count() > 0
        if wanted and self._sub is None:
            if self._model is None and not self._load_model():
                return
            self._stats = ReportWindow(time.monotonic())
            self._sub = self.create_subscription(
                PointCloud2, self._cloud_topic, self._on_cloud, qos_profile_sensor_data
            )
            self.get_logger().info(
                f"detected_objects has a subscriber: detecting on {self._sub.topic_name}"
            )
        elif not wanted and self._sub is not None:
            self.destroy_subscription(self._sub)
            self._sub = None
            with self._lock:
                self._sweeps.clear()
                self._tracker.clear()
                self._pending = None
            self.get_logger().info("no subscriber left on detected_objects: stopped")

    def _load_model(self):
        path = os.path.abspath(self._model_dir)
        # TensorRT builds its engines here on a first start, which can take minutes.
        self.get_logger().info(
            f"loading the model in '{path}' on {self._providers}, {self._tensorrt}",
            throttle_duration_sec=10.0,
        )
        started = time.monotonic()
        try:
            # Checked before the sessions: a retry over a misspelt class reads a yaml, not an engine.
            trigger_labels = cp.class_labels(
                cp.ModelParams.load(path).class_names, self._trigger_classes
            )
            model = cp.CenterPoint(path, self._providers, self._tensorrt)
        except Exception as e:  # a missing file, an unknown class, an engine not built
            self.get_logger().error(
                f"cannot load the model in '{path}' after {time.monotonic() - started:.1f} s "
                f"({type(e).__name__}: {e}); trying again while detected_objects has a subscriber",
                throttle_duration_sec=10.0,
            )
            return False
        with self._lock:
            self._model = model
            self._trigger_labels = trigger_labels
        p = model.params
        self.get_logger().info(
            f"model '{path}' on {model.providers} in {time.monotonic() - started:.1f} s: "
            f"{p.grid[0]} x {p.grid[1]} pillars of {p.voxel_size[0]} m, "
            f"classes {list(p.class_names)}, publishing scans with {self._trigger_classes} "
            f"(labels {list(trigger_labels)})"
        )
        return True

    def _on_cloud(self, msg):
        stamp = Time.from_msg(msg.header.stamp)
        try:
            tf = self._tf.lookup_transform(
                self._odom_frame, msg.header.frame_id, stamp, Duration(seconds=self._tf_timeout)
            )
        except tf2_ros.TransformException as e:
            self.get_logger().warn(
                f"scan dropped: no transform {self._odom_frame} <- {msg.header.frame_id} at "
                f"{stamp.nanoseconds * 1e-9:.3f} within {self._tf_timeout} s ({e})",
                throttle_duration_sec=2.0,
            )
            return
        points = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        if len(points) == 0:
            self.get_logger().warn(
                f"scan dropped: {msg.width * msg.height} points in the message, none finite",
                throttle_duration_sec=2.0,
            )
            return
        q, v = tf.transform.rotation, tf.transform.translation
        R = cf.quat_to_matrix(q.x, q.y, q.z, q.w)
        t = np.array([v.x, v.y, v.z])
        with self._lock:
            self._sweeps.add(stamp.nanoseconds * 1e-9, points, R, t)
            self._pending = (msg.header.stamp, R, t)
            self._stats.scans_in += 1
            self._lock.notify()

    def stop(self):
        """End the worker; before the interpreter goes, or it dies inside the network."""
        self._stop.set()
        with self._lock:
            self._lock.notify()
        self._worker.join(timeout=5.0)

    def _detect_loop(self):
        while not self._stop.is_set():
            with self._lock:
                if self._pending is None:
                    self._lock.wait(timeout=1.0)
                if self._pending is None or self._model is None:
                    continue
                stamp, R_ob, t_ob = self._pending
                self._pending = None
                model = self._model
                trigger_labels = self._trigger_labels
                R, t, yaw = cf.level_from_odom(R_ob, t_ob, self._lidar_height)
                points = self._sweeps.stacked(R, t, self._max_height)
            started = time.monotonic()
            level_boxes = model.detect(points, min(self._score, self._continue_score))
            # Judged in the level frame, whose origin is on the ground under the lidar.
            near = cp.within_range(level_boxes, self._max_range)
            boxes = cf.boxes_to_odom(level_boxes, R, t, yaw)
            strong = boxes[:, cp.SCORE] >= self._score
            # Every person is tracked, so one walking into range already has a heading.
            people = cp.rows_with_labels(boxes, trigger_labels)
            with self._lock:
                ids, headings = self._tracker.update(
                    stamp.sec + stamp.nanosec * 1e-9, boxes[people, :2], strong[people]
                )
            track_ids = np.zeros(len(boxes), dtype=np.int64)
            track_ids[people] = ids
            # A box under score_threshold is published only as a tracked person's.
            keep = near & (strong | (track_ids > 0))
            boxes = cp.set_headings(boxes, people, headings)[keep]
            track_ids = track_ids[keep]
            published = cp.has_labels(boxes, trigger_labels)
            if published:
                try:
                    self._pub.publish(
                        self._to_msg(stamp, boxes, track_ids, model.params.class_names)
                    )
                except Exception:  # the context went down under a detection in flight
                    if rclpy.ok():
                        raise
                    return
            self._report(time.monotonic() - started, len(boxes), len(points), published)

    def _report(self, seconds, boxes, points, published):
        s = self._stats
        s.detected += 1
        s.detect_seconds += seconds
        s.boxes += boxes
        s.published += published
        elapsed = time.monotonic() - s.started
        if elapsed < REPORT_PERIOD:
            return
        self.get_logger().info(
            f"last {elapsed:.0f} s: {s.scans_in} scans in, {s.detected} detected on "
            f"({1000 * s.detect_seconds / s.detected:.0f} ms each, {points} points in the last), "
            f"{s.boxes} boxes within {self._max_range} m, {s.published} scans published "
            f"(with {self._trigger_classes})"
        )
        self._stats = ReportWindow(time.monotonic())

    def _to_msg(self, stamp, boxes, track_ids, class_names):
        """track_ids: one per box, 0 for a box that is not tracked."""
        out = Detection3DArray()
        out.header.stamp = stamp
        out.header.frame_id = self._odom_frame
        for b, track_id in zip(boxes, track_ids):
            det = Detection3D()
            det.header = out.header
            det.id = str(track_id) if track_id else ""
            centre = det.bbox.center
            centre.position.x, centre.position.y, centre.position.z = (float(c) for c in b[:3])
            centre.orientation.z = math.sin(b[cp.YAW] / 2)
            centre.orientation.w = math.cos(b[cp.YAW] / 2)
            det.bbox.size.x = float(b[cp.LENGTH])
            det.bbox.size.y = float(b[cp.WIDTH])
            det.bbox.size.z = float(b[cp.HEIGHT])
            result = ObjectHypothesisWithPose()
            result.hypothesis.class_id = class_names[int(b[cp.LABEL])]
            result.hypothesis.score = float(b[cp.SCORE])
            result.pose.pose = centre
            det.results.append(result)
            out.detections.append(det)
        return out


def main():
    rclpy.init()
    node = ObjectDetector()
    # Two threads: one for the scans and the watch timer, one for /tf.
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # No destroy_node(): the process is ending, and a second Ctrl-C (a
        # terminal sends one, the launch another) would land in it.
        node.stop()
        executor.shutdown(timeout_sec=2.0)
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
