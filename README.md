# SyncAI-Robot-Object-Detection

The ROS 2 (Humble) package `syncai_object_detection`: 3D boxes of people and
vehicles from the robot's LiDAR. One node, `object_detector`, runs a
CenterPoint (pillars) network on Point-LIO's dense scan and publishes each
detection's class, score, position, heading and size.

**Status: under evaluation.** The weights are trained on driving data (a
spinning lidar on a car roof, outdoors); how far they hold on a MID360 at knee
height is what `tools/` measures ("What it finds" has the first answer). The
package is cloned into the Workspace's `src/` by hand and no session starts it.

## The node

`/<robot_id>/object_detector` (Python, `rclpy`).

| | Name | Type | Notes |
|---|---|---|---|
| Subscribes | `pointlio/body_cloud_dense` | `sensor_msgs/PointCloud2` | Point-LIO's dense, deskewed scan in its body frame. Only while `detected_objects` has a subscriber |
| TF | `<robot_id>/pointlio_odom` ← the cloud's frame | | at each scan's stamp, to level the scan and stack past ones |
| Publishes | `detected_objects` | `vision_msgs/Detection3DArray` | in `<robot_id>/pointlio_odom`, stamped as the scan |

Each `Detection3D` carries one result: `hypothesis.class_id` is the model's own
class name (`CAR`, `TRUCK`, `BUS`, `BICYCLE`, `PEDESTRIAN`), `hypothesis.score`
its confidence. `bbox.center` is the box's centre with its heading as a yaw-only
orientation; `bbox.size` is x = length (along the heading), y = width,
z = height. `id` is empty.

What a consumer can rely on:

- **A scan with nothing in it still publishes**, an empty array, so boxes drawn
  from the scan before can be cleared.
- **Idle until someone listens.** With no subscriber on `detected_objects` the
  node holds no cloud subscription (Point-LIO then skips the dense scan's
  deskew) and runs nothing; the model is loaded at the first subscriber. So it
  starts, and idles, on a machine with no weights and no GPU.
- **The newest scan only.** Every scan is taken in and stacked, but a network
  slower than the lidar detects on the newest one and skips the rest; the rate
  of `detected_objects` is the network's, not the lidar's.
- **No tracking.** Nothing ties a box to the one before it: no id, no velocity,
  no "moving" or "parked". The boxes are for display; nothing here feeds
  navigation.

### Parameters

`params/object_detector_params.yaml`, then `params/models/<robot_model>.yaml`
(the launch refuses a model with no file).

| Parameter | Default | |
|---|---|---|
| `cloud_topic` | `pointlio/body_cloud_dense` | relative, so it follows the namespace |
| `model_dir` | `models/lidar_centerpoint/base` | a model bundle, relative to the cwd (the workspace root) |
| `execution_providers` | `["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]` | onnxruntime's, in order of preference; one the installed onnxruntime lacks is skipped with a warning |
| `tensorrt_cache_dir` | `models/tensorrt_cache` | TensorRT's engines, built on the first start and loaded after; relative to the cwd |
| `tensorrt_fp16` | true | TensorRT in half precision |
| `tensorrt_workspace_mb` | 4096 | MiB of scratch memory TensorRT may use to build and run an engine |
| `score_threshold` | 0.35 | boxes under it are not published |
| `num_past_frames` | 2 | scans stacked behind the newest |
| `max_height` | 0.0 | drop points this far above the ground, m; 0 keeps all |
| `transform_tolerance` | 0.2 | s a scan waits for its transform |
| `odom_frame` | `pointlio_odom` | the launch sets `<robot_id>/pointlio_odom` |
| `lidar_height` | per model, no default | Point-LIO's body frame above the ground, m: G23 0.481, M20 0.60. The Workspace's value (its `config/models/model_keys.yaml`) |

## The model

Autoware's CenterPoint ONNX bundles
([AutowareFoundation/lidar_centerpoint](https://huggingface.co/AutowareFoundation/lidar_centerpoint),
v4.1), fetched by `scripts/download_models.sh` into the workspace's `models/`
and never committed. Two are fetched: `base` (0.32 m pillars to 76.8 m) and
`short_range` (0.16 m pillars to 51.2 m).

A bundle is two graphs, a pillar encoder and a backbone-neck-head. What sits
before and after them (voxelisation, the pillar features, the BEV scatter, box
decoding, circle NMS) is `syncai_object_detection/centerpoint.py`, written from
the source of Autoware's
[`autoware_lidar_centerpoint`](https://github.com/autowarefoundation/autoware_universe/tree/main/perception/autoware_lidar_centerpoint)
(Apache-2.0) formula for formula, since the weights were trained against that
pre-processing. Its second NMS stage (IoU in BEV) is not ported.

The network wants a car's frame: level, x forward, z = 0 on the ground.
`cloud_frames.py` builds it from each scan's Point-LIO pose: the gravity-aligned
odom frame turned by the body's yaw, with its origin `lidar_height` below the
body. Past scans are stacked in the newest scan's frame, each point with its
age, as the model was trained.

### What it finds

One G23 bag so far, indoors (a lobby, corridors and a canteen, 9.5 minutes,
one scan every 4 s judged against the camera; 2026-12-03), with the pretrained
weights as they come:

- **People standing or walking in the open are found**: 15 of the 17 seen
  within 10 m, at `base`, three scans, score 0.35. The two missed had a box
  under the threshold (0.30, 0.19). At 11 to 15 m a walking person is boxed in
  about half the scans, so the boxes blink without a tracker.
- **People sitting, behind a table or a sofa back, or on a staircase are not**:
  none of 10, with no box even at 0.1.
- **Few false boxes**: about one per 10 scans, mostly a sofa as `CAR`. The
  canteen's tables and benches drew almost none.
- `base` beats `short_range` (15 against 10 of the 17), three scans beat one
  (15 against 13), and cropping the ceiling does not help.
- No vehicle has been in front of it yet.

**Licences.** The weights are Apache-2.0, but their training data includes
nuScenes and Argoverse 2, which are released for non-commercial use: settle
that before the model ships in a product.

## Running it

In the robot image, from the workspace root:

```bash
sudo apt install ros-humble-vision-msgs   # not in the image yet
pip install --user onnxruntime            # no rosdep key
src/syncai_object_detection/scripts/download_models.sh
colcon build --symlink-install --packages-select syncai_object_detection
ros2 launch syncai_object_detection object_detector.launch.py
```

The node then waits for a subscriber:

```bash
ros2 topic echo /<robot_id>/detected_objects
```

On a CPU a detection takes a third of a second or more (`base`, three scans:
0.35 s on an Apple M-series host, `short_range` 0.8 s there and 1.3 s in the
robot image under OrbStack), which is for replays on a workstation. On the
robot it needs a GPU execution provider, which the image does not have yet.

## Evaluating a bag

`tools/replay_bag.sh` plays a recorded bag's raw lidar and IMU through
Point-LIO and the node, and records the dense scans, `/tf` and the node's
boxes. `tools/eval_sweep.py` then runs the node's own core on those scans for
every combination of model, stacked scans and ceiling crop, and writes a CSV of
boxes, one picture per evaluated scan (the camera frame with the boxes
projected, beside the top view) and a video of a stretch. It needs the original
bag for the camera frames, `camera_info` and `/tf_static`.

```bash
# in the robot image, workspace root, no stack running; 1x only
src/syncai_object_detection/tools/replay_bag.sh record/<bag> record/<run>

# anywhere with uv (the script names its own dependencies)
uv run src/syncai_object_detection/tools/eval_sweep.py \
  --run record/<run> --original record/<bag> \
  --models models/lidar_centerpoint --out <dir> --clip 60 30
```

`replay_bag.sh` uses the Workspace's `config/cyclonedds.xml` (loopback only), so
a replay cannot reach a robot on the network. The bag must be uncompressed.

## Tests

```bash
uv run --with numpy --with pyyaml --with pytest python -m pytest test
```

`test/test_centerpoint.py` (pillars, scatter, decoding, NMS against hand-worked
numbers, TensorRT's input ranges), `test/test_cloud_frames.py` (the level
frame, the sweep stack) and `test/test_execution_providers.py` (the provider
list onnxruntime is handed, TensorRT's options) need neither ROS nor weights. The decoding as a whole is checked by eye on a
driving scan: `python -m syncai_object_detection.centerpoint <kitti .bin>
--model-dir <bundle> --z-offset 1.73` must put its `CAR` boxes on the cars.

## Licence

Apache-2.0 (`LICENSE`).
