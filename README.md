# SyncAI-Robot-Object-Detection

The ROS 2 (Humble) package `syncai_object_detection`: 3D boxes of people and
vehicles from the robot's LiDAR. One node, `object_detector`, runs a
CenterPoint (pillars) network on Point-LIO's dense scan and, for every scan
with a person within 5 m of the robot, publishes each detection's class, score,
position, heading and size. People are tracked: each keeps an id and is turned
the way they walk.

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
| Publishes | `detected_objects` | `vision_msgs/Detection3DArray` | in `<robot_id>/pointlio_odom`, stamped as the scan; only the boxes within `publish_max_range` (5 m), and only the scans with a box of `publish_trigger_classes` (`PEDESTRIAN`) among them |

Each `Detection3D` carries one result: `hypothesis.class_id` is the model's own
class name (`CAR`, `TRUCK`, `BUS`, `BICYCLE`, `PEDESTRIAN`), `hypothesis.score`
its confidence. `bbox.center` is the box's centre with its heading as a yaw-only
orientation; `bbox.size` is x = length (along the heading), y = width,
z = height.

**A person's heading is the way they walk, not the model's.** The model's own
yaw for a person flips front to back from scan to scan (on robot01 a person
standing still had a quarter to a third of their boxes turned by 180°), so
the boxes of `publish_trigger_classes` are tracked and each is turned along
its track's smoothed velocity. A person who stops keeps the heading they came
with, whichever way they then turn on the spot. **One who has not walked yet
has no heading**: their box has yaw 0 and a square footprint (length = width),
which is how to tell. `id` is the track's number, the same from scan to scan
while the person stays detected (a new one after 3 s unseen), and empty for
every other class, whose yaw is the model's.

**A tracked person's box may score under `score_threshold`.** A person's
score hovers around it (median 0.47 within 5 m), so on one G23 bag people
within 5 m had a box at or over 0.35 in 42 % of the scans, and a new id
after most of the longer gaps. A box down to `track_continue_score_threshold`
(0.20) is therefore published when it continues a person's track; it never
starts one, and not for longer than `track_max_missed_seconds` after the
track's last box at or over `score_threshold`. On that bag: a box in 73 % of
the scans, 31 ids where there were 83. Every other class is published from
`score_threshold` up, as before.

What a consumer can rely on:

- **Only what is near, and only the scans with a person**: boxes further
  than `publish_max_range` (5 m, horizontal, from under the lidar) are
  dropped, and a scan is sent when one of the boxes left is of
  `publish_trigger_classes` (`PEDESTRIAN`). A scan without one sends nothing,
  not an empty array. So no message means no one within range *or* a node
  that has stopped, and a consumer clears the boxes it shows by their age;
  a scan or two without the person between two with them is common. Pick
  the people out by `class_id`; the other classes within range come along.
- **Idle until someone listens.** With no subscriber on `detected_objects` the
  node holds no cloud subscription (Point-LIO then skips the dense scan's
  deskew) and runs nothing; the model is loaded at the first subscriber. So it
  starts, and idles, on a machine with no weights and no GPU.
- **The newest scan only.** Every scan is taken in and stacked, but a network
  slower than the lidar detects on the newest one and skips the rest; the rate
  of `detected_objects` is at most the network's, not the lidar's.
- **Tracking is for people only, and simple**: nearest match to where each
  track is expected (its velocity carried forward, fading, with a reach that
  grows while it goes undetected), no Kalman filter, no velocity published. Two people who
  cross within `track_match_distance` of each other can swap ids. The boxes
  are for display; nothing here feeds navigation.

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
| `publish_trigger_classes` | `["PEDESTRIAN"]` | a scan is published only when one of its boxes is of these classes, named as in the model's `ml_package.param.yaml`; a name the model does not have stops the model from loading, with an error logged |
| `publish_max_range` | 5.0 | boxes further than this from the robot are not published, m |
| `track_match_distance` | 0.6 | a person's box further than this from where a track is expected starts a new track, m |
| `track_match_distance_growth` | 0.3 | the reach above grows by this per second a track has had no box, m/s |
| `track_prediction_time_constant` | 1.0 | a track with no box is expected where its velocity, fading with this time constant, takes it, s |
| `track_max_missed_seconds` | 3.0 | a track with no box for this long is dropped; long, because a person close to the robot loses their box for seconds at a time |
| `track_velocity_time_constant` | 0.5 | smoothing of a track's velocity, s |
| `track_moving_speed` | 0.3 | under this speed a person is standing and keeps their last heading, m/s |
| `score_threshold` | 0.35 | boxes under it are not published, but a tracked person's (next row) |
| `track_continue_score_threshold` | 0.20 | a person's box from this score up is published when it continues a track whose last box at or over `score_threshold` is no older than `track_max_missed_seconds`; `score_threshold` or over switches it off |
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

In the robot image, from the workspace root, with the package cloned into the
Workspace's `src/` (`src/SyncAI-Robot-Object-Detection`):

```bash
src/SyncAI-Robot-Object-Detection/scripts/download_models.sh   # into models/, where the node looks
colcon build --symlink-install --packages-select syncai_object_detection
ros2 launch syncai_object_detection object_detector.launch.py
```

The node then waits for a subscriber, and sends nothing while no one is in
view:

```bash
ros2 topic echo /<robot_id>/detected_objects
```

**On the robot it runs on the GPU**, in the Workspace's `dev-gpu` image
(`syncai-robot-gpu`: `dev` plus CUDA, cuDNN, TensorRT, onnxruntime-gpu and
`vision_msgs`; so far only on the Workspace's `feature/gpu-inference`
branch), which robot01 runs with

```bash
docker compose -f docker-compose.robots.yml -f docker-compose.gpu.yml up -d robot01
```

There a detection takes 87 to 107 ms with TensorRT in FP16 (`base`, three
scans: 9 to 10 a second on robot01). The first start builds TensorRT's
engines into `models/tensorrt_cache/`, about 9 minutes during which the node
takes no subscriber; later starts load them in 4 to 7 s.

**In the `dev` image**, which has neither `vision_msgs` nor onnxruntime,
install them first:

```bash
sudo apt install ros-humble-vision-msgs
pip install --user onnxruntime   # no rosdep key
```

onnxruntime then skips TensorRT and CUDA with a warning and runs on the CPU,
a third of a second or more a detection (`base`, three scans: 0.35 s on an
Apple M-series host, `short_range` 0.8 s there and 1.3 s in the robot image
under OrbStack), which is for replays on a workstation.

## Evaluating a bag

`tools/replay_bag.sh` plays a recorded bag's raw lidar and IMU through
Point-LIO and the node, and records the dense scans, `/tf` and the node's
boxes (the scans with a person within range only; `eval_sweep.py --max-range`
must be the node's `publish_max_range`). `tools/eval_sweep.py` then runs the node's own core on those scans for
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
numbers, TensorRT's input ranges, the classes that trigger publishing, the
range mask and the headings written into boxes), `test/test_tracking.py` (the
people tracker on walked, stood, stopped and crossing paths, and on boxes under
the score threshold), `test/test_cloud_frames.py` (the level
frame, the sweep stack) and `test/test_execution_providers.py` (the provider
list onnxruntime is handed, TensorRT's options) need neither ROS nor weights. The decoding as a whole is checked by eye on a
driving scan: `python -m syncai_object_detection.centerpoint <kitti .bin>
--model-dir <bundle> --z-offset 1.73` must put its `CAR` boxes on the cars.

## Licence

Apache-2.0 (`LICENSE`).
