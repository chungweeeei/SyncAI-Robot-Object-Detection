#!/usr/bin/env bash
# Replay a recorded bag's raw lidar + IMU through Point-LIO and object_detector,
# and record what tools/eval_sweep.py reads: the dense scans, /tf and the boxes.
#
# Run inside the robot image, from the workspace root, with no stack running.
# A G23 bag (livox topics); 1x only, Point-LIO does not keep up with more.
#   tools/replay_bag.sh <bag dir or .db3> <output bag dir> [robot_id]
set -euo pipefail

bag="$1"
out="$2"
robot="${3:-robot01}"

# The stack's own DDS wiring: loopback only. A replay must never reach a robot.
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$PWD/config/cyclonedds.xml"
export ROS_DOMAIN_ID=1

logs="$out.logs"
mkdir -p "$logs"
pids=()
cleanup() {
  # TERM, not INT: a non-interactive shell starts background jobs with SIGINT
  # ignored, and `ros2 launch` then never sees it.
  kill -TERM "${pids[@]}" 2>/dev/null || true
  wait || true
}
trap cleanup EXIT

ros2 launch syncai_pointlio pointlio.launch.py >"$logs/pointlio.log" 2>&1 &
pids+=($!)
ros2 launch syncai_object_detection object_detector.launch.py >"$logs/object_detector.log" 2>&1 &
pids+=($!)
# The recorder is the subscriber that wakes the detector.
ros2 bag record -o "$out" "/$robot/pointlio/body_cloud_dense" /tf "/$robot/detected_objects" \
  >"$logs/record.log" 2>&1 &
pids+=($!)

sleep 8 # nodes up, and the detector's 1 Hz watch has seen the recorder
ros2 bag play "$bag" --topics "/$robot/livox/lidar" "/$robot/livox/imu"
sleep 3 # the last scans through the network
