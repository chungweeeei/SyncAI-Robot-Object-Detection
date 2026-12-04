#!/usr/bin/env bash
# Fetch Autoware's CenterPoint ONNX bundles (Apache-2.0 weights; their training
# data includes nuScenes, which is non-commercial: README, "The model").
# Usage: scripts/download_models.sh [dest]   (default models/lidar_centerpoint,
# relative to the cwd: run it from the workspace root, where the node looks)
set -euo pipefail

dest="${1:-models/lidar_centerpoint}"
base_url="https://huggingface.co/AutowareFoundation/lidar_centerpoint/resolve/main"

for variant in base short_range; do
  mkdir -p "$dest/$variant"
  for file in pts_voxel_encoder.onnx pts_backbone_neck_head.onnx ml_package.param.yaml; do
    echo "$variant/$file"
    curl --fail --location --silent --show-error -o "$dest/$variant/$file" "$base_url/$variant/$file"
  done
done
echo "models in $dest"
