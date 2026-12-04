# TODO

- centerpoint.py 拆開純邏輯（pillar、解碼、NMS）與 onnxruntime 推論 adapter
- research/gpu-inference：CenterPoint 用 Jetson GPU 推論的可行性研究（docs/plan-gpu-inference.md）
- Workspace Dockerfile 的 `FROM ubuntu:22.04` 固定 digest（tag 一換，整張 image 的 cache 全部失效）
