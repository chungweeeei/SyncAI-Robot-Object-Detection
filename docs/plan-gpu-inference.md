# 研究：CenterPoint 在 Jetson GPU 上推論（research/gpu-inference）

Feature research，不是 production。研究完把結論留在這裡；不轉成正式功能的話，整份連同 branch 收掉。

## 目前做到哪

- 已完成：R0（兩個 repo 都開了 `research/gpu-inference` branch，筆記也建好了）
- 已完成：R2，`syncai-robot-gpu` 已經 build 好，驗證通過（見「量測結果」）；改動 commit 在 Workspace 的同名 branch
- 下一步：R3，換掉 robot01（動手前先問使用者）
- Branch：本 repo 和 Workspace 都是 `research/gpu-inference`
- 原則：完全不碰 robotdog-ai 這個容器，也不在 host 上跑 GPU 測試；所有量測都在 robot01 容器裡做

## 要回答的問題

1. 在 robot01 的環境裡，網路能不能跑在 Jetson GPU 上？能快多少？
2. 加上 CUDA 的 image 能不能照常跑現行的 navigation stack？robot01 換成這張 image 後，除了多出 GPU 能力，其他要完全一樣。

## 已知事實（2026-12-04）

- **硬體與軟體**：AGX Orin 64GB、L4T R36.4.4（JetPack 6.2.1）、CUDA 12.6、cuDNN 9.3、TensorRT 10.3；host 上有 `trtexec`。
- **NVIDIA apt 源**：host 和 robotdog-ai 都用 `repo.download.nvidia.com/jetson/{common,t234} r36.4 main`，金鑰是 `jetson-ota-public.asc`。
- **容器拿不到 CUDA**：JetPack 6 的 container runtime 只注入驅動（`libcuda`），CUDA、cuDNN、TensorRT 要 image 自己帶。
- **舊 image 不能用**：本機的 `syncai-robot-base:latest` 是 2026-10-28 build 的，之後 Dockerfile 又改了兩次，跑不了現行的 nav stack。GPU image 要從現行的 Dockerfile 建。
- **robotdog 共用 DDS**：這台 host 跑的是 production `robotdog`，它跟 robot01 用同一個 domain 1、同一份 cyclonedds 設定、同一份 `robot.ini`。**所以 image 驗證用的一次性容器一律 `--network none`；實際跑 node 時在 robot01 本身裡面跑，吃 robot01 自己的點雲，不另外播 bag。**
- **GPU 已經在忙**：robotdog-ai 讓 GPU 使用率（GR3D）平均約 70%，晶片溫度（tj）約 82 °C。
- **只有網路能上 GPU**：②encoder 和 ④head 可以搬到 GPU；①voxelize、③scatter、⑤decode+NMS 還是 numpy，在 CPU 上跑。

## 設計

- **GPU image**：在 Workspace 的 Dockerfile 加 `dev-gpu` stage（`FROM dev`）。
  - 用 r36.4 apt 源**只新增**套件：CUDA 12.6 runtime、cuDNN 9、TensorRT 10.3、`python3-libnvinfer`、`vision_msgs`。
  - 裝完就刪掉 apt 源。
  - 用 pip 裝 onnxruntime-gpu，numpy 固定在系統版本。
- **build 方式**：`docker build --target dev-gpu -t syncai-robot-gpu .`。
- **robot01 改用 GPU image**：用 `docker-compose.gpu.yml` override，由使用者自己操作。
- **相容性防線**：
  - `dev` 和 `dev-gpu` 的 dpkg 清單只能多出新套件，原有套件版本不能變。
  - numpy 版本不變，`pip check` 要通過。
  - 研究期間不在 `dev-gpu` 裡重新 build nav 套件，避免它們偵測到 CUDA 後連結到 CUDA。

## 單位

1. **R2　建 GPU image（Workspace）**
   - 做什麼：加 `dev-gpu` stage 和 `docker-compose.gpu.yml`，build 出 `syncai-robot-gpu`。
     - 用的 onnxruntime-gpu wheel 是 jetson-ai-lab 的 1.23.0，有附 CUDA 和 TensorRT provider，用 hash 鎖定版本，並以 `--no-deps` 安裝，所以系統的 numpy 1.21.5 不會被換掉。
   - 驗證：在 `--network none` 的一次性容器裡，`get_available_providers()` 要列出 TensorRT 和 CUDA，`import tensorrt` 要成功；dpkg 套件清單跟 `dev` 比只能多不能改。
2. **R3　換掉 robot01（動手前先問使用者）**
   - 做什麼：用 `docker compose -f docker-compose.robots.yml -f docker-compose.gpu.yml up -d robot01` 重建容器。nav stack 會中斷約一分鐘，機器人要先停好不動。
   - 驗證：nav session 每個視窗的 log 都正常（`log/stack/robot01/*/current`）。
3. **R4　本 repo 程式改動**
   - 做什麼：
     - provider 選項由一個純函式組出（FP16、engine 快取、encoder 的形狀範圍）；
     - params 加對應的鍵；
     - log 改成分段計時、印出 providers；
     - 補測試。
   - 驗證：單元測試在 host 和 Mac 都通過。
4. **R5　在 robot01 裡量測**
   - 做什麼：下載模型；`colcon build --packages-select syncai_object_detection`；用 CPU 和 GPU 設定各跑一次 node，吃 robot01 自己 Point-LIO 的即時點雲；比對各段耗時、頻率、CPU 用量、GPU 使用率和溫度（tegrastats 只看，不碰 robotdog-ai）。
   - 驗證：對照表寫進本文件。
5. **R6　收尾**
   - 做什麼：結論寫進本文件，branch 保留，由使用者決定去留。

**備案**：如果 onnxruntime-gpu 裝不起來，改用 TensorRT Python API（`python3-libnvinfer` + `cuda-python`）。

## 量測結果

### R2：GPU image（2026-12-04，`syncai-robot-gpu` 9c0ed1f3f789，10.1 GB）

- **GPU 能不能用**：在 `--network none` 的一次性容器裡檢查
  - onnxruntime 1.23.0：`get_device()` 回 `GPU`，providers 是 `[Tensorrt, CUDA, CPU]`
  - TensorRT 10.3.0 能 import，也能建出 Builder，`platform_has_fast_fp16` 是 True
  - `cudaGetDeviceCount` 回 1
  - onnxruntime、TensorRT、cuDNN 的 `.so` 用 `ldd` 檢查，全都找得到
- **要另外補的套件**：`libcudla-12-6`。TensorRT 會連到 `libcudla.so.1`，但沒在套件相依裡宣告，所以 apt 不會自己裝，要手動列進清單
- **對 nav stack 的影響**：拿 `dev`（同一次 build）和 `dev-gpu` 比
  - dpkg：只多了 14 個套件（CUDA runtime、cuDNN、TensorRT、`python3-libnvinfer`、`ros-humble-vision-msgs`），原有套件**一個版本都沒變、一個都沒少**
  - pip：只多了 `onnxruntime-gpu==1.23.0`、`tensorrt==10.3.0`；numpy 維持 1.21.5
  - NVIDIA 的 apt 源裝完就移除了，image 裡只剩 `ros2.list` 和 `nodesource.sources`
- **跟 robot01 現在用的舊 image 不一樣**：舊的是 10-28 的 `syncai-robot-base`，和這次重建的 `dev` 相比：
  - 337 個套件版本不同，大多是 ROS Humble 的 sync 更新，例如 rclcpp 16.0.21 → 16.0.23、rmw_cyclonedds 1.3.5 → 1.3.6；libc6 3.15 → 3.18
  - 多了 4 個 Fast DDS 套件，來自 11-23 的 Dockerfile 改動
  - 這些差異不是 GPU 造成的，換成現行的 `dev` 也一樣會有。不過 Workspace 的 `install/` 是用舊 image build 的，R3 要盯 nav 的 log
- **build 時間**：兩次都從頭重建，各花 25 分鐘以上。原因是 `FROM ubuntu:22.04` 這個 tag 在兩次 build 之間指到了不同的 digest，cache 全部失效
