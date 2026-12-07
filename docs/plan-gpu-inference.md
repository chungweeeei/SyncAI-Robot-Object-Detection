# 研究：CenterPoint 在 Jetson GPU 上推論（feature/gpu-inference）

Feature research，不是 production。研究完把結論留在這裡；不轉成正式功能的話，整份連同 branch 收掉。

## 目前做到哪

- 已完成：R0（兩個 repo 都開了 branch，筆記也建好了）
- 已完成：R2，`syncai-robot-gpu` 已經 build 好，驗證通過（見「量測結果」）；改動 commit 在 Workspace 的同名 branch
- 已完成：R3，robot01 已經換成 `syncai-robot-gpu`，nav stack 正常（見「量測結果」）
- 已完成：`execution_providers` 改成 `[CUDA, CPU]`（params 和 README，commit e1172d4），讓 launch 直接用 CUDA 跑。U2 又把它改成 `[Tensorrt, CUDA, CPU]`。onnxruntime 沒有 CUDA 時只發 warning，跑在 CPU 上（已在 robot01 實測），所以工作站播 bag 照樣能用
- 已完成：用 CUDA provider 在 robot01 上跑了一次，GPU 這條路走得通（見「量測結果 / 初步」）
- 進行中：R4b TensorRT FP16，採做法一（onnxruntime TensorRT EP），分段計時（R4a）延後。原因 3（cuDNN 一直重挑演算法）已經排除：encoder 沒有 Conv，head 的輸入大小是固定的
  - U1 實驗 A 成立：`trt_max_workspace_size` 設成 4 GB 後，head 建得出 engine（見「量測結果 / R4b TensorRT FP16 在 robot01 上」）
  - U2 的程式已經寫好並 commit，也在 robot01 上用 launch 跑過；單元測試在 host 上 25 個全過（d7a16b1 一起跑的）
  - FP16 在空曠處抓得到人（見「量測結果 / R4b：空曠處有人」）；框對不對還沒跟現場實況對照
- 下一步：
  - 跟現場實況對照空曠處那次的框（現場幾個人、在哪個方向）
  - 比較 FP16 和 FP32 的準確度：同一個場景各跑一次
  - 在 robotdog-ai 有用 GPU 的時候再量一次
  - 現在每次偵測約 105 ms，其中兩個網路只佔約 38 ms，剩下大多在 CPU 段，R4a 分段計時值得做了
- 已完成：追蹤器兩段分數門檻（`track_continue_score_threshold`），用 `record/detect_raw_data` 離線重播驗證過（見「量測結果 / 追蹤的離線重播」）；**機器人上還沒跑**
- 兩個 branch 都已 push 到 GitHub。Workspace 的 remote 還是 HTTPS，本機沒有 HTTPS 憑證，所以是直接 push 到它的 SSH 網址
- Branch：本 repo 和 Workspace 都是 `feature/gpu-inference`（原名 `research/gpu-inference`，使用者 2026-12-04 改名）
- 原則：完全不碰 robotdog-ai 這個容器，也不在 host 上跑 GPU 測試；所有量測都在 robot01 容器裡做
- 註解和 log 用英文，跟這個 repo 和 Workspace 的慣例一致（使用者 2026-12-04 決定）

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

1. **R4b　TensorRT FP16**（先做，使用者 2026-12-04 決定）
   - 為什麼：在 CUDA FP32 上，head 一次要 163.5 ms，佔掉整段 215 ms 的大部分（「量測結果 / R4b 步驟 0」）
   - **U1　診斷 head 建 engine 失敗的原因**：不改 repo，在 robot01 裡用合成輸入跑
     - 實驗 A：onnxruntime TensorRT EP，明確把 `trt_max_workspace_size` 設成 4 GB
     - 實驗 B：直接用 TensorRT Python API（`python3-libnvinfer`）建 head 的 FP16 engine，等同 trtexec
     - 依結果決定做法：
       - A 成功 → 做法一
       - A 失敗、B 成功 → 做法一加上更多 onnxruntime 選項，或改走做法三
       - A、B 都失敗 → 做法二
   - **U2　程式改動（做法一：onnxruntime TensorRT EP 跑兩個網路）**
     - 新增純邏輯模組 `execution_providers.py`：組出每個 session 的 provider 清單，TensorRT 那一項附上選項（FP16、workspace、engine 快取、timing 快取、形狀範圍）
     - `centerpoint.py`：
       - 新增 `tensorrt_input_ranges()`，從 `ModelParams` 推出兩個網路的形狀範圍：
         - encoder：`1..max_pillars × 32 × F`，最常見值是 6000 和 `max_pillars` 取小的那個
         - head：固定 `1×32×ny×nx`
       - `CenterPoint` 多一個選填的 `tensorrt` 參數
     - node：讀新參數；開始載入模型時記一行 log（每 10 s 最多一行），載入成功或失敗都附上耗時
     - 還沒處理的風險：載入失敗時，node 每秒重試一次。換成 TensorRT 之後，每次重試都會重新建 engine，GPU 會被一直佔用。要不要加退避（backoff）等使用者決定
     - params：`execution_providers` 改成 `[Tensorrt, CUDA, CPU]`，新增 `tensorrt_cache_dir`、`tensorrt_fp16`、`tensorrt_workspace_mb`
     - 測試：`test/test_execution_providers.py`，以及 `test_centerpoint.py` 補上形狀範圍的測試
     - README 的參數表、ARCHITECTURE.md（不進 git）
     - 實作數量不增加：推論還是只有 onnxruntime 一套
   - **U3　在 robot01 上驗證**
     - provider 那行要出現 `TensorrtExecutionProvider`
     - 總耗時跟 215 ms 比，GR3D 跟平均 87%、中位數 99% 比
     - Point-LIO 不能跳 scan
     - 同一份真實點雲用 CUDA FP32 和 TensorRT FP16 各跑一次，比較框的中心距離和分數差；最後請人站在前面再看一次
   - 備選做法：
     - 做法二：head 改用 FP16 版的 ONNX，在 CUDA EP 上跑
     - 做法三：直接用 TensorRT Python API。推論的實作會變成兩套，要使用者放行
2. **R4a　分段計時**（延後：看完 R4b 的效果再決定要不要做）
   - 為什麼：目前只知道總時間 215 ms。TensorRT 只能加速 ② encoder 和 ④ head；如果 CPU 那幾段才是大頭，換 TensorRT 的效果有限
   - 做什麼：
     - `CenterPoint` 加 `detect_timed()`，回傳框和各段的耗時；`detect()` 改成呼叫它、只取框。管線還是只有一份，`eval_sweep` 和 `main()` 不用改
     - 新增一個純邏輯模組，累積每次偵測的各段耗時，算出平均和 p95；node 的 `_report` 每 10 s 印一行
     - 計時的段：stack、voxelize、encoder、scatter、head、decode、nms、publish、total
   - 驗證：
     - 新模組有單元測試，host 和 Mac 都要過
     - 在 robot01 上跑，各段加總要接近 total
3. **R5　在 robot01 裡量測**
   - 做什麼：下載模型；`colcon build --packages-select syncai_object_detection`；用 CPU 和 GPU 設定各跑一次 node，吃 robot01 自己 Point-LIO 的即時點雲；比對各段耗時、頻率、CPU 用量、GPU 使用率和溫度（tegrastats 只看，不碰 robotdog-ai）。
   - 驗證：對照表寫進本文件。
4. **R6　收尾**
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

### R3：robot01 換成 GPU image（2026-12-04）

- **換之前先預檢**：開一次性容器（`--network none`，Workspace 唯讀掛載），分別用舊 image 和新 image 對 `install/` 的 112 個 ELF 跑 `ldd -r`
  - 兩邊的結果一行不差：新 image 沒有多出任何缺少的函式庫，也沒有多出任何未定義符號
  - 兩邊都有的問題，全部出在 `install/` 裡殘留、nav session 不會載入的舊套件：`syncai_costmap_2d`、`syncai_map_server`、`libsyncai_dock_to_pose_action_bt_node.so`
- **換完之後**（容器由使用者重建）：
  - robot01 用的是 `syncai-robot-gpu`，`syncai-dev` 的 9 個視窗都在
  - 這次啟動後的 log 裡，沒有任何 died、ERROR、FATAL 或 undefined symbol
  - `lio_odom` 9.9 Hz，`map → robot01/base_link` 有值
  - 在容器裡 onnxruntime 列得出 `[Tensorrt, CUDA, CPU]` 三個 provider
- **注意**：在 Workspace 下不帶 `-f` 執行 `docker compose up -d`，robot01 會被重建回 `syncai-robot-base`

### 初步：CUDA provider 在 robot01 上（2026-12-04，`base` 模型，疊 3 個 scan，機器人靜止）

- node 載入時回報 `on ['CUDAExecutionProvider', 'CPUExecutionProvider']`
- **偵測耗時**：每次 214–216 ms（整段 `detect()`，包含仍在 CPU 上的 voxelize、decode、NMS）；每 10 s 進來 100 個 scan，做了 46–47 次，所以輸出約 4.6 Hz。對照之前在 Mac 上用 CPU 是 0.35 s
- **tegrastats**（host 上量，只看不碰）：

  | | 偵測停止 | 偵測進行中 |
  |---|---|---|
  | GR3D（GPU 使用率） | 平均 45%，中位數 42% | 平均 87%，中位數 99% |
  | CPU（12 核平均） | 57% | 59% |
  | tj | 81.9 °C | 83.5 °C |
  | GPU+SOC 功耗 | 21.3 W | 29.1 W |

- Point-LIO 在偵測期間沒有跳過任何 scan
- **還不知道 215 ms 花在哪一段**，要等 R4 的分段計時。可能的原因有三個，都還沒驗證：
  - CPU 段本來就佔掉大部分時間
  - GPU 跟 robotdog-ai 搶資源：偵測時 GPU 的使用率中位數已經到 99%
  - encoder 每個 scan 的輸入大小都不同，cuDNN 可能每遇到一個新大小就重新挑一次演算法（已排除：encoder 沒有 Conv，head 的輸入大小是固定的）
- **對 robotdog-ai 的影響**：偵測時 GPU 接近滿載，可能拖慢 robotdog-ai。依原則不碰它，所以這點沒有量

### R4b 步驟 0：不改程式的實驗（2026-12-04，在 robot01 裡跑，用合成輸入，各跑 50 次）

- 輸入：encoder 是 4000–8000 個 pillar 輪流餵，head 是 1×32×480×480
- TensorRT 的設定：FP16、engine 快取、timing 快取，形狀範圍如「單位 / R4b」

| 網路 | CUDA FP32 中位數 | TensorRT FP16 中位數 | 建 engine | 從快取載入 |
|---|---|---|---|---|
| encoder | 8.4 ms | 3.7 ms | 9.6 s | 3.9 s |
| head | **163.5 ms** | 建 engine 失敗 | — | — |

- **215 ms 大部分是 head**：用 CUDA FP32 跑，head 一次就要 163.5 ms
- **head 建 engine 失敗**：錯誤是 `Could not find any implementation for node Conv_0 + Relu_1`
  - 前面有 546 行 warning：`Device memory is insufficient to use tactic`，每次要 42–85 MB，但只拿得到 36–41 MB
  - robot01 裡 `cudaMemGetInfo` 回報還有 52 GB 可用，容器也沒有設記憶體上限
  - 推測：onnxruntime 給 TensorRT 的 workspace 上限太小。**還沒驗證**；明確設 `trt_max_workspace_size` 重試的那一步被使用者暫停了

### R4b：TensorRT FP16 在 robot01 上（2026-12-04，`base` 模型，疊 3 個 scan，機器人靜止，畫面裡沒有人）

- **head 建得出來了**：`tensorrt_workspace_mb: 4096` 之後，沒有再出現任何一行「記憶體不足」的 warning（U1 實驗 A 成立）
- **第一次啟動**：建兩份 engine 共 **533.6 s**（約 9 分鐘）。這段時間 node 負責偵測訂閱的那條執行緒是卡住的。Point-LIO 這段時間沒有跳過任何 scan
- **之後啟動**：直接從 `models/tensorrt_cache/` 載入，encoder 1.6 s、head 2.2 s。快取裡有兩份 engine：head 10.4 MB、encoder 229 KB
- **同樣條件下比較兩個網路**（robotdog-ai 當時沒用 GPU，GR3D 閒置是 0%；合成輸入，各跑 50 次取中位數）：

  | 網路 | CUDA FP32 | TensorRT FP16 |
  |---|---|---|
  | head | 98.5 ms（p90 100.1） | **32.1 ms**（p90 43.8） |
  | encoder | 9.3 ms（p90 11.9） | 5.6 ms（p90 9.7） |

  - 之前量到 head 用 CUDA FP32 要 163.5 ms，那時 robotdog-ai 佔了 GPU 約 45%。同一個網路，搶 GPU 時多花了約 65 ms
- **node 整段**：每次偵測 103–107 ms；每 100 個 scan 做了 90–95 次，輸出約 9.2 Hz
  - 兩個網路加起來約 38 ms，剩下約 65 ms 應該是 CPU 段（voxelize、scatter、decode、NMS、轉回 odom），還沒分段量過
- **tegrastats**：偵測時 GR3D 平均 31%、中位數 15%，GPU+SOC 7.9 W，tj 71 °C；閒置時 GR3D 0%、3.6 W
- **還不能下結論的地方**：
  - 之前 CUDA 的 215 ms 是在 robotdog-ai 佔用 GPU 時量的，這次的 105 ms 不是，兩者條件不同
  - FP16 的準確度還沒驗證
- **有人站在機器人旁邊的測試**（使用者在場，各跑 20 s）：
  - TensorRT FP16：170 幀，0 個框
  - CUDA FP32：118 幀，0 個框
  - 兩種精度都沒偵測到任何東西，**所以不是 FP16 造成的**
  - 同一時間抓了一幀點雲：3 m 內有 16k 個點，四周都有東西，有好幾個方向從 0.5 m 處就有點（0.5 m 以內被 Point-LIO 的 `lidar_min_range` 濾掉了）
  - README 的評估只涵蓋「站在空曠處的人」，人貼近機器人或周圍很雜亂的情況沒評估過
- **停 node 比較慢**：用 TensorRT 時，對 launch 送 SIGINT 後，超過 15 s 才結束。空曠處那次 3 s 就正常結束了，原因不明

### R4b：空曠處有人（2026-12-04，TensorRT FP16，`base` 模型，疊 3 個 scan，約 40 s）

- **node 整段**：每 10 s 偵測 99–101 個 scan，約 10 Hz，每次 87–91 ms，比沒人那次的 103–107 ms 快；robotdog-ai 當時用了多少 GPU 沒量
- **有行人的 scan**：從第 9 秒起，每秒約 10 則裡有 7–11 則有 PEDESTRIAN，只有一秒是 0
- **同時抓到的人**：最多 4 人，距離 1.0–4.7 m，分數 0.35–0.76，多半在 0.5 上下。方位多在右側（−60° 到 −120°）和後方，正前方很少
- **其他類別**：BICYCLE 每秒 1–6 個，CAR 偶爾 2–3 個；現場有沒有腳踏車或車還沒確認
- **可疑的固定框**：13.4 m、−108° 斷斷續續有一個 PEDESTRIAN（0.36–0.44，剛好在門檻 0.35 之上），位置不動，可能是靜止物體
- **還沒對照**：現場實際有幾個人、站在哪裡，使用者還沒提供，所以上面的框是否正確還不能下結論

### 行人朝向與追蹤（2026-12-04，TensorRT FP16，`base` 模型，robot01，現場一個人）

- **模型的行人 yaw 不能用**：同一個人站在 2.5 m 不動約 9 s，24–38% 的偵測朝向翻了 180°；走遠時朝向也亂跳。框中心很穩：站著時標準差 1.5–4 cm，相鄰兩次位移中位數約 3 cm
- **改用追蹤的移動方向後**（最近點配對、速度平滑 0.5 s、0.3 m/s 以上才更新朝向）：走動時框的朝向跟實際移動方向差幾度內，停下後保持不變；`publish_max_range` 5 m 下發出的框最遠 4.2 m，範圍內沒人時 topic 安靜
- **人靠近機器人時偵測會中斷**：35 s 內 7 次，每次 1.0–2.8 s，都在 2.1 m 內，中斷前分數 0.35–0.47（整體中位數 0.53）。推測是近距離 lidar 只看到人的一部分，沒驗證。軌跡保留 0.5 s 時，同一個人拿到 8 個編號
- `track_max_missed_seconds` 因此改成 3.0；**改完還沒實測**，包括人邊走邊消失時，預測位置會不會跑離他重新出現的地方
- 那次偵測較慢：101 個 scan 偵測 89 個，每次 108 ms；GPU 當時的佔用沒量

### 追蹤的離線重播（2026-12-04，`record/detect_raw_data`，Mac CPU FP32，`base` 模型，疊 3 個 scan）

- **資料**：G23 站著不動，229 s、2291 個 dense scan，3–4 個人在 5 m 內繞著機器人走。bag 只有 dense scan 和 `/tf`，沒有相機
- **參考答案**：點雲扣掉靜態背景後，會動、人形大小的點群（每個 scan 平均 2.9 個），連成 21 段軌跡。93% 的點群在 0.5 m 內有 ≥ 0.10 的行人框，所以當成人
- **召回率**：門檻 0.35 下，5 m 內的人只有 42% 的 scan 有框，跟距離無關；行人分數中位數 0.47，就在門檻邊上
- **低分框多半是人**：行人框落在會動點群上的比例，≥ 0.35 是 98%，0.25–0.35 是 91–94%，0.20–0.25 是 81%，0.15–0.20 是 58%，0.10–0.15 是 30%
- **改之前的追蹤**：21 段軌跡發了 83 個編號，換號 62 次。47 次是軌跡還在，但人消失約 1.8 s 後走出了 0.6 m 的配對範圍；15 次是超過 3 s 被丟掉。只調 `track_match_distance`（到 1.0）或 `track_max_missed_seconds`（到 5.0）還有 40–58 次
- **改法**：≥ `score_threshold` 的框才能開新軌跡；既有軌跡可以接到 `track_continue_score_threshold`，但軌跡最近 `track_max_missed_seconds` 內要有過 ≥ `score_threshold` 的框。用改完的 `tracking.py` 照 node 的流程重播：

  | `track_continue_score_threshold` | 有框的 scan | 編號數 | 換號次數 | 不在點群上的框 |
  |---|---|---|---|---|
  | 0.35（關閉，等於改之前） | 42% | 83 | 62 | 2% |
  | 0.25 | 63% | 40 | 22 | 3% |
  | 0.20（預設） | 73% | 31 | 14 | 3% |
  | 0.15 | 80% | 27 | 10 | 4% |
  | 0.10 | 87% | 21 | 4 | 5% |

  - **中斷後的配對也改了**：配對範圍隨消失時間變大（`track_match_distance_growth` 0.3 m/s，3 s 時 1.5 m），預測位置用逐漸衰減的速度（`track_prediction_time_constant` 1.0 s）。原因是人消失 1–3 s 後，離等速預測位置 p90 0.53 m，而且常在轉彎或放慢時消失。延續門檻 0.20 下，編號數 31 → 21、換號 14 → 6；不在點群上的框 3%、朝向誤差都沒變。同一個編號出現在兩段參考軌跡上的有 4 個，逐一看過：3 個是同一個人被參考軌跡切成兩段（前一段結束後 1–4 s、約 1 m 內接著出現，兩段沒有同時存在）；1 個（編號 43）是兩個人同時在場時，編號從一個人跳到另一個人身上，是配對範圍放大的代價。只用延續門檻、範圍固定時，5 個都是前一種
  - 同一個編號在沒有點群的地方最多持續 3.0 s，也就是 `track_max_missed_seconds`。沒有這條限制時，延續門檻 0.15 下有一條軌跡黏在雜物上發了 39 s
  - 預設先用 0.20，因為只有這一份 bag
- **朝向**：走路時誤差中位數 9°、90% 在 24° 內，反向約 1%，改前改後一樣
- **模型的其他輸出**：rot（yaw）走路時誤差中位數 29°、13% 反向；vel 誤差中位數 27°，站著的人中位數還有 0.27 m/s。兩個都不用。位置、尺寸、高度正常
- **模型與疊幀數**（每 3 個 scan 取一個；5 m 內、門檻 0.35 的召回率）：
  - `base` 疊 1 個 23%、疊 3 個 44%、疊 5 個 51%（Mac 上耗時幾乎一樣，框的位置沒有多落後）
  - `short_range` 疊 3 個 67%（2 m 內 78% 對 47%），但不在點群上的行人框是 5 倍（每個 scan 0.11 對 0.02），Mac 上每次 0.96 s 對 0.32 s
  - 在機器人周圍補一圈合成地面點沒有幫助
- **還沒做**：
  - 在機器人上（TensorRT FP16）跑改完的 node
  - `num_past_frames` 改成 4 在機器人上的耗時
  - `short_range` 在機器人上的耗時，以及它在 10 Hz 下的追蹤
  - 機器人移動中、人站著很久的情況：這份 bag 都沒有
- 分析用的腳本沒有進 repo
