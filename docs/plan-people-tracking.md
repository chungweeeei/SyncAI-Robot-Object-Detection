# 追蹤行人：朝向用移動方向，只發周圍 5 m

## 目前做到哪

- 進行中：U1（追蹤器純模組＋測試）
- 未開始：U2（範圍遮罩、寫入朝向的純函式）、U3（node、params、README、eval_sweep）
- Branch：`feature/gpu-inference`

## 決定（使用者 2026-12-04）

1. 追蹤器用最近點配對＋平滑速度（不用 Kalman filter；遇到配錯再換）。
2. 行人的朝向用移動方向；沒在動的人保留最後一次走動的方向；從沒動過的人沒有朝向。
3. 只發機器人周圍 5 m 內的框（`publish_max_range`），5 m 內有行人才發。

## 診斷

- **病因**：模型給的行人 yaw 分不出前後。robot01 實測（2026-12-04，TensorRT FP16）：
  - 同一個人站在 2.5 m 不動約 9 s，24–38% 的偵測朝向翻了 180°。
  - 人從 2.1 m 走遠到 5.9 m，朝向在 −170°、+34°、+110° 之間亂跳。
  - Autoware 也把 PEDESTRIAN、BICYCLE 的朝向標成不可用；模型 yaml 對行人的朝向可信度門檻是 0。
- **可用的資訊**：框的位置很穩。站著不動時標準差 1.5–4 cm，相鄰兩次偵測的位移中位數約 3 cm、九成在 5.5 cm 內。框在 odom 座標，機器人自己的移動不會算成人在動。
- **現況放不下**：每個 scan 獨立偵測，沒有任何地方記「這個框就是上次那個人」；訊息的 `id` 是空的。
- **牽動誰**：
  - 往上：backend（未來的訂閱者：`id` 有值了、行人的 orientation 意思變了、5 m 外的框不再出現）、`tools/eval_sweep.py`（比對 node 輸出時要套同一個 R；它只比位置和數量）、`tools/replay_bag.sh`（不用改）、README、ARCHITECTURE.md。
  - 往下：`centerpoint` 的框欄位、`cloud_frames.boxes_to_odom`。
- **還沒驗證的事實**：
  - 速度門檻 0.3 m/s、平滑時間常數 0.5 s 是從上面的抖動推的初值，沒實測。
  - 兩人交錯時最近點配對會不會配錯，沒實測。
  - 13.4 m 的固定誤判在 R = 5 m 後不再觸發發布，沒實測。

## 設計

只加一個純模組，其餘動局部。做完後「追蹤」只有一份實作，沒有取代既有的東西。

```
偵測（水平座標系）→ 5 m 內的遮罩
        ↓ 轉回 odom
追蹤器.update(時間, 全部行人框的 xy) → 每個框的軌跡編號、朝向（或沒有）
        ↓ 行人框寫入朝向；沒有朝向的：yaw 0、長寬取較大者（正方形）
只留 5 m 內 → 裡面有行人才發（`id` = 軌跡編號）
```

- **`tracking.py`（新，純邏輯，不 import ROS 也不 import centerpoint）**：
  - 每條軌跡：編號、位置、平滑速度、最後看到的時間、朝向。
  - 配對：軌跡先用速度預測到這次的時間，全部「軌跡–框」距離由小到大貪婪配對，超過 `match_distance` 不配。
  - 配到：速度 = 位移／時間差，做指數平滑（時間常數 `velocity_time_constant`）；速率 ≥ `moving_speed` 就把朝向更新成速度方向，否則保留原值。
  - 沒配到的框開新軌跡；軌跡超過 `max_missed_seconds` 沒配到就刪。時間倒退（bag 重播）就全部清掉。
- **追蹤的類別**：就是 `publish_trigger_classes`（行人），不另開參數。
- **追蹤在全部距離的行人上做**，範圍過濾放在發布前：人從遠處走進 5 m 時已經有方向。
- **距離**：lidar 正下方地面點到框中心的水平距離，在水平座標系裡就是 hypot(x, y)。
- **「沒有朝向」怎麼表示**：`vision_msgs` 沒有這種欄位。約定為 yaw 0 加正方形框；有朝向的框保留模型的長寬。

## 單位

| 單位 | 內容 | 驗證 |
|---|---|---|
| U1 | `tracking.py`：`TrackerSettings`、`Tracker.update` | pytest：直線走、站著抖動不產生朝向、走完停下保留方向、漏幾個 scan 編號不變、兩人並行不互換、軌跡過期、時間倒退；隨機壓力測試 |
| U2 | `centerpoint.py`：`within_range(boxes, max_range)`、`set_headings(boxes, rows, headings)` | pytest：手算案例＋隨機對照 |
| U3 | node 接上、四個追蹤參數＋`publish_max_range`、訊息 `id`、log、params、README、ARCHITECTURE.md；`eval_sweep` 比對時套同一個 R | pytest；robot01 實測：橫向走過看框的方向、停下、一開始就站著、走出 5 m topic 安靜 |
