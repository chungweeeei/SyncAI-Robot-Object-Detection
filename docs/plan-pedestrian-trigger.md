# 有行人才發布 detected_objects

讓 backend 訂閱 `detected_objects`，把行人顯示在前端上。backend、前端的實作不在這份規劃內。

## 目前做到哪

- 進行中：U1（純函式＋測試）
- 未開始：U2（node、params、README）
- Branch：沿用 `research/gpu-inference`（使用者 2026-12-04 決定，不另開）

## 決定（使用者 2026-12-04）

1. 只在偵測到行人的 scan 才發布；沒有行人的 scan 不發。
2. node 不過濾類別：有發的時候，該 scan 的框全部照發（5 類），由 backend 自己挑 `PEDESTRIAN`。
3. 型別維持 `vision_msgs/Detection3DArray`。
4. 哪些類別會觸發發布，用參數 `publish_trigger_classes: ["PEDESTRIAN"]` 指定，在載入模型前比對模型的類別清單。

## 診斷

- **為什麼現在做不到**：node 每偵測完一個 scan 就發一則，包括沒有任何框的 scan（發空陣列）。「該不該發」只看「偵測完了沒」，沒有「這個 scan 有沒有某類物件」的判斷。
- **類別從哪來**：框陣列的 `LABEL` 欄是模型類別清單的索引，清單來自模型 bundle 的 `ml_package.param.yaml`。base 和 short_range 都是 `["CAR", "TRUCK", "BUS", "BICYCLE", "PEDESTRIAN"]`。
- **同類實作**：本 repo 把框變成輸出的有三處。
  - node `_to_msg`：發 topic，這次要改。
  - `tools/eval_sweep.py`：拿錄下的 node 輸出跟核心算的框比對，只比對 node 有發的 scan。有發的 scan 是全類別，數量照樣對得起來，不用改。
  - `centerpoint.py` CLI：印出框給人看，不用改。
- **牽動誰**
  - 往上：
    - backend（未來的訂閱者）。
    - `tools/replay_bag.sh`：錄這個 topic，之後只錄得到有行人的 scan。
    - `tools/eval_sweep.py`：同上，不用改。
    - README 的使用方保證：「沒東西也發空陣列」要改。
    - ARCHITECTURE.md。
  - 往下：`centerpoint` 的 `LABEL` 欄和 `ModelParams.class_names`。
- **還沒驗證的事實**
  - FP16 找得到人嗎：還沒驗證，見 `plan-gpu-inference.md`。找不到的話，topic 會一直安靜，看起來像壞掉。
  - backend 的 best_effort 訂閱收得到 node 的 reliable 發布嗎：ROS 2 的相容規則允許，但還沒實測。

## 設計

只動局部，不動結構。

- **`centerpoint.py`** 加兩個純函式，都是新增，不取代既有程式：
  - `class_labels(class_names, wanted)`：把類別名稱轉成 label 編號。名稱不在模型裡或清單是空的，就 raise。
  - `has_labels(boxes, labels)`：判斷有沒有任一框屬於這些 label。
- **node**
  - 讀參數 `publish_trigger_classes`。
  - `_load_model` 建 session 之前，先用 `ModelParams.load` 解析出 label。名稱錯了就 error log、不載入、不訂閱，每秒重試的成本只有讀一次 yaml。
  - `_detect_loop` 只在 `has_labels` 為真時發布。
  - `_report` 多記發了幾則。
- **實作份數**：「判斷這個 scan 有沒有某類」做完只有 `has_labels` 一份。

```
scan → ⑤ 解碼 + NMS → 框（5 類）→ has_labels(框, 行人)?
                                    ├─ 是 → 全部框照發
                                    └─ 否 → 不發（只計數）
```

## 單位

| 單位 | 內容 | 驗證 |
|---|---|---|
| U1 | `centerpoint.py` 的 `class_labels`、`has_labels`，以及測試 | `uv run --with numpy --with pyyaml --with pytest python -m pytest test`。測試涵蓋：有行人、只有車、空陣列、名稱打錯、空清單，另加隨機壓力測試對照逐一判斷 |
| U2 | node 參數與發布條件、`_report`、params、README（node 表、使用方保證、參數表）、模組 docstring、ARCHITECTURE.md（不進 git） | pytest。使用者同意後在 robot01 跑 node：沒人時 `ros2 topic echo` 應該安靜；人在前方 2–5 m 時應該有訊息；log 的 published 數要對得上 |
