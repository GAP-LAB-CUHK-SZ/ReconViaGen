# ReconViaGen Scene Skill — 输入数据规范与精细 Mask 制作指南

> [!IMPORTANT]
> **只有原始 RGB-D 视频是不够的！**
> 本 Skill 适用于**任意室内房间**（ScanNet++、Ropedia-Xperience-2、iPhone ARKit、COLMAP/自采 RGB-D 等），但高质量可编辑重建强依赖 **标定去畸变多视角 RGB + 重力对齐外参 + 真实尺度度量深度 + 精细 2D 实例 Mask + 严格划分的留出集**。下文逐项说明硬性规范与避坑要点。

---

## 1. 完整输入清单总览

| 输入项 | 是否必需 | 标准格式 | 缺少或不达标的后果 |
|---|---|---|---|
| **① 去畸变多视角 RGB + 相机内外参** | **必需** | Pinhole JPG/PNG + `transforms_undistorted.json`（世界系 **`+Z` 竖直向上、地面 `z ≈ 0`**） | 相机未对齐 `+Z` 会导致重力锁、柜体垂直构建、向下射线支撑审计全部失效 |
| **② 像素对齐的真实尺度度量深度** | **必需** | `projection/<frame>-z.png`（`uint16` 毫米，`1000 = 1.0 m`，与 RGB 像素对齐或 1/2 分辨率等比对齐） | 未标定尺度的单目深度（10–30% 尺度漂移）会打垮 `witness_depth_f_2cm`、MARCO 配准和 `obs_anchors.json` |
| **③ 隐私 / 动态遮挡物掩码** | **强烈建议** | `resized_undistorted_masks/<frame>.png`（`255`=有效静态场景，`0`=操作员双脚/人手/隐私打码） | 人手/脚部/黑框残留会污染 Stage D 颜色投影与 PSNR 评估 |
| **④ 精细且跨视角一致的 2D 实例 Mask** | **核心瓶颈（必需）** | 已有数据集 2D 实例标签，**或**用本仓库 `prepare_xperience2.py` / SAM3 自动发现 + 审核 | **这是影响小物体几何还原度的第一大因素**（详见第 3 节 6 条硬标准） |
| **⑤ 留出评估划分（`select` / `official`）** | **必需** | `select.json`（5 帧）+ `official.json`（8–16 帧）+ `review.json`（4 帧）+ `detail.json`（4 帧） | 混入倒置横滚帧/纯地板帧会拉低评测可信度；训练与留出集未隔离会导致过拟合 |
| **⑥ GT 3D 扫描网格（`mesh_aligned_0.05.ply`）** | **可选（仅离线评测）** | PLY 网格（与相机同坐标系） | **重建全程严禁读取**；仅在最终封版后用于离线计算 3D Scene CD / F@2cm / F@5cm |

---

## 2. 标准目录结构（适用于任何室内场景）

无论原始数据来自 ScanNet++、Xperience-2 还是自采设备，统一整理为以下结构（用 `SCANNET_RAW_DIR` 指向 `<raw_root>`）：

```text
<raw_root>/<scene_id>/
├── dslr/
│   ├── nerfstudio/transforms_undistorted.json   # Pinhole fl_x, fl_y, cx, cy, w, h, frames[], test_frames[]
│   ├── resized_undistorted_images/<frame>.JPG   # 去畸变清晰 RGB
│   └── resized_undistorted_masks/<frame>.png    # 0=屏蔽(人/脚/打码), 255=有效静态场景
└── scans/
    └── mesh_aligned_0.05.ply                    # [可选] 仅用于封版后离线 3D 评测，重建全程严禁读取

<obs_root>/<scene_id>/
├── projection/
│   ├── <frame>-z.png                            # uint16 毫米深度 (0=无效, 1000=1.0m)
│   └── <frame>.png                              # uint16 实例索引图 (0=背景, id+1=实例id；无 GT 时由 SAM3 生成)
├── reference.json                               # {"local_from_scan": 4x4 单位阵或对齐到 +Z 向上的刚体变换}
├── obs_anchors.json                             # 纯由训练 masks+depth 反投影得到的房间边界与物体观测框
├── select.json / review.json / detail.json / official.json
└── evidence/<frame>.jpg & <frame>-privacy.png
```

### 坐标系硬性要求（极易踩坑！）
1. **世界坐标系**：必须 **`+Z` 竖直向上**，主地面位于 **`z ≈ 0.0 m`**，单位为**米**。
2. **相机外参约定（`CAMERA_CONVENTION`）**：
   - `CAMERA_CONVENTION=scannetpp`（默认）：ScanNet++ / 本仓库 `prepare_xperience2.py` 导出的 XY 交换 Nerfstudio 格式。
   - `CAMERA_CONVENTION=nerfstudio`：标准 OpenGL/Nerfstudio `c2w`（无 XY 交换）。
   - `CAMERA_CONVENTION=opencv`：标准 OpenCV `c2w`（`+X` 右、`+Y` 下、`+Z` 前）。
3. **验证命令**：整理完后立刻运行 `python scripts/doctor.py --scene-dir <raw_root>/<sid> --obs-dir <obs_root>/<sid>`，确保输出 **`median cam_up_z > 0.70`** 且深度 `dtype=uint16, median ∈ [0.3, 12.0] m`！

---

## 3. 精细 2D 实例 Mask 的 6 条硬标准（最关键！）

如果只给一个粗糙的检测框或随便跑一版分割，后面 `n032000_s020000` 生成与 MARCO 配准会直接复现不好。**无论使用数据集自带掩码还是 SAM3 自动发现，请务必满足以下 6 条标准**：

### ① 整物完整（Whole-Object Completeness）
- **多部件家具**：椅子必须同时覆盖**靠背 + 坐垫 + 椅腿/脚轮**；如果 mask 只覆盖椅背，SAM 置信度依然很高但生成的 3D 模型会缺腿悬空。
- **透明 / 高反光容器（矿泉水瓶、玻璃杯、玻璃瓶、洗发水瓶）**：激光/深度传感器往往穿透透明塑料/玻璃，**只打在不透明纸标签上**。2D mask 必须**基于 RGB 将瓶盖、瓶颈、透明瓶身和瓶底整只完整抠出**（见 `refine_flagged_objects.py`），否则生成物会退化成 10 cm 悬浮药丸残片！

### ② 一物一 ID，严禁多物粘连（No Multi-Object Merging）
- 并排摆放的 5 个啤酒瓶、一摞杯子、紧挨的两把椅子，**绝对不能合并成同一个实例 ID**。
- 粘连掩码的真实后果：生成模型通常只生成 1 只标准形态的瓶子，但配准阶段为了填满 5 只瓶子 55 cm 的联合深度框，会把单瓶横向拉扁 **`5~7×`** 变成失真胖墩！
- **自动兜底**：若上游数据存在粘连，`select_best_seed.py` 会自动打标 `SEVERE_BLOAT_CLUSTER` 或 `HIGH_ANISO_SPLIT_OR_FIX`，此时务必跑 `scripts/refine_flagged_objects.py` 用 SAM3 局部 ROI 拆分成独立子实例并近各向同性重配准（`aniso <= 1.18×`）。

### ③ 拒绝邻居泄漏与深度边缘飞点
- Mask 边缘严禁吃进桌面、墙壁或隔壁物体像素；本流程在深度反投影与 Stage D 投影中会自动侵蚀 1–2 px，但如果 mask 本身溢出一大块背景，3D 包围盒会被拉大到背景墙。

### ④ 完整未裁切 + 宽基线配对（20°–75°）
- 送入 `n032000_s020000` 推理的 2 张输入视角必须是**完整在画面内部（未贴边裁切）**的清晰帧，且两帧绕物体中心的夹角在 **`20°~75°`** 之间（切忌选连续两帧 2° 近似重复视角，否则深度退化、背面几何崩塌）。

### ⑤ 每个前景物体至少保留 `>= 5` 个独立干净视角
- 我们的 8 信号无 GT-3D 选 seed 机制中：2 帧用于 3D 生成，**其余 `>= 3` 帧作为独立 witness 视角**计算 `witness_iou`、`witness_depth_f_2cm` 和 `witness_freespace_ok`。
- 如果某个小物体（例如桌面遥控器）在 SAM3 抽帧里只被检出 2–3 帧，会导致缺少 witness 视角（`witness_iou = 0.00`）而被门控误筛！遇到小物体密集场景，请调大 `--max-sam3-frames`（如 `50~60`）。

### ⑥ 静态前景 vs 建筑固定设施分流（Fixture vs Foreground）
- **严格剔除动态物**：拍摄者手部/脚部/人体/宠物必须留在 privacy mask (`0`) 中，绝不建为 3D 轨迹。
- **固定建筑/平面大柜分流**：`wall / floor / ceiling / door / window / cabinet / counter / sink / bathtub` 标记为 `fixture_anchor`（写入 `obs_anchors.json` 供 metered Astra 构建精确几何，并驱动 `SINK_BASIN_SEALED`、`FIXTURE_MISSING_OR_HIDDEN`、`OPEN_PLUMBING_ENCLOSED` 审计），**不送小物体 3D 生成器**；其余小物体、家电、瓶罐、工具、椅子、桌台小物走 `n032000_s020000` 3-seed。

---

## 4. 两种场景数据的推荐接入路线

### 路线 A：已有 2D 实例掩码（ScanNet++ 或自标数据集）
1. 用 `prepare_equal_inputs.py` 生成严格无 GT-3D 的 `shared_inputs/<sid>/`（自动屏蔽 `select.json` 与 `official.json`）。
2. 走标准主流程：`candidates.py`（3-seed `n032000_s020000`）→ `register_aha3d_marco.py` → `select_best_seed.py`（8 信号）→ `refine_flagged_objects.py`（自动拆分粘连/透明瓶）→ `prep_room_from_selection.py` → `run_from_scratch.py`（`$1` Astra + Stage D）。

### 路线 B：只有 RGB-D 录制 / 3D 扫描 + 位姿（无 2D 实例掩码，如 Xperience-2 / iPhone / 自采房间）
1. 将相机和深度对齐到 **`+Z` 向上、地面 `z ≈ 0`**，过滤掉模糊帧、倒置横滚帧（`cam_up_z < 0.72`）、纯看地板/天花板帧（`|fwd_z| > 0.50`）和人脚遮挡严重帧（`valid_frac < 0.94`）。
2. 运行 `prepare_xperience2.py`（或参考其 SAM3 多视角追踪逻辑），按房间类型用 `--extra-prompts` 补充新域物体词条（例如机器人实验室加 `"robot arm:robotic arm" "oscilloscope" "soldering iron"`），自动生成 `audit.json`、`admitted/masks/`、`obs_anchors.json` 和干净正立的 `select/review/detail/official` 划分。
3. 接路线 A 的第 2 步完成端到端重建。
