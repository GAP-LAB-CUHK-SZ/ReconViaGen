# ScanNet++ demo 怎么选

你先自己翻 ScanNet++ 的训练照片。我在做的四个先跳过：`724c40236c`、`e3e0617f98`、`c0da8f4a4d`、`bb87c292ad`。[场景清单](../../outputs/scannetpp_large_train_selection/screen.json)

**什么场景值得做？** 优先挑空间大、桌面和架子上小物体多的，比如摆满工具的实验室、有杯碗瓶罐的厨房。先看全景能不能交代房间布局，再翻近景，看能不能逐件认出桌上摆了什么。大房间里只有几件家具，或者东西虽多、放大还是一团，都可以往后排。一件小物体只要有一张拍清楚的训练照，就值得做。

**小物体尽量多建，按件跑 mask 和 seed。**

1. **Mask**：有两个清楚的视角就用两个；凑不齐就用最好的一张，按单视角建。用 SAM3 换框、补正负点，多出几版 mask，叠回原图看。比如杯把的洞要留出来，旁边的瓶子要分开。
2. **Seed**：每件固定输入照片和 mask，第一轮跑 `--seeds 7 17 42 73`。如果杯把、壶嘴这些细节还差一点，保持输入不动，再跑 `--seeds 101 137 211 313`，从两轮里一起挑。如果每个 seed 都粘着同一块桌面，先修 mask，再用第一轮的四个 seed 重跑。只有单视角时就和那张实拍对轮廓，转一下 mesh 看厚度和破面；有第二张照片再用它核对侧面。

**我们的 pipeline 里，Astra 主要负责桌子、柜子、架子这些大件，顺手替换我们建坏的 mesh。** 可以直接给它这段 prompt：

> 沙发和柜子必须逐件核对宽、深、高和支撑。座面、柜体或层板缺失时，单独交给 Astra 补建，同机位审核通过后替换进终稿，并标明来源。按实例编号核对每张桌子、柜子和架子。把实拍和同机位渲染并排看，量桌面高、前后边缘、支撑脚落点和邻物间距。仅把失败的大件连同测量值和两个角度的裁图交给建模 agent。完整的大件先调整体位姿，框架损坏的按测量值重建。植物用根部和冠层、柜体用底面与侧壁识别本体朝向，扶正后再锁。用另一机位复核，形状始终失真的实例从交付场景移除。纹理使用通过独立机位检查的多帧投影颜色。实际建场与终审共用[前景修复 prompt](foreground_replacement_prompt.txt)。

**新 demo 的 pose 用 LASA1M raw 14k（`lasa1m_raw_s014000`）。** 按目前已完成的 ScanNet++ Val50 评估，这版的平均 F-score@2cm 最高，50 个场景、1857 个物体上是 **0.5233**。加载底座和增量的配置沿用这次评测。[14k 权重](../../outputs/lasa1m_from_hyperscene129294_40k_20261123/runs/train/checkpoints/epoch=10-step=14000.ckpt) · [加载配置](../../outputs/val50_lasa1m_raw14k20k_20261123/plan.json) · [评测结果](../../outputs/val50_lasa1m_raw14k20k_20261123/results/summary.json)

## 代码怎么跑

下面在共享 GPU 机器上操作。先把 `TAG`、`FRAME` 换成自己选的实例和训练帧。这里用已经跑过的手机举例，方便对照文件。

```bash
cd /root/csz/yingbo/reconviagen-scene
S="$PWD/scripts/scannetpp"
P="$PWD/outputs/scannetpp_small_dense_pilots"
M="$PWD/outputs/scannetpp_all_small/mask_repair"
TAG=c0da8f4a4d_0214
FRAME=DSC00002
D="$PWD/outputs/scannetpp_demo_work/$TAG"
KEY="${TAG}_${FRAME}"
mkdir -p "$D/masks/points"
```

### 1. 初始 mask 和重分

初始 mask 来自扫描实例投影。`inventory.load/cast` 计算这帧能看见的实例和深度，`views.collect` 取 `实例编号 + 1` 对应的像素，再和 DSLR 有效区域相交。已有 inventory 的场景可以用下面的入口为指定物体准备视图。新场景先准备同一场景的 inventory。每帧的 RGB、mask、depth 和相机参数要对应同一个裁剪框。[实例投影](../../outputs/scannetpp_small_dense_pilots/inventory.py) · [裁剪和视图清单](../../outputs/scannetpp_small_dense_pilots/small_appearance/views.py)

```bash
"$P/instance_revision/furniture/run.sh" "$P/small_appearance/views.py" "${TAG%_*}" "$((10#${TAG##*_}))" --sparse-output "$D/views"
VIEWS="$D/views/$TAG/views.json"
```

**轮廓漏了或粘到邻物时，跑 SAM3 点提示。** 这个脚本从自己的目录读任务，所以复制一份到本次工作目录。准备下面两个 JSON，路径和点坐标换成当前帧的；点坐标是裁剪图左上角起算的整数 `[x,y]`。正点放在目标内部，负点放在容易粘进来的桌面或邻物上。RGB、旧实例 mask、有效区 mask 三张图同尺寸，有效区取同帧 DSLR validity 的同一裁剪。[点提示推理](../../outputs/scannetpp_all_small/mask_repair/predict_sam.py) · [手机的实际点击记录](../../outputs/scannetpp_all_small/mask_repair/points/c0da8f4a4d_0214_DSC00002_raw.json)

- `$D/masks/worklist.json` 写一个列表，例如 `[{"key":"c0da8f4a4d_0214_DSC00002","category":"smartphone","rgb_crop":"/绝对路径/rgb.png","old_mask":"/绝对路径/mask.png","valid_mask":"/绝对路径/valid.png"}]`。
- `$D/masks/points/$KEY.json` 写 `{"key":"c0da8f4a4d_0214_DSC00002","status":"points","positive":[[125,208]],"negative":[[132,164]]}`。这里的坐标只对应上面手机点击记录里的裁剪，换框就要重新点。

```bash
cp "$M/predict_sam.py" "$D/masks/"
CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/sam3/bin/python "$D/masks/predict_sam.py" --once
```

看 `$D/masks/proposals/$KEY.json`。状态为 `proposed` 时，`mask` 字段是推荐的 PNG；同一份 JSON 的 `candidates` 列出其余候选。把轮廓叠回原图，确认后把选中的图存成 `$D/mask-v1.png`。点错了就改点击 JSON 再跑。之前还用过两种补救：旧投影大致准时，用 SAM3 类别提示和松紧两个框出候选；边界仍然不准时，用 SAM 2.1 large 从旧投影和 SAM3 候选再细分。这两个脚本的批处理入口绑定了旧场景清单，新任务可复用其中的 `retry(row, model, processor)` 和 `run(job, predictor)`。[SAM3 换框](../../outputs/scannetpp_all_small/mask_repair/alignment_pass/resegment.py) · [SAM 2.1 精修](../../outputs/scannetpp_all_small/mask_repair/alignment_pass/agent_final/predict.py)

### 2. 同一输入出多份 mesh

确认 `FRAME` 在 `$VIEWS` 的 `train` 里，而且 `mask-v1.png` 与该帧 RGB、深度逐像素对齐。修 mask 时若扩大过框，先同步更新 RGB、深度和裁剪内参。下面每个 seed 生成一份独立 mesh。第二轮可以接着写同一个目录，已完成的候选会保留。[多 seed 生成入口](generate_seed_candidates.py)

```bash
gen=(python3 "$S/generate_seed_candidates.py" --tag "$TAG" --view "$FRAME"
     --views-manifest "$VIEWS" --mask v1 "$D/mask-v1.png" --output "$D/seeds" --gpus 0)
"${gen[@]}" --seeds 7 17 42 73
# 第一轮细节还不够，再补这四个
"${gen[@]}" --seeds 101 137 211 313
```

换第二张训练照时，用它自己的 `--view` 和对应 mask 再跑一组；每组按单张图生成。要对比两版 mask，可以在同一条命令里加 `--mask v2 "$D/mask-v2.png"`，共用同一组 seed。所有候选的照片、mask、seed 和 `raw_npz` 路径都在 `$D/seeds/manifest.json`。

### 3. 从候选里选出最好的一份

**先看完整 mesh 是否成形，再用可见表面摆放。** 房间 `c0da8f4a4d` 的保温瓶 0252、蓝杯 0305 和插座 0285 曾因追逐遮挡 mask 的边缘被拟合成弯瓶、凹腰杯和卷板。轮廓 IoU 甚至随之上升。以原始场景位姿下的双向表面 Chamfer（毫米）、固定距离阈值的 F-score 及两个方向的距离评价 3D 对齐。扫描缺面时另列可见面的贴合与补全结构的人工核对结果。小件只允许整件旋转、平移、等比缩放。导出后逐顶点检查同一个相似变换，并核对面索引和原生色。使用独立视角检查可见表面的深度、朝向和支撑；杯腔、把手等在全部 seed 中都缺失时，回到生成输入检查。[四件回退实验](../../outputs/scannetpp_cabinet_first_room/c0da8f4a4d/full-mesh/shape-audit/rollback/results.json)


这批小物体实际用的是 **`prepare_local_shape_pairs.py` → `rank_local_shape_pairs.py`**。前者把每个候选拟合到场景，在另外的训练机位渲染，算轮廓 IoU 和深度一致性；后者放大两个候选差异最大的地方，让本地 Qwen3-VL 对着实拍做 A/B，再交换 A/B 顺序。两次意见不一致时会结合几何分。候选超过四个先淘汰，最后几份两两比较。[批量任务里的实际调用](../../outputs/scannetpp_all_small/batch.py) · [拟合与渲染](prepare_local_shape_pairs.py) · [两两比较与排名](rank_local_shape_pairs.py)

```bash
FIT="$P/instance_revision/furniture/run.sh"
"$FIT" "$S/prepare_local_shape_pairs.py" --manifest "$D/seeds/manifest.json" \
    --output "$D/rank" --workers 2
"$FIT" "$S/rank_local_shape_pairs.py" "$D/rank" --url http://127.0.0.1:29879/v1
```

这里的地址换成正在跑的 Qwen3-VL 服务。需要自己起服务时，照[批量启动脚本](../../outputs/scannetpp_all_small/launch-host.sh)里启动 `semantics/serve_local.py` 的几行，端口和 `--url` 对上。新场景做多视角排名还需要 `$P/<场景ID>/evidence/reference.json` 里的 `local_from_scan`。视图清单保留 `train / witness / official` 三组，后两组留给最终检查。若同目录有 `fit.json`，拟合会优先读它。

**最后取 `$D/rank/result.json` 的 `winner`**。`$D/rank/<winner>/placed.npz` 是拟合后的 mesh，`orbit.png` 是转一圈的预览，`duels-retry/` 能看到每次比较的图和理由。例如已有实例 `724c40236c_0003` 自动选中 `raw-03768-s000017`，对应 `DSC03768` 的 seed 17。[实际 result.json](../../outputs/scannetpp_all_small/objects/724c40236c_0003/result.json) · [选中的 mesh 预览](../../outputs/scannetpp_all_small/objects/724c40236c_0003/raw-03768-s000017/orbit.png)

**只有一两个可用机位也照常生成。** 上面的自动拟合、排名代码要求至少四个可用训练机位。视角少的物体跳过第 3 步，对着实拍看各候选的轮廓、开孔和厚度，手选后记下候选 ID。要在 Blender 里转着看，可用下面几行把第 2 步的结果导出成 PLY，文件名就是候选 ID。

```bash
"$FIT" - "$D/seeds/manifest.json" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
import trimesh

manifest = Path(sys.argv[1])
for row in json.loads(manifest.read_text())["candidates"]:
    if row["status"] == "complete":
        with np.load(row["raw_npz"]) as mesh:
            obj = trimesh.Trimesh(mesh["v"], mesh["f"], vertex_colors=mesh["c"], process=False)
            obj.export(manifest.parent / (row["id"] + ".ply"))
PY
```
