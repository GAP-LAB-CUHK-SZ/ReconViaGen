"""
============================================================================
train_mv_sam3d_ss_lora.py
----------------------------------------------------------------------------
完整数据 LoRA 训练入口（多 obj，HyperSim single_objects_processed 全集）。
和 train_mv_sam3d_ss_lora_overfit.py 共用同一套 TrainingMVSSPipeline + bugfix，
区别只在：dataset 是多 obj 的 HypersimMVSingleObjectDataset（每 step 随机一个 obj），
视角采样用 spread（在该物体全部视角里随机分散选 num_views 个），forward 时再随机用
其中的 1~6 个（augmentation，view-0 永远保留作参考帧）。

同时支持 overfit 单物体模式：给 --scene/--obj 即切到 HypersimMVSingleObjectOverfitDataset，
用来在改完脚本后做「单物体训练 → 同物体推理 → mesh 正确 → 再全量训练」的自检。两种模式走
完全相同的 forward / 随机视角 / bugfix 设置，只差 dataset 限定到 1 个物体 + virtual_len。

三件套 bugfix（与 _overfit 版一致，否则会发散 / plateau）：
  1. LoRA target_modules 含 MLP (mlp.0/mlp.2) + adaLN_modulation.1（15 patterns）
  2. 解冻 pose 4 个 modality 的 latent_mapping（在 LoRA wrap + expand 之后）
  3. 解冻所有 LayerNorm .norm / gamma（预期 192 个）
  4. warmup + cosine schedule（把 _warmup_steps / _total_steps 传给 pipeline）

Usage:
    # overfit 单物体自检（Step C）
    python train_mv_sam3d_ss_lora.py --scene ai_001_002 --obj table \
        --max-steps 8000 --devices 1 --save-dir checkpoints/lora_unified_overfit_check

    # 全量多卡（Step E）
    python train_mv_sam3d_ss_lora.py --devices 8 --accumulate-grad-batches 4 \
        --max-steps 200000 --save-dir checkpoints/mv_sam3d_oxyz_lora
============================================================================
"""
import os
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

import sys
import math
import json
import argparse
import re
import random
from pathlib import Path

czs_path = "/root/csz/yingbo/sam-3d-objects"
if czs_path in sys.path:
    sys.path.remove(czs_path)
sys.path.append("notebook")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy

from peft import LoraConfig, get_peft_model

from training import load_model_part
from dataset import (
    HypersimMVSingleObjectDataset,
    HypersimMVSingleObjectOverfitDataset,
    MixedMVSingleObjectDataset,
    NamedConcatMVSingleObjectDataset,
    apply_frame_allowlist,
    mv_custom_collate,
)
from scripts.hyperscene.integration import add_arguments as add_hyperscene_arguments
from scripts.hyperscene.integration import build_source as build_hyperscene_source


# ============================================================================
# 共用工具函数
# ============================================================================
def expand_latent_mapping_channels(latent_mapping):
    """把 latent_mapping.shape 的 in/out_layer 通道翻倍（8 + xyz 8 = 16）。"""
    old_input_layer = latent_mapping.input_layer
    old_out_layer = latent_mapping.out_layer
    old_in_channels = old_input_layer.in_features
    model_channels = old_input_layer.out_features

    new_input_layer = nn.Linear(old_in_channels * 2, model_channels)
    with torch.no_grad():
        new_input_layer.weight[:, :old_in_channels] = old_input_layer.weight
        new_input_layer.weight[:, old_in_channels:] = old_input_layer.weight
        new_input_layer.bias.copy_(old_input_layer.bias)

    new_out_layer = nn.Linear(model_channels, old_in_channels * 2)
    with torch.no_grad():
        new_out_layer.weight[:old_in_channels, :] = old_out_layer.weight
        new_out_layer.weight[old_in_channels:, :] = old_out_layer.weight
        new_out_layer.bias[:old_in_channels] = old_out_layer.bias
        new_out_layer.bias[old_in_channels:] = old_out_layer.bias

    latent_mapping.input_layer = new_input_layer
    latent_mapping.out_layer = new_out_layer
    return latent_mapping


def build_lora_target_modules(ss_generator):
    """
    从 ss_generator backbone 的 latent_names 自动推断 LoRA target modules。

    backbone 结构（MOTModulatedTransformerCrossBlock）:
      - self_attn (MOTMultiHeadSelfAttention):
          to_qkv: ModuleDict{ shape: Linear, ... }
          to_out:  ModuleDict{ shape: Linear, ... }
      - cross_attn: ModuleDict
          shape: MultiHeadAttention  →  to_q, to_kv, to_out (all Linear)
      - mlp: ModuleDict
          shape: FeedForwardNet → mlp (nn.Sequential) → 0:Linear, 1:GELU, 2:Linear
      - adaLN_modulation: nn.Sequential → 0:SiLU, 1:Linear

    [2026-05-31] 对齐 partgen 老脚本 train_sam3d_part_ss_lora.py 的 target_modules:
    LoRA 不只包 attention，还包 MLP (FFN) + adaLN_modulation。MLP 是 transformer
    容量的大头 (mlp_ratio=4), 只 LoRA attention 让 shape latent 收敛能力受限。
    另外训练脚本会显式解冻所有 .norm / gamma (LayerNorm 的 affine params)。

    ⚠️ 必须与 train_mv_sam3d_ss_lora_overfit.build_lora_target_modules 逐字一致——
    infer_and_visualize.py 从 _overfit 脚本 import 它来重建模型加载 ckpt，两边
    target_modules 不一致会导致 lora_A/lora_B key 对不上、加载错位。
    """
    backbone = ss_generator.reverse_fn.backbone
    latent_names = backbone.latent_names

    target_modules = []
    for name in latent_names:
        # Self-attention MOT: to_qkv/to_out 是 ModuleDict，子模块 to_qkv.{name} 才是 Linear
        target_modules.append(f"to_qkv.{name}")
        target_modules.append(f"to_out.{name}")
        # Cross-attention: cross_attn.{name} 是 MultiHeadAttention，子模块 {name}.to_q 等是 Linear
        target_modules.append(f"{name}.to_q")
        target_modules.append(f"{name}.to_kv")
        target_modules.append(f"{name}.to_out")
        # MLP (FeedForwardNet): block.mlp.{name}.mlp.{0,2} 是两个 Linear (中间 1 是 GELU 无参)
        # endswith 匹配 path '.mlp.shape.mlp.0' / '.mlp.shape.mlp.2'
        target_modules.append(f"{name}.mlp.0")
        target_modules.append(f"{name}.mlp.2")

    # adaLN_modulation 是 nn.Sequential(SiLU, Linear)，每 block 共享（不 per-modality）
    # path: reverse_fn.backbone.blocks.{i}.adaLN_modulation.1
    target_modules.append("adaLN_modulation.1")

    # [2026-06-20] 拿掉 pose 四件套 head 的 LoRA：input_layer/out_layer 不再纳入 LoRA、
    # 保持冻结不训。曾在 [2026-06-18] 把这些 head 加进 LoRA（修 translation/scale 学不动），
    # 但用户决定改回不动 head；且这样能与 train_mv_sam3d_ss_lora_overfit.build_lora_target_modules
    # 逐字一致（它本就无 head loop）→ infer_and_visualize(从 overfit import) / eval / train 三者
    # LoRA key 重新对齐。head 不在 target 即被 get_peft_model 冻结（脚本只额外解冻 .norm/gamma）。

    print(f"[LoRA] latent_names = {latent_names}")
    print(f"[LoRA] target_modules = {target_modules}")
    return target_modules


# 6D rotation 归一化常数（与 training_pipeline_pointmap.py 的 ROTATION_6D_MEAN/STD 一致），
# 用来把 pose head 输出的 '6drotation_normalized' 反归一化。
_R6D_MEAN = torch.tensor([-0.06366084883674913, 0.008438224692279752, 0.00017084786438302483,
                          0.0007126610473540038, -0.0030916726538816417, 0.5166093753457688])
_R6D_STD = torch.tensor([0.6656971967514863, 0.6787012271867754, 0.30345010594844524,
                         0.4394504420678794, 0.39817973931717104, 0.6176286868761914])


def _recover_final_T(rot6d_norm, scale_log, trans, **norm_kwargs):
    """从 pose 三件套 (6drotation_normalized, scale_log, translation) 重建 4x4
    final_transformation（NOCS[0,1] → view-0 cam-meters 世界系），列向量约定：
    [R*diag(s)  t; 0 0 0 1]。与 infer_and_visualize / get_input 的约定一致。"""
    from pytorch3d.transforms import rotation_6d_to_matrix
    rot6d = rot6d_norm.float().cpu() * _R6D_STD + _R6D_MEAN
    R = rotation_6d_to_matrix(rot6d.unsqueeze(0))[0].numpy()             # (3,3) 列 = b1,b2,b3
    s = torch.exp(scale_log.float().cpu()).numpy()                       # (3,)
    t = trans.float().cpu().numpy()                                     # (3,)
    from pose_target_decoding import restore_scale_translation
    s, t = restore_scale_translation(s, t, **norm_kwargs)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R * s[None, :]
    T[:3, 3] = t
    return T


def _voxel_idx_to_world(occ_bool, T):
    """64^3 occupancy → 占据体素 NOCS 坐标 (idx+0.5)/64 → 齐次 → T → 世界系点 (N,3)。"""
    idx = np.argwhere(occ_bool)                                          # (N,3)
    if len(idx) == 0:
        return np.zeros((0, 3), np.float64)
    nocs = (idx.astype(np.float64) + 0.5) / 64.0
    h = np.concatenate([nocs, np.ones((len(nocs), 1))], axis=1)
    return (T @ h.T).T[:, :3]


def _world_iou_and_overlay(P_pred, P_gt, grid=64):
    """把两组世界系点离散到同一个公共网格算 IoU；同时渲染 R=pred / G=gt 的 3 视投影 RGB 图。"""
    allP = np.concatenate([P_pred, P_gt], axis=0) if (len(P_pred) and len(P_gt)) else \
           (P_pred if len(P_pred) else P_gt)
    if len(allP) == 0:
        return 0.0, np.zeros((grid, grid * 3, 3), np.uint8)
    lo = allP.min(0); ext = float((allP.max(0) - lo).max()) + 1e-6
    def quant(P):
        if len(P) == 0:
            return np.zeros((grid, grid, grid), bool)
        q = np.clip(np.floor((P - lo) / ext * (grid - 1)).astype(int), 0, grid - 1)
        g = np.zeros((grid, grid, grid), bool)
        g[q[:, 0], q[:, 1], q[:, 2]] = True
        return g
    gp, gg = quant(P_pred), quant(P_gt)
    inter = float((gp & gg).sum()); union = float((gp | gg).sum())
    iou = inter / max(union, 1.0)
    # 3 视投影 overlay：R=pred, G=gt（重叠=黄）
    views = []
    for ax in (2, 1, 0):
        rp = np.flipud(gp.max(axis=ax).astype(np.float32))
        rg = np.flipud(gg.max(axis=ax).astype(np.float32))
        rgb = np.stack([rp, rg, np.zeros_like(rp)], axis=-1)
        views.append(rgb)
    img = np.concatenate(views, axis=1)
    return iou, (np.clip(img, 0, 1) * 255).astype(np.uint8)


def _write_ply_points(path, pts_rgb_list):
    """把若干 (points(N,3), color(3,)) 写成单个彩色 PLY 点云（ascii）。
    pred/gt 用不同颜色叠在一起，GLB viewer / MeshLab 里一眼看出几何与朝向是否对。"""
    chunks, colors = [], []
    for pts, col in pts_rgb_list:
        if pts is None or len(pts) == 0:
            continue
        chunks.append(np.asarray(pts, np.float32))
        colors.append(np.tile(np.asarray(col, np.uint8)[None], (len(pts), 1)))
    if not chunks:
        return False
    P = np.concatenate(chunks, 0); C = np.concatenate(colors, 0)
    with open(path, 'w') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {len(P)}\n')
        f.write('property float x\nproperty float y\nproperty float z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\n')
        f.write('end_header\n')
        for (x, y, z), (r, g, b) in zip(P, C):
            f.write(f'{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}\n')
    return True


def _occ_to_glb(occ_bool):
    """64³ bool occupancy → marching-cubes mesh（trimesh），失败返回 None。
    顶点归一到 NOCS [0,1]³，方便和 GT 直接比尺度/朝向。"""
    try:
        from skimage import measure
        import trimesh
        if occ_bool.sum() < 8:
            return None
        occ_pad = np.pad(occ_bool.astype(np.float32), 1)   # 封边，避免边界开口
        verts, faces, _, _ = measure.marching_cubes(occ_pad, level=0.5)
        verts = (verts - 1) / occ_bool.shape[0]            # → [0,1]³
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    except Exception:
        return None


def _voxel_thin_ratio(root, scene_id, obj_id, voxel_source='legacy'):
    """voxel 最短轴 span / 最长轴 span。薄平面物体（画/地毯，GT voxel 退化成厚度~0 的薄片）
    接近 0；正常 3D 物体三轴饱满 >0.3。读不到当作正常(返回 1.0)。
    用于 viz/val 集排除退化薄物体——它们的 voxel-IoU 几乎必然≈0，会污染 val_iou_shape/mean。"""
    voxel_name = {
        'legacy': 'voxel.npz',
        'sam3d_posY': 'voxel_sam3d_posY.npz',
        'sam3d_negY': 'voxel_sam3d_negY.npz',
        'sam3d_oa': 'voxel_sam3d_oa.npz',
        'sam3d_oa_frontfix': 'voxel_sam3d_oa_frontfix.npz',
        'sam3d_oa_frontfix_o3d': 'voxel_sam3d_oa_frontfix_o3d.npz',
    }.get(voxel_source, 'voxel.npz')
    try:
        c = np.load(os.path.join(str(root), scene_id, obj_id, voxel_name))['coords']
        span = c.max(0) - c.min(0)
        mx = float(span.max())
        return float(span.min()) / mx if mx > 0 else 0.0
    except Exception:
        return 1.0


def _read_pair_list(path):
    pairs = []
    with open(path) as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if not line:
                continue
            scene, sep, obj = line.partition('/')
            if not sep or not scene or not obj:
                raise ValueError(f"Bad scene/object line in {path}: {line!r}")
            pairs.append((scene, obj))
    return pairs


def _parse_mix_ratio(text):
    sep = ':' if ':' in text else ','
    weights = [float(x) for x in text.split(sep) if x.strip()]
    if len(weights) < 2 or any(w <= 0 for w in weights):
        raise ValueError(f"--mix-ratio must be >=2 positive weights like 1:1 or 1:1:1, got {text!r}")
    return weights


def _set_exact_pairs(ds, list_path, label):
    assert list_path, f"{label} list is required"
    assert os.path.exists(list_path), f"{label} list does not exist: {list_path}"
    pairs = _read_pair_list(list_path)
    missing = []
    exact = []
    for scene, obj in pairs:
        obj_dir = ds.root / scene / obj
        if (obj_dir / ds.meta_filename).exists() and (obj_dir / ds.voxel_filename).exists():
            exact.append((scene, obj))
        else:
            missing.append(f"{scene}/{obj}")
            if len(missing) >= 5:
                break
    if missing:
        raise RuntimeError(
            f"{label} list has objects missing {ds.meta_filename} + {ds.voxel_filename}; "
            f"examples={missing}"
        )
    ds.data = exact
    if not ds.data:
        raise RuntimeError(f"{label} list produced an empty dataset: {list_path}")
    print(f"[LoRA] {label}: exact list {list_path} -> {len(ds.data)} objects")
    return ds


def _build_exact_hypersim_dataset(data_root, voxel_source, list_path, label,
                                  num_views, view_sampling, rand_mask=False,
                                  pointmap_source='gt', moge_cache_name='moge_aligned',
                                  depth_cache_root=None, rand_crop=False,
                                  rand_crop_box_factor=1.0, w2c_dz_table=None):
    ds = HypersimMVSingleObjectDataset(
        data_files=data_root, task='rgb', rand_mask=rand_mask, skip_index_scan=True,
        num_views=num_views, view_sampling=view_sampling, test_mode=False,
        voxel_source=voxel_source,
        pointmap_source=pointmap_source, moge_cache_name=moge_cache_name,
        depth_cache_root=depth_cache_root,
        rand_crop=rand_crop, rand_crop_box_factor=rand_crop_box_factor,
        w2c_dz_table=w2c_dz_table,
    )
    return _set_exact_pairs(ds, list_path, label)


def _apply_two_frame_pair(ds, random_pair, min_deg):
    targets = getattr(ds, 'datasets', None)
    if targets is None:
        targets = [ds]
    for child in targets:
        _apply_two_frame_pair(child, random_pair=random_pair, min_deg=min_deg) \
            if hasattr(child, 'datasets') else None
        if hasattr(child, 'num_views'):
            child._view_pair_mode = True
            child._pair_random = bool(random_pair)
            child._pair_min_deg = float(min_deg)


class ExternalMVValidationDataset(Dataset):
    """Lazy LASA-like external validation dataset with deterministic GT targets.

    ADT and MetaScenes were prepared into the same two-frame layout consumed by
    ``build_lasa_batch``.  Samples retain their leading B=1 dimension and are
    therefore loaded with ``batch_size=None`` (no second collation step).
    """

    def __init__(self, manifest_path, cache_dir, label, fixed_adt_only=False):
        self.manifest_path = Path(manifest_path)
        with self.manifest_path.open() as stream:
            self.rows = sorted(json.load(stream), key=lambda row: row['tag'])
        if not self.rows:
            raise RuntimeError(f"{label} manifest is empty: {self.manifest_path}")
        if fixed_adt_only:
            invalid = [row['tag'] for row in self.rows
                       if not row['tag'].startswith('Apartment_release_clean_')]
            if invalid:
                raise RuntimeError(
                    f"{label} must be ADT fixed-only; handheld/recognition rows found: {invalid[:5]}")
        missing = [row['obj_dir'] for row in self.rows if not Path(row['obj_dir']).is_dir()]
        if missing:
            raise RuntimeError(f"{label} object directories missing: {missing[:5]}")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.label = label

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        # Lazy imports keep the standard training path free of external-eval deps.
        from scripts.hypersim_so.lasa_infer import build_lasa_batch
        from scripts.hypersim_so.eval_external_val_loss import external_target

        row = self.rows[index]
        frames = [int(value) for value in row.get('frames', [0, 1])]
        batch, proj, _cloud = build_lasa_batch(row['obj_dir'], frames, res=518)
        occupancy, w2c = external_target(row, proj, self.cache_dir)
        batch['global_ss'] = occupancy
        batch['w2c'] = w2c
        batch['pose_object_key'] = [str(Path(row['obj_dir']).absolute())]
        return batch


def _print_smoke_batch(tag, batch):
    print(f"[smoke] {tag}: keys={sorted(batch.keys())}")
    for key, value in batch.items():
        if torch.is_tensor(value):
            finite = torch.isfinite(value.float()).float().mean().item() \
                if value.numel() > 0 and value.is_floating_point() else 1.0
            print(f"[smoke]   {key}: shape={tuple(value.shape)} dtype={value.dtype} finite={finite:.4f}")


def _run_dataloader_smoke(train_loader, val_loader, num_batches):
    for i, batch in enumerate(train_loader):
        _print_smoke_batch(f"train[{i}]", batch)
        if i + 1 >= num_batches:
            break
    if val_loader is not None:
        val_loaders = val_loader if isinstance(val_loader, (list, tuple)) else [val_loader]
        for loader_idx, current_loader in enumerate(val_loaders):
            for i, batch in enumerate(current_loader):
                _print_smoke_batch(f"val{loader_idx}[{i}]", batch)
                if i + 1 >= num_batches:
                    break


class InferenceVizCallback(pl.Callback):
    """每次 validation 后，在 rank0 对几个固定 val 物体跑一次推理（flow-matching 采样 →
    ss_decoder 解 occupancy + pose head 出 pose），把 pred 物体按【预测 pose】、GT 物体按
    【GT pose】各自摆到 view-0 cam-meters 世界系，算 **world-frame IoU**（pose+shape 联合，
    pose 错也会拉低）。同时记一个 shape-only canonical IoU 做诊断，外加 R=pred/G=gt 的 3 视
    overlay 图到 TensorBoard。只解 occupancy（不跑重的 watertight mesh），异常全吞、不影响训练。"""

    def __init__(self, viz_batches, cfg_strength=7.0, inference_steps=25, geom_dir=None):
        super().__init__()
        self.viz_batches = viz_batches            # list[(name, batch_dict_on_cpu)]
        self.cfg_strength = cfg_strength
        self.inference_steps = inference_steps
        # 每次 val 额外把 pred/gt 几何存成 PLY(+GLB) —— IoU/velocity-MSE 会骗人，
        # 直接看 3D 文件才能判朝向反/碎块/尺度错。None 则不存。
        self.geom_dir = geom_dir

    @torch.no_grad()
    def on_validation_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        tb = None
        for lg in (trainer.loggers or []):
            if isinstance(lg, TensorBoardLogger):
                tb = lg.experiment
        if tb is None:
            return
        from training_rng import isolated_training_rng
        with isolated_training_rng(pl_module.device):
            self._run_validation_viz(trainer, pl_module, tb)

    def _run_validation_viz(self, trainer, pl_module, tb):
        from training_rng import seed_local_rng
        # PEFT forwards attribute reads, but writes stay on the wrapper. Set
        # sampler state on the actual generator, whose modules already contain LoRA.
        from pose_regression import find_core_generator
        ss_gen = find_core_generator(pl_module.models['ss_generator'])
        saved = (getattr(ss_gen, 'no_shortcut', None), getattr(ss_gen.reverse_fn, 'strength', None),
                 getattr(ss_gen, 'inference_steps', None), getattr(ss_gen.reverse_fn, 'strength_pm', None))
        # [2026-07-06] Lightning 在 on_validation_end 前已把模型切回 train() → LoRA dropout
        # 在采样时激活，val_iou 曲线/val_geom 被系统性压低约一半（实验：sofa01 eval 0.284 vs
        # train 0.095-0.155）。viz 推理必须强制 eval()，结束后恢复原 training 状态。
        was_training = pl_module.training
        pl_module.eval()
        step = trainer.global_step
        try:
            # 大 batch DDP 下 rank0 显存吃紧；val 时训练图已释放，先清缓存腾出空间给推理采样，
            # 避免 viz 时 OOM（即便 OOM 也被下面的 try/except 接住，不影响训练）。
            torch.cuda.empty_cache()
            ss_gen.no_shortcut = True
            ss_gen.reverse_fn.strength = self.cfg_strength
            ss_gen.reverse_fn.strength_pm = getattr(pl_module, 'ss_cfg_strength_pm', 0.0)
            if self.inference_steps:
                ss_gen.inference_steps = self.inference_steps
            world_ious, shape_ious = [], []
            for name, cpu_batch in self.viz_batches:
                try:
                    batch = {k: (v.to(pl_module.device) if torch.is_tensor(v) else v)
                             for k, v in cpu_batch.items()}
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        seed_local_rng(42, pl_module.device)
                        cond_args, cond_kwargs, gt_latent = pl_module.get_input(batch)
                        lat_shape = {k: (1, v.pos_emb.shape[0], v.input_layer.in_features)
                                     for k, v in ss_gen.reverse_fn.backbone.latent_mapping.items()}
                        ret = ss_gen(lat_shape, pl_module.device, *cond_args, **cond_kwargs)
                        shape_lat = ret['shape'].float()
                        shape_lat = shape_lat[..., :8]  # OXYZ 16ch→取 OCC 前8通道喂 ss_decoder；纯 OCC8 原样
                        occ = pl_module.models['ss_decoder'](
                            shape_lat.permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16))
                    occ_pred = (occ[0, 0] > 0).cpu().numpy().astype(bool)
                    occ_gt = (batch['global_ss'][0, 0] > 0.5).cpu().numpy().astype(bool)

                    # canonical shape-only IoU（诊断：只看形状，不管 pose）
                    inter = float((occ_pred & occ_gt).sum()); union = float((occ_pred | occ_gt).sum())
                    shape_iou = inter / max(union, 1.0)
                    shape_ious.append(shape_iou)

                    # world-frame IoU：pred 用预测 pose、GT 用 GT pose，各自摆到世界系再算
                    from pointmap_normalization import compute_norm_T_from_pointmap
                    from pose_target_decoding import normalized_visible_extent
                    norm_T = compute_norm_T_from_pointmap(
                        batch['point_map'], batch['mask'], batch.get('rgb_pointmap'),
                        batch.get('rgb_image_mask'),
                        recipe=getattr(pl_module, '_pointmap_norm_recipe', 'ssi_shared'))
                    norm_kwargs = dict(
                        translation_norm=getattr(pl_module, '_translation_norm', 'scene'),
                        scale_norm=getattr(pl_module, '_scale_norm', 'scene'))
                    if norm_kwargs['scale_norm'] == 'visible':
                        norm_kwargs['visible_extent'] = normalized_visible_extent(batch, norm_T)[0]
                    T_pred = _recover_final_T(ret['6drotation_normalized'][0, 0],
                                              ret['scale'][0, 0], ret['translation'][0, 0], **norm_kwargs)
                    T_gt = _recover_final_T(gt_latent['6drotation_normalized'][0, 0],
                                            gt_latent['scale'][0, 0], gt_latent['translation'][0, 0], **norm_kwargs)
                    # Return both meshes to the input camera frame, in its metric units.
                    T_pred = np.linalg.inv(norm_T[0]) @ T_pred
                    T_gt = np.linalg.inv(norm_T[0]) @ T_gt
                    if getattr(pl_module, '_pose_convention', 'nocs05') == 'official':
                        # official 约定的 final_T 是 local→cam；voxel idx 在 NOCS_05 → 右乘 inv(T_ln)
                        _T_ln_inv = np.linalg.inv(pl_module.pose_local_to_nocs_matrix().double().numpy())
                        T_pred = T_pred @ _T_ln_inv
                        T_gt = T_gt @ _T_ln_inv
                    P_pred = _voxel_idx_to_world(occ_pred, T_pred)
                    P_gt = _voxel_idx_to_world(occ_gt, T_gt)
                    world_iou, overlay = _world_iou_and_overlay(P_pred, P_gt)
                    world_ious.append(world_iou)

                    tb.add_scalar(f'val_iou_world/{name}', world_iou, step)
                    tb.add_scalar(f'val_iou_shape/{name}', shape_iou, step)
                    tb.add_image(f'recon_world/{name}', overlay, step, dataformats='HWC')

                    # ---- 存几何文件供人眼检查（pred 红 / gt 绿）----
                    if self.geom_dir is not None:
                        gdir = os.path.join(self.geom_dir, f'step{step:07d}')
                        os.makedirs(gdir, exist_ok=True)
                        # canonical voxel 点云：(idx+0.5)/64 → NOCS [0,1]，shape-only（不含 pose）
                        gp = (np.argwhere(occ_pred) + 0.5) / occ_pred.shape[0]
                        gg = (np.argwhere(occ_gt) + 0.5) / occ_gt.shape[0]
                        _write_ply_points(os.path.join(gdir, f'{name}_canon.ply'),
                                          [(gp, (220, 40, 40)), (gg, (40, 200, 40))])
                        # world-frame 点云：pred 用预测 pose、gt 用 GT pose（看 pose+shape 联合）
                        _write_ply_points(os.path.join(gdir, f'{name}_world.ply'),
                                          [(P_pred, (220, 40, 40)), (P_gt, (40, 200, 40))])
                        # pred mesh（canonical）存 GLB，方便在 viewer 里转着看朝向/破洞
                        m = _occ_to_glb(occ_pred)
                        if m is not None:
                            try: m.export(os.path.join(gdir, f'{name}_pred.glb'))
                            except Exception: pass
                except Exception as e:
                    print(f'[viz] {name} 推理失败(跳过): {type(e).__name__}: {e}')
            if world_ious:
                tb.add_scalar('val_iou_world/mean', float(np.mean(world_ious)), step)
                tb.add_scalar('val_iou_shape/mean', float(np.mean(shape_ious)), step)
                print(f'[viz] step {step}: world-IoU mean={np.mean(world_ious):.3f} '
                      f'shape-IoU mean={np.mean(shape_ious):.3f} over {len(world_ious)} objs')
        except Exception as e:
            print(f'[viz] 整体失败(跳过): {type(e).__name__}: {e}')
        finally:
            if saved[0] is not None: ss_gen.no_shortcut = saved[0]
            if saved[1] is not None: ss_gen.reverse_fn.strength = saved[1]
            if saved[2] is not None: ss_gen.inference_steps = saved[2]
            if saved[3] is not None: ss_gen.reverse_fn.strength_pm = saved[3]
            if was_training:
                pl_module.train()
            torch.cuda.empty_cache()


class FrozenShapePoseCallback(pl.Callback):
    """Avoid optimizer drift when no sample in an accumulation window passes t gate."""
    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        from pose_regression import find_core_generator, finish_pose_optimizer_window
        core = find_core_generator(pl_module.models['ss_generator'])
        updated = finish_pose_optimizer_window(core, optimizer)
        pl_module.log('train_pose_optimizer_active', float(updated), on_step=True, on_epoch=False)
        if updated and core.regression_conditional_only:
            # [2026-09-29] shape 分支解冻时它的梯度单独记（ShapeBranchGradClipCallback），
            # 这里仍只统计非 shape 参数，保证这条曲线与冻结 shape 的 run 同口径可比。
            shape_ids = getattr(core.reverse_fn.backbone, '_shape_trainable_ids', frozenset())
            norms = [p.grad.detach().float().norm() for group in optimizer.param_groups
                     for p in group['params'] if p.grad is not None and id(p) not in shape_ids]
            if not norms:
                raise RuntimeError('Active pose update has no gradients')
            grad_norm = torch.stack(norms).norm()
            if not torch.isfinite(grad_norm):
                raise FloatingPointError('Non-finite pose gradients before optimizer step')
            pl_module.log('train_pose_grad_norm_before_clip', grad_norm, on_step=True, on_epoch=False)

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        from dataclasses import asdict
        from pose_regression import find_core_generator
        core = find_core_generator(pl_module.models['ss_generator'])
        config = getattr(core, 'pose_task_config', None)
        saved_pose_d = (checkpoint.get('pose_regression_training') or {}).get('include_pose_d', False)
        if saved_pose_d != bool(getattr(core.reverse_fn.backbone, 'pose_include_d', False)):
            raise ValueError('Pose d embedding protocol changed: use weights-only --resume for a new experiment')
        saved_train_shape = (checkpoint.get('pose_regression_training') or {}).get('train_shape', False)
        if saved_train_shape != bool(getattr(core, 'regression_shape_pass_weight', 0.)):
            raise ValueError('Shape-branch training policy changed: use weights-only --resume for a new experiment')
        saved_output_freeze = (checkpoint.get('pose_regression_training') or {}).get('freeze_output_heads', False)
        if saved_output_freeze != bool(getattr(core, 'pose_output_heads_frozen', False)):
            raise ValueError('Pose output-head policy changed: full-state resume must keep optimizer parameter groups')
        current = asdict(config) if config is not None else None
        saved_time_min = (checkpoint.get('pose_regression_training') or {}).get('shape_time_uniform_min')
        if saved_time_min != getattr(core, 'regression_shape_time_uniform_min', None):
            raise ValueError('Pose shape-time distribution changed: use weights-only --resume for a new experiment')
        saved_task = checkpoint.get('pose_task_training')
        if saved_task is not None:
            # [2026-09-21] 给 PoseTaskConfig 加字段会让**所有旧 checkpoint** 的 full-state
            # resume 失效：存的 dict 里没有新键，比较必然不等。以前每加一个字段就补一行
            # setdefault（scale_latent_weight 就是这么来的），加 scale_geometry_weight 时
            # 又漏了一次，正在跑的 CB2 续训当场崩掉。改成按 dataclass 的默认值统一回填：
            # 新字段的默认值恒等于"该功能关闭"，所以回填后与旧 run 的语义一致。
            # 反向情形（存的键在新 config 里已不存在）仍然会不等而报错 —— 那是配置真的变了。
            from dataclasses import fields
            from pose_task_loss import PoseTaskConfig
            defaults = {f.name: f.default for f in fields(PoseTaskConfig)}
            saved_task = {**defaults, **dict(saved_task)}
        if saved_task != current:
            raise ValueError('Pose task objective/config changed: use weights-only --resume for a new experiment; '
                             '--resume-full-state requires the same pose_task_training metadata')

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        from pose_regression import find_core_generator
        core = find_core_generator(pl_module.models['ss_generator'])
        from dataclasses import asdict
        if getattr(core, 'pose_task_config', None) is not None:
            checkpoint['pose_task_training'] = asdict(core.pose_task_config)
        checkpoint['pose_regression_training'] = {
            'freeze_shape': True, 'min_t': core.pose_loss_min_t,
            'modalities': sorted(core.regression_modalities),
            'terminal_probability': core.regression_terminal_probability,
            'shape_time_uniform_min': getattr(core, 'regression_shape_time_uniform_min', None),
            'conditional_only': core.regression_conditional_only,
            'target_math': 'fp32_v2',
            'include_pose_d': bool(getattr(core.reverse_fn.backbone, 'pose_include_d', False)),
            'freeze_output_heads': bool(getattr(core, 'pose_output_heads_frozen', False)),
            # [2026-09-29] freeze_shape=True 仍表示共享模块冻结；train_shape 记 shape 专属分支是否在训。
            'train_shape': bool(getattr(core, 'regression_shape_pass_weight', 0.)),
            'shape_pass_weight': float(getattr(core, 'regression_shape_pass_weight', 0.) or 0.),
        }


class ShapeBranchGradClipCallback(pl.Callback):
    """[2026-09-29] Clip the shape branch and everything else as two separate groups.

    Global clipping at 0.5 is active on ~100% of steps, so pooling the new shape
    gradients into it would shrink every pose update (the coupling seen with the
    confidence head). The non-shape set is exactly what the frozen-shape runs
    clipped, with the same threshold, so the pose side keeps the same rule.
    Replaces the trainer's gradient_clip_val, which must be None in this mode.
    """
    def __init__(self, max_norm):
        self.max_norm = float(max_norm)

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        from pose_regression import find_core_generator
        core = find_core_generator(pl_module.models['ss_generator'])
        shape_ids = core.reverse_fn.backbone._shape_trainable_ids
        params = [p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        shape = [p for p in params if id(p) in shape_ids]
        rest = [p for p in params if id(p) not in shape_ids]
        for name, group in (('shape', shape), ('nonshape', rest)):
            if not group:
                continue
            norm = torch.nn.utils.clip_grad_norm_(group, self.max_norm)
            if not torch.isfinite(norm):
                raise FloatingPointError(f'Non-finite {name} gradients before optimizer step')
            pl_module.log(f'train_{name}_grad_norm_before_clip', norm, on_step=True, on_epoch=False)


class PoseEMACallback(pl.Callback):
    """[2026-10-10] 可训练参数的 EMA 影子（pose_ema.ParamEMA）。不改训练轨迹；每 every_n_train_steps
    在 rank0 写一个只含可训练键的差分 ckpt 到 <save_dir>/ema/epoch=E-step=S.ckpt（评估侧 strict=False 加载）。
    影子状态随 full-state 一起保存，续训不丢。必须排在 LatestFullStateCheckpoint 之前，保证存进去的是本步更新后的影子。"""

    def __init__(self, decay, dirpath, every_n_train_steps):
        super().__init__()
        self.decay = float(decay)
        self.dirpath = os.path.realpath(dirpath)
        self.every_n_train_steps = int(every_n_train_steps)
        self.ema = None
        self._pending = None
        self._last_step = -1

    def _ensure(self, pl_module):
        if self.ema is None:
            from pose_ema import ParamEMA
            self.ema = ParamEMA(pl_module.named_parameters(), self.decay)
            if self._pending is not None:
                self.ema.load_state_dict(self._pending)
                self._pending = None
            n = sum(v.numel() for v in self.ema.shadow.values())
            print(f'[ema] 跟踪 {len(self.ema.shadow)} 个可训练张量（{n:,} 参数），decay={self.decay}', flush=True)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._ensure(pl_module)
        if self._last_step < 0:
            self._last_step = int(trainer.global_step)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if step == self._last_step:
            return                                  # 累积中的 micro-batch，优化器还没走
        self._last_step = step
        self.ema.update(pl_module.named_parameters(), step)
        if step > 0 and step % self.every_n_train_steps == 0 and trainer.is_global_zero:
            os.makedirs(self.dirpath, exist_ok=True)
            path = os.path.join(self.dirpath, f'epoch={trainer.current_epoch}-step={step}.ckpt')
            torch.save({'state_dict': self.ema.export(), 'ema_decay': self.decay, 'global_step': step}, path + '.tmp')
            os.replace(path + '.tmp', path)
            print(f'[ema] saved {path}', flush=True)

    def state_dict(self):
        return self.ema.state_dict() if self.ema is not None else {}

    def load_state_dict(self, state_dict):
        if not state_dict:
            return
        if self.ema is not None:
            self.ema.load_state_dict(state_dict)
        else:
            self._pending = state_dict


class LatestFullStateCheckpoint(pl.Callback):
    """Keep one atomically replaced checkpoint with optimizer/scheduler state.

    The regular ModelCheckpoint callback intentionally keeps lightweight
    weights-only snapshots for checkpoint sweeps.  This callback complements
    them with a single resumable checkpoint so long Full-FT jobs can be
    continued without resetting Adam moments.
    """

    def __init__(self, dirpath, every_n_train_steps):
        super().__init__()
        self.dirpath = os.path.realpath(dirpath)
        self.every_n_train_steps = int(every_n_train_steps)
        self._last_saved_step = -1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if (step <= 0 or step == self._last_saved_step or
                step % self.every_n_train_steps != 0):
            return
        os.makedirs(self.dirpath, exist_ok=True)
        final_path = os.path.join(self.dirpath, 'latest-full-state.ckpt')
        temporary_path = final_path + '.tmp'
        trainer.save_checkpoint(temporary_path, weights_only=False)
        if trainer.is_global_zero:
            os.replace(temporary_path, final_path)
            with open(os.path.join(self.dirpath, 'latest-full-state.step'), 'w') as stream:
                stream.write(f'{step}\n')
            print(f'[checkpoint] resumable full state saved: {final_path} (step={step})')
        trainer.strategy.barrier()
        self._last_saved_step = step


class TrainableOnlyModelCheckpoint(ModelCheckpoint):
    """[2026-10-11] weights-only ckpt 只存会变的键：requires_grad 的参数 + fork 新增的嵌入。

    默认 ModelCheckpoint 存整条 pipeline（1.1B 参数，7.6GB/个），而可训练的 LoRA/norm/头只有 ~0.7GB。
    cephfs 被塞满（stage-1 run 因 ENOSPC 崩）后改成差分保存：冻结权重由 pipeline 自带的 base 提供，
    --resume 与推理端（infer_adt_pred_voxel_mesh_bulk / lora_delta_variants 的差分 ckpt）都是 strict=False 加载，
    与 lora_delta_variants_20260903.py 产物同一格式。full_state（LatestFullStateCheckpoint）仍是完整可恢复状态。
    保留规则必须 ⊇ 该 run 与 base 的所有差异键；冒烟时用 α=0 差分 ckpt 的键集做过包含性核对。
    """
    EXTRA_KEEP = re.compile(r'(lora_[AB]|ss_condition_embedder\.(mv_view_emb|ref_src_emb)|confidence_head|quality_head)')

    def _save_checkpoint(self, trainer, filepath):
        checkpoint = trainer._checkpoint_connector.dump_checkpoint(self.save_weights_only)
        keep = {n for n, p in trainer.lightning_module.named_parameters() if p.requires_grad}
        sd = checkpoint['state_dict']
        kept = {k: v for k, v in sd.items() if k in keep or self.EXTRA_KEEP.search(k)}
        checkpoint['state_dict'] = kept
        checkpoint['trainable_only'] = True
        if trainer.is_global_zero:
            print(f'[checkpoint] trainable-only save: {len(kept)}/{len(sd)} keys -> {filepath}', flush=True)
        trainer.strategy.save_checkpoint(checkpoint, filepath, storage_options=None)
        trainer.strategy.barrier('Trainer.save_checkpoint')
        # 与 ModelCheckpoint._save_checkpoint 原版一致：记下本步已存。漏掉这两行时，梯度累积的
        # 几个微批共享同一个 global_step，会在同一步重复保存（实测生成 -v1 重复文件）。
        self._last_global_step_saved = trainer.global_step
        self._last_checkpoint_saved = filepath
        if trainer.is_global_zero:
            from weakref import proxy
            for logger in trainer.loggers:
                logger.after_save_checkpoint(proxy(self))


def main():
    ap = argparse.ArgumentParser()
    # 数据
    ap.add_argument('--data-root', type=str,
                    default='/root/chongjie/code/scenegens/hypersim_process/data/single_objects_processed')
    ap.add_argument('--voxel-source', type=str, default='legacy',
                    choices=['legacy', 'sam3d_posY', 'sam3d_negY', 'sam3d_oa',
                             'sam3d_oa_frontfix', 'sam3d_oa_frontfix_o3d'],
                    help='global_ss/meta source: legacy voxel.npz or SAM3D-aligned candidates. '
                         'sam3d_oa_frontfix_o3d = Open3D 表面体素化+bbox居中+靠背yaw 重做(2026-06-20).')
    ap.add_argument('--mix-train', action='store_true',
                    help='启用 HyperSim/LASA 两源 mix training。单源训练/overfit 不受影响。')
    ap.add_argument('--mix-ratio', type=str, default='1:1',
                    help='HyperSim:LASA 采样权重，例如 1:1、2:1。仅 --mix-train 生效。')
    ap.add_argument('--hypersim-data-root', type=str,
                    default='/root/chongjie/code/scenegens/hypersim_process/data/single_objects_processed_fixed')
    ap.add_argument('--hypersim-voxel-source', type=str, default='sam3d_oa_frontfix_o3d',
                    choices=['legacy', 'sam3d_posY', 'sam3d_negY', 'sam3d_oa',
                             'sam3d_oa_frontfix', 'sam3d_oa_frontfix_o3d'])
    ap.add_argument('--hypersim-include-list', type=str, default=None)
    ap.add_argument('--hypersim-val-list', type=str, default=None)
    ap.add_argument('--lasa-w2c-dz-table', type=str, default=None,
                    help='可选 tsv(uid\tdz_m)：对 --lasa-* 槽位数据的 pose 目标 w2c 在 cam-z 加逐物体'
                         '深度修正（MARCO silhouette 位姿深度盲的修复量，见 docs/marco_depth_repair_20260903.md）。')
    ap.add_argument('--lasa-data-root', type=str,
                    default='/root/csz/data_partcrafter/LASA_HYPERSIM_LOWRES_OAV2')
    ap.add_argument('--lasa-voxel-source', type=str, default='sam3d_oa_frontfix_o3d',
                    choices=['legacy', 'sam3d_posY', 'sam3d_negY', 'sam3d_oa',
                             'sam3d_oa_frontfix', 'sam3d_oa_frontfix_o3d'])
    ap.add_argument('--lasa-include-list', type=str, default=None)
    ap.add_argument('--lasa-val-list', type=str, default=None)
    # [2026-08-12] 逐帧白名单：{"scene/obj": [帧索引...]}。two-frame-pair 每个 __getitem__
    # 重新随机抽对，物体级名单挡不住坏帧；给出后训练只在通过帧里配对，物体名单也收缩到白名单。
    # [2026-08-27] HyperSim 逐帧白名单（mix 模式）。HyperSim 88 视角是场景轨迹，随机帧 mask 中位 0.04%、91% <1%，
    # 无过滤会毁掉预训练 pose（见 docs/oneframe_official_datacheck_20260824.md §6.2）。
    # 名单：outputs/hypersim_frame_quality_filter_20260827/hypersim_frame_allowlist_*_with_val_passthrough.json
    ap.add_argument('--hypersim-frame-allowlist', type=str, default=None,
                    help='HyperSim 训练/val 集逐帧可见度+质量白名单 JSON（同 --lasa-frame-allowlist 语义，val 需 passthrough 版）。')
    ap.add_argument('--lasa-frame-allowlist', type=str, default=None,
                    help='LASA 训练集逐帧质量白名单 JSON（scripts/hypersim_so/'
                         'build_lasa_frame_quality_lists_20260812.py 生成）。')
    ap.add_argument('--frame-allowlist-missing', choices=['error', 'allow'], default='error',
                    help='白名单里没有的物体：error=报错（默认，禁止静默用坏帧）；allow=退回旧全帧采样。')
    # [2026-08-24] 非 mix 单源模式的逐帧白名单（同 --lasa-frame-allowlist 语义，作用于
    # --data-root 那个唯一训练源；train/val 集都收缩，val 用带 passthrough 的 JSON）。
    ap.add_argument('--frame-allowlist', type=str, default=None,
                    help='单源(非 --mix-train)模式的逐帧质量白名单 JSON。')
    # NymeriaPlus 训练源（可选第三路 mix）；给出 --nymeriaplus-data-root 即接入三路 mix
    ap.add_argument('--nymeriaplus-data-root', type=str, default=None)
    ap.add_argument('--nymeriaplus-voxel-source', type=str, default='sam3d_oa_frontfix_o3d',
                    choices=['legacy', 'sam3d_posY', 'sam3d_negY', 'sam3d_oa',
                             'sam3d_oa_frontfix', 'sam3d_oa_frontfix_o3d'])
    ap.add_argument('--nymeriaplus-include-list', type=str, default=None)
    ap.add_argument('--nymeriaplus-val-list', type=str, default=None)
    ap.add_argument('--nymeriaplus-frame-allowlist', type=str, default=None,
                    help='可选第三训练源的逐帧质量白名单 JSON；仅作用于训练集。'
                         '验证集保持原 held-out 帧，以便不同训练清洗方案可直接比较。')
    # Realsee3D 训练源（可选第四路 mix）；给出 --realsee3d-data-root 即接入
    # 目录契约与 HyperSim/LASA 完全相同（mesh.glb / images / masks / depth /
    # info.json / frame_selection_metadata.json），走同一个 _build_exact_hypersim_dataset。
    ap.add_argument('--realsee3d-data-root', type=str, default=None)
    ap.add_argument('--realsee3d-voxel-source', type=str, default='sam3d_oa_frontfix_o3d',
                    choices=['legacy', 'sam3d_posY', 'sam3d_negY', 'sam3d_oa',
                             'sam3d_oa_frontfix', 'sam3d_oa_frontfix_o3d'])
    ap.add_argument('--realsee3d-include-list', type=str, default=None)
    ap.add_argument('--realsee3d-val-list', type=str, default=None)
    ap.add_argument('--realsee3d-frame-allowlist', type=str, default=None,
                    help='Realsee3D 逐帧质量白名单 JSON；仅作用于训练集，验证集保持原 held-out 帧。')
    # [2026-09-30] MARCO 训练源（可选第五路 mix，排在 Realsee3D 之后）；给出 --marco-data-root 即接入。
    # 目录契约同 LASA（MARCO_RECONVIAGEN_10000 旧库），走同一个 _build_exact_hypersim_dataset。
    # 以前 MARCO 借 --lasa-* 槽位接入；这里给独立槽位，mix 权重/TB 名字不再与 LASA 混淆。
    ap.add_argument('--marco-data-root', type=str, default=None)
    ap.add_argument('--marco-voxel-source', type=str, default='sam3d_oa_frontfix_o3d',
                    choices=['legacy', 'sam3d_posY', 'sam3d_negY', 'sam3d_oa',
                             'sam3d_oa_frontfix', 'sam3d_oa_frontfix_o3d'])
    ap.add_argument('--marco-include-list', type=str, default=None)
    ap.add_argument('--marco-val-list', type=str, default=None)
    ap.add_argument('--marco-frame-allowlist', type=str, default=None,
                    help='MARCO 逐帧白名单 JSON；训练集与验证集都用（MARCO 未通过帧有 mask 泄漏，不能当 held-out 帧）。')
    add_hyperscene_arguments(ap)
    ap.add_argument('--pointmap-source', type=str, default='gt',
                    choices=['gt', 'moge_aligned', 'moge_scene_aligned',
                             'mps_projected', 'mps_fused_1cm', 'vggt_scene_aligned',
                             'vggt_pose_sim3_raw'],
                    help='gt or cached pointmap depth source; moge_aligned is legacy object-only A/B.')
    ap.add_argument('--moge-cache-name', type=str, default='moge_aligned',
                    help='Object-local cache for moge_aligned; root-level shared cache for '
                         'moge_scene_aligned (default automatically becomes _moge_scene_aligned).')
    ap.add_argument('--depth-cache-root', type=str, default=None,
                    help='Repo-local root for explicit mps/vggt depth caches.')
    ap.add_argument('--smoke-dataloader', action='store_true',
                    help='只构建并迭代 dataloader，打印 batch shape 后退出，不加载模型。')
    ap.add_argument('--smoke-batches', type=int, default=2)
    ap.add_argument('--strict-data-errors', action='store_true',
                    help='遇到缺失/损坏样本立即失败；正式消融必须开启，禁止静默换物体。')
    ap.add_argument('--seed', type=int, default=42,
                    help='Python/NumPy/PyTorch/DataLoader worker 统一随机种子。')
    ap.add_argument('--save-dir', type=str, default='checkpoints/mv_sam3d_oxyz_lora')
    ap.add_argument('--load-views', type=int, default=6,
                    help='dataloader 每个物体加载多少个视角（spread 采样）')
    ap.add_argument('--min-views', type=int, default=1,
                    help='forward 时随机用的最少视角数（view-0 永远保留）')
    ap.add_argument('--max-views', type=int, default=6,
                    help='forward 时随机用的最多视角数')
    ap.add_argument('--rand-mask', action='store_true', help='随机遮挡增广')
    # Released SAM 3D centered random bbox crop; train only, validation stays fixed.
    ap.add_argument('--rand-crop', action='store_true',
                    help='使用官方中心随机 bbox crop（仅训练集）')
    ap.add_argument('--rand-crop-box-factor', type=float, default=1.0,
                    help='官方 random_box_size_factor；实际 bbox factor = 1 + U(0,1) * 此值')
    ap.add_argument('--num-workers', type=int, default=8)
    # overfit 单物体模式：给出 --scene/--obj 即切换
    ap.add_argument('--scene', type=str, default=None,
                    help='给出则进 overfit 单物体模式（配合 --obj）')
    ap.add_argument('--obj', type=str, default=None)
    ap.add_argument('--virtual-len', type=int, default=200,
                    help='overfit 模式下每个虚拟 epoch 多少 step')
    ap.add_argument('--view-aug', action='store_true',
                    help='overfit 模式下也开随机 1-6 视角增广（默认关：用固定视角做干净的 overfit '
                         '基线复现）。全量模式恒开，不受此 flag 影响。')
    ap.add_argument('--view-indices', type=str, default=None,
                    help='仅单物体 overfit：逗号分隔的固定帧索引；数量必须等于 --load-views。')
    # [2026-06-29] 2 帧（视差感知）训练：固定 2 帧，view0=对内 apparent 最大，view1=夹角≥pair-min-deg。
    # 训练随机合法对、val 确定性固定对。需 --load-views 2；开启后强制不设 _train_view_sample。
    # 可见度过滤在物体级（build_2frame_subset.py + --include-list），此处不做逐帧过滤。
    ap.add_argument('--two-frame-pair', action='store_true', default=False,
                    help='视差配对训练（dataset._select_views_n）。--load-views 2=原 2 帧固定对；'
                         '>2=N 帧视差贪心选帧，可再配 --min/max-views 做 forward 变帧数子采。')
    ap.add_argument('--pair-min-deg', type=float, default=15.0,
                    help='2 帧对最小视差角（绕物体相机射线夹角），默认 15°。')
    # LoRA 超参（已验证：r=alpha=128 即 scaling=1，不要 scaling=2）
    ap.add_argument('--translation-norm', choices=['scene', 'object'], default='scene',
                    help="translation target 的归一化基准。'scene'(默认,兼容既有 ckpt)=除以 ssi_scale(场景尺度)；"
                         "'object'=再除以 mean(gt_scale)=物体尺寸 → target 变成'厚度补偿占物体尺寸的比例'，跨域一致。"
                         '动机：scene 下分子∝物体尺寸、分母∝场景尺寸，两者不相干 → 模型学成常数 → 跨域过冲 7× ⇒ '
                         '世界系 0.44m 系统性偏移。详见 docs/pose_translation_target_design_flaw_20260830.md。'
                         '⚠️ 改变 pose target 定义 → 与所有既有 ckpt 不兼容，必须从 base 重训；'
                         '推理端须传同名开关。')
    ap.add_argument('--scale-norm', choices=['scene', 'visible'], default='scene',
                    help="scale target 的归一化基准，与 --translation-norm 对称。"
                         "'scene'(默认,兼容既有 ckpt)=物体尺寸/ssi_scale(场景尺度)；"
                         "'visible'=再除以可见前景点云外接 → target 变成'物体比看得见的部分大多少'。"
                         '动机：scene 下分母是场景统计，finetune 学到训练域统计、换域即错 —— 实测未见域上 '
                         'posed 外接/GT：F→marco171 1.35×、I s12000 1.92×、MARCO单源→ADT 2.30×，base 仅 1.13×；'
                         '新 target 跨域一致(HyperSim 1.02/LASA 0.95/MARCO 0.96/ADT 1.09/marco171 1.14)。'
                         '⚠️ 改变 pose target 定义 → 与既有 ckpt 不兼容，必须从 base 重训；推理端须传同名开关。')
    ap.add_argument('--rotation-loss-weight', type=float, default=1.0,
                    help='flow-matching loss 里 6drotation_normalized latent 的权重（其余保持原值）。'
                         '默认 1.0 = 与既有 run 逐位一致；设 0 = 完全撤掉旋转监督。\n'
                         '动机（2026-09-20 实测，pred_vs_fitted_rotation_20260920.py，242 上 fscore≥0.8 共 230 例）：'
                         '把预测朝向与 ICP 拟合出的「对生成网格正确的朝向」直接比（同一目标空间，无坐标系复合），'
                         '「摆对」(<30°) 的比例是 base(未训练) **30.9%%**、而 **GT 标签自己只有 10.0%%** —— '
                         '预训练模型从图像读朝向，本来就比标签准 3 倍。开着旋转监督的 run 被拖到标签水平：'
                         'F 13.0%%、I 12.2%%（−18pp）；关掉的都保住了：A 30.4%%、C 28.7%%、ROTOFF 25.7%%。'
                         '且在「标签本来就对」的 22 例子集上模型误差**没有**显著更小（p=0.17~0.77）'
                         '→ 模型摆对与否与标签是否正确无关，它没在跟标签走。\n'
                         '⚠️ ROTOFF 的 −5.2pp 说明撤监督不给替代信号会漂，权重设 0 未必最优，值得扫。\n'
                         '与 --pose-rotation-supervision 的区别：后者在 pose-task-loss 里，而 configure_pose_task '
                         '硬性要求 --pose-regression（单步载体，242 上光读数就吃掉 26.8%%）；这个开关不依赖它，'
                         '可以直接加在 Run F 那种正常多步配方上。')
    ap.add_argument('--translation-loss-weight', type=float, default=1.0,
                    help='flow-matching loss 里 translation latent 的权重（其余 latent 保持 1.0）。默认 1.0=与既有 run 完全一致。'
                         '动机（2026-09-05 收缩测量，outputs/pose_oracle_20260905/shrink_*.json）：--translation-norm object 把 '
                         'target 每轴 std 从 ~1.0 压到 [0.145,0.151,0.208]，速度场里逐物体信号只占 ~2%% 方差、loss 各 latent 等权相加 '
                         '→ translation 分支梯度饥饿，网络学到均值就停：pred≈0.34·gt+0.07（242 同域，corr 0.55；ADT corr 0.18），'
                         '薄物体被推远、厚物体被拉近，ADT/LASA 系统性偏近。纯优化旋钮：不改 target 定义、不进任何常数、推理端无需配对。'
                         '判据：s2000 起用 translation_shrinkage_probe 看 held-out 斜率是否从 0.34 向 1 走（训练集涨而 held-out 不涨=过拟合）。')
    ap.add_argument('--pose-anchor-l2', type=float, default=0.0,
                    help='LoRA 对 base 权重的 L2 锚定强度 λ（仅 LoRA 模式）。'
                         '惩罚 Σ‖B@A‖²/‖W_base‖²，作用范围由 --anchor-scope 决定。'
                         '动机(E3-v2 更新)：r128+tnorm 实测 2k→12k r90 中位增量=0 而更新幅度×3.06'
                         '（方向 2k 内就定了，之后只在放大幅度），in-domain 零收益、跨域过冲退化'
                         '（ADT zero-IoU 0%%→11.6%%）→ 压幅度、逼模型找新方向。0=关闭。')
    ap.add_argument('--anchor-scope', choices=['pose', 'all'], default='pose',
                    help='锚定作用范围。pose=只锚 pose 模态 LoRA 层（E3 v1，已证伪：幅度过冲'
                         'shape 分支 ×3.8 比 pose ×2.6 更凶，只锚 pose 锚错了地方）；'
                         'all=锚定全部 LoRA 层（E3-v2）。')
    ap.add_argument('--lora-r', type=int, default=128)
    ap.add_argument('--lora-alpha', type=int, default=128)
    ap.add_argument('--lora-dropout', type=float, default=0.05)
    ap.add_argument('--train-latent-heads', action='store_true', default=False,
                    help='全量解冻 latent_mapping 的 input_layer/out_layer (shape+pose 头)。'
                         '默认 False=冻结不训(2026-06-20 用户决定);True 恢复旧行为。')
    ap.add_argument('--pose-head-only', '--freeze-shape', dest='pose_head_only',
                    action='store_true', default=False,
                    help='需配合 --full-finetune：冻结 shape latent_mapping，只训练四个 pose latent head；'
                         '共享的 ss_generator 主干仍做全量微调。')
    ap.add_argument('--freeze-latent-mappings', action='store_true', default=False,
                    help='需配合 --full-finetune：冻结全部 shape/pose latent_mapping，只对 DiT '
                         'ss_generator 主干做全量微调。用于与默认冻结 latent mappings 的 LoRA '
                         '配置做严格对照。')
    ap.add_argument('--grad-checkpoint', action='store_true', default=False,
                    help='开启 backbone 各 block 的 gradient checkpointing,省激活显存(高 rank 如 r1024 防 OOM),数值等价但慢 ~20-30%%。')
    # [2026-08-24] PointPatchEmbed 输入分辨率。历史硬编码 296(37²=1369 token,对齐 DINO 37²)；
    # 官方 yaml 是 256(32²=1024 token)。单视角官方一致性实验用 256(与官方推理评估完全一致)。
    ap.add_argument('--pointmap-input-size', type=int, default=296,
                    help='ss_condition_embedder.module_list[2].input_size（默认 296=主线惯例；官方=256）。')
    # [2026-08-25] pose 目标 canonical 帧约定（见 training_pipeline_pointmap.get_input 注释）。
    # nocs05=历史默认（voxel 网格 [0,1]^3 角点原点）；official=官方 pose head 的居中 y-up local 帧，
    # 与预训练权重一致、可被官方 pose_decoder 直接解码。
    ap.add_argument('--pose-convention', choices=['nocs05', 'official'], default='nocs05',
                    help='pose 目标 canonical 帧约定：nocs05（默认，历史）| official（对齐官方 pose head）。')
    # [2026-09-08] pose branch 单步回归头（pose_regression.py / docs/pose_regression_head_20260908.md）：
    # pose 模态不加噪、输入置零、直接回归 GT latent；shape 照旧 flow matching。网络结构/参数不变，
    # 推理端须传同名开关。--pose-regression / --pose-regression-modalities / --pose-regression-read 由 helper 注册。
    from pose_regression import add_pose_regression_args
    add_pose_regression_args(ap)
    from pose_task_loss import add_pose_task_args
    add_pose_task_args(ap)
    ap.add_argument('--pose-regression-loss-mult', type=float, default=1.0,
                    help='回归模态 loss 的额外倍率（乘在 yaml loss_weights 之上，仅训练侧）。速度目标方差≈var(x1)+1，'
                         '改回归后 pose loss 量级下降、相对 shape 的梯度份额变小，需要时用它补回。1.0=不动。')
    ap.add_argument('--pose-regression-freeze-heads', action='store_true', default=False,
                    help='回归模式默认解冻 6drot/translation/scale 三个 head 的 input_layer.bias/pos_emb/out_layer'
                         '（out_layer 从速度语义改为值语义需重学；input_layer.weight 输入恒零梯度恒零，保持冻结）。'
                         '加此开关则全部 head 保持冻结、只靠 trunk LoRA。')
    ap.add_argument('--pose-regression-freeze-output-heads', action='store_true',
                    help='Only freeze regression out_layer parameters; input bias and position embeddings keep their default training policy.')
    ap.add_argument('--pose-regression-freeze-shape', action=argparse.BooleanOptionalAction,
                    default=True,
                    help='回归训练默认严格冻结 shape、共享调制和条件编码模块，仅保留 pose 专属参数可训。'
                         '--no-pose-regression-freeze-shape 可恢复联合训练；仅 --pose-regression 时生效。')
    ap.add_argument('--pose-regression-train-shape', action='store_true', default=False,
                    help='[2026-09-29] 共享模块（adaLN、t/d embedder、条件编码）照旧严格冻结，但放开 shape '
                         '专属分支（blocks.*.shape、latent_mapping.shape 里原本可训的参数），并加一条与推理 ODE '
                         '同口径的 shape flow-matching 前向（训练采样器的 t、pose 为零 query、d=0、CFG 条件丢弃同预训练）。'
                         'pose 前向逐字不变；shape 受保护、pose 读它的 K/V 已 detach，两支梯度互不相通。'
                         '梯度裁剪改为 shape / 非 shape 两组各按 0.5，非 shape 一组与冻结 run 同规则。'
                         '需要 --pose-regression 且保持 --pose-regression-freeze-shape。')
    ap.add_argument('--shape-lr-mult', type=float, default=1.0,
                    help='[2026-09-29] --pose-regression-train-shape 时 shape 分支单独一个 param group，'
                         'LR = --lr × 该乘数。1.0 = 与 rest 组同 LR（首个 train-shape run 的设置）。')
    ap.add_argument('--voxel-yaw-align-json', type=str, default=None,
                    help='[2026-10-10] 两阶段解冻 shape 的 stage-1：scripts/hypersim_so/shape_yaw_align_20261010.py 的输出，'
                         '{objects: {abs obj_dir: {axis2: {k}}}}。GT 体素绕竖直轴转 k·90° 对齐 base 生成朝向，'
                         'w2c_0_nocs 同步右乘使位姿目标逐点不变；不在表里的物体不动。默认关闭=逐位不变。')
    ap.add_argument('--shape-loss-exclude-roots', nargs='*', default=[],
                    help='[2026-09-29] 这些数据根目录下的物体不参与 shape pass（前向照跑、loss 置零），'
                         '位姿监督不受影响。用于排除伪标签 shape（如 Realsee3D 的 MV-SAM3D 重建）。')
    # 优化
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--pose-lr-mult', type=float, default=1.0,
                    help='[R1 2026-09-08] pose 分支（参数名含 6drotation_normalized 的 LoRA 层与解冻 norm/gamma）单独一个 '
                         'optimizer param group，LR = --lr × 该乘数；其余参数 LR 不变。1.0=与既有 run 完全一致。'
                         '动机：pose 分支 LoRA 幅度随 step 线性涨（s12000 ×3）→ 跨域小件平移爆点（零 IoU 13.9%%），'
                         '推理端 pose×0.85 能修，训练侧对症的是降该分支的步长而非 rank/锚定（E3/J 已证伪）。')
    ap.add_argument('--max-steps', type=int, default=200000)
    ap.add_argument('--warmup-steps', type=int, default=500)
    ap.add_argument('--schedule-total-steps', type=int, default=None,
                    help='cosine schedule 的绝对总步数；默认等于 --max-steps。权重续训时可保持原始时间轴。')
    ap.add_argument('--schedule-step-offset', type=int, default=0,
                    help='cosine schedule 的绝对 step 偏移；仅影响 LR，不改变本次 Trainer/global_step。')
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--accumulate-grad-batches', type=int, default=1)
    ap.add_argument('--devices', type=int, default=1)
    # [2026-06-18] DDP 后端：原硬编码 gloo(CPU通信,极慢,4卡比单卡慢2.7倍)。
    # nccl 是 GPU 直连,多卡应快得多。默认 nccl,可回退 gloo。
    ap.add_argument('--ddp-backend', type=str, default='nccl', choices=['nccl', 'gloo'],
                    help='DDP 通信后端: nccl(GPU直连,快) / gloo(CPU,慢,旧默认)')
    ap.add_argument('--full-finetune', action='store_true',
                    help='SFT 全量微调 ss_generator(不加 LoRA)；测最小改动设计在全容量下是否 work')
    ap.add_argument('--save-every', type=int, default=2000)
    ap.add_argument('--pose-ema-decay', type=float, default=0.,
                    help='[2026-10-10] >0 时维护可训练参数的 EMA 影子（不改训练），每 --save-every 步写 '
                         '<save_dir>/ema/ 下的差分 ckpt。0=关闭。')
    ap.add_argument('--save-trainable-only', action='store_true', default=False,
                    help='[2026-10-11] weights-only ckpt 只存 requires_grad 参数 + fork 新增嵌入（7.6GB→~0.7GB），'
                         '差分格式与 lora_delta_variants 产物相同；full_state 不受影响。')
    ap.add_argument('--full-state-every', type=int, default=0,
                    help='>0 时每 N step 覆盖保存一个含 optimizer/scheduler 的可续训 checkpoint；'
                         'weights-only sweep checkpoints 仍由 --save-every 单独保存。')
    ap.add_argument('--resume', type=str, default=None,
                    help='从 ckpt 恢复（save_weights_only ckpt，只载权重）')
    ap.add_argument('--resume-full-state', type=str, default=None,
                    help='从完整 Lightning checkpoint 严格恢复模型、optimizer、scheduler 和 global step。'
                         '不能与 --resume 同时使用。')
    # validation + tensorboard + 推理可视化（仅全量模式默认开）
    ap.add_argument('--no-val', action='store_true', help='关闭 validation / 推理可视化')
    ap.add_argument('--val-every', type=int, default=2000,
                    help='每 N 个 train step 跑一次 validation（val loss + 推理可视化）')
    ap.add_argument('--val-objs', type=int, default=8,
                    help='held-out val 物体数（算 per-modality val loss）')
    ap.add_argument('--viz-objs', type=int, default=3,
                    help='跑 occupancy 推理 + TB 可视化的固定物体数')
    ap.add_argument('--inwild-adt-manifest', type=str, default=None,
                    help='ADT fixed-only LASA-like JSON manifest；作为独立 in-the-wild val loss。')
    ap.add_argument('--inwild-metascenes-manifest', type=str, default=None,
                    help='MetaScenes LASA-like JSON manifest；作为独立 in-the-wild val loss。')
    ap.add_argument('--inwild-target-cache', type=str, default=None,
                    help='外部 val GT voxel cache；默认 <save-dir>/inwild_target_cache。')
    ap.add_argument('--early-stop-val-window', type=int, default=20000,
                    help='validation loss 早停窗口（train step）；0=关闭。默认 20000 step。')
    ap.add_argument('--early-stop-min-delta', type=float, default=1e-4,
                    help='validation loss 在早停判断中需要达到的最小改善量，默认 1e-4。')
    # [2026-06-10] t 采样 + 多视角融合开关（shape 收敛诊断）
    ap.add_argument('--uniform-t', action='store_true',
                    help='flow-matching t 采样用均匀 U[0,1]（对齐 ReconViaGen/TRELLIS），'
                         '替代官方为 pose 调的 lognorm(mean=-1)。训 shape 关键。')
    ap.add_argument('--view-emb', type=str, default='per_view', choices=['per_view', 'ref_src'],
                    help='concat 模式下的视角嵌入: per_view(每视角独立序号emb,默认) / '
                         'ref_src(2个:ref=view0/src=其余共享, 角色语义更稳, 贴近官方)')
    ap.add_argument('--mv-fuse', type=str, default='avg', choices=['avg', 'concat'],
                    help='多视角融合：avg=per-view cross-attn 等权平均（旧基线）；'
                         'concat=token-concat 单 context + per-view emb（P2）。'
                         '默认 avg 以与历史基线做单变量对照。')
    # [2026-06-15] pointmap 归一化配方：qbox_legacy(quantile-box, scale=bbox最大轴长, 无效→NaN)
    # 取代 ssi_shared(ObjectCentricSSI)。SSI 在薄/小物体上 scale 塌缩→translation 爆炸(clamp=100)。
    ap.add_argument('--norm-recipe', type=str, default='qbox_legacy',
                    choices=['qbox_legacy', 'ssi_shared', 'ssi_first'],
                    help='pointmap/pose 归一化：qbox_legacy=2/98 分位 box(默认, 抗 translation 爆炸)；'
                         'ssi_shared=官方 ObjectCentricSSI(全视角 pool)；'
                         'ssi_first=ObjectCentricSSI 但只用第一帧 view-0 算 shift/scale(位姿目标固定)。')
    # [2026-06-28] avg 融合给 view-0(参考帧)加权: w0∈(0,1), 其余视角平分 (1-w0)。0=等权(旧行为)。
    ap.add_argument('--view-weight-0', type=float, default=0.0,
                    help='avg 融合时 view-0 的权重(0.5~0.8); 0.0=等权 1/N(默认/旧行为)。仅 mv-fuse=avg 生效。')
    # [2026-06-10] 单类别实验：判别"网络问题 vs 泛化问题"
    ap.add_argument('--category', type=str, default=None,
                    help='只训练 obj 名字含该关键词的单类别（如 chair）。判别网络能否 overfit 单类别。')
    # [2026-06-16] 偏移物体排除：canonical.glb 严重偏离原点(相对偏移>0.3)的 157 个物体，
    # voxel 稀疏坏掉(legacy/sam3d 两套都坏，是数据本身问题)。每行 "scene/obj"。
    ap.add_argument('--exclude-list', type=str, default=None,
                    help='排除名单文件，每行 "scene/obj"。从训练集(及 val/viz)中剔除这些物体。')
    # [2026-06-17] 白名单：只训练名单内物体（如筛选后的干净 chair）。每行 "scene/obj"。
    ap.add_argument('--include-list', type=str, default=None,
                    help='白名单文件，每行 "scene/obj"。只保留名单内物体进训练集。')
    # [2026-06-17] 指定 held-out val 名单（替代跨步取）。每行 "scene/obj"，从训练集移除做泛化评估。
    ap.add_argument('--val-list', type=str, default=None,
                    help='held-out val 名单文件，每行 "scene/obj"。指定则用它做 val 集(从训练集移除)。')
    ap.add_argument('--viz-in-train', action='store_true',
                    help='viz/val 物体保留在训练集（测拟合/overfit 的解码 IoU，而非 held-out 泛化）。')
    args = ap.parse_args()
    if getattr(args, 'voxel_yaw_align_json', None):
        import json as _json
        _yaw_doc = _json.load(open(args.voxel_yaw_align_json))
        _yaw = {k: int(v['axis2']['k']) % 4 for k, v in _yaw_doc['objects'].items() if 'axis2' in v}
        HypersimMVSingleObjectDataset._voxel_yaw_align = _yaw
        print(f'[voxel-yaw-align] {args.voxel_yaw_align_json}: {len(_yaw)} 个物体，k!=0 的 {sum(1 for v in _yaw.values() if v)} 个；'
              f'DataLoader 以 fork 启动，类属性随子进程继承')

    if not 0.0 <= args.pose_regression_min_t < 1.0:
        raise ValueError('--pose-regression-min-t must satisfy 0 <= t < 1')
    if args.pose_regression and args.pose_regression_freeze_heads and args.train_latent_heads:
        raise ValueError('--pose-regression-freeze-heads conflicts with --train-latent-heads')
    if args.pose_regression_freeze_output_heads and (
            not args.pose_regression or args.pose_regression_freeze_heads or args.freeze_latent_mappings
            or args.train_latent_heads or args.full_finetune):
        raise ValueError('--pose-regression-freeze-output-heads requires LoRA regression with the default input-query policy')

    if args.resume and args.resume_full_state:
        raise ValueError('--resume and --resume-full-state are mutually exclusive')
    if args.full_state_every < 0:
        raise ValueError('--full-state-every must be non-negative')
    if args.resume_full_state and not os.path.isfile(args.resume_full_state):
        raise FileNotFoundError(f'full-state checkpoint not found: {args.resume_full_state}')

    schedule_total_steps = args.schedule_total_steps or args.max_steps
    if args.schedule_step_offset < 0:
        raise ValueError('--schedule-step-offset must be non-negative')
    if schedule_total_steps <= args.schedule_step_offset:
        raise ValueError('--schedule-total-steps must be greater than --schedule-step-offset')

    pl.seed_everything(args.seed, workers=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"[LoRA] deterministic input seed = {args.seed}; strict_data_errors={args.strict_data_errors}")

    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None and torch.cuda.is_available():
        torch.cuda.set_device(int(local_rank))
        print(f"[LoRA] set CUDA device from LOCAL_RANK={local_rank}")

    overfit_mode = (args.scene is not None) and (args.obj is not None)
    torch.autograd.set_detect_anomaly(False)

    # ========================================================================
    # 1. 数据
    # ========================================================================
    # 是否开随机 1-6 视角增广：全量模式恒开；overfit 模式默认关（固定视角做干净基线复现），
    # 给 --view-aug 才开。固定视角时 norm_T 不变 → pose/shape target 固定 → 能干净 overfit。
    use_view_aug = (not overfit_mode) or args.view_aug

    if overfit_mode:
        if args.mix_train:
            raise ValueError("--mix-train cannot be combined with --scene/--obj overfit mode")
        # overfit 单物体模式：dataset 限定 1 个物体
        #   - 干净基线（默认）：randomize_views=False + consecutive 视角 → 视角/目标全固定，可缓存
        #   - --view-aug：randomize_views=True + spread → 每步随机视角，验证增广路径（target 会动）
        ds = HypersimMVSingleObjectOverfitDataset(
            data_files=args.data_root,
            target_scene=args.scene, target_obj=args.obj,
            num_views=args.load_views,
            view_sampling='spread' if use_view_aug else 'consecutive',
            rand_mask=args.rand_mask, virtual_len=args.virtual_len,
            randomize_views=use_view_aug, cache_in_memory=not use_view_aug,
            voxel_source=args.voxel_source,
            pointmap_source=args.pointmap_source,
            moge_cache_name=args.moge_cache_name,
            depth_cache_root=args.depth_cache_root,
        )
        if args.view_indices:
            fixed_views = [int(value.strip()) for value in args.view_indices.split(',') if value.strip()]
            if len(fixed_views) != args.load_views:
                raise ValueError(
                    f"--view-indices has {len(fixed_views)} views, expected --load-views={args.load_views}")
            ds._explicit_view_indices = fixed_views
            print(f"[LoRA] overfit fixed view indices: {fixed_views}")
        if args.two_frame_pair:
            assert args.load_views >= 2, f"--two-frame-pair 需 --load-views >= 2（当前 {args.load_views}）"
            ds._view_pair_mode = True
            ds._pair_random = bool(use_view_aug)
            ds._pair_min_deg = args.pair_min_deg
            print(f"[LoRA] overfit {args.load_views}-frame pair: random={bool(use_view_aug)}, min_deg={args.pair_min_deg}")
        loader = DataLoader(ds, batch_size=1, shuffle=False,
                            collate_fn=mv_custom_collate, num_workers=args.num_workers)
        print(f'[LoRA] OVERFIT mode: target = {ds.data[0]}, virtual_len = {len(ds)}, view_aug = {use_view_aug}')
    else:
        if args.mix_train:
            weights = _parse_mix_ratio(args.mix_ratio)
            _rc = dict(rand_crop=args.rand_crop,
                       rand_crop_box_factor=args.rand_crop_box_factor,
                       pointmap_source=args.pointmap_source, moge_cache_name=args.moge_cache_name,
                       depth_cache_root=args.depth_cache_root)
            hyp_ds = _build_exact_hypersim_dataset(
                args.hypersim_data_root, args.hypersim_voxel_source,
                args.hypersim_include_list, 'HyperSim train',
                num_views=args.load_views, view_sampling='spread', rand_mask=args.rand_mask, **_rc)
            lasa_ds = _build_exact_hypersim_dataset(
                args.lasa_data_root, args.lasa_voxel_source,
                args.lasa_include_list, 'LASA train',
                num_views=args.load_views, view_sampling='spread', rand_mask=args.rand_mask,
                w2c_dz_table=args.lasa_w2c_dz_table, **_rc)
            if args.hypersim_frame_allowlist:
                apply_frame_allowlist(hyp_ds, args.hypersim_frame_allowlist, label='HyperSim train',
                                      strict=args.frame_allowlist_missing == 'error')
            if args.lasa_frame_allowlist:
                apply_frame_allowlist(lasa_ds, args.lasa_frame_allowlist, label='LASA train',
                                      strict=args.frame_allowlist_missing == 'error')
            mix_datasets = [hyp_ds, lasa_ds]
            mix_names = ['hypersim', 'lasa']
            # 三路 mix：加入 NymeriaPlus（若提供 --nymeriaplus-data-root）
            if getattr(args, 'nymeriaplus_data_root', None):
                np_ds = _build_exact_hypersim_dataset(
                    args.nymeriaplus_data_root, args.nymeriaplus_voxel_source,
                    args.nymeriaplus_include_list, 'NymeriaPlus train',
                    num_views=args.load_views, view_sampling='spread', rand_mask=args.rand_mask, **_rc)
                if args.nymeriaplus_frame_allowlist:
                    apply_frame_allowlist(
                        np_ds, args.nymeriaplus_frame_allowlist,
                        label='NymeriaPlus train',
                        strict=args.frame_allowlist_missing == 'error')
                mix_datasets.append(np_ds)
                mix_names.append('nymeriaplus')
            # 四路 mix：加入 Realsee3D（若提供 --realsee3d-data-root）
            if getattr(args, 'realsee3d_data_root', None):
                rs_ds = _build_exact_hypersim_dataset(
                    args.realsee3d_data_root, args.realsee3d_voxel_source,
                    args.realsee3d_include_list, 'Realsee3D train',
                    num_views=args.load_views, view_sampling='spread', rand_mask=args.rand_mask, **_rc)
                if args.realsee3d_frame_allowlist:
                    apply_frame_allowlist(
                        rs_ds, args.realsee3d_frame_allowlist,
                        label='Realsee3D train',
                        strict=args.frame_allowlist_missing == 'error')
                mix_datasets.append(rs_ds)
                mix_names.append('realsee3d')
            # 五路 mix：加入 MARCO（若提供 --marco-data-root）
            if getattr(args, 'marco_data_root', None):
                marco_ds = _build_exact_hypersim_dataset(
                    args.marco_data_root, args.marco_voxel_source,
                    args.marco_include_list, 'MARCO train',
                    num_views=args.load_views, view_sampling='spread', rand_mask=args.rand_mask, **_rc)
                if args.marco_frame_allowlist:
                    apply_frame_allowlist(
                        marco_ds, args.marco_frame_allowlist,
                        label='MARCO train',
                        strict=args.frame_allowlist_missing == 'error')
                mix_datasets.append(marco_ds)
                mix_names.append('marco')
            hyperscene_ds = build_hyperscene_source(
                args, _build_exact_hypersim_dataset, 'train',
                num_views=args.load_views, view_sampling='spread', rand_mask=args.rand_mask, **_rc)
            if hyperscene_ds is not None:
                mix_datasets.append(hyperscene_ds)
                mix_names.append('hyperscene')
            for source_ds in mix_datasets:
                source_ds._strict_data_errors = bool(args.strict_data_errors)
            assert len(weights) == len(mix_datasets), \
                f"--mix-ratio 需 {len(mix_datasets)} 个权重（当前 {len(weights)}: {weights}）"
            ds = MixedMVSingleObjectDataset(mix_datasets, weights=weights, names=mix_names)
            if args.two_frame_pair:
                # [2026-07-06] 泛化到 N 帧：dataset._select_views_n。n==2 走 ≥min_deg 视差配对；
                # n>2 随机 spread 选帧（**无视差门槛**，view0=组内 apparent 最大）。
                assert args.load_views >= 2, f"--two-frame-pair 需 --load-views >= 2（当前 {args.load_views}）"
                _apply_two_frame_pair(ds, random_pair=True, min_deg=args.pair_min_deg)
                _sel = (f"≥{args.pair_min_deg}° 视差配对" if args.load_views == 2
                        else "随机 spread（无视差门槛）")
                print(f"[LoRA] MIX {args.load_views}-frame train: {_sel}, view0=组内 apparent 最大")
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                collate_fn=mv_custom_collate, num_workers=args.num_workers)
            _cnts = " ".join(f"{n}={len(d.data)}" for n, d in zip(mix_names, mix_datasets))
            print(f"[LoRA] MIX mode: {_cnts} weights={weights} virtual_len={len(ds)}")
        else:
            # 全量模式：每 step 随机一个 obj，视角 spread 采样
            ds = HypersimMVSingleObjectDataset(
                data_files=args.data_root, task='rgb', rand_mask=args.rand_mask,
                num_views=args.load_views, view_sampling='spread',
                voxel_source=args.voxel_source,
                pointmap_source=args.pointmap_source,
                moge_cache_name=args.moge_cache_name,
                depth_cache_root=args.depth_cache_root,
                rand_crop=args.rand_crop,
                rand_crop_box_factor=args.rand_crop_box_factor,
            )
            # 单类别过滤（判别网络能否 overfit 单类别）
            if args.category:
                _before = len(ds.data)
                ds.data = [(s, o) for (s, o) in ds.data if args.category.lower() in o.lower()]
                print(f"[LoRA] 单类别 '{args.category}': {_before} → {len(ds.data)} 个物体")
                assert len(ds.data) > 0, f"类别 '{args.category}' 无匹配物体"
            # 偏移物体排除（canonical.glb 严重偏离原点 → voxel 稀疏坏掉，数据本身问题）
            if args.exclude_list:
                assert os.path.exists(args.exclude_list), f"exclude-list 不存在: {args.exclude_list}"
                with open(args.exclude_list) as f:
                    _excl = set()
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        _s, _, _o = line.partition('/')   # "scene/obj"
                        _excl.add((_s, _o))
                _before = len(ds.data)
                ds.data = [(s, o) for (s, o) in ds.data if (s, o) not in _excl]
                _removed = _before - len(ds.data)
                print(f"[LoRA] 偏移物体排除({args.exclude_list}): {_before} → {len(ds.data)} 个物体 "
                      f"(名单 {len(_excl)} 项, 命中剔除 {_removed} 个)")
                assert len(ds.data) > 0, "排除后训练集为空"
            # 白名单：只保留名单内物体（如筛选后的干净 chair）
            if args.include_list:
                ds = _set_exact_pairs(ds, args.include_list, 'train include')
            # [2026-08-24] 单源模式逐帧白名单（同 mix 模式 --lasa-frame-allowlist 语义）
            if args.frame_allowlist:
                apply_frame_allowlist(ds, args.frame_allowlist, label='train',
                                      strict=args.frame_allowlist_missing == 'error')
            ds._strict_data_errors = bool(args.strict_data_errors)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                collate_fn=mv_custom_collate, num_workers=args.num_workers)
            print(f'[LoRA] FULL-DATA mode: train objects = {len(ds.data)}')
            # [2026-06-29] 2 帧视差配对（训练：随机合法对）。[2026-07-06] 泛化 N 帧（load-views>2）。
            if args.two_frame_pair:
                assert args.load_views >= 2, f"--two-frame-pair 需 --load-views >= 2（当前 {args.load_views}）"
                ds._view_pair_mode = True
                ds._pair_random = True
                ds._pair_min_deg = args.pair_min_deg
                print(f"[LoRA] {args.load_views}-frame parallax 训练: 随机合法集合, view0=组内 apparent 最大, "
                      f"min_deg={args.pair_min_deg} (无逐帧可见度门槛)")

    # ---- validation 集 + 推理可视化固定 batch（仅全量模式、未 --no-val）----
    # 之前用 test_mode 尾部 1%，结果只覆盖 3 个相邻 scene（且头部全是同款 sushi plate），
    # val/world-IoU 曲线同质、参考性差。改为：在完整排序物体列表上**均匀跨步**取 val 物体，
    # 覆盖 ai_001..ai_05x 各类物体；再把这些物体从训练集中移除以保持 held-out。
    val_loader = None
    viz_batches = []
    if (not overfit_mode) and (not args.no_val):
        if args.mix_train:
            hyp_val_ds = _build_exact_hypersim_dataset(
                args.hypersim_data_root, args.hypersim_voxel_source,
                args.hypersim_val_list, 'HyperSim val',
                num_views=args.load_views, view_sampling='consecutive', rand_mask=False,
                pointmap_source=args.pointmap_source, moge_cache_name=args.moge_cache_name,
                depth_cache_root=args.depth_cache_root)
            lasa_val_ds = _build_exact_hypersim_dataset(
                args.lasa_data_root, args.lasa_voxel_source,
                args.lasa_val_list, 'LASA val',
                num_views=args.load_views, view_sampling='consecutive', rand_mask=False,
                pointmap_source=args.pointmap_source, moge_cache_name=args.moge_cache_name,
                depth_cache_root=args.depth_cache_root)
            if args.hypersim_frame_allowlist:
                apply_frame_allowlist(
                    hyp_val_ds, args.hypersim_frame_allowlist, label='HyperSim val',
                    strict=args.frame_allowlist_missing == 'error')
            if args.lasa_frame_allowlist:
                apply_frame_allowlist(
                    lasa_val_ds, args.lasa_frame_allowlist, label='LASA val',
                    strict=args.frame_allowlist_missing == 'error')
            val_datasets = [hyp_val_ds, lasa_val_ds]
            val_names = ['hypersim', 'lasa']
            if getattr(args, 'nymeriaplus_data_root', None) and getattr(args, 'nymeriaplus_val_list', None):
                np_val_ds = _build_exact_hypersim_dataset(
                    args.nymeriaplus_data_root, args.nymeriaplus_voxel_source,
                    args.nymeriaplus_val_list, 'NymeriaPlus val',
                    num_views=args.load_views, view_sampling='consecutive', rand_mask=False,
                    pointmap_source=args.pointmap_source, moge_cache_name=args.moge_cache_name,
                    depth_cache_root=args.depth_cache_root)
                val_datasets.append(np_val_ds)
                val_names.append('nymeriaplus')
            if getattr(args, 'realsee3d_data_root', None) and getattr(args, 'realsee3d_val_list', None):
                rs_val_ds = _build_exact_hypersim_dataset(
                    args.realsee3d_data_root, args.realsee3d_voxel_source,
                    args.realsee3d_val_list, 'Realsee3D val',
                    num_views=args.load_views, view_sampling='consecutive', rand_mask=False,
                    pointmap_source=args.pointmap_source, moge_cache_name=args.moge_cache_name,
                    depth_cache_root=args.depth_cache_root)
                val_datasets.append(rs_val_ds)
                val_names.append('realsee3d')
            if getattr(args, 'marco_data_root', None) and getattr(args, 'marco_val_list', None):
                marco_val_ds = _build_exact_hypersim_dataset(
                    args.marco_data_root, args.marco_voxel_source,
                    args.marco_val_list, 'MARCO val',
                    num_views=args.load_views, view_sampling='consecutive', rand_mask=False,
                    pointmap_source=args.pointmap_source, moge_cache_name=args.moge_cache_name,
                    depth_cache_root=args.depth_cache_root)
                if args.marco_frame_allowlist:
                    apply_frame_allowlist(
                        marco_val_ds, args.marco_frame_allowlist, label='MARCO val',
                        strict=args.frame_allowlist_missing == 'error')
                val_datasets.append(marco_val_ds)
                val_names.append('marco')
            hyperscene_val_ds = build_hyperscene_source(
                args, _build_exact_hypersim_dataset, 'val',
                num_views=args.load_views, view_sampling='consecutive', rand_mask=False)
            if hyperscene_val_ds is not None:
                val_datasets.append(hyperscene_val_ds)
                val_names.append('hyperscene')
            for source_ds in val_datasets:
                source_ds._strict_data_errors = bool(args.strict_data_errors)
            val_ds = NamedConcatMVSingleObjectDataset(
                val_datasets, names=val_names)
            if args.two_frame_pair:
                _apply_two_frame_pair(val_ds, random_pair=False, min_deg=args.pair_min_deg)
                print(f"[LoRA] MIX 2-frame pair val: deterministic pairs, min_deg={args.pair_min_deg}")
            val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                                    collate_fn=mv_custom_collate, num_workers=2)
            for i in range(min(args.viz_objs, len(val_ds))):
                viz_batches.append((val_ds.get_name(i), mv_custom_collate([val_ds[i]])))
            _val_counts = " ".join(f"{n}={len(d.data)}" for n, d in zip(val_names, val_datasets))
            print(f"[LoRA] MIX val: {_val_counts} total={len(val_ds)} viz={[n for n, _ in viz_batches]}")
        else:
            _need = max(args.val_objs, args.viz_objs)
            if args.val_list:
                # 指定 held-out val 名单（外部划分好的，泛化评估）
                assert os.path.exists(args.val_list), f"val-list 不存在: {args.val_list}"
                _val_pairs = _read_pair_list(args.val_list)
                print(f"[LoRA] 使用指定 val 名单({args.val_list}): {len(_val_pairs)} 个 held-out 物体")
            else:
                _all = sorted(set(ds.data))                       # ds=训练集(test_mode=False)，跨所有训练 scene
                # [2026-06-10] 排除薄平面退化物体（画/地毯等，GT voxel 厚度~0 的薄片，voxel-IoU 几乎
                # 必然≈0 → 污染 val_iou_shape/mean 的判读）。先跨步取候选(多样)，过滤掉薄物体，
                # 再从正常 3D 物体里跨步取 _need 个。
                _THIN = 0.20
                if len(_all) > _need:
                    _cand_n = min(len(_all), _need * 4)
                    _sc = len(_all) / _cand_n
                    _cands = [_all[int(i * _sc)] for i in range(_cand_n)]          # 跨步候选(scene 多样)
                    _cands_3d = [p for p in _cands if _voxel_thin_ratio(ds.root, p[0], p[1], args.voxel_source) >= _THIN]
                    _pool = _cands_3d if len(_cands_3d) >= _need else _cands
                    print(f"[LoRA] viz/val 候选 {len(_cands)} → 排除薄平面后 {len(_cands_3d)} 个正常 3D 物体（thin_ratio≥{_THIN}）")
                    _st = len(_pool) / _need
                    _val_pairs = [_pool[int(i * _st)] for i in range(_need)]       # 从正常 3D 物体跨步取
                else:
                    _val_pairs = list(_all)
            _val_set = set(_val_pairs)
            if (not args.full_finetune) and (not args.viz_in_train):
                ds.data = [p for p in ds.data if p not in _val_set]   # LoRA: held-out（从训练集移除）
            else:
                # viz 物体【保留在训练集中】→ 直接看训练物体的解码 voxel-IoU(测拟合/overfit 是否完全)
                print(f"[viz-in-train] viz {len(_val_pairs)} 个物体保留在训练集 → 测训练物体 voxel-IoU(拟合是否完全)")
            val_ds = HypersimMVSingleObjectDataset(
                data_files=args.data_root, task='rgb', rand_mask=False,
                num_views=args.load_views, view_sampling='consecutive', test_mode=False,
                voxel_source=args.voxel_source, pointmap_source=args.pointmap_source,
                moge_cache_name=args.moge_cache_name,
                depth_cache_root=args.depth_cache_root)
            val_ds.data = _val_pairs
            # [2026-08-24] 单源逐帧白名单也作用于 val（用带 val passthrough 的 JSON 时 val 物体直通）
            if args.frame_allowlist:
                apply_frame_allowlist(val_ds, args.frame_allowlist, label='val',
                                      strict=args.frame_allowlist_missing == 'error')
            val_ds._strict_data_errors = bool(args.strict_data_errors)
            # [2026-06-29] 2 帧视差配对（val/viz：确定性固定对，与最终推理同口径）。须在 viz_batches 构建前设。
            if args.two_frame_pair:
                val_ds._view_pair_mode = True
                val_ds._pair_random = False
                val_ds._pair_min_deg = args.pair_min_deg
                print(f"[LoRA] 2-frame pair val: 确定性固定对 (view0=全局 apparent 最大), min_deg={args.pair_min_deg}")
            val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                                    collate_fn=mv_custom_collate, num_workers=2)
            # 固定 viz batch：取前 viz_objs 个（已跨步分散在不同 scene），视角随机一次后定死，缓存到 CPU
            for i in range(min(args.viz_objs, len(val_ds.data))):
                name = f'{val_ds.data[i][0]}_{val_ds.data[i][1]}'
                viz_batches.append((name, mv_custom_collate([val_ds[i]])))
            _n_scenes = len(set(s for s, _ in _val_pairs))
            print(f'[LoRA] val 物体 = {len(_val_pairs)} (跨 {_n_scenes} 个 scene), '
                  f'viz 物体 = {len(viz_batches)} ({[n for n,_ in viz_batches]})')

    # Keep the original train-domain validation and add true in-the-wild sets as
    # separate dataloaders.  Separate metric names prevent an easy/internal set
    # from hiding regressions on ADT or MetaScenes in one pooled mean.
    val_loaders = []
    val_loader_names = []
    if val_loader is not None:
        val_loaders.append(val_loader)
        val_loader_names.append('train_domain')
    if not args.no_val:
        cache_root = Path(args.inwild_target_cache or
                          os.path.join(args.save_dir, 'inwild_target_cache'))
        rank_cache = cache_root / f"rank_{local_rank or '0'}"
        external_specs = (
            ('adt_fixed', args.inwild_adt_manifest, True),
            ('metascenes', args.inwild_metascenes_manifest, False),
        )
        for name, manifest, fixed_adt_only in external_specs:
            if not manifest:
                continue
            external_ds = ExternalMVValidationDataset(
                manifest, rank_cache / name, name, fixed_adt_only=fixed_adt_only)
            val_loaders.append(DataLoader(
                external_ds, batch_size=None, shuffle=False, num_workers=2))
            val_loader_names.append(name)
            print(f"[LoRA] in-the-wild val: {name}={len(external_ds)} "
                  f"manifest={manifest} fixed_adt_only={fixed_adt_only}")
    fit_val_loaders = None
    if len(val_loaders) == 1:
        fit_val_loaders = val_loaders[0]
    elif val_loaders:
        fit_val_loaders = val_loaders

    if args.smoke_dataloader:
        _run_dataloader_smoke(loader, fit_val_loaders, args.smoke_batches)
        print("[smoke] dataloader smoke complete; exiting before model load.")
        return

    # ========================================================================
    # 2. 加载 pipeline
    # ========================================================================
    config_file = "checkpoints/hf-download/checkpoints/pipeline.yaml"
    pipeline = load_model_part(config_file)
    pipeline._validation_dataset_names = val_loader_names
    print("[LoRA] pipeline loaded.")

    # ---- t 采样 + 多视角融合（在 LoRA wrap 前设，ss_generator 还是裸 FlowMatching 实例）----
    pipeline._mv_fuse = args.mv_fuse
    print(f"[LoRA] mv_fuse = {args.mv_fuse}")
    pipeline._view_emb_mode = args.view_emb
    print(f"[LoRA] view_emb = {args.view_emb}")
    pipeline._pointmap_norm_recipe = args.norm_recipe
    print(f"[LoRA] pointmap norm recipe = {args.norm_recipe}")
    pipeline._pose_convention = args.pose_convention
    print(f"[LoRA] pose convention = {args.pose_convention}"
          + ("（官方 local 帧：居中 voxel 网格帧，目标与预训练 pose head 一致）" if args.pose_convention == 'official' else ""))
    if args.uniform_t:
        from sam3d_objects.model.backbone.generator.flow_matching.model import uniform_t_sampler
        pipeline.models['ss_generator'].training_time_sampler_fn = uniform_t_sampler
        print("[LoRA] t 采样 = 均匀 U[0,1]（对齐 ReconViaGen/TRELLIS；替代 lognorm mean=-1）")
    else:
        print("[LoRA] t 采样 = lognorm(mean=-1)（官方 pose 配方）")
    if args.rotation_loss_weight != 1.0:
        # 与 translation 同一套机制（见下方注释）。**只乘 6drotation_normalized 这一个键**，
        # 绝不整个覆盖 loss_weights —— Run T 当初就是覆盖成"全 1 + 某项×w"，把其余 latent
        # 连带放大、还把原本权重为 0 的项打开，15 分钟后才从 tb 发现。
        _gen = pipeline.models['ss_generator']
        _keys = list(_gen.reverse_fn.backbone.latent_mapping.keys())
        assert '6drotation_normalized' in _keys, f"latent_mapping 里没有 6drotation_normalized: {_keys}"
        _base = _gen.loss_weights
        if isinstance(_base, dict):
            _new = dict(_base)
            _new['6drotation_normalized'] = float(_base['6drotation_normalized']) * args.rotation_loss_weight
        else:
            _new = {k: (float(_base) * args.rotation_loss_weight if k == '6drotation_normalized'
                        else float(_base)) for k in _keys}
        _gen.loss_weights = _new
        print(f'[LoRA] loss_weights: base={_base} -> {_new}'
              f'（只有 6drotation_normalized ×{args.rotation_loss_weight}）')
    if args.translation_loss_weight != 1.0:
        # per-latent 权重：FlowMatching.loss 用 optree.tree_broadcast_map(_safe_loss, loss_fn, loss_weights, prediction, target)，
        # dict 与 prediction 同键即可逐 latent 广播（已验证：{'translation':10} → 该项 ×10，其余 ×1）。
        # 必须在 get_peft_model 包裹之前设到 base generator 上（wrapper 的 .loss 透传到这里）。
        _gen = pipeline.models['ss_generator']
        _keys = list(_gen.reverse_fn.backbone.latent_mapping.keys())
        assert 'translation' in _keys, f"latent_mapping 里没有 translation: {_keys}"
        # ⚠️ 在**原有权重**上只乘 translation，不要整个覆盖：pipeline 自带的 loss_weights 不是标量 1.0
        #   （首版覆盖成"全 1 + translation×w"，等于把 rotation/scale 各放大 10 倍、还把原本权重为 0 的
        #   translation_scale 打开，Run T 首次启动 15 分钟后从 tb 发现，已停并重起）。
        _base = _gen.loss_weights
        if isinstance(_base, dict):
            _new = dict(_base); _new['translation'] = float(_base['translation']) * args.translation_loss_weight
        else:
            _new = {k: (float(_base) * args.translation_loss_weight if k == 'translation' else float(_base)) for k in _keys}
        _gen.loss_weights = _new
        print(f"[LoRA] loss_weights: base={_base} -> {_new}（只有 translation ×{args.translation_loss_weight}；tb 的 train_translation 同比放大，判读时除回）")

    # [2026-09-08] pose 单步回归开关：写到裸 ShortCut 实例与其 CFG 包装上（在 get_peft_model 之前；
    # PEFT 包装只转发读不转发写，wrap 后再 `gen.xxx = ...` 是空操作）。未开启时不做任何事。
    from pose_regression import apply_from_args as _apply_pose_regression
    _apply_pose_regression(pipeline.models['ss_generator'], args,
                           loss_weight_mult=args.pose_regression_loss_mult)
    from pose_task_loss import (configure_pose_confidence, configure_pose_generated_latent,
                                configure_pose_generated_points, configure_pose_quality,
                                configure_pose_relabel, configure_pose_task,
                                configure_pose_generated_bounds, configure_pose_rotation_teacher)
    configure_pose_task(pipeline, args)
    # [2026-09-18] A 实验：重标位姿标签。独立于 --pose-task-loss，必须在 pipeline 建好之后。
    configure_pose_relabel(pipeline, args)
    # [2026-10-15] 旋转老师（无歧义重标物体的显式旋转项，只进 pose context）。
    configure_pose_rotation_teacher(pipeline, args)
    # [2026-09-18] C 方案：几何项预测侧换成生成几何的点。
    configure_pose_generated_points(pipeline, args)
    # [2026-09-19] B 方案：pose 分支的 shape 条件换成缓存的生成 latent（修训练/推理分布错配）。
    configure_pose_generated_latent(pipeline, args)
    # [2026-10-02] 臂 A：各向异性尺度目标所需的生成形状逐轴外框（--pose-aniso-scale-weight > 0 时才加载）。
    configure_pose_generated_bounds(pipeline, args)
    # [2026-09-19] confidence head **不能**在这里注册：紧接着的第 3 步 `for p in
    # pipeline.parameters(): p.requires_grad = False` 会把刚建好的头一并冻掉，
    # 头就不会进 optimizer（实测 [R1] 打印 rest group 0 tensors，logvar 全程恒为 0）。
    # 已移到第 5 步所有冻结/解冻结束之后、可训练参数统计之前。
    if args.pose_regression and not args.uniform_t:
        print(f"[pose-regression] t 使用 lognorm(mean=-1)，仅 t>{args.pose_regression_min_t:g} 监督 pose；"
              "建议 --uniform-t 增加有效样本比例，监控 train_pose_active_fraction。")

    # ========================================================================
    # 3. 冻结所有参数
    # ========================================================================
    for p in pipeline.parameters():
        p.requires_grad = False

    # ========================================================================
    # 4. 对 ss_generator 注入 LoRA
    # ========================================================================
    ss_generator = pipeline.models['ss_generator']
    if args.full_finetune:
        # SFT：全量微调 ss_generator（不加 LoRA）。下方对 condition_embedder/latent_mapping/
        # LayerNorm 的解冻照常生效（对全量是冗余但无害）。
        for p in ss_generator.parameters():
            p.requires_grad = True
        print("[SFT] full fine-tune ss_generator (no LoRA, 全参可训)")
    else:
        target_modules = build_lora_target_modules(ss_generator)
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        pipeline.models['ss_generator'] = get_peft_model(ss_generator, lora_config)
        pipeline.models['ss_generator'].print_trainable_parameters()

    # ========================================================================
    # 5. 解冻需要全量训练的小模块（与 SFT / overfit 一致）
    # ========================================================================
    pipeline.models["ss_condition_embedder"].eval()
    pipeline.models["ss_condition_embedder"].module_list[2].input_size = args.pointmap_input_size
    print(f"[LoRA] PointPatchEmbed input_size = {args.pointmap_input_size}"
          + ("（官方口径）" if args.pointmap_input_size == 256 else ""))
    for p in pipeline.models["ss_condition_embedder"].module_list[2].parameters():
        p.requires_grad = True
    for p in pipeline.models["ss_condition_embedder"].projection_nets.parameters():
        p.requires_grad = True
    pipeline.models["ss_condition_embedder"].idx_emb.requires_grad = True
    # 视角嵌入(mv_view_emb / ref_src_emb)只在 concat 融合的前向里被使用(token-cat 单 context
    # 需要标识"第几个视角")；avg 融合是 per-view list 等权平均，前向根本不读视角嵌入 →
    # avg 下解冻它们=死参数(无梯度、停在 init)。所以只在 concat 下解冻并随 other_params 优化。
    if args.mv_fuse == 'concat':
        # [2026-08-18] 只解冻前向真正读的那个视角嵌入（get_input concat 分支按 _view_emb_mode
        # 二选一：ref_src 读 ref_src_emb，否则 mv_view_emb）。另一个保持冻结，避免
        # requires_grad=True 却无梯度的死参数（DDP find_unused_parameters 能兜底，但不干净）。
        # 对应 configure_optimizers 同日修复：按 _view_emb_mode 收对应嵌入进 optimizer。
        _active_emb = 'ref_src_emb' if args.view_emb == 'ref_src' else 'mv_view_emb'
        if hasattr(pipeline.models["ss_condition_embedder"], _active_emb):
            _emb_p = getattr(pipeline.models["ss_condition_embedder"], _active_emb)
            _emb_p.requires_grad = True
            print(f"[LoRA] mv_fuse = concat, view_emb = {args.view_emb}: "
                  f"解冻 {_active_emb} ({_emb_p.numel()} params)")
    else:
        print(f"[LoRA] mv_fuse = {args.mv_fuse}: 视角嵌入(mv_view_emb/ref_src_emb)前向未用 → 不解冻")

    _backbone = pipeline.models['ss_generator'].reverse_fn.backbone
    if args.pose_head_only and args.train_latent_heads:
        raise ValueError('--pose-head-only/--freeze-shape cannot be combined with --train-latent-heads')
    if args.freeze_latent_mappings and args.train_latent_heads:
        raise ValueError('--freeze-latent-mappings cannot be combined with --train-latent-heads')
    if args.freeze_latent_mappings and args.pose_head_only:
        raise ValueError('--freeze-latent-mappings cannot be combined with --pose-head-only/--freeze-shape')
    if args.pose_regression and args.freeze_latent_mappings and not args.pose_regression_freeze_heads:
        raise ValueError('--pose-regression 默认解冻 pose head，与 --freeze-latent-mappings 冲突；'
                         '要严格冻结全部 head 请同时加 --pose-regression-freeze-heads')
    # [2026-06-20] 用户决定：输入/输出头(latent_mapping 的 input_layer/out_layer，含 shape
    # 与 pose 4 件套)不再训练——既不 LoRA(build_lora_target_modules 已去 head)，也不全量解冻。
    # 默认冻结；--train-latent-heads 可恢复旧行为(shape + pose head 全量训练，曾用于修 pose 学不动)。
    if args.freeze_latent_mappings:
        if not args.full_finetune:
            raise ValueError('--freeze-latent-mappings requires --full-finetune')
        for _mapping in _backbone.latent_mapping.values():
            for p in _mapping.parameters():
                p.requires_grad = False
        print('[SFT] --freeze-latent-mappings: shape + pose latent_mapping 全部冻结；'
              '共享 ss_generator DiT 主干保持全量微调')
    elif args.pose_head_only:
        if not args.full_finetune:
            raise ValueError('--pose-head-only/--freeze-shape requires --full-finetune')
        for p in _backbone.latent_mapping['shape'].parameters():
            p.requires_grad = False
        for _modality in ['6drotation_normalized', 'scale', 'translation', 'translation_scale']:
            if _modality in _backbone.latent_mapping:
                for p in _backbone.latent_mapping[_modality].parameters():
                    p.requires_grad = True
        print('[SFT] --pose-head-only: shape latent_mapping 冻结，pose 4 件套 latent_mapping heads 解冻；'
              '共享 ss_generator 主干保持全量微调')
    elif args.full_finetune:
        for _mapping in _backbone.latent_mapping.values():
            for p in _mapping.parameters():
                p.requires_grad = True
        print('[SFT] full fine-tune: shape + pose latent_mapping heads 全部解冻')
    elif args.train_latent_heads:
        for p in _backbone.latent_mapping['shape'].parameters():
            p.requires_grad = True
        for _modality in ['6drotation_normalized', 'scale', 'translation', 'translation_scale']:
            if _modality in _backbone.latent_mapping:
                for p in _backbone.latent_mapping[_modality].parameters():
                    p.requires_grad = True
        print("[LoRA] --train-latent-heads: 全量解冻 shape + pose 4 件套 latent_mapping heads")
    elif args.pose_regression and not args.pose_regression_freeze_heads:
        # [2026-09-08] 回归模式（LoRA）：out_layer 从速度语义改为值语义需重学；输入恒零 → 只有 bias/pos_emb/out_layer
        # 参与前向，input_layer.weight 梯度恒为 0（解冻只会被 AdamW weight_decay 白白衰减、破坏 ckpt）保持冻结；
        # translation_scale 权重 0 不解冻；shape head 保持冻结。
        from pose_regression import head_train_modalities
        _n_head = 0
        for _modality in head_train_modalities(args.pose_regression_modalities):
            _head = _backbone.latent_mapping[_modality]
            _head.input_layer.bias.requires_grad = True
            if isinstance(_head.pos_emb, torch.nn.Parameter):
                _head.pos_emb.requires_grad = True
            for p in _head.out_layer.parameters():
                p.requires_grad = True
            _n_head += 1
        print(f"[pose-regression] 解冻 {_n_head} 个 pose head 的 input_layer.bias / pos_emb / out_layer"
              "（input_layer.weight、translation_scale、shape head 保持冻结）")
    else:
        print("[LoRA] latent_mapping heads (input_layer/out_layer, shape+pose) 保持冻结 (不训练)")
    if (args.pose_regression and args.pose_regression_objective == 'clean'
            and args.full_finetune and not args.freeze_latent_mappings):
        # full-FT 路径上面已把所有 head 解冻；回归模态的 input_layer.weight 输入恒零、梯度恒零，冻回去避免 wd 衰减
        from pose_regression import parse_modalities as _parse_reg_mods
        for _modality in _parse_reg_mods(args.pose_regression_modalities):
            _backbone.latent_mapping[_modality].input_layer.weight.requires_grad = False
        print("[pose-regression] full-finetune：回归模态的 input_layer.weight 冻结（输入恒零，梯度恒零）")

    # [2026-06-20] gradient checkpointing：高 rank(如 r1024,trainable 1.3B)激活+优化器态会 OOM；
    # 开 checkpoint 用计算换显存(数值等价,只慢 ~20-30%)。低 rank 不需要,默认关。
    if args.grad_checkpoint:
        _nck = 0
        for _blk in _backbone.blocks:
            _blk.use_checkpoint = True; _nck += 1
        if hasattr(_backbone, 'cond_blocks'):
            for _blk in _backbone.cond_blocks:
                _blk.use_checkpoint = True; _nck += 1
        print(f"[LoRA] grad-checkpoint: 开启 {_nck} 个 block 的 gradient checkpointing (省激活显存)")

    # [2026-06-28] avg 加权融合: 把 view-0 权重设到每个 DiT cross block(_apply_cross_attn 读取)。
    if getattr(args, 'view_weight_0', 0.0) and args.view_weight_0 > 0:
        _nw = 0
        for _blk in _backbone.blocks:
            _blk._view_weight_0 = args.view_weight_0; _nw += 1
        print(f"[LoRA] view-weight-0 = {args.view_weight_0}: view-0 加权融合, 设到 {_nw} 个 block "
              f"(其余视角平分 {1.0 - args.view_weight_0:.3f})")
    else:
        print("[LoRA] view-weight-0 = 0 (等权 1/N 融合, 旧行为)")

    # [2026-05-31] 对齐 partgen 老脚本：显式解冻所有 LayerNorm 的 affine params (.norm, gamma)
    # PEFT 没法 wrap LayerNorm (没有低秩可分解), 但 SFT 全量训练时这些都会更新, LoRA 也该解冻.
    _norm_count = 0
    for name, p in pipeline.models['ss_generator'].named_parameters():
        if '.norm' in name or 'gamma' in name:
            p.requires_grad = True
            _norm_count += 1
    print(f"[LoRA] 额外解冻 LayerNorm/gamma params: {_norm_count}")
    # latent_mapping 内若未来加入名字包含 norm/gamma 的参数，上面的通用规则也不能破坏
    # --freeze-latent-mappings 的严格冻结语义，因此在最终统计/构建 optimizer 前再次锁定。
    if args.freeze_latent_mappings or (args.pose_regression and args.pose_regression_freeze_heads):
        for _mapping in _backbone.latent_mapping.values():
            for p in _mapping.parameters():
                p.requires_grad = False
    if (args.shape_lr_mult != 1.0 or args.shape_loss_exclude_roots) and not args.pose_regression_train_shape:
        raise ValueError('--shape-lr-mult / --shape-loss-exclude-roots require --pose-regression-train-shape')
    if args.shape_lr_mult != 1.0 and args.pose_lr_mult == 1.0:
        # 分组逻辑只在 pose-lr-mult 的重建 optimizer 分支里，否则会被静默忽略。
        raise ValueError('--shape-lr-mult currently requires --pose-lr-mult != 1.0')
    if args.shape_loss_exclude_roots:
        for _root in args.shape_loss_exclude_roots:
            if not os.path.isdir(_root):
                raise FileNotFoundError(f'--shape-loss-exclude-roots: {_root}')
        pipeline._shape_loss_exclude_roots = tuple(
            os.path.join(os.path.abspath(_root), '') for _root in args.shape_loss_exclude_roots)
        print(f'[train-shape] shape pass 排除: {pipeline._shape_loss_exclude_roots}')
    if args.pose_regression_train_shape and not (args.pose_regression and args.pose_regression_freeze_shape):
        raise ValueError('--pose-regression-train-shape requires --pose-regression with the shared-module freeze '
                         '(--pose-regression-freeze-shape)')
    if args.pose_regression and args.pose_regression_freeze_shape:
        from pose_regression import freeze_shape_for_pose
        print(f'[pose-regression] strict shape freeze: '
              f'{freeze_shape_for_pose(pipeline, train_shape=args.pose_regression_train_shape)}'
              + (' (shape branch trainable via its own flow-matching pass)' if args.pose_regression_train_shape else ''))
    if args.pose_regression:
        from pose_regression import find_core_generator, freeze_pose_output_heads
        _core = find_core_generator(pipeline.models['ss_generator'])
        _core.pose_output_heads_frozen = args.pose_regression_freeze_output_heads
        if args.pose_regression_freeze_output_heads:
            _frozen_outputs = freeze_pose_output_heads(_backbone, args.pose_regression_modalities)
            print(f'[pose-regression] output-only freeze: {_frozen_outputs} parameters; input bias/pos_emb policy unchanged')
    # [2026-09-19] 几何项的逐样本 aleatoric 加权（目标随机性降权）。必须落在这里：
    # 所有 requires_grad 的冻结/解冻都已执行完（第 3 步全冻 + LoRA/LayerNorm/pose head 解冻
    # + freeze_shape_for_pose / freeze_pose_output_heads），此后不再有人动 requires_grad，
    # 头注册时置的 requires_grad=True 才能活到 configure_optimizers。
    # 放在可训练参数统计之前，统计数字才把这 6,145 个参数算进去。
    configure_pose_confidence(pipeline, args)
    # [2026-09-27] confidence logits 头（mAP 用）。与上面同一时机、同一理由：
    # requires_grad 的冻结/解冻已全部执行完，此后不再有人动它。
    configure_pose_quality(pipeline, args)
    if (float(getattr(args, 'pose_quality_weight', 0.)) > 0 and args.pose_lr_mult == 1.0
            and args.pose_quality_lr != args.lr):
        raise ValueError(
            f'--pose-quality-lr={args.pose_quality_lr:g} 需要 --pose-lr-mult != 1.0 才会生效'
            f'（否则 optimizer 不重分组，头只能用 --lr={args.lr:g}）。')
    # --pose-confidence-lr 只在下面 `args.pose_lr_mult != 1.0` 的重分组分支里生效。
    # pose_lr_mult == 1.0 时不重建 optimizer，头会落在唯一那个 group 用 args.lr ——
    # 与其静默忽略一个 LR 开关（刚刚才被这类静默失效坑过），不如直接报错。
    if args.pose_confidence and args.pose_lr_mult == 1.0 and args.pose_confidence_lr != args.lr:
        raise ValueError(
            f'--pose-confidence-lr={args.pose_confidence_lr:g} 需要 --pose-lr-mult != 1.0 才会生效'
            f'（否则 optimizer 不重分组，头只能用 --lr={args.lr:g}）。'
            '要么设 --pose-confidence-lr 等于 --lr，要么给 --pose-lr-mult 一个非 1 的值。')

    _latent_mapping_audit = {
        _name: {
            'trainable': sum(p.numel() for p in _mapping.parameters() if p.requires_grad),
            'total': sum(p.numel() for p in _mapping.parameters()),
        }
        for _name, _mapping in _backbone.latent_mapping.items()
    }
    print(f"[latent-mapping-audit] {_latent_mapping_audit}")

    # ========================================================================
    # 6. 可训练参数统计
    # ========================================================================
    total_params = sum(p.numel() for p in pipeline.parameters())
    trainable_params = sum(p.numel() for p in pipeline.parameters() if p.requires_grad)
    print(f"[LoRA] Total params: {total_params:,}")
    print(f"[LoRA] Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

    # ========================================================================
    # 8. 随机视角数增广 + warmup/total step（传给 pipeline）
    # ========================================================================
    # forward 时每步随机用 [min_views, max_views] 个视角（view-0 永远保留）。
    # get_input 只在 self.training 且该属性非 None 时启用，val/inference 不受影响。
    # 干净 overfit（use_view_aug=False）时不设此属性 → 不做 subsample → 用固定全部视角。
    if args.two_frame_pair and args.load_views == 2:
        # 2 帧固定在 dataset 选好（view0+视差搭档），不再 forward 内子采/排序，否则破坏配对。
        print('[LoRA] 2-frame pair: 跳过 _train_view_sample（固定 2 帧，不做 forward 子采）')
    elif args.two_frame_pair and use_view_aug:
        # [2026-07-06] N 帧视差训练：dataset 视差感知选 load_views 帧（view0=组内 apparent 最大），
        # forward 再随机保留 K∈[min,max] 帧（view0 恒保留）→ 变帧数(1~N)训练，推理任意帧数可用。
        pipeline._train_view_sample = (args.min_views, args.max_views)
        print(f'[LoRA] {args.load_views}-frame parallax + 随机视角数: K ∈ [{args.min_views}, {args.max_views}]'
              f'（view-0 恒保留）')
    elif use_view_aug:
        pipeline._train_view_sample = (args.min_views, args.max_views)
        print(f'[LoRA] 随机视角增广开启: K ∈ [{args.min_views}, {args.max_views}]（view-0 恒保留）')
    else:
        print('[LoRA] 随机视角增广关闭（固定视角，干净 overfit 基线）')
    # ========================================================================
    # pose 分支 base 锚定（E3）：收集 pose 模态的 LoRA 层，供 training_step 算 L2 惩罚
    # ========================================================================
    pipeline._translation_norm = args.translation_norm
    if args.translation_norm == 'object':
        print('[TNORM] translation target 归一化基准 = object（除以 mean(gt_scale)=物体尺寸）；'
              'pointmap 输入仍用 scene scale。与既有 ckpt 不兼容，须从 base 重训，推理端须传 --translation-norm object')
    pipeline._scale_norm = args.scale_norm
    if args.scale_norm == 'visible':
        print('[SNORM] scale target 归一化基准 = visible（再除以可见前景点云 p2-p98 外接）；'
              'pointmap 输入不变。与既有 ckpt 不兼容，须从 base 重训，推理端须传 --scale-norm visible')
    pipeline._pose_anchor_l2 = float(args.pose_anchor_l2)
    pipeline._pose_anchor_layers = []
    if args.pose_anchor_l2 > 0:
        if args.full_finetune:
            raise ValueError('--pose-anchor-l2 仅支持 LoRA 模式（Full-FT 需另存 base 权重副本，未实现）')
        _backbone_for_anchor = pipeline.models['ss_generator'].reverse_fn.backbone
        _pose_modalities = [n for n in _backbone_for_anchor.latent_names if n != 'shape']
        _seen = set()
        for _mname, _mod in pipeline.models['ss_generator'].named_modules():
            _A = getattr(_mod, 'lora_A', None)
            _B = getattr(_mod, 'lora_B', None)
            if _A is None or _B is None or 'default' not in _A:
                continue
            # scope=pose: 层路径里出现 pose 模态名才锚（'shape' 不含任何 pose 名，安全）；
            # scope=all : 全部 LoRA 层都锚（E3-v2：幅度过冲主要在 shape 分支）。
            if args.anchor_scope == 'pose' and \
                    not any(f'.{_m}.' in f'.{_mname}.' for _m in _pose_modalities):
                continue
            if _mname in _seen:
                continue
            _seen.add(_mname)
            _base_w = getattr(_mod, 'base_layer', _mod).weight
            _bsq = float(_base_w.detach().float().pow(2).sum())
            if _bsq <= 0:
                continue
            pipeline._pose_anchor_layers.append((_A['default'], _B['default'], 1.0 / _bsq))
        print(f'[E3] base 锚定: λ={args.pose_anchor_l2} scope={args.anchor_scope} '
              f'覆盖 {len(pipeline._pose_anchor_layers)} 个 LoRA 层 '
              f'(pose 模态={_pose_modalities})')
        if not pipeline._pose_anchor_layers:
            raise ValueError('--pose-anchor-l2 > 0 但没有匹配到任何 pose LoRA 层')

    # configure_optimizers 用 _warmup_steps / _total_steps 构 warmup+cosine schedule
    pipeline._warmup_steps = args.warmup_steps
    pipeline._total_steps = schedule_total_steps
    pipeline._schedule_step_offset = args.schedule_step_offset
    print(f'[LoRA] LR schedule: warmup={args.warmup_steps}, total={schedule_total_steps}, '
          f'offset={args.schedule_step_offset}, trainer_steps={args.max_steps}')

    # ========================================================================
    # 9. 覆盖 lr（pipeline.configure_optimizers 硬编码 5e-5）
    # ========================================================================
    # ⚠️ 关键修复：LambdaLR 在构造时就把 base_lrs 锁成当时的 lr(=5e-5)，之后改 initial_lr
    # 不会更新 base_lrs。所以光改 param_groups['lr']/['initial_lr'] 没用，必须同时改
    # scheduler.base_lrs，cosine 才会以 args.lr 为基准（否则实际 base 仍是 5e-5）。
    if args.lr != 5e-5 or args.pose_lr_mult != 1.0:
        _orig_configure_optimizers = pipeline.configure_optimizers

        def _patched_configure_optimizers():
            cfg = _orig_configure_optimizers()
            opt = cfg['optimizer'] if isinstance(cfg, dict) else cfg
            for g in opt.param_groups:
                g['lr'] = args.lr
                g['initial_lr'] = args.lr
            if isinstance(cfg, dict) and 'lr_scheduler' in cfg:
                sched = cfg['lr_scheduler']['scheduler']
                sched.base_lrs = [args.lr for _ in sched.base_lrs]
            # [R1 2026-09-08] pose 分支单独 param group（LR × --pose-lr-mult），其余不变。
            # 重建 optimizer + LambdaLR（沿用原 lr_lambda），LambdaLR 会按各组 initial lr 记 base_lrs。
            if args.pose_lr_mult != 1.0:
                # [2026-09-08] 同时收 pose head：latent_mapping.translation/scale/translation_scale 的名字不含
                # 6drotation_normalized，之前会漏到 rest 组（默认 head 冻结时无影响，--pose-regression /
                # --train-latent-heads 解冻后才有参数落到这里）。
                from pose_regression import POSE_MODALITIES as _POSE_MODS
                _pose_ids = {id(p) for n, p in pipeline.models['ss_generator'].named_parameters()
                             if p.requires_grad and ('6drotation_normalized' in n
                                                     or any(f'latent_mapping.{_m}.' in n for _m in _POSE_MODS))}
                _all = [p for g in opt.param_groups for p in g['params']]
                _pose = [p for p in _all if id(p) in _pose_ids]
                _rest = [p for p in _all if id(p) not in _pose_ids]
                assert _pose, 'pose-lr-mult: 没找到 pose 分支可训练参数'
                # [2026-09-19] confidence head 必须落在 rest 组（基础 LR，新头从零学不该被
                # pose_lr_mult 压住），且必须真的在 optimizer 里。曾因注册早于"冻结所有参数"
                # 而被冻掉 → rest group 0 tensors、logvar 全程恒 0，训练静默无效。
                _conf = getattr(pipeline.models['ss_generator'], 'pose_confidence_head', None)
                _conf_group = []
                if _conf is not None:
                    _rest_ids = {id(p) for p in _rest}
                    _missing = [n for n, p in _conf.named_parameters() if id(p) not in _rest_ids]
                    assert not _missing, (
                        f'pose-confidence: {len(_missing)} 个头参数不在 optimizer 的 rest 组里 '
                        f'({_missing[:3]}) —— 多半是 requires_grad 被后续冻结步骤清掉了')
                    # 从零初始化的小头，LR 与"微调 72M 预训练权重"的 1e-5 不是一个量级：
                    # 实测 1e-5 下 logvar 20 步只走 6e-4，16000 步累计 0.16，学不出样本间差异。
                    _conf_ids = {id(p) for p in _conf.parameters()}
                    _conf_group = [p for p in _rest if id(p) in _conf_ids]
                    _rest = [p for p in _rest if id(p) not in _conf_ids]
                # confidence 头在 backbone 里（nn.Linear(model_channels, 1)），不是
                # ss_generator 的直接子模块，所以按名字从 named_parameters 里捞。
                _qual_names = [n for n, _ in pipeline.models['ss_generator'].named_parameters()
                               if n.endswith('confidence_head.weight') or n.endswith('confidence_head.bias')]
                _qual = [p for n, p in pipeline.models['ss_generator'].named_parameters()
                         if n in _qual_names and p.requires_grad]
                _qual_group = []
                if _qual:
                    _qual_ids = {id(p) for p in _qual}
                    _rest_ids = {id(p) for p in _rest}
                    assert _qual_ids <= _rest_ids, (
                        'pose-quality: confidence 头参数不在 optimizer 的 rest 组里 —— '
                        '多半是 requires_grad 被后续冻结步骤清掉了')
                    _qual_group = [p for p in _rest if id(p) in _qual_ids]
                    _rest = [p for p in _rest if id(p) not in _qual_ids]
                _shape_group = []
                if args.shape_lr_mult != 1.0:
                    from pose_regression import find_core_generator as _find_core
                    _shape_ids = _find_core(pipeline.models['ss_generator']).reverse_fn.backbone._shape_trainable_ids
                    _shape_group = [p for p in _rest if id(p) in _shape_ids]
                    assert len(_shape_group) == len(_shape_ids), 'shape-lr-mult: shape 参数不全在 rest 组里'
                    _rest = [p for p in _rest if id(p) not in _shape_ids]
                _wd = opt.defaults.get('weight_decay', 0.01)
                _lr_pose = args.lr * args.pose_lr_mult
                _groups = [{'params': _rest, 'lr': args.lr, 'initial_lr': args.lr, 'lr_mult': 1.0},
                           {'params': _pose, 'lr': _lr_pose, 'initial_lr': _lr_pose,
                            'lr_mult': args.pose_lr_mult}]
                if _conf_group:
                    _lr_conf = float(args.pose_confidence_lr)
                    _groups.append({'params': _conf_group, 'lr': _lr_conf, 'initial_lr': _lr_conf,
                                    'lr_mult': _lr_conf / args.lr})
                    print(f'[pose-confidence] 独立 param group: {len(_conf_group)} tensors '
                          f'({sum(p.numel() for p in _conf_group):,} params) lr={_lr_conf:g}')
                if _shape_group:
                    _lr_shape = args.lr * args.shape_lr_mult
                    _groups.append({'params': _shape_group, 'lr': _lr_shape, 'initial_lr': _lr_shape,
                                    'lr_mult': args.shape_lr_mult})
                    print(f'[train-shape] 独立 param group: {len(_shape_group)} tensors '
                          f'({sum(p.numel() for p in _shape_group):,} params) lr={_lr_shape:g}')
                if _qual_group:
                    _lr_qual = float(args.pose_quality_lr)
                    _groups.append({'params': _qual_group, 'lr': _lr_qual, 'initial_lr': _lr_qual,
                                    'lr_mult': _lr_qual / args.lr})
                    print(f'[pose-quality] 独立 param group: {len(_qual_group)} tensors '
                          f'({sum(p.numel() for p in _qual_group):,} params) lr={_lr_qual:g}')
                new_opt = torch.optim.AdamW(_groups, lr=args.lr, weight_decay=_wd)
                if isinstance(cfg, dict) and 'lr_scheduler' in cfg:
                    _lam = cfg['lr_scheduler']['scheduler'].lr_lambdas[0]
                    cfg['lr_scheduler']['scheduler'] = torch.optim.lr_scheduler.LambdaLR(new_opt, lr_lambda=_lam)
                    cfg['optimizer'] = new_opt
                else:
                    cfg = new_opt
                print(f'[R1] pose-branch LR mult = {args.pose_lr_mult}: pose group {len(_pose)} tensors '
                      f'({sum(p.numel() for p in _pose):,} params) lr={_lr_pose:g}; rest group {len(_rest)} tensors '
                      f'({sum(p.numel() for p in _rest):,} params) lr={args.lr:g}; weight_decay={_wd}')
            return cfg

        pipeline.configure_optimizers = _patched_configure_optimizers
        print(f'[LoRA] 覆盖 lr = {args.lr}（含 scheduler.base_lrs）')

    # ---- Force LR override AFTER PL restores optimizer state from --resume ----
    # 用 manual weight-only resume 时 configure_optimizers 会重跑、LR 本就正确；
    # 留这个 callback 是为防 PL 原生 ckpt_path resume 覆盖（CLAUDE.md 已知坑）。
    class _ForceLRCallback(pl.Callback):
        def __init__(self, lr):
            self.lr = lr

        def on_train_start(self, trainer, pl_module):
            for opt in trainer.optimizers:
                for g in opt.param_groups:
                    g['lr'] = self.lr * g.get('lr_mult', 1.0)   # [R1] 按组乘数
            print(f'[LoRA] on_train_start: forced LR={self.lr} on {len(trainer.optimizers)} optimizer(s)'
                  + (f'; group lrs={[g["lr"] for g in trainer.optimizers[0].param_groups]}'
                     if trainer.optimizers and len(trainer.optimizers[0].param_groups) > 1 else ''))

    _force_lr_value = args.lr
    if args.schedule_step_offset >= 0:
        if args.schedule_step_offset < args.warmup_steps:
            _schedule_scale = args.schedule_step_offset / max(1, args.warmup_steps)
        else:
            _schedule_progress = (
                (args.schedule_step_offset - args.warmup_steps)
                / max(1, schedule_total_steps - args.warmup_steps)
            )
            _schedule_progress = min(1.0, max(0.0, _schedule_progress))
            _schedule_scale = 0.5 * (1.0 + math.cos(math.pi * _schedule_progress))
        _force_lr_value = args.lr * _schedule_scale
    force_lr = _ForceLRCallback(_force_lr_value)

    # ========================================================================
    # 10. --resume：手动加载权重（ckpt 是 save_weights_only）
    # ========================================================================
    if args.resume:
        print(f'[LoRA] 从 {args.resume} 加载权重...')
        ckpt = torch.load(args.resume, map_location='cpu')
        state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
        missing, unexpected = pipeline.load_state_dict(state_dict, strict=False)
        print(f'[LoRA] 加载完成: missing={len(missing)}, unexpected={len(unexpected)}')
        if missing:
            print(f'[LoRA] missing (前5): {missing[:5]}')
        if unexpected:
            print(f'[LoRA] unexpected (前5): {unexpected[:5]}')

    # ========================================================================
    # 11. Callbacks & Trainer
    # ========================================================================
    os.makedirs(args.save_dir, exist_ok=True)
    _CkptCls = TrainableOnlyModelCheckpoint if args.save_trainable_only else ModelCheckpoint
    ckpt_cb = _CkptCls(
        dirpath=args.save_dir,
        every_n_train_steps=args.save_every,
        save_top_k=-1,
        save_weights_only=True,
    )
    if args.save_trainable_only:
        print('[checkpoint] --save-trainable-only: weights-only ckpt 只存可训练键（差分格式，strict=False 加载）', flush=True)
    csv_logger = CSVLogger(save_dir=args.save_dir, name='lightning_logs', flush_logs_every_n_steps=10)
    tb_logger = TensorBoardLogger(save_dir=args.save_dir, name='tb')
    loggers = [csv_logger, tb_logger]

    callbacks = [ckpt_cb]
    if args.pose_ema_decay > 0:
        callbacks.append(PoseEMACallback(args.pose_ema_decay, os.path.join(args.save_dir, 'ema'), args.save_every))
        print(f'[ema] decay={args.pose_ema_decay}，每 {args.save_every} 步写 {args.save_dir}/ema/', flush=True)
    if not args.resume_full_state:
        callbacks.append(force_lr)
    if args.full_state_every > 0:
        callbacks.append(LatestFullStateCheckpoint(
            os.path.join(args.save_dir, 'full_state'), args.full_state_every))
        print(f'[checkpoint] full-state resume checkpoint every {args.full_state_every} steps '
              f'(single rolling file under {args.save_dir}/full_state)')
    if val_loader is not None and args.early_stop_val_window > 0:
        if args.val_every <= 0:
            raise ValueError('--val-every must be positive when early stopping is enabled')
        _early_patience = max(1, math.ceil(args.early_stop_val_window / args.val_every))
        early_stop_cb = EarlyStopping(
            monitor='val_loss',
            mode='min',
            min_delta=args.early_stop_min_delta,
            patience=_early_patience,
            check_on_train_epoch_end=False,
            verbose=True,
            strict=True,
        )
        callbacks.append(early_stop_cb)
        print(f'[LoRA] validation early stopping: window={args.early_stop_val_window} steps, '
              f'val_every={args.val_every}, patience={_early_patience} checks, '
              f'min_delta={args.early_stop_min_delta}')
    elif args.early_stop_val_window > 0:
        print('[LoRA] validation early stopping requested but no val_loader is available -> disabled')
    if viz_batches:
        callbacks.append(InferenceVizCallback(
            viz_batches, cfg_strength=getattr(pipeline, 'ss_cfg_strength', 7.0),
            geom_dir=os.path.join(args.save_dir, 'val_geom')))
    if args.pose_regression and args.pose_regression_freeze_shape:
        callbacks.append(FrozenShapePoseCallback())
    if args.pose_regression_train_shape:
        # 必须排在 FrozenShapePoseCallback 之后：它可能先把空窗口的梯度清掉。
        callbacks.append(ShapeBranchGradClipCallback(0.5))

    trainer_kwargs = dict(
        devices=args.devices,
        accelerator='cuda',
        max_steps=args.max_steps,
        max_epochs=-1,                          # 只让 max_steps 控制；否则 PL 默认 max_epochs=1000 会提前封顶

        precision='bf16-mixed',                 # 不要 fp16：flow matching loss 跨数量级会 NaN
        log_every_n_steps=1,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=None if args.pose_regression_train_shape else 0.5,   # train-shape 时由 ShapeBranchGradClipCallback 分组裁
        enable_progress_bar=True,
        logger=loggers,
    )
    # 有任意 validation loader 时按 step 间隔跑 validation（内部 + in-the-wild loss）。
    if fit_val_loaders is not None:
        trainer_kwargs['val_check_interval'] = args.val_every
        trainer_kwargs['check_val_every_n_epoch'] = None
    if args.devices > 1:
        trainer_kwargs['strategy'] = DDPStrategy(
            find_unused_parameters=True, process_group_backend=args.ddp_backend)
        print(f"[LoRA] DDP backend = {args.ddp_backend} (devices={args.devices})")
    trainer = pl.Trainer(**trainer_kwargs)

    # ========================================================================
    # 12. Train
    # ========================================================================
    print('[LoRA] starting fit...')
    fit_kwargs = {'ckpt_path': args.resume_full_state} if args.resume_full_state else {}
    if fit_val_loaders is not None:
        trainer.fit(pipeline, loader, fit_val_loaders, **fit_kwargs)
    else:
        trainer.fit(pipeline, loader, **fit_kwargs)


if __name__ == '__main__':
    main()
