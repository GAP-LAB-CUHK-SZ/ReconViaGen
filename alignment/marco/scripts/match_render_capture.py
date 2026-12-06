#!/usr/bin/env python3
"""
用 MARCO 在 render 图与 capture 图之间预测语义对应点，
输出与 LASA1M_KEYPOINT_ANNOTATE_v2 兼容的 keypoints JSON，
可直接喂给 compute_world_pose_v3.py 计算 world pose。

依赖目录结构 (来自 LASA1M_ANNOTATE 与 LASA1M_KEYPOINT_ANNOTATE_v2):
  LASA1M_ANNOTATE/{scene}/{obj}/
      renders/{view}.png            # MARCO source 图 (Gaussian 渲染)
      depths/{view}.npy             # 用于在 render 上挑前景点
      cameras/{view}.json
      images/{frame}.png            # 真实 capture 彩图

  LASA1M_KEYPOINT_ANNOTATE_v2/{scene}/{obj}/
      selected_frames.json          # frame_X -> capture image index
      captures/frame_X.png          # 复制的 capture 图 (与 images/{idx}.png 等价)
      renders/{view}.png            # 复制的 render 图

输出:
  OUT_KEYPOINTS_ROOT/{scene}/{obj}_keypoints.json   (与 v2 标注同格式)

用法:
  conda activate marco
  python match_render_capture.py \\
      --scene_id 47334184 \\
      --object_id 0058aac7-3895-4518-a203-f92f1da00617 \\
      --checkpoint /root/csz/data_partcrafter/MARCO/checkpoints/marco_release.pth \\
      --out_root /root/csz/data_partcrafter/MARCO_KEYPOINT_ANNOTATE_v2
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# 让 hubconf / models 导入工作
MARCO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MARCO_ROOT))

from models import build_marco  # noqa: E402


DATA_ROOT = Path(os.environ.get("RECONSCENENET_DATA_ROOT", Path(__file__).resolve().parents[3] / "data"))
ANNOTATE_ROOT = Path(os.environ.get("LASA1M_ANNOTATE_ROOT", DATA_ROOT / "LASA1M_ANNOTATE"))
KEYPOINT_ANNOTATE_ROOT = Path(os.environ.get("LASA1M_KEYPOINT_ANNOTATE_ROOT", DATA_ROOT / "LASA1M_KEYPOINT_ANNOTATE_v2"))

# MARCO inference 配置
INFERENCE_RES = 840            # MARCO 训练分辨率
INFERENCE_RES_MULTI = [560, 840, 1120]  # 多尺度推理 (都是 patch_size=14 的倍数)
GRID_STEP = 12                 # 渲染图前景采样的网格步长 (像素)
MIN_FG_DEPTH = 1               # render depth > 0 即认为是前景
CYCLE_THRESH_RATIO = 0.05      # 循环一致性阈值 = ratio * inference_res
TOPK_MAX = 512                 # 每对图最多保留的关键点

_NORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ============ Image preprocessing (与 util/visualization.preprocess_data 等价) ============

def _resize_longest_side(img: Image.Image, out_size: int) -> Image.Image:
    w, h = img.size
    s = out_size / max(w, h)
    return img.resize((int(round(w * s)), int(round(h * s))), Image.BILINEAR)


def _pad_to_square(t: torch.Tensor) -> torch.Tensor:
    _, h, w = t.shape
    target = max(h, w)
    return F.pad(t, (0, target - w, 0, target - h), mode="constant", value=0)


def prepare_pair(
    src_pil: Image.Image,
    trg_pil: Image.Image,
    inference_res: int,
    device: torch.device,
):
    """resize+pad 两张图，返回 (samples, src_resized_size, trg_resized_size, pad_size)."""
    src_r = _resize_longest_side(src_pil, inference_res)
    trg_r = _resize_longest_side(trg_pil, inference_res)
    src_t = _pad_to_square(_NORM(src_r))
    trg_t = _pad_to_square(_NORM(trg_r))
    samples = torch.stack([src_t, trg_t]).unsqueeze(0).to(device)
    return samples, src_r.size, trg_r.size, samples.shape[-1]


def scale_kps_orig_to_padded(
    kps_orig: np.ndarray,
    orig_size: Tuple[int, int],
    resized_size: Tuple[int, int],
) -> np.ndarray:
    """原图像素坐标 -> resize+pad 后的方图坐标 (pad 是 bottom/right, 左上对齐)."""
    ow, oh = orig_size
    rw, rh = resized_size
    out = kps_orig.astype(np.float32).copy()
    out[:, 0] *= rw / ow
    out[:, 1] *= rh / oh
    return out


def scale_kps_padded_to_orig(
    kps_pad: np.ndarray,
    orig_size: Tuple[int, int],
    resized_size: Tuple[int, int],
) -> np.ndarray:
    ow, oh = orig_size
    rw, rh = resized_size
    out = kps_pad.astype(np.float32).copy()
    out[:, 0] *= ow / rw
    out[:, 1] *= oh / rh
    return out


def in_valid_pad_region(
    kps_pad: np.ndarray,
    resized_size: Tuple[int, int],
) -> np.ndarray:
    rw, rh = resized_size
    return (kps_pad[:, 0] >= 0) & (kps_pad[:, 0] < rw) & \
           (kps_pad[:, 1] >= 0) & (kps_pad[:, 1] < rh)


# ============ Render foreground sampling ============

def load_render_depth_mask(annotate_dir: Path, view: str) -> np.ndarray:
    """返回 (H, W) 布尔前景掩码 (depth > 0)."""
    d = np.load(annotate_dir / "depths" / f"{view}.npy")
    if d.dtype != bool:
        return d > MIN_FG_DEPTH
    return d


def sample_render_keypoints(
    fg_mask: np.ndarray,
    render_size: Tuple[int, int],
    step: int,
) -> np.ndarray:
    """在 render 前景上按网格采点，返回 (N, 2) [x,y] 原图坐标."""
    H_d, W_d = fg_mask.shape
    rw, rh = render_size
    sx, sy = rw / W_d, rh / H_d
    pts = []
    for v in range(step // 2, H_d, step):
        for u in range(step // 2, W_d, step):
            if fg_mask[v, u]:
                pts.append([(u + 0.5) * sx, (v + 0.5) * sy])
    if not pts:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32)


# ============ MARCO inference ============

@torch.no_grad()
def marco_match_multi_scale(
    model,
    src_pil: Image.Image,
    trg_pil: Image.Image,
    src_kps_orig: np.ndarray,
    device: torch.device,
    scales: list,
    cycle_ratio: float = CYCLE_THRESH_RATIO,
    topk_max: int = TOPK_MAX,
):
    """对同一对 (src, trg) 用多个 inference_res 跑 MARCO, 合并匹配后去重 + 选 topk."""
    all_src, all_trg, all_err = [], [], []
    per_scale_meta = []
    for s in scales:
        kept_src, kept_trg, meta = marco_match(
            model, src_pil, trg_pil, src_kps_orig, device,
            inference_res=s, cycle_thresh=cycle_ratio * s, topk_max=topk_max * 2,
        )
        per_scale_meta.append({"scale": s, **meta})
        if len(kept_src) == 0: continue
        # 同源点不同 scale 可能多次命中, 后续 dedupe 用源像素 round
        all_src.append(kept_src); all_trg.append(kept_trg)
        # 把 cycle 误差归一到 [0,1] (除以阈值) 作为优先级
        all_err.append(np.full(len(kept_src), meta.get("cycle_err_mean") or 0.0))
    if not all_src:
        return np.zeros((0, 2)), np.zeros((0, 2)), {
            "n_scales": len(scales), "n_kept": 0,
            "per_scale": per_scale_meta,
        }
    src_all = np.concatenate(all_src, 0)
    trg_all = np.concatenate(all_trg, 0)
    err_all = np.concatenate(all_err, 0)

    # 按源像素 (round) dedupe, 同源点取 cycle_err 最小的尺度
    src_keys = np.round(src_all).astype(np.int64)
    keys = src_keys[:, 0] * 1000003 + src_keys[:, 1]
    order = np.argsort(err_all)
    seen, kept_idx = set(), []
    for idx in order:
        k = int(keys[idx])
        if k in seen: continue
        seen.add(k); kept_idx.append(idx)
        if len(kept_idx) >= topk_max: break
    kept_idx = np.array(kept_idx, dtype=int)

    return src_all[kept_idx], trg_all[kept_idx], {
        "n_scales": len(scales),
        "n_kept": int(len(kept_idx)),
        "n_concat_before_dedupe": int(len(src_all)),
        "per_scale": per_scale_meta,
        "cycle_err_mean": float(err_all[kept_idx].mean()) if len(kept_idx) else None,
    }


@torch.no_grad()
def marco_match(
    model,
    src_pil: Image.Image,
    trg_pil: Image.Image,
    src_kps_orig: np.ndarray,
    device: torch.device,
    inference_res: int = INFERENCE_RES,
    cycle_thresh: float = None,
    topk_max: int = TOPK_MAX,
):
    """
    返回:
      kept_src_orig: (M, 2) 通过循环一致性筛选的 source 关键点 (原图坐标)
      kept_trg_orig: (M, 2) 对应 target 关键点 (原图坐标)
      meta: dict
    """
    if cycle_thresh is None:
        cycle_thresh = CYCLE_THRESH_RATIO * inference_res

    samples, src_r_size, trg_r_size, pad_size = prepare_pair(
        src_pil, trg_pil, inference_res, device
    )

    src_kps_pad = scale_kps_orig_to_padded(src_kps_orig, src_pil.size, src_r_size)
    src_kps_t = torch.from_numpy(src_kps_pad).unsqueeze(0).to(device)  # (1, N, 2)

    img_size = (pad_size, pad_size)
    # 1. forward: src on render -> trg on capture
    pred_trg = model(samples, src_kps_t, img_size).squeeze(0).cpu().numpy()

    # 2. backward: 用预测出的 trg 点作为 source 反查回 render
    samples_bw = samples.flip(1)  # 交换 (src, trg)
    pred_trg_t = torch.from_numpy(pred_trg).unsqueeze(0).to(device)
    pred_back = model(samples_bw, pred_trg_t, img_size).squeeze(0).cpu().numpy()

    # 循环一致性: 反查回的 src 应该接近原始 src
    cycle_err = np.linalg.norm(pred_back - src_kps_pad, axis=1)

    # 过滤: target 必须落在 capture resize 后的有效区域 (非 pad 区)
    trg_valid = in_valid_pad_region(pred_trg, trg_r_size)
    src_valid = in_valid_pad_region(pred_back, src_r_size)
    keep = (cycle_err < cycle_thresh) & trg_valid & src_valid

    # 按循环一致性误差升序，取前 K
    kept_idx = np.where(keep)[0]
    if len(kept_idx) > topk_max:
        order = np.argsort(cycle_err[kept_idx])[:topk_max]
        kept_idx = kept_idx[order]

    kept_src_orig = src_kps_orig[kept_idx]
    kept_trg_orig = scale_kps_padded_to_orig(pred_trg[kept_idx], trg_pil.size, trg_r_size)

    meta = {
        "n_sampled": int(len(src_kps_orig)),
        "n_kept": int(len(kept_idx)),
        "cycle_err_mean": float(cycle_err[kept_idx].mean()) if len(kept_idx) else None,
        "cycle_thresh_px": float(cycle_thresh),
        "inference_res": inference_res,
    }
    return kept_src_orig, kept_trg_orig, meta


# ============ I/O ============

def load_selected_frames(scene_id: str, object_id: str) -> dict:
    p = KEYPOINT_ANNOTATE_ROOT / scene_id / object_id / "selected_frames.json"
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def crop_capture_roi(
    capture_pil: Image.Image,
    bbox: list,
    padding_ratio: float,
) -> Tuple[Image.Image, Tuple[float, float]]:
    """按 bbox + 边缘 padding 裁 capture, 返回 (crop, (offset_x, offset_y))."""
    W, H = capture_pil.size
    x1, y1, x2, y2 = bbox
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pad = padding_ratio * max(w, h)
    cx1 = max(0.0, x1 - pad); cy1 = max(0.0, y1 - pad)
    cx2 = min(float(W), x2 + pad); cy2 = min(float(H), y2 + pad)
    crop = capture_pil.crop((int(cx1), int(cy1), int(cx2), int(cy2)))
    return crop, (cx1, cy1)


def apply_mask_to_capture(
    capture_pil: Image.Image,
    mask: np.ndarray,
    fill: str = "mean",
) -> Image.Image:
    """把 capture 上 GT mask 之外的像素填成指定颜色, 让 MARCO 只关注目标实例.

    Args:
        capture_pil: 与 mask 同尺寸的 capture RGB.
        mask: (H, W) bool, True 是目标实例区域.
        fill: 'mean' = 用 mask 内部 RGB 均值填; 'gray' = 128; 'black' = 0.
    Returns:
        填充后的 RGB PIL image.
    """
    arr = np.array(capture_pil)
    if arr.shape[:2] != mask.shape:
        # 尺寸不一致 (理论不会发生, 因为 capture 和 mask 都来自同一帧)
        raise ValueError(f"capture {arr.shape[:2]} != mask {mask.shape}")
    if fill == "mean":
        if mask.any():
            color = arr[mask].mean(axis=0).astype(np.uint8)
        else:
            color = np.array([128, 128, 128], dtype=np.uint8)
    elif fill == "gray":
        color = np.array([128, 128, 128], dtype=np.uint8)
    elif fill == "black":
        color = np.array([0, 0, 0], dtype=np.uint8)
    else:
        raise ValueError(f"unknown fill mode: {fill}")
    out = arr.copy()
    out[~mask] = color
    return Image.fromarray(out)


def list_views_and_captures(
    scene_id: str, object_id: str, all_frames: bool = False
) -> Tuple[List[str], List[Tuple[str, int]]]:
    """
    返回:
      views: ["front_left", "back_right", ...]
      captures: [("frame_X.png" 或 "<idx>.png", real_idx), ...]

    Args:
        all_frames: True 则忽略 selected_frames.json, 用 LASA1M_ANNOTATE/images/*.png 全部帧.
                    每帧都有 masks/{idx}.png, 避免实例歧义且证据更多.
    """
    annotate_dir = ANNOTATE_ROOT / scene_id / object_id
    views = sorted(p.stem for p in (annotate_dir / "renders").glob("*.png"))

    if all_frames:
        captures = sorted(
            (p.name, int(p.stem)) for p in (annotate_dir / "images").glob("*.png")
        )
        return views, captures

    selected = load_selected_frames(scene_id, object_id)
    if selected:
        captures = [(f"{k}.png", v["index"]) for k, v in sorted(selected.items())]
    else:
        # 没有 selected_frames: 用 images/ 中的全部帧, 命名沿用真实 index
        captures = sorted(
            (p.name, int(p.stem)) for p in (annotate_dir / "images").glob("*.png")
        )
    return views, captures


def build_keypoint_record(
    src_view: str,
    capture_name: str,
    src_kps: np.ndarray,
    trg_kps: np.ndarray,
    meta: dict,
    start_id: int = 1,
) -> Tuple[dict, int]:
    keypoints = []
    for i, (s, t) in enumerate(zip(src_kps, trg_kps)):
        keypoints.append({
            "render_xy": [float(s[0]), float(s[1])],
            "capture_xy": [float(t[0]), float(t[1])],
            "id": start_id + i,
        })
    record = {
        "render_image": f"{src_view}.png",
        "capture_image": capture_name,
        "keypoints": keypoints,
        "marco_meta": meta,
    }
    return record, start_id + len(keypoints)


# ============ Main ============

def build_marco_model(checkpoint: str, device: torch.device) -> torch.nn.Module:
    model = build_marco()
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_id", required=True)
    parser.add_argument("--object_id", required=True)
    parser.add_argument("--checkpoint", required=True,
                        help="MARCO checkpoint .pth")
    parser.add_argument("--out_root", default=str(DATA_ROOT / "MARCO_KEYPOINT_ANNOTATE_v2"),
                        help="保存目录, 输出 {out_root}/{scene}/{obj}_keypoints.json")
    parser.add_argument("--grid_step", type=int, default=GRID_STEP,
                        help="渲染前景采样网格步长 (像素), 越小越密")
    parser.add_argument("--topk", type=int, default=TOPK_MAX,
                        help="每对图最多保留的关键点数")
    parser.add_argument("--inference_res", type=int, default=INFERENCE_RES)
    parser.add_argument("--multi_scale", type=str, default=None,
                        help="启用多尺度推理, 逗号分隔, e.g. '640,840,1024'")
    parser.add_argument("--cycle_ratio", type=float, default=CYCLE_THRESH_RATIO,
                        help="循环一致性阈值 = ratio * inference_res (像素)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use_roi", action="store_true",
                        help="按 selected_frames.box_2d_rend 把 capture 裁到物体附近再喂 MARCO "
                             "(对远距离小目标有用)")
    parser.add_argument("--roi_padding", type=float, default=0.25,
                        help="ROI 边缘 padding 比例 (相对 bbox 长边)")
    parser.add_argument("--mask_filter", action="store_true",
                        help="丢掉预测 capture 点落在 GT mask 外的匹配 (LASA1M_ANNOTATE/masks/{idx}.png)")
    parser.add_argument("--ransac_filter", action="store_true",
                        help="用 cv2 fundamental matrix RANSAC 过滤几何不一致的对应点")
    parser.add_argument("--ransac_thresh", type=float, default=3.0,
                        help="findFundamentalMat 的 reprojection 阈值 (像素), 默认 3px")
    parser.add_argument("--mask_capture", action="store_true",
                        help="送入 MARCO 之前把 capture 上 GT mask 外区域填均值色, "
                             "让模型只关注目标实例 (对多个同类实例同框时有效)")
    parser.add_argument("--mask_fill", default="mean", choices=["mean", "gray", "black"],
                        help="--mask_capture 用的填充颜色 (默认 mean)")
    parser.add_argument("--all_frames", action="store_true",
                        help="忽略 selected_frames.json, 用 LASA1M_ANNOTATE/images/ 下全部帧 "
                             "(每帧都有自己的 mask, 避免实例歧义 + 证据更多)")
    args = parser.parse_args(argv)

    scene_id = args.scene_id
    object_id = args.object_id
    annotate_dir = ANNOTATE_ROOT / scene_id / object_id
    if not annotate_dir.exists():
        raise FileNotFoundError(f"ANNOTATE 目录不存在: {annotate_dir}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[load] MARCO checkpoint: {args.checkpoint}")
    model = build_marco_model(args.checkpoint, device)

    views, captures = list_views_and_captures(scene_id, object_id, all_frames=args.all_frames)
    if not views or not captures:
        raise RuntimeError(f"未找到 views={views} / captures={captures}")
    print(f"[info] views={views}  captures={[c[0] for c in captures]}")

    selected_frames = load_selected_frames(scene_id, object_id) if args.use_roi else {}

    annotations = []
    next_id = 1
    for view in views:
        render_path = annotate_dir / "renders" / f"{view}.png"
        fg_mask = load_render_depth_mask(annotate_dir, view)
        src_pil = Image.open(render_path).convert("RGB")
        src_kps = sample_render_keypoints(fg_mask, src_pil.size, args.grid_step)
        if len(src_kps) == 0:
            print(f"[warn] {view}: 无前景采样点, 跳过")
            continue
        print(f"[view] {view}: sampled {len(src_kps)} render points")

        for cap_name, real_idx in captures:
            cap_path = annotate_dir / "images" / f"{real_idx}.png"
            if not cap_path.exists():
                print(f"[warn]   capture {cap_path} 不存在, 跳过")
                continue
            trg_pil_full = Image.open(cap_path).convert("RGB")

            # 在 ROI/匹配前先把非目标实例区域填掉
            if args.mask_capture:
                mask_path = annotate_dir / "masks" / f"{real_idx}.png"
                if mask_path.exists():
                    m = np.array(Image.open(mask_path))
                    m_bin = (m[..., 0] if m.ndim == 3 else m) > 0
                    trg_pil_full = apply_mask_to_capture(
                        trg_pil_full, m_bin, fill=args.mask_fill)

            roi_offset = (0.0, 0.0)
            trg_pil = trg_pil_full
            # ROI 从 GT mask 算 bbox (fallback for all_frames mode)
            if args.use_roi:
                cap_stem = Path(cap_name).stem
                sel = selected_frames.get(cap_stem) if selected_frames else None
                bbox = sel.get("box_2d_rend") if sel else None
                if bbox is None:
                    # fallback: GT mask 计算 bbox
                    mask_path = annotate_dir / "masks" / f"{real_idx}.png"
                    if mask_path.exists():
                        m = np.array(Image.open(mask_path))
                        m_bin = (m[..., 0] if m.ndim == 3 else m) > 0
                        ys, xs = np.where(m_bin)
                        if len(xs) > 10:
                            bbox = [float(xs.min()), float(ys.min()),
                                     float(xs.max()), float(ys.max())]
                if bbox is not None:
                    trg_pil, roi_offset = crop_capture_roi(
                        trg_pil_full, bbox, args.roi_padding)
                    print(f"  [roi] crop {trg_pil_full.size} -> {trg_pil.size}"
                          f"  offset={roi_offset}")
            # 下面是旧的 ROI 逻辑 (会被上面 if 短路掉, 但保留向后兼容)
            if False and args.use_roi:
                cap_stem = Path(cap_name).stem
                sel = selected_frames.get(cap_stem)
                bbox = sel.get("box_2d_rend") if sel else None
                if bbox is not None:
                    trg_pil, roi_offset = crop_capture_roi(
                        trg_pil_full, bbox, args.roi_padding
                    )
                    print(f"  [roi] crop {trg_pil_full.size} -> {trg_pil.size}"
                          f"  offset={roi_offset}")

            if args.multi_scale:
                raw_scales = [int(s) for s in args.multi_scale.split(",")]
                # 对齐到 DINOv2 patch_size=14 的倍数
                scales = [max(14, (s // 14) * 14) for s in raw_scales]
                kept_src, kept_trg, meta = marco_match_multi_scale(
                    model, src_pil, trg_pil, src_kps, device,
                    scales=scales, cycle_ratio=args.cycle_ratio, topk_max=args.topk,
                )
            else:
                kept_src, kept_trg, meta = marco_match(
                    model, src_pil, trg_pil, src_kps, device,
                    inference_res=args.inference_res,
                    cycle_thresh=args.cycle_ratio * args.inference_res,
                    topk_max=args.topk,
                )
            # 把 ROI 内的 target 坐标加回原图
            if args.use_roi and len(kept_trg) > 0:
                kept_trg = kept_trg + np.array(roi_offset, dtype=np.float32)

            # 2D geometric RANSAC filter: 用 fundamental matrix 拒绝几何不一致的对应
            if args.ransac_filter and len(kept_src) >= 8:
                import cv2
                src_pts = kept_src.reshape(-1, 1, 2).astype(np.float32)
                trg_pts = kept_trg.reshape(-1, 1, 2).astype(np.float32)
                F, inliers_mask = cv2.findFundamentalMat(
                    src_pts, trg_pts, cv2.FM_RANSAC,
                    ransacReprojThreshold=args.ransac_thresh, confidence=0.99,
                    maxIters=2000,
                )
                if inliers_mask is not None:
                    inliers = inliers_mask.ravel().astype(bool)
                    n_before = len(kept_src)
                    kept_src = kept_src[inliers]
                    kept_trg = kept_trg[inliers]
                    meta["ransac_kept"] = int(inliers.sum())
                    meta["ransac_dropped"] = int(n_before - inliers.sum())

            # GT mask filter: 丢掉落在 mask 外的目标点
            if args.mask_filter and len(kept_trg) > 0:
                mask_path = annotate_dir / "masks" / f"{real_idx}.png"
                if mask_path.exists():
                    m = np.array(Image.open(mask_path))
                    m_bin = (m[..., 0] if m.ndim == 3 else m) > 0
                    H_m, W_m = m_bin.shape
                    u = np.clip(kept_trg[:, 0].round().astype(int), 0, W_m - 1)
                    v = np.clip(kept_trg[:, 1].round().astype(int), 0, H_m - 1)
                    in_mask = m_bin[v, u]
                    n_before = len(kept_trg)
                    kept_src = kept_src[in_mask]
                    kept_trg = kept_trg[in_mask]
                    meta["mask_filter_kept"] = int(in_mask.sum())
                    meta["mask_filter_dropped"] = int(n_before - in_mask.sum())

            n_kept = meta.get("n_kept") or 0
            n_sam = meta.get("n_sampled") or sum(s.get("n_sampled", 0)
                                                  for s in meta.get("per_scale", []))
            print(f"  -> {cap_name}: kept {n_kept}/{n_sam}"
                  + (f" scales={meta.get('n_scales')}" if "per_scale" in meta else "")
                  + (f" ransac={meta.get('ransac_kept')}" if args.ransac_filter else "")
                  + (f" mask_in={meta.get('mask_filter_kept')}" if args.mask_filter else "")
                  + f"  cycle_err_mean={meta.get('cycle_err_mean')}")

            if len(kept_src) < 3:
                print(f"     keypoints<3, 跳过该对")
                continue

            record, next_id = build_keypoint_record(
                view, cap_name, kept_src,
                kept_trg.astype(np.float32),
                meta, start_id=next_id,
            )
            annotations.append(record)

    out_dir = Path(args.out_root) / scene_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{object_id}_keypoints.json"
    with open(out_path, "w") as f:
        json.dump({"object_id": object_id, "annotations": annotations}, f, indent=2)
    print(f"[save] {out_path}  (annotations={len(annotations)})")


if __name__ == "__main__":
    main()
