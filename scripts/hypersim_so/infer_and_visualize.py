"""
============================================================================
infer_and_visualize.py
----------------------------------------------------------------------------
Inference + visualization for an overfit checkpoint (Stage 1 or Stage 2).

Pipeline:
  1. Load pipeline + Lightning ckpt (same model surgery as training).
  2. Load the SAME (scene, obj) used for overfit and build a batch.
  3. Build conditioning + run ss_generator ODE to get ret = {shape, 6drot, scale, translation, ...}.
  4. Decode shape latent (first 8 ch) via ss_decoder → 64³ occupancy → marching cubes → mesh.
  5. Recover 4×4 final_transformation_pred (NOCS → view-0 doubly-normalized cam frame) from
     (6drotation_normalized, scale_log, translation).
  6. Re-derive norm_T from the batch pointmap (same logic as get_input), so we can map any 3D
     point between dataset-normalized and get_input-normalized frames.
  7. Per view: fit K_eff from the doubly-normalized pointmap (since each pixel has a 3D coord),
     project mesh vertices (transformed by predicted / GT pose) onto the 518×518 RGB image.

Outputs (under --out-dir):
  pred_mesh_nocs.glb                        # predicted mesh in NOCS [0,1]
  gt_mesh_nocs.glb                          # mesh from gt voxel (batch['global_ss'])
  decoder_gt_latent_mesh_nocs.glb           # mesh decoded from gt_latent['shape'] (sanity for decoder)
  voxel_iou.txt                             # IoU(pred occ, gt voxel) + IoU(pred occ, decoder(gt_latent))
  pose_comparison.txt                       # pred vs gt R, scale, translation, full 4x4
  mesh_canonical_compare.png                # 3D scatter of pred vs gt canonical mesh
  view{0..V-1}_proj.png                     # RGB + mesh-projection panels (pred / gt pose)

Usage:
  python scripts/hypersim_so/infer_and_visualize.py \
    --ckpt checkpoints/overfit_stage1/epoch=14-step=1500.ckpt \
    --scene ai_001_002 --obj ROTEL \
    --out-dir checkpoints/overfit_stage1/infer_viz
============================================================================
"""
import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from skimage import measure

from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_PROJECT_ROOT = '/root/csz/yingbo/reconviagen-scene'
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, 'notebook'))    # for `training.load_model_part`

from dataset import HypersimMVSingleObjectOverfitDataset, mv_custom_collate                 # noqa: E402
from train_mv_sam3d_ss_lora_overfit import build_lora_target_modules                          # noqa: E402
from training import (                                                                         # noqa: E402
    load_model_part, check_hydra_safety, WHITELIST_FILTERS, BLACKLIST_FILTERS,
)
from omegaconf import OmegaConf                                                                # noqa: E402
from hydra.utils import instantiate                                                            # noqa: E402
from sam3d_objects.pipeline import training_pipeline_pointmap as tpp                          # noqa: E402
from pointmap_normalization import compute_object_centric_ssi_stats                            # noqa: E402
from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform                   # noqa: E402
from sam3d_objects.pipeline.inference_utils import (                                           # noqa: E402
    prune_sparse_structure, downsample_sparse_structure,
)
from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils                  # noqa: E402
from sam3d_objects.model.backbone.tdfy_dit.models.sparse_structure_vae_xyz import (           # noqa: E402
    SparseStructureDecoderXYZ,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def rot6d_to_matrix(rot6d):
    """rot6d: (..., 6) → (..., 3, 3). Columns are b1, b2, b3 (matches partgen / Transform3d).

    Training does:
        gt_rot_6d = cat([rotation[..., :, 0], rotation[..., :, 1]], dim=-1)
    so first 3 dims = R[:, 0] (col 0), next 3 dims = R[:, 1] (col 1).
    """
    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = b2 / b2.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    # Each column is b1, b2, b3
    return torch.stack([b1, b2, b3], dim=-1)


def occ_to_mesh(occ_np):
    """(R,R,R) bool/float → trimesh in voxel index space [0, R]. None if empty."""
    if not (occ_np > 0.5).any():
        return None
    try:
        verts, faces, _, _ = measure.marching_cubes(occ_np.astype(float), level=0.5)
    except Exception as e:
        print(f'[infer] marching_cubes failed: {e}')
        return None
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def write_ply_points(path, pts_rgb_list):
    chunks, colors = [], []
    for pts, color in pts_rgb_list:
        pts = np.asarray(pts, dtype=np.float32)
        if pts.size == 0:
            continue
        chunks.append(pts.reshape(-1, 3))
        colors.append(np.tile(np.asarray(color, dtype=np.uint8)[None], (len(pts), 1)))
    if not chunks:
        return
    pts = np.concatenate(chunks, axis=0)
    rgb = np.concatenate(colors, axis=0)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(pts, rgb):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


def save_voxel_compare_png(path, pred_pts, gt_pts):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    specs = [("X", "Y", 0, 1), ("X", "Z", 0, 2), ("Y", "Z", 1, 2)]
    for ax, (xl, yl, xi, yi) in zip(axes, specs):
        if len(gt_pts):
            ax.scatter(gt_pts[:, xi], gt_pts[:, yi], s=2, c="#2ca02c", alpha=0.35, label="gt voxel")
        if len(pred_pts):
            ax.scatter(pred_pts[:, xi], pred_pts[:, yi], s=2, c="#d62728", alpha=0.45, label="pred voxel")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linewidth=0.3, alpha=0.4)
    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


from pointmap_normalization import compute_norm_T_from_pointmap


def fit_pinhole_K(pm_cam, mask, num_samples=2000):
    """pm_cam: (3, H, W) — pointmap in some pinhole-compatible cam frame (e.g. cam-meters).
    mask: (H, W) bool. Fit (fx, fy, cx, cy) such that u = fx X/Z + cx, v = fy Y/Z + cy.
    """
    valid = mask & (pm_cam[2] > 1e-4)
    vs, us = np.where(valid)
    if len(vs) == 0:
        return None
    if len(vs) > num_samples:
        idx = np.random.default_rng(0).choice(len(vs), num_samples, replace=False)
        vs, us = vs[idx], us[idx]
    XYZ = pm_cam[:, vs, us].T  # (N, 3)
    Z = XYZ[:, 2]
    A_u = np.stack([XYZ[:, 0] / Z, np.ones_like(Z)], axis=1)
    fx, cx = np.linalg.lstsq(A_u, us.astype(float), rcond=None)[0]
    A_v = np.stack([XYZ[:, 1] / Z, np.ones_like(Z)], axis=1)
    fy, cy = np.linalg.lstsq(A_v, vs.astype(float), rcond=None)[0]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=np.float64)


def K_after_bbox_crop(K_orig: np.ndarray, x0, y0, x1, y1, out_res: int):
    """Original pinhole K → K for an image cropped to (y0..y1, x0..x1) then resized to out_res^2.

    The dataset crops a square bbox (side = max(dy, dx) * 1.2, clamped to image bounds), then
    grid_samples to out_res. Equivalent K:
        new_fx = K[0,0] * out_res / (x1 - x0)
        new_cx = (K[0,2] - x0) * out_res / (x1 - x0)
        new_fy = K[1,1] * out_res / (y1 - y0)
        new_cy = (K[1,2] - y0) * out_res / (y1 - y0)
    """
    sx = out_res / max(x1 - x0, 1e-6)
    sy = out_res / max(y1 - y0, 1e-6)
    K_new = K_orig.copy().astype(np.float64)
    K_new[0, 0] = K_orig[0, 0] * sx
    K_new[1, 1] = K_orig[1, 1] * sy
    K_new[0, 2] = (K_orig[0, 2] - x0) * sx
    K_new[1, 2] = (K_orig[1, 2] - y0) * sy
    return K_new


def compute_crop_bbox(mask_2d: np.ndarray, margin: float = 1.2):
    """Replay _prepare_batch's bbox computation (square, side = 1.2*max(dy,dx), clamped to image)."""
    H, W = mask_2d.shape
    ys, xs = np.where(mask_2d)
    if len(ys) == 0:
        return 0.0, 0.0, float(W - 1), float(H - 1)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    cy = (y0 + y1) * 0.5
    cx = (x0 + x1) * 0.5
    side = max(y1 - y0, x1 - x0) * margin
    y0n = max(cy - side / 2.0, 0.0)
    y1n = min(cy + side / 2.0, H - 1.0)
    x0n = max(cx - side / 2.0, 0.0)
    x1n = min(cx + side / 2.0, W - 1.0)
    return float(x0n), float(y0n), float(x1n), float(y1n)


def select_best_views(obj_dir, num_views, num_views_total, min_area_frac=0.4):
    """按 mask 可见度筛帧：丢掉物体几乎不可见/被严重遮挡的帧，再在可见帧里均匀取
    num_views 个（兼顾视角多样性）。返回 (排序后帧索引列表, 每帧面积比 dict)。

    可见度 = mask 前景像素数 / 全图像素数。同一物体跨帧相对比较有效：面积越大 =
    相机越近 / 遮挡越少。推理时挑高可见度帧能避免"帧太差→IoU 极低→看不出 pose 差异"。
    """
    areas = {}
    for i in range(num_views_total):
        mp = os.path.join(obj_dir, 'masks', f'{i}.png')
        if not os.path.exists(mp):
            continue
        m = np.array(Image.open(mp))
        if m.ndim == 3:
            m = m[..., 0]
        areas[i] = float((m > 0).mean())
    if not areas:
        return list(range(min(num_views, num_views_total))), {}
    max_area = max(areas.values())
    # 保留可见度 >= min_area_frac * 最大可见度的帧（丢掉极小/被严重遮挡帧）
    valid = sorted([i for i, a in areas.items() if a >= min_area_frac * max_area])
    if len(valid) < num_views:
        # 可见帧不够：退化为取面积最大的 num_views 个
        valid = sorted([i for i, _ in sorted(areas.items(), key=lambda kv: -kv[1])][:num_views])
    # 在可见帧里均匀取 num_views 个（视角多样性）
    if len(valid) > num_views:
        sel = np.linspace(0, len(valid) - 1, num_views).round().astype(int)
        picked = sorted({valid[j] for j in sel})
        k = 0
        while len(picked) < num_views and k < len(valid):
            if valid[k] not in picked:
                picked.append(valid[k])
            k += 1
        picked = sorted(picked)[:num_views]
    else:
        picked = valid
    return picked, areas


def project_points(verts_cam, K, H, W):
    """verts_cam: (M, 3) → (M, 2) pixel uv. Clamp to image bounds. Returns also valid mask."""
    Z = verts_cam[:, 2]
    valid = (Z > 1e-4)
    uv = np.full((len(verts_cam), 2), np.nan)
    u = K[0, 0] * verts_cam[valid, 0] / Z[valid] + K[0, 2]
    v = K[1, 1] * verts_cam[valid, 1] / Z[valid] + K[1, 2]
    uv[valid, 0] = u
    uv[valid, 1] = v
    in_bounds = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return uv, valid & in_bounds


# [removed 2026-05-27] compose_final_T was a diagnostic pose reconstruction in the
# doubly-normalized frame; it is NOT the SAM3D pose head and gave misleading pose numbers.
# Superseded entirely by the official pose head (pipeline.pose_decoder). Do not reintroduce.


# ---------------------------------------------------------------------------
# Real SAM3D Stage-2 decode (slat_generator → slat_decoder_mesh → watertight mesh)
# ---------------------------------------------------------------------------
def load_slat_stage(config_path, device):
    """Instantiate a full InferencePipelinePointMap (keeps the slat models that the
    training pipeline deletes), then free the redundant Stage-1 / GS-decoder weights.

    Returns a pipeline exposing .sample_slat + .models['slat_decoder_mesh'] +
    .slat_preprocessor + .condition_embedders['slat_condition_embedder'].
    """
    config = OmegaConf.load(config_path)
    config.rendering_engine = 'pytorch3d'      # disable nvdiffrast
    config.compile_model = False
    config.workspace_dir = os.path.dirname(config_path)
    config.device = device
    config.depth_model = None                  # we feed occupancy directly; never run MoGe
    # NOTE: do NOT override _target_ (load_model_part forces TrainingMVSSPipeline, which
    # deletes the slat models). Keep the yaml's InferencePipelinePointMap.
    check_hydra_safety(config, WHITELIST_FILTERS, BLACKLIST_FILTERS)
    slat_pipe = instantiate(config)
    # Free the big models we don't use (Stage-1 comes from the fine-tuned training pipeline;
    # we only decode mesh, not gaussians).
    for k in ['ss_generator', 'slat_decoder_gs', 'slat_decoder_gs_4']:
        if k in slat_pipe.models:
            del slat_pipe.models[k]
    # InferencePipelinePointMap is a plain wrapper (not an nn.Module); set eval/device per model.
    for store in (slat_pipe.models, getattr(slat_pipe, 'condition_embedders', {})):
        for m in store.values():
            if hasattr(m, 'eval'):
                m.eval()
            if hasattr(m, 'to'):
                m.to(device)
    return slat_pipe


def _coords_from_occ(occ_np, device):
    """(R,R,R) occupancy → (N,4) int coords [batch=0, x, y, z], pruned to surface + downsampled.

    Mirrors inference_pipeline.sample_sparse_structure (argwhere → prune → downsample).
    """
    occ_t = torch.from_numpy((occ_np > 0.5).astype(np.uint8)).to(device)
    xyz = torch.nonzero(occ_t > 0, as_tuple=False).int()                      # (N, 3)
    if xyz.shape[0] == 0:
        return None, 1
    coords = torch.cat([torch.zeros(xyz.shape[0], 1, dtype=torch.int32, device=device), xyz], dim=1)
    coords = prune_sparse_structure(coords, max_neighbor_axes_dist=1)
    coords_before_downsample = coords.clone()
    coords, downsample_factor = downsample_sparse_structure(coords)

    downsample_meta = None
    if downsample_factor != 1:
        xyz0 = coords_before_downsample[:, 1:].float()
        coords_min = xyz0.min(dim=0)[0]
        coords_max = xyz0.max(dim=0)[0]
        original_size = coords_max - coords_min + 1
        target_size = original_size / float(downsample_factor)
        offset = (original_size - target_size) / 2
        target_min = coords_min + offset
        target_max = coords_min + offset + target_size - 1
        downsample_meta = {
            'coords_min': coords_min.detach().cpu().numpy(),
            'coords_max': coords_max.detach().cpu().numpy(),
            'target_size': target_size.detach().cpu().numpy(),
            'target_min': target_min.detach().cpu().numpy(),
            'target_max': target_max.detach().cpu().numpy(),
        }
    return coords.to(device), downsample_factor, downsample_meta


def _restore_downsampled_slat_vertices(verts_centered, downsample_meta):
    """Invert SAM3D's bbox-centered sparse-structure downsample for mesh vertices.

    slat_decoder_mesh vertices are centered in the same 64-cube as the sparse coords
    it receives. downsample_sparse_structure does not simply divide coords by a
    scalar; it shrinks the occupied bbox toward its own center. For projection, put
    the decoded surface back into the original occupancy bbox before converting to
    NOCS.
    """
    if downsample_meta is None:
        return verts_centered

    coords_min = np.asarray(downsample_meta['coords_min'], dtype=np.float64)
    coords_max = np.asarray(downsample_meta['coords_max'], dtype=np.float64)
    target_size = np.asarray(downsample_meta['target_size'], dtype=np.float64)
    target_min = np.asarray(downsample_meta['target_min'], dtype=np.float64)
    denom = np.maximum(target_size - 1.0, 1e-6)

    coord_down = (verts_centered.astype(np.float64) + 0.5) * 64.0
    coord_orig = (coord_down - target_min[None, :]) / denom[None, :]
    coord_orig = coord_orig * (coords_max - coords_min)[None, :] + coords_min[None, :]
    return (coord_orig / 64.0 - 0.5).astype(np.float32)


def _decode_mesh_from_coords(slat_pipe, slat_input_dict, coords):
    """coords (N,4) int → SLat → watertight MeshExtractResult (verts in [-0.5, 0.5])."""
    slat = slat_pipe.sample_slat(slat_input_dict, coords)
    mesh_list = slat_pipe.models['slat_decoder_mesh'](slat)
    mesh = mesh_list[0]
    if not getattr(mesh, 'success', True) or mesh.vertices.shape[0] == 0:
        return None
    return mesh


def real_decode_watertight_mesh(slat_pipe, occ_pred_np, obj_dir, device, out_dir,
                                num_views_for_cond=0):
    """Full real-decode path. Returns a trimesh in NOCS_05 [0,1] (verts = slat_verts + 0.5,
    same frame as the predicted voxel — flexicubes does NOT permute axes), plus exports a
    y-up watertight GLB. Also writes an identity-vs-YZswap sanity panel.

    Returns (pred_mesh_nocs05 trimesh | None, glb_path | None).
    """
    coords, dsf, downsample_meta = _coords_from_occ(occ_pred_np, device)
    if coords is None:
        print('[infer] real-decode: empty occupancy, skipping')
        return None, None
    print(f'[infer] real-decode: {coords.shape[0]} surface coords (downsample_factor={dsf})')

    # --- slat conditioning: view-0 raw RGBA (gross shape is fixed by occupancy; view-0 is enough)
    img0 = np.array(Image.open(os.path.join(obj_dir, 'images', f'{num_views_for_cond}.jpg')))[..., :3]
    m0 = np.array(Image.open(os.path.join(obj_dir, 'masks', f'{num_views_for_cond}.png')))
    if m0.ndim == 3:
        m0 = m0[..., 0]
    rgba = np.concatenate([img0.astype(np.uint8), ((m0 > 0).astype(np.uint8) * 255)[..., None]], axis=-1)
    slat_input_dict = slat_pipe.preprocess_image(rgba, slat_pipe.slat_preprocessor)

    # --- decode (identity) ---
    mesh = _decode_mesh_from_coords(slat_pipe, slat_input_dict, coords)
    if mesh is None:
        print('[infer] real-decode: slat_decoder_mesh produced empty mesh, skipping')
        return None, None
    verts_id = mesh.vertices.float().cpu().numpy()                            # centered decoder frame
    # downsample_sparse_structure compresses the occupied bbox toward its center before
    # Stage 2. For camera projection we need the mesh back in the original 64-cube, so
    # invert that bbox affine instead of applying a blunt uniform *downsample_factor.
    verts_id_restored = _restore_downsampled_slat_vertices(verts_id, downsample_meta)

    # --- sanity: also decode YZ-swapped coords (mirror to_glb's (x,y,z)->(x,z,-y)) ---
    try:
        coords_swap = coords.clone()
        coords_swap[:, 2] = coords[:, 3]
        coords_swap[:, 3] = 63 - coords[:, 2]
        mesh_sw = _decode_mesh_from_coords(slat_pipe, slat_input_dict, coords_swap)
        verts_sw = _restore_downsampled_slat_vertices(
            mesh_sw.vertices.float().cpu().numpy(), downsample_meta
        ) if mesh_sw is not None else None
    except Exception as e:
        print(f'[infer] real-decode: YZ-swap sanity decode failed: {e}')
        verts_sw = None

    fig = plt.figure(figsize=(12, 6))
    for col, (vv, ttl) in enumerate([(verts_id_restored, 'identity (used)'), (verts_sw, 'YZ-swap (sanity)')]):
        ax = fig.add_subplot(1, 2, col + 1, projection='3d')
        if vv is not None:
            ax.scatter(vv[::20, 0], vv[::20, 1], vv[::20, 2], s=1, alpha=0.4)
        ax.set_title(f'slat mesh — {ttl}')
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
        for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            lim(-0.5, 0.5)
    plt.tight_layout()
    plt.close()  # [skipped extra output: slat_orientation_sanity.png]

    # --- projection-frame mesh: centered slat verts → NOCS_05 (no YZ swap) ---
    pred_mesh_nocs05 = trimesh.Trimesh(
        vertices=verts_id_restored + 0.5,
        faces=mesh.faces.cpu().numpy(),
        process=False,
    )

    # --- export a y-up watertight GLB ---
    # flexicubes output is already a closed manifold, so we skip to_glb's fill_holes/simplify/texture
    # postprocess (those need nvdiffrast/CUDA headers). to_glb's ONLY geometric transform is the
    # z-up→y-up swap at postprocessing_utils:666 — we apply that here so the GLB matches SAM3D's
    # native output convention.
    R_YUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)         # verts @ R_YUP, = to_glb:666
    glb_path = os.path.join(out_dir, 'pred_mesh_watertight.glb')
    glb = trimesh.Trimesh(vertices=verts_id_restored @ R_YUP,
                          faces=mesh.faces.cpu().numpy(), process=False)
    try:
        glb.export(glb_path)
        print(f'[infer] real-decode: exported {glb_path} '
              f'(watertight={glb.is_watertight}, euler={glb.euler_number}, {len(glb.vertices)} verts)')
    except Exception as e:
        print(f'[infer] real-decode: GLB export failed: {e}')
        glb_path = None

    return pred_mesh_nocs05, glb_path


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default=None,
                    help='Lightning .ckpt with trained weights. Required; omitting it is disabled.')
    ap.add_argument('--pretrained-only', action='store_true',
                    help='DISABLED. Official SAM3D baselines must use pristine official code.')
    ap.add_argument('--scene', type=str, default='ai_001_002')
    ap.add_argument('--obj', type=str, default='ROTEL')
    ap.add_argument('--use-pose-head', dest='use_pose_head', action='store_true', default=True,
                    help='Project predicted mesh using pipeline.pose_decoder() output (scale/R/t in cam-meters), '
                         'i.e. the SAM3D pose head. DEFAULT ON.')
    ap.add_argument('--no-use-pose-head', dest='use_pose_head', action='store_false',
                    help='Disable the pose_decoder (SAM3D pose head) projection.')
    ap.add_argument('--out-dir', type=str, required=True)
    ap.add_argument('--num-views', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--cfg', type=float, default=None,
                    help='Override ss CFG strength (default pipeline value =7). Probe pose/shape sampling sensitivity.')
    ap.add_argument('--inference-steps', type=int, default=None,
                    help='Override ss_generator.inference_steps (default = yaml value, usually 2). Higher = better ODE integration.')
    ap.add_argument('--use-actual-pose', action='store_true',
                    help='Diagnostic: project pred mesh using actual final_T_gt = norm_T @ w2c (skips 6D reconstruction).')
    ap.add_argument('--data-root', type=str,
                    default='/root/chongjie/code/scenegens/hypersim_process/data/single_objects_processed')
    ap.add_argument('--voxel-source', type=str, default='legacy',
                    choices=['legacy', 'sam3d_posY', 'sam3d_negY', 'sam3d_oa', 'sam3d_oa_frontfix',
                             'sam3d_oa_frontfix_o3d'],
                    help='Must match the voxel source used by training.')
    ap.add_argument('--pointmap-source', type=str, default='gt',
                    choices=['gt', 'moge_aligned', 'moge_scene_aligned',
                             'mps_projected', 'mps_fused_1cm', 'vggt_scene_aligned',
                             'vggt_pose_sim3_raw'],
                    help='Must match training; moge_aligned is the legacy object-only diagnostic source.')
    ap.add_argument('--moge-cache-name', type=str, default='moge_aligned',
                    help='Object-local or root-level shared cache directory, depending on pointmap source.')
    ap.add_argument('--depth-cache-root', type=str, default=None,
                    help='Repo-local root for explicit mps/vggt depth caches.')
    ap.add_argument('--config', type=str,
                    default='checkpoints/hf-download/checkpoints/pipeline.yaml')
    ap.add_argument('--lora', action='store_true',
                    help='Inject LoRA into ss_generator before loading ckpt (for LoRA overfit checkpoints)')
    ap.add_argument('--lora-r', type=int, default=16, help='LoRA rank')
    ap.add_argument('--lora-alpha', type=int, default=32, help='LoRA alpha')
    ap.add_argument('--norm-recipe', type=str, default='ssi_shared',
                    choices=['ssi_shared', 'qbox_legacy'],
                    help='pointmap/位姿归一化配方：2026-06-10 之前训的 ckpt 用 qbox_legacy，'
                         '之后（条件/位姿共享官方 ObjectCentricSSI）用 ssi_shared')
    ap.add_argument('--mv-fuse', type=str, default='concat',
                    choices=['concat', 'avg'],
                    help='多视角融合：concat=token-concat 单 context（P2，新 ckpt）；'
                         'avg=per-view cross-attn 等权平均（旧 ckpt）')
    ap.add_argument('--view-weight-0', type=float, default=0.0,
                    help='avg 加权融合: view-0(参考帧) 权重, 其余视角平分 (1-w0)。'
                         '必须与训练一致 (w065 ckpt 用 0.65); 0=等权 1/N (旧行为)。')
    # [2026-09-08] --pose-regression / --pose-regression-modalities / --pose-regression-read（须与训练 ckpt 一致）
    from pose_regression import add_pose_regression_args
    add_pose_regression_args(ap)
    ap.add_argument('--real-decode', dest='real_decode', action='store_true', default=True,
                    help='Decode the predicted occupancy with the REAL SAM3D Stage-2 '
                         '(slat_generator → slat_decoder_mesh) to get a watertight mesh, '
                         'and use it for all projections (default on).')
    ap.add_argument('--no-real-decode', dest='real_decode', action='store_false',
                    help='Fall back to marching_cubes mesh for projection.')
    ap.add_argument('--view-indices', type=str, default=None,
                    help='逗号分隔的显式帧索引（如 "3,12,40,55"），覆盖自动筛帧。第一个=参考帧。')
    ap.add_argument('--auto-best-views', dest='auto_best_views', action='store_true', default=True,
                    help='按 mask 可见度自动筛高可见度帧（默认开），避免帧太差导致结果崩。')
    ap.add_argument('--no-auto-best-views', dest='auto_best_views', action='store_false',
                    help='关闭自动筛帧，用 0..num_views-1 连续帧。')
    ap.add_argument('--min-area-frac', type=float, default=0.4,
                    help='筛帧时保留 mask 面积 >= 此比例*最大面积 的帧（默认 0.4）。')
    # [2026-06-29] 2 帧（视差感知）固定对：view0=全局 apparent 最大，view1=与 view0 夹角≥min 的帧里
    # apparent 最大。与训练/eval 同口径（dataset._select_view_pair, random_pair=False）。需 --num-views 2。
    ap.add_argument('--two-frame-pair', action='store_true', default=False,
                    help='固定 2 帧视差对（确定性）；需 --num-views 2，meta 含 frame_apparent_size/frame_view_dir。')
    ap.add_argument('--pair-min-deg', type=float, default=15.0,
                    help='2 帧对的最小视差角（绕物体相机射线夹角），默认 15°。')
    ap.add_argument('--overlay-color', type=str, default=None,
                    help='scene_overlay_ref 实心着色的基色 "r,g,b"(0-1)；用于三方对比统一风格。')
    ap.add_argument('--display-rotate', type=int, choices=(0, 90, 180, 270), default=0,
                    help='仅旋转保存的 RGB/overlay QA 图片；不改变相机、pose 或投影。')
    args = ap.parse_args()
    if args.pretrained_only or args.ckpt is None:
        raise SystemExit(
            '[infer_and_visualize] --pretrained-only / missing --ckpt is disabled. '
            'This script uses the reconviagen training/eval wrapper, so foundation-only '
            'runs are not a valid official SAM3D baseline. Use the pristine official '
            'SAM3D scripts (for external/LASA/ADT: scripts/hypersim_so/cmp3way_official_pose_ext.py).'
        )

    def rotate_saved_for_display(path):
        if args.display_rotate and os.path.exists(path):
            with Image.open(path) as saved:
                saved.rotate(-args.display_rotate, expand=True).save(path)

    os.makedirs(args.out_dir, exist_ok=True)

    # ─── Self-documenting README ──────────────────────────────────────────────
    # Write a README.txt in the output dir so anyone looking at the images later
    # knows exactly what training config produced this inference.
    readme_lines = [
        f'=== Inference run: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")} ===',
        '',
        f'ckpt:           {args.ckpt}',
        f'pretrained_only: {args.pretrained_only}',
        f'scene / obj:    {args.scene} / {args.obj}',
        f'num_views:      {args.num_views}',
        f'voxel_source:   {args.voxel_source}',
        f'pointmap_source: {args.pointmap_source}',
        f'moge_cache_name: {args.moge_cache_name}',
        f'use_pose_head:  {args.use_pose_head}',
        f'lora wrap:      {args.lora}  (r={args.lora_r}, alpha={args.lora_alpha})',
        f'data_root:      {args.data_root}',
        f'config:         {args.config}',
        f'seed:           {args.seed}',
        '',
        '--- voxel.npz info (read from precompute output) ---',
    ]
    try:
        _voxel_name = {
            'legacy': 'voxel.npz',
            'sam3d_posY': 'voxel_sam3d_posY.npz',
            'sam3d_negY': 'voxel_sam3d_negY.npz',
            'sam3d_oa': 'voxel_sam3d_oa.npz',
            'sam3d_oa_frontfix': 'voxel_sam3d_oa_frontfix.npz',
            'sam3d_oa_frontfix_o3d': 'voxel_sam3d_oa_frontfix_o3d.npz',
        }[args.voxel_source]
        _meta_name = {
            'legacy': 'object_meta.json',
            'sam3d_posY': 'object_meta_sam3d_posY.json',
            'sam3d_negY': 'object_meta_sam3d_negY.json',
            'sam3d_oa': 'object_meta_sam3d_oa.json',
            'sam3d_oa_frontfix': 'object_meta_sam3d_oa_frontfix.json',
            'sam3d_oa_frontfix_o3d': 'object_meta_sam3d_oa_frontfix_o3d.json',
        }[args.voxel_source]
        _vox_path = os.path.join(args.data_root, args.scene, args.obj, _voxel_name)
        _vox = np.load(_vox_path)
        _coords = _vox['coords']
        readme_lines.append(f'  path:           {_vox_path}')
        readme_lines.append(f'  occupied voxels: {len(_coords)}')
        readme_lines.append(f'  axis ranges:     '
                            f'X[{_coords[:,0].min()}-{_coords[:,0].max()}], '
                            f'Y[{_coords[:,1].min()}-{_coords[:,1].max()}], '
                            f'Z[{_coords[:,2].min()}-{_coords[:,2].max()}]')
        _meta_path = os.path.join(args.data_root, args.scene, args.obj, _meta_name)
        if os.path.exists(_meta_path):
            _meta = json.load(open(_meta_path))
            readme_lines.append(f'  voxel_source:   {_meta.get("voxel_source", "?")}')
            readme_lines.append(f'  voxel_frame:    {_meta.get("voxel_frame", "?")}')
    except Exception as e:
        readme_lines.append(f'  (failed to read: {e})')

    with open(os.path.join(args.out_dir, 'README.txt'), 'w') as f:
        f.write('\n'.join(readme_lines) + '\n')
    device = 'cuda'

    # -----------------------------------------------------------------------
    # 1. load pipeline + do same training-time surgery
    #    (ss_condition_embedder.module_list[2].input_size=296, optional LoRA/BG).
    # -----------------------------------------------------------------------
    pipeline = load_model_part(args.config)

    use_pretrained_only = False
    # Apply same surgery as training so the Lightning ckpt loads cleanly.
    if args.lora:
        from peft import LoraConfig, get_peft_model
        for p in pipeline.parameters():
            p.requires_grad = False
        ss_generator = pipeline.models['ss_generator']
        target_modules = build_lora_target_modules(ss_generator)
        lora_config = LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=0.0, target_modules=target_modules, bias="none",
        )
        pipeline.models['ss_generator'] = get_peft_model(ss_generator, lora_config)
        print(f'[infer] LoRA injected: r={args.lora_r}, alpha={args.lora_alpha}')

    pipeline.models['ss_condition_embedder'].module_list[2].input_size = 296

    # ---------------------------------------------------------------
    # load Lightning checkpoint state_dict
    # ---------------------------------------------------------------
    ckpt = torch.load(args.ckpt, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)
    missing, unexpected = pipeline.load_state_dict(state_dict, strict=False)
    print(f'[infer] loaded ckpt — missing keys: {len(missing)}, unexpected: {len(unexpected)}')
    if len(missing) < 20:
        for k in missing:
            print(f'   MISSING {k}')
    if len(unexpected) < 20:
        for k in unexpected:
            print(f'   UNEXPECT {k}')

    pipeline._pointmap_norm_recipe = args.norm_recipe   # get_input 条件/位姿归一化配方
    pipeline._mv_fuse = args.mv_fuse                     # 多视角融合方式（concat/avg）
    print(f'[infer] pointmap norm recipe = {args.norm_recipe}, mv_fuse = {args.mv_fuse}')
    # avg 加权融合: view-0 权重设到每个 DiT cross block(须与训练一致, 见 modulated.py _apply_cross_attn)。
    _vw0 = getattr(args, 'view_weight_0', 0.0)
    if _vw0 and _vw0 > 0:
        _nw = 0
        for _blk in pipeline.models['ss_generator'].reverse_fn.backbone.blocks:
            _blk._view_weight_0 = _vw0; _nw += 1
        print(f'[infer] view-weight-0 = {_vw0}: view-0 加权融合, 设到 {_nw} 个 block')
    # [2026-09-08] pose 单步回归（须与训练 ckpt 一致）；写到底层 generator/CFG 上，未开启时不做任何事
    from pose_regression import apply_from_args as _apply_pose_regression
    _apply_pose_regression(pipeline.models['ss_generator'], args)
    pipeline.eval()
    pipeline.to(device)

    # -----------------------------------------------------------------------
    # 3. dataset → single-sample batch
    # -----------------------------------------------------------------------
    ds = HypersimMVSingleObjectOverfitDataset(
        data_files=args.data_root,
        target_scene=args.scene, target_obj=args.obj,
        num_views=args.num_views, rand_mask=False, virtual_len=1,
        randomize_views=False,
        voxel_source=args.voxel_source,
        pointmap_source=args.pointmap_source,
        moge_cache_name=args.moge_cache_name,
        depth_cache_root=args.depth_cache_root,
    )
    if args.view_indices:
        ds._explicit_view_indices = [int(v.strip()) for v in args.view_indices.split(',') if v.strip()]
    print(f'[infer] target = {ds.data[0]}, len = {len(ds)}')

    # -----------------------------------------------------------------------
    # 3b. 视角筛选：默认按 mask 可见度挑高可见度帧（避免帧太差→结果崩→看不出 pose 差异）。
    #     view_indices[0] = 参考帧（dataset 把所有 pointmap 旋到它的相机系）。
    #     这些索引同时用于后面所有投影 overlay 的 disk 读取，保证条件帧与可视化帧一致。
    # -----------------------------------------------------------------------
    _obj_dir_vi = os.path.join(args.data_root, args.scene, args.obj)
    _meta_name_vi = {
        'legacy': 'object_meta.json',
        'sam3d_posY': 'object_meta_sam3d_posY.json',
        'sam3d_negY': 'object_meta_sam3d_negY.json',
        'sam3d_oa': 'object_meta_sam3d_oa.json',
        'sam3d_oa_frontfix': 'object_meta_sam3d_oa_frontfix.json',
        'sam3d_oa_frontfix_o3d': 'object_meta_sam3d_oa_frontfix_o3d.json',
    }.get(args.voxel_source, 'object_meta.json')
    _num_views_total = int(json.load(open(os.path.join(_obj_dir_vi, _meta_name_vi)))['num_views'])
    if args.view_indices:
        view_indices = [int(x) % _num_views_total for x in args.view_indices.split(',')]
        print(f'[infer] using explicit --view-indices = {view_indices}')
    elif getattr(args, 'two_frame_pair', False):
        from dataset import _select_view_pair
        _om_vi = json.load(open(os.path.join(_obj_dir_vi, _meta_name_vi)))
        _fas, _dirs = _om_vi.get('frame_apparent_size'), _om_vi.get('frame_view_dir')
        if _fas and _dirs and len(_fas) == _num_views_total and len(_dirs) == _num_views_total \
                and _num_views_total >= 2:
            view_indices = _select_view_pair(_fas, _dirs, _num_views_total,
                                             min_deg=args.pair_min_deg, random_pair=False)
            print(f'[infer] 2-frame pair (deterministic) = {view_indices} '
                  f'(apparent {[round(_fas[i], 4) for i in view_indices]})')
        else:
            print('[infer][WARN] meta 缺 frame_apparent_size/frame_view_dir → 回退 select_best_views')
            view_indices, _areas = select_best_views(
                _obj_dir_vi, args.num_views, _num_views_total, args.min_area_frac)
    elif args.auto_best_views:
        view_indices, _areas = select_best_views(
            _obj_dir_vi, args.num_views, _num_views_total, args.min_area_frac)
        print(f'[infer] auto-selected views by visibility = {view_indices} '
              f'(mask-area frac = {[round(_areas.get(i, 0.0), 4) for i in view_indices]}, '
              f'total {_num_views_total} frames)')
    else:
        view_indices = list(range(min(args.num_views, _num_views_total)))
        print(f'[infer] using consecutive views = {view_indices}')
    ds._explicit_view_indices = view_indices
    ds._cached_item = None  # 让缓存按新视角重建

    sample = ds[0]
    batch = mv_custom_collate([sample])
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

    # -----------------------------------------------------------------------
    # 4. forward: get conditioning + run flow matching ODE + decode shape.
    #    - Overfit mode: reuse training pipeline get_input (returns gt_latent too).
    #    - Pretrained-only mode: build condition manually (mirror app_mv3d.run_mv_inference)
    #      because the original 8-ch ss_generator's gt_latent path isn't compatible with our
    #      training-pipeline's 16-ch shape latent assembly.
    # -----------------------------------------------------------------------
    with torch.no_grad():
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            torch.manual_seed(args.seed)
            ss_gen = pipeline.models['ss_generator']

            # Inference-time tweaks the official pipeline does — needed for both pretrained
            # and overfit, otherwise the shortcut model takes a non-zero `d` step that
            # combined with CFG produces a noise-y output.
            ss_gen.no_shortcut = True
            _cfg = args.cfg if args.cfg is not None else pipeline.ss_cfg_strength
            ss_gen.reverse_fn.strength = _cfg                                      # CFG strength (yaml = 7)
            ss_gen.reverse_fn.strength_pm = pipeline.ss_cfg_strength_pm            # 0 by default
            if args.inference_steps is not None:
                ss_gen.inference_steps = args.inference_steps
                print(f'[infer] OVERRIDE inference_steps = {args.inference_steps}')
            print(f'[infer] CFG strength = {_cfg}, inference_steps = {ss_gen.inference_steps} (seed={args.seed})')

            # UNIFIED path: always use get_input() for conditioning — ensures pretrained
            # and overfit models see EXACTLY the same per-view condition pipeline.
            cond_args, cond_kwargs, gt_latent = pipeline.get_input(batch)
            if use_pretrained_only:
                gt_latent = None

            # [DIAGNOSTIC] compute the ACTUAL final_T_gt = norm_T @ w2c_0_nocs (training target)
            # — bypasses 6D decompose/Gram-Schmidt reconstruction
            _norm_T_diag = compute_norm_T_from_pointmap(
                batch['point_map'], batch['mask'],
                rgb_pointmaps=batch.get('rgb_pointmap'),
                rgb_masks=batch.get('rgb_image_mask'), recipe=args.norm_recipe)[0]
            _w2c_diag = batch['w2c'][0].cpu().numpy()
            actual_final_T_gt = _norm_T_diag @ _w2c_diag
            print('[DIAG] norm_T (line 695 path):')
            print(_norm_T_diag)
            print('[DIAG] w2c_0_nocs (from batch):')
            print(_w2c_diag)
            print('[DIAG] actual final_T_gt = norm_T @ w2c_0_nocs:')
            print(actual_final_T_gt)

            lat_shape = {
                k: (1,) + (v.pos_emb.shape[0], v.input_layer.in_features)
                for k, v in ss_gen.reverse_fn.backbone.latent_mapping.items()
            }
            print('[infer] lat_shape:', {k: v for k, v in lat_shape.items()})

            ret = ss_gen(lat_shape, device, *cond_args, **cond_kwargs)
            print('[infer] ret keys:', list(ret.keys()))

            # decode predicted shape via ss_decoder (8-channel occupancy latent)
            shape_lat_pred = ret['shape'].float()
            ss_occ_pred = pipeline.models['ss_decoder'](
                shape_lat_pred.permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16)
            )
            print(f'[infer] ss_occ_pred stats: min={ss_occ_pred.min().item():.4f} '
                  f'max={ss_occ_pred.max().item():.4f} '
                  f'mean={ss_occ_pred.mean().item():.4f} '
                  f'frac_pos={(ss_occ_pred > 0).float().mean().item():.4f}')
            print(f'[infer] shape_lat_pred stats: mean={shape_lat_pred.mean().item():.4f} '
                  f'std={shape_lat_pred.std().item():.4f}')

            if gt_latent is not None:
                shape_lat_gt = gt_latent['shape'].float()
                ss_occ_gt = pipeline.models['ss_decoder'](
                    shape_lat_gt.permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16)
                )

    occ_pred_np = (ss_occ_pred[0, 0] > 0).float().cpu().numpy()
    if gt_latent is not None:
        occ_decoder_gt_np = (ss_occ_gt[0, 0] > 0).float().cpu().numpy()
    else:
        occ_decoder_gt_np = np.zeros_like(occ_pred_np)
    gt_voxel_np = (batch['global_ss'][0, 0] > 0.5).cpu().numpy()

    # -----------------------------------------------------------------------
    # 7. voxel IoU
    # -----------------------------------------------------------------------
    def iou(a, b):
        inter = (a & b).sum(); union = (a | b).sum()
        return inter / max(union, 1)
    pred_bool = occ_pred_np > 0.5
    dec_gt_bool = occ_decoder_gt_np > 0.5
    iou_pred_vs_gt_voxel = iou(pred_bool, gt_voxel_np)
    iou_pred_vs_decoder_gt = iou(pred_bool, dec_gt_bool)
    iou_decoder_gt_vs_gt_voxel = iou(dec_gt_bool, gt_voxel_np)

    print(f'[infer] IoU(pred occ, GT voxel)               = {iou_pred_vs_gt_voxel:.4f}')
    print(f'[infer] IoU(pred occ, decoder(gt_latent) occ) = {iou_pred_vs_decoder_gt:.4f}')
    print(f'[infer] IoU(decoder(gt_latent) occ, GT voxel) = {iou_decoder_gt_vs_gt_voxel:.4f}')

    pred_voxel_pts = (np.argwhere(pred_bool) + 0.5) / 64.0
    gt_voxel_pts = (np.argwhere(gt_voxel_np) + 0.5) / 64.0
    write_ply_points(
        os.path.join(args.out_dir, 'both_voxel_canon.ply'),
        [(pred_voxel_pts, (220, 40, 40)), (gt_voxel_pts, (40, 200, 40))],
    )
    write_ply_points(os.path.join(args.out_dir, 'pred_voxel_canon.ply'), [(pred_voxel_pts, (220, 40, 40))])
    write_ply_points(os.path.join(args.out_dir, 'gt_voxel_canon.ply'), [(gt_voxel_pts, (40, 200, 40))])
    save_voxel_compare_png(
        os.path.join(args.out_dir, 'voxel_canonical_compare.png'),
        pred_voxel_pts,
        gt_voxel_pts,
    )
    print(f'[infer] saved voxel PLY/PNG compare ({len(pred_voxel_pts)} pred, {len(gt_voxel_pts)} gt)')

    # -----------------------------------------------------------------------
    # 6b. WORLD-frame voxel: pred voxel @ pred-pose, gt voxel @ gt-pose
    #     （直观看出 pose 学得对不对——红=pred@T_pred，绿=gt@T_gt，重叠=黄）
    # -----------------------------------------------------------------------
    if gt_latent is not None:
        import train_mv_sam3d_ss_lora as _T
        try:
            T_pred = _T._recover_final_T(ret['6drotation_normalized'][0, 0],
                                         ret['scale'][0, 0], ret['translation'][0, 0])
            T_gt = _T._recover_final_T(gt_latent['6drotation_normalized'][0, 0],
                                       gt_latent['scale'][0, 0], gt_latent['translation'][0, 0])
            P_pred_world = _T._voxel_idx_to_world(pred_bool, T_pred)
            P_gt_world = _T._voxel_idx_to_world(gt_voxel_np.astype(bool), T_gt)
            world_iou, world_overlay = _T._world_iou_and_overlay(P_pred_world, P_gt_world)
            _T._write_ply_points(os.path.join(args.out_dir, 'pred_voxel_world.ply'),
                                 [(P_pred_world, (220, 40, 40))])
            _T._write_ply_points(os.path.join(args.out_dir, 'gt_voxel_world.ply'),
                                 [(P_gt_world, (40, 200, 40))])
            _T._write_ply_points(os.path.join(args.out_dir, 'both_voxel_world.ply'),
                                 [(P_pred_world, (220, 40, 40)), (P_gt_world, (40, 200, 40))])
            Image.fromarray(world_overlay).save(
                os.path.join(args.out_dir, 'voxel_world_compare.png'))
            print(f'[infer] saved WORLD voxel PLY/PNG (world_iou={world_iou:.4f}, '
                  f'{len(P_pred_world)} pred, {len(P_gt_world)} gt)')
            with open(os.path.join(args.out_dir, 'pose_comparison.txt'), 'a') as f:
                f.write(f'\n[world voxel] world_iou(pred@T_pred vs gt@T_gt) = {world_iou:.4f}\n')
                f.write(f'T_pred=\n{T_pred}\nT_gt=\n{T_gt}\n')
        except Exception as e:
            print(f'[infer] WORLD voxel export 失败: {type(e).__name__}: {e}')

    # -----------------------------------------------------------------------
    # 8. save meshes
    # -----------------------------------------------------------------------
    pred_mesh = occ_to_mesh(occ_pred_np)
    gt_mesh = occ_to_mesh(gt_voxel_np.astype(float))
    decoder_gt_mesh = occ_to_mesh(occ_decoder_gt_np)
    # [output cleanup] keep /64 normalization for all (downstream overlays need NOCS-space
    # meshes), but only export gt_mesh_nocs.glb. pred_mesh_nocs (marching-cubes, superseded by
    # the SAM3D stage-2 watertight mesh) and the decoder-sanity mesh are no longer written.
    for mesh, name, _do_export in [
        (pred_mesh, 'pred_mesh_nocs.glb', True),
        (gt_mesh, 'gt_mesh_nocs.glb', True),
        (decoder_gt_mesh, 'decoder_gt_latent_mesh_nocs.glb', False),
    ]:
        if mesh is not None:
            mesh.vertices = mesh.vertices / 64.0                                  # voxel → NOCS [0, 1]
            if _do_export:
                mesh.export(os.path.join(args.out_dir, name))
                print(f'[infer] saved {name} ({len(mesh.vertices)} verts)')

    # -----------------------------------------------------------------------
    # 8b. REAL SAM3D Stage-2 decode → watertight mesh (replaces marching_cubes for projection)
    #     pred_mesh (marching_cubes, NOCS [0,1]) is kept above as pred_mesh_nocs.glb for compare.
    # -----------------------------------------------------------------------
    pred_mesh_is_watertight = False
    if args.real_decode and pred_mesh is not None:
        _obj_dir = os.path.join(args.data_root, args.scene, args.obj)
        try:
            slat_pipe = load_slat_stage(args.config, device)
            pred_mesh_wt, _glb = real_decode_watertight_mesh(
                slat_pipe, occ_pred_np, _obj_dir, device, args.out_dir, num_views_for_cond=view_indices[0],
            )
            del slat_pipe
            torch.cuda.empty_cache()
            if pred_mesh_wt is not None:
                pred_mesh = pred_mesh_wt           # NOCS_05 [0,1]; feeds all projection panels below
                pred_mesh_is_watertight = True
                print('[infer] using REAL watertight mesh for projection.')
            else:
                print('[infer] real-decode returned None — falling back to marching_cubes mesh.')
        except Exception as e:
            import traceback
            print(f'[infer] real-decode FAILED, falling back to marching_cubes mesh: {e}')
            traceback.print_exc()

    # -----------------------------------------------------------------------
    # 9. shape IoU summary (pose is handled by the official pose head; see
    #    pose_head_output.txt + all_views_pred_mesh_pose_head_overlay.png)
    # -----------------------------------------------------------------------
    with open(os.path.join(args.out_dir, 'pose_comparison.txt'), 'w') as f:
        f.write(f'=== shape IoU ===\n\n')
        f.write(f'IoU(pred occ, GT voxel)               = {iou_pred_vs_gt_voxel:.4f}\n')
        f.write(f'IoU(pred occ, decoder(gt_latent) occ) = {iou_pred_vs_decoder_gt:.4f}\n')
        f.write(f'IoU(decoder(gt_latent) occ, GT voxel) = {iou_decoder_gt_vs_gt_voxel:.4f}\n')
    print(f'[infer] saved pose_comparison.txt (IoU only)')

    # -----------------------------------------------------------------------
    # 10. canonical mesh comparison plot
    # -----------------------------------------------------------------------
    if pred_mesh is not None and gt_mesh is not None:
        fig = plt.figure(figsize=(15, 6))
        ax1 = fig.add_subplot(131, projection='3d')
        vp = pred_mesh.vertices
        ax1.scatter(vp[::10, 0], vp[::10, 1], vp[::10, 2], s=1, c='red', alpha=0.3)
        ax1.set_title(f'Predicted mesh — NOCS [0,1]\n{len(vp)} verts'); ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.set_zlim(0, 1)

        ax2 = fig.add_subplot(132, projection='3d')
        vg = gt_mesh.vertices
        ax2.scatter(vg[::10, 0], vg[::10, 1], vg[::10, 2], s=1, c='blue', alpha=0.3)
        ax2.set_title(f'GT mesh (global_ss) — NOCS [0,1]\n{len(vg)} verts'); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.set_zlim(0, 1)

        ax3 = fig.add_subplot(133, projection='3d')
        ax3.scatter(vp[::10, 0], vp[::10, 1], vp[::10, 2], s=1, c='red', alpha=0.3, label='pred')
        ax3.scatter(vg[::10, 0], vg[::10, 1], vg[::10, 2], s=1, c='blue', alpha=0.2, label='gt')
        ax3.set_title('Overlay (pred vs gt)'); ax3.set_xlim(0, 1); ax3.set_ylim(0, 1); ax3.set_zlim(0, 1); ax3.legend()
        plt.tight_layout()
        out = os.path.join(args.out_dir, 'mesh_canonical_compare.png')
        plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
        print(f'[infer] saved {out}')

    # -----------------------------------------------------------------------
    # 11. per-view projection: project predicted mesh onto each view RGB
    # -----------------------------------------------------------------------
    if pred_mesh is None:
        print('[infer] no predicted mesh, skipping per-view projection')
        return

    # re-derive norm_T (same logic as get_input inside)
    norm_T_np = compute_norm_T_from_pointmap(
        batch['point_map'], batch['mask'],
        rgb_pointmaps=batch.get('rgb_pointmap'),
        rgb_masks=batch.get('rgb_image_mask'), recipe=args.norm_recipe)[0]  # (4, 4)
    inv_norm_T = np.linalg.inv(norm_T_np)
    print(f'[infer] norm_T diag = {np.diag(norm_T_np)[:3]}, trans = {norm_T_np[:3, 3]}')

    H = batch['image'].shape[-2]
    W = batch['image'].shape[-1]

    # ─── view-0 precise projection ───────────────────────────────────────
    # The dataset rotates ALL views' pointmaps into view-0 cam_meters frame.
    # We fit K directly from view-0's raw cam-meters pointmap (NOT doubly-normalized).
    # In cam-meters, the simple pinhole `u = fx X/Z + cx` is exact (no shift, no scale).
    # For projection: transform predicted-mesh-in-doubly-norm BACK to cam-meters via inv(norm_T),
    # then apply K to get pixels.

    pm0 = batch['point_map'][0, 0].cpu().numpy()                                      # (3, H, W) shifted-cam-meters
    mask0 = (batch['mask'][0, 0, 0].cpu().numpy() > 0.5)

    # Analytic K for the cropped+resized view-0 image:
    #   read original K from cameras/0.json, replay _prepare_batch bbox from the raw 1024x768 mask.
    obj_dir = os.path.join(args.data_root, args.scene, args.obj)
    _ref_frame = view_indices[0]   # 参考帧 = dataset 把 pointmap 旋到其相机系的那一帧
    cam0 = json.load(open(os.path.join(obj_dir, 'cameras', f'{_ref_frame}.json')))
    # [2026-06-16] 读与 voxel-source 同源的 meta（sam3d voxel ↔ sam3d meta，铁律：不混朝向）。
    _meta_name = {
        'legacy': 'object_meta.json',
        'sam3d_posY': 'object_meta_sam3d_posY.json',
        'sam3d_negY': 'object_meta_sam3d_negY.json',
        'sam3d_oa': 'object_meta_sam3d_oa.json',
        'sam3d_oa_frontfix': 'object_meta_sam3d_oa_frontfix.json',
        'sam3d_oa_frontfix_o3d': 'object_meta_sam3d_oa_frontfix_o3d.json',
    }.get(args.voxel_source, 'object_meta.json')
    om = json.load(open(os.path.join(obj_dir, _meta_name)))
    K_orig = np.array([
        [cam0['intrinsics']['fx'], 0, cam0['intrinsics']['cx']],
        [0, cam0['intrinsics']['fy'], cam0['intrinsics']['cy']],
        [0, 0, 1.0],
    ])
    raw_mask = np.array(Image.open(os.path.join(obj_dir, 'masks', f'{_ref_frame}.png'))) > 0
    x0c, y0c, x1c, y1c = compute_crop_bbox(raw_mask, margin=1.2)
    K_eff_v0 = K_after_bbox_crop(K_orig, x0c, y0c, x1c, y1c, out_res=H)
    print(f'[infer] view 0 crop bbox = ({x0c:.0f}, {y0c:.0f}) - ({x1c:.0f}, {y1c:.0f})')
    print(f'[infer] view 0 K_eff (cam-meters, analytic) = fx={K_eff_v0[0,0]:.1f} '
          f'fy={K_eff_v0[1,1]:.1f} cx={K_eff_v0[0,2]:.1f} cy={K_eff_v0[1,2]:.1f}')

    # View-0 camera matrices (OpenGL → OpenCV).
    _flip = np.diag([1, -1, -1, 1]).astype(np.float64)
    w2c_gl_np = np.array(cam0['extrinsics'], dtype=np.float64)
    c2w_gl_np = np.linalg.inv(w2c_gl_np)
    c2w_cv_np = c2w_gl_np @ _flip
    w2c_cv_np = np.linalg.inv(c2w_cv_np)
    max_extent = float(om['world_bbox_meters']['max_extent'])

    # The pointmap is ALWAYS in "shifted" cam-meters (the +0.5 NOCS offset goes through
    # w2c_0_for_pm = w2c_0_meters @ inv(T_m2n)). To project any point from this frame to
    # pixels, we must subtract this shift to get true cam-meters.
    pointmap_shift_cam = w2c_cv_np[:3, :3] @ np.array([0.5 * max_extent] * 3, dtype=np.float64)

    # Determine whether the dataset used the canonical-frame path for w2c_0_nocs (batch['w2c']).
    # When canonical frame: batch['w2c'] = w2c_0_meters @ T_NOCS_to_world
    #   → maps NOCS [0,1] to TRUE cam-meters (no shift)
    #   → inv(norm_T) @ final_T @ NOCS = true cam-meters → project directly
    # When old path: batch['w2c'] = w2c_0_meters @ inv(T_m2n)
    #   → maps NOCS [0,1] to SHIFTED cam-meters (has +0.5*max_extent offset)
    #   → inv(norm_T) @ final_T @ NOCS = shifted cam-meters → subtract shift to project
    use_canonical_frame = ('T_obj_world_hyp_zup' in om and 'meters_per_asset_unit' in om)
    print(f'[infer] use_canonical_frame={use_canonical_frame}, pointmap_shift_cam={pointmap_shift_cam}')

    def to_cam_meters_view0(verts_doubly_norm):
        """Doubly-normalized coords → true cam-meters (view-0) for projection."""
        verts_h = np.concatenate([verts_doubly_norm, np.ones((len(verts_doubly_norm), 1))], axis=1)
        cam_coords = (inv_norm_T @ verts_h.T).T[:, :3]
        if use_canonical_frame:
            # inv(norm_T) @ norm_T @ w2c_canonical @ NOCS = true cam already
            return cam_coords
        else:
            # inv(norm_T) gives shifted cam → subtract shift to get true cam
            return cam_coords - pointmap_shift_cam[None, :]
    # [removed] view-0 pred/gt-pose scatter projection (depended on compose_final_T).

    # ─── all-view RGB + GT mask reference panel ──────────────────────────
    fig, axes = plt.subplots(2, args.num_views, figsize=(4.5 * args.num_views, 9))
    if args.num_views == 1:
        axes = axes[:, None]
    for vidx in range(args.num_views):
        img_v = (batch['image'][0, vidx].cpu().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
        mask_v = (batch['mask'][0, vidx, 0].cpu().numpy() > 0.5)
        _fr = view_indices[vidx]
        axes[0, vidx].imshow(img_v); axes[0, vidx].set_title(f'frame {_fr} RGB'); axes[0, vidx].axis('off')
        axes[1, vidx].imshow(img_v); axes[1, vidx].imshow(mask_v.astype(float), alpha=0.4, cmap='Greens')
        axes[1, vidx].set_title(f'frame {_fr} + GT mask'); axes[1, vidx].axis('off')
    plt.tight_layout()
    out = os.path.join(args.out_dir, 'all_views_rgb.png')
    plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
    print(f'[infer] saved {out}')

    # ─── per-view filled-mesh overlay (like a paper figure) ─────────────────
    # For each view, transform the predicted mesh into that view's true cam-meters frame, then
    # rasterise the triangles on top of the RGB image. Order back-to-front by average Z and
    # alpha-blend so far-away triangles show through closer ones.
    from matplotlib.collections import PolyCollection

    _fisheye_ray_cache = {}
    _fisheye_tree_cache = {}

    def camera_ray_lut(camera):
        if str(camera.get('camera_model', '')).upper() != 'FISHEYE624':
            return None
        ray_path = Path(camera['ray_lut_path'])
        if not ray_path.is_absolute():
            ray_path = Path(obj_dir) / ray_path
        key = str(ray_path.resolve())
        if key not in _fisheye_ray_cache:
            _fisheye_ray_cache[key] = np.load(ray_path).astype(np.float32)
        return _fisheye_ray_cache[key]

    def render_mesh_overlay(ax, img_rgb, verts_cam_N, faces, K_eff_N, alpha=0.45,
                            cmap_name='viridis', solid_color=None, ray_lut=None):
        """solid_color=None → 按深度着色(旧);给 (r,g,b) → 实心法线着色(与三方投影统一)。"""
        ax.imshow(img_rgb)
        if len(verts_cam_N) == 0 or len(faces) == 0:
            ax.axis('off')
            return
        # Project all vertices. Native FISHEYE624 uses the exact per-pixel ray
        # table; K_eff_N remains the legacy pinhole path.
        if ray_lut is not None:
            from scipy.spatial import cKDTree
            tree_key = id(ray_lut)
            if tree_key not in _fisheye_tree_cache:
                _fisheye_tree_cache[tree_key] = cKDTree(
                    np.asarray(ray_lut, np.float32).reshape(-1, 3))
            radius = np.linalg.norm(verts_cam_N, axis=1)
            directions = verts_cam_N / np.clip(radius[:, None], 1e-8, None)
            angular_proxy, pixel_index = _fisheye_tree_cache[tree_key].query(
                directions, workers=-1)
            in_front = (radius > 1e-4) & (angular_proxy < 0.02)
            uv = np.full((len(verts_cam_N), 2), np.nan)
            uv[in_front, 0] = pixel_index[in_front] % ray_lut.shape[1]
            uv[in_front, 1] = pixel_index[in_front] // ray_lut.shape[1]
            Z = radius
        else:
            Z = verts_cam_N[:, 2]
            in_front = Z > 1e-4
            uv = np.full((len(verts_cam_N), 2), np.nan)
            uv[in_front, 0] = K_eff_N[0, 0] * verts_cam_N[in_front, 0] / Z[in_front] + K_eff_N[0, 2]
            uv[in_front, 1] = K_eff_N[1, 1] * verts_cam_N[in_front, 1] / Z[in_front] + K_eff_N[1, 2]
        # filter faces: all 3 verts must be in front
        face_in_front = in_front[faces].all(axis=1)
        good_faces = faces[face_in_front]
        if len(good_faces) == 0:
            ax.axis('off')
            return
        # face uv triangles: (F, 3, 2)
        tri_uv = uv[good_faces]
        # average Z per face for depth ordering + colour
        face_z = Z[good_faces].mean(axis=1)
        # sort back-to-front (largest Z first)
        order = np.argsort(-face_z)
        if solid_color is not None:
            # 实心法线着色（与 cmp3way_project_mv 统一）
            tri3 = verts_cam_N[good_faces]                                            # (F,3,3)
            nrm = np.cross(tri3[:, 1] - tri3[:, 0], tri3[:, 2] - tri3[:, 0])
            nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
            light = np.array([0.3, 0.4, -1.0]); light /= np.linalg.norm(light)
            shade = np.clip(np.abs(nrm @ light), 0, 1) * 0.6 + 0.4
            colors = np.clip(np.array(solid_color)[None] * shade[:, None], 0, 1)[order]
        else:
            face_z_sorted = face_z[order]
            z_norm = (face_z_sorted - face_z_sorted.min()) / max(face_z_sorted.max() - face_z_sorted.min(), 1e-6)
            colors = matplotlib.colormaps[cmap_name](1.0 - z_norm)                    # closer = lighter
        tri_uv = tri_uv[order]
        pc = PolyCollection(tri_uv, facecolors=colors, edgecolors='none', alpha=alpha)
        ax.add_collection(pc)
        ax.set_xlim(0, img_rgb.shape[1])
        ax.set_ylim(img_rgb.shape[0], 0)
        ax.axis('off')

    pred_faces = np.asarray(pred_mesh.faces)
    print(f'[infer] mesh: {len(pred_mesh.vertices)} verts, {len(pred_faces)} faces')

    # [removed] CROPPED per-view pred-mesh @ gt-pose overlay (depended on compose_final_T).

    # ─── correct world projection (canonical.glb based) ─────────────────────
    # The dataset's pose chain bakes in the *inflated* world_bbox_meters.max_extent (1.30 m for
    # ROTEL, vs the real ~0.42 m), so the predicted pose mis-scales the mesh by ~3×. For a
    # visually correct overlay we bypass the model's pose and use:
    #   canonical.glb (asset units) → world meters via world_pose.npy + meters_per_asset_unit
    #   → cam meters via cameras/{vidx}.json's w2c (OpenGL→OpenCV flip)
    #   → pixels via the camera's K (no crop).
    # We use canonical.glb instead of the predicted voxel because IoU(pred, gt voxel) ≈ 0.99,
    # so the canonical mesh and the predicted mesh are visually indistinguishable.
    # [2026-06-16] GT world pose 来自与 voxel **同源**的 meta 的 T_obj_world_hyp_zup
    # （sam3d voxel ↔ sam3d meta，铁律：绝不混 canonical.glb 旧朝向与 sam3d transform）。
    # GT 参考图改用 **GT sam3d voxel**（occ_gt，sam3d NOCS 帧）而非 canonical.glb mesh，
    # 走与 pred overlay 完全相同的 NOCS→world 链（pitch + T_world_m），保证同源不混朝向。
    if ('T_obj_world_hyp_zup' in om) and ('meters_per_asset_unit' in om):
        T_obj_world_au = np.asarray(om['T_obj_world_hyp_zup'], dtype=np.float64)            # sam3d 朝向: canonical_hyp(au) → world_hyp(t in au)
        m_per_unit = float(om['meters_per_asset_unit'])
        v_pitch = float(om['voxel_pitch_asset_units'])
        grid_extent_asset = 64.0 * v_pitch
        # [2026-06-20] bbox-centered voxel (sam3d_oa_frontfix_o3d) 的 grid 中心偏移；
        # 与 dataset.py:1160-1162 (T_NOCS_to_can_asset 的平移 = -0.5*grid + v_center) 一致。
        # 对 origin-centered voxel 此项≈0，向后兼容。
        v_center_asset = np.asarray(om.get('voxel_canonical_center_asset', [0.0, 0.0, 0.0]),
                                    dtype=np.float64)
        T_world_m = T_obj_world_au.copy()
        T_world_m[:3, 3] *= m_per_unit                                                      # t: asset units → meters
        print(f'[infer] (sam3d meta) m_per_unit = {m_per_unit:.6f}, pitch = {v_pitch:.4f}, '
              f'T_obj_world trans(au) = {T_obj_world_au[:3, 3]}')

        def nocs05_to_world(verts_nocs05):
            """NOCS_05[0,1]³ (sam3d Z-up canonical) → world meters，与 dataset T_NOCS_to_world 同链。"""
            verts_can_asset = (verts_nocs05 - 0.5) * grid_extent_asset + v_center_asset[None, :]
            verts_can_hyp_m = verts_can_asset * m_per_unit
            return (T_world_m[:3, :3] @ verts_can_hyp_m.T).T + T_world_m[:3, 3]

        def overlay_voxel_allviews(verts_nocs05, faces, out_name, title, cmap):
            """把 NOCS voxel mesh 经 GT world pose 投到所有视角 RGB。"""
            verts_world = nocs05_to_world(verts_nocs05)
            fig, axes = plt.subplots(2, args.num_views, figsize=(5 * args.num_views, 8))
            if args.num_views == 1:
                axes = axes[:, None]
            for pos, vidx in enumerate(view_indices):
                img_v_raw = np.array(Image.open(os.path.join(obj_dir, 'images', f'{vidx}.jpg')))
                cam_v = json.load(open(os.path.join(obj_dir, 'cameras', f'{vidx}.json')))
                K_v_orig = np.array([
                    [cam_v['intrinsics']['fx'], 0, cam_v['intrinsics']['cx']],
                    [0, cam_v['intrinsics']['fy'], cam_v['intrinsics']['cy']],
                    [0, 0, 1.0],
                ])
                w2c_cv_v = np.linalg.inv(np.linalg.inv(np.array(cam_v['extrinsics'], dtype=np.float64)) @ _flip)
                verts_h = np.concatenate([verts_world, np.ones((len(verts_world), 1))], axis=1)
                verts_cam_v = (w2c_cv_v @ verts_h.T).T[:, :3]
                axes[0, pos].imshow(img_v_raw); axes[0, pos].set_title(f'frame {vidx} RGB'); axes[0, pos].axis('off')
                render_mesh_overlay(
                    axes[1, pos], img_v_raw, verts_cam_v, faces, K_v_orig,
                    alpha=0.7, cmap_name=cmap, ray_lut=camera_ray_lut(cam_v))
                axes[1, pos].set_title(f'frame {vidx} + {title}')
            plt.tight_layout()
            out = os.path.join(args.out_dir, out_name)
            plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
            print(f'[infer] saved {out}')

        # GT 参考图：GT sam3d voxel + GT world pose（与训练 global_ss 同源）
        gt_mesh_voxel = occ_to_mesh(gt_voxel_np.astype(bool))
        if gt_mesh_voxel is not None and len(gt_mesh_voxel.vertices) > 0:
            overlay_voxel_allviews(np.asarray(gt_mesh_voxel.vertices) / 64.0,
                                   np.asarray(gt_mesh_voxel.faces),
                                   'all_views_gt_voxel_overlay.png',
                                   'GT voxel @ GT world pose', 'spring')

        # ─── PRED voxel + GT world pose overlay（剥离 pose 误差，只看 shape）──────
        # 与 GT overlay 完全相同的 NOCS→world 链，仅把 GT voxel 换成 pred voxel。
        pred_mesh_voxel = pred_mesh if pred_mesh_is_watertight else occ_to_mesh(occ_pred_np)
        if pred_mesh_voxel is not None and len(pred_mesh_voxel.vertices) > 0:
            _vv = np.asarray(pred_mesh_voxel.vertices)
            verts_nocs05_pred = _vv if pred_mesh_is_watertight else _vv / 64.0   # [0,1] sam3d Z-up
            overlay_voxel_allviews(verts_nocs05_pred, np.asarray(pred_mesh_voxel.faces),
                                   'all_views_pred_mesh_overlay.png',
                                   'PRED voxel @ GT world pose', 'viridis')

        # ─── PREDICTED mesh + PRED pose-head overlay (use_pose_head mode) ─────
        # [restored 2026-05-28] Use the SAME full-chain inversion as the GT-pose overlay:
        #   verts_doubly_norm = final_T_pred @ verts_nocs05_homo
        #   verts_cam = inv_norm_T @ verts_doubly_norm  (via to_cam_meters_view0)
        # final_T_pred is built from ret['translation'/'6drotation_normalized'/'scale'] —
        # the MV-SAM3D-trained pose head's outputs. This matches what stage1's inference did
        # (it used compose_final_T + inv_norm_T) and avoids the frame-mixed pose_decoder path.
        try:
            from pytorch3d.transforms import rotation_6d_to_matrix
        except ImportError:
            rotation_6d_to_matrix = None

        # ROTATION_6D MEAN/STD from training_pipeline_pointmap.py (un-normalize 6drot output)
        _R6D_MEAN = torch.tensor([-0.06366084883674913, 0.008438224692279752,
                                  0.00017084786438302483, 0.0007126610473540038,
                                  -0.0030916726538816417, 0.5166093753457688])
        _R6D_STD = torch.tensor([0.6656971967514863, 0.6787012271867754,
                                 0.30345010594844524, 0.4394504420678794,
                                 0.39817973931717104, 0.6176286868761914])

        if args.use_pose_head and rotation_6d_to_matrix is not None:
            # Build final_T_pred from the MV-SAM3D pose head's outputs (= ret modalities)
            rot6d_norm = ret['6drotation_normalized'][0, 0].float().cpu()                  # (6,)
            scale_log  = ret['scale'][0, 0].float().cpu()                                  # (3,)
            trans      = ret['translation'][0, 0].float().cpu()                            # (3,)
            rot6d = rot6d_norm * _R6D_STD + _R6D_MEAN
            R_head = rotation_6d_to_matrix(rot6d.unsqueeze(0))[0].numpy()                  # (3,3) cols=b1,b2,b3
            s_head = torch.exp(scale_log).numpy()                                          # (3,)
            t_head = trans.numpy()                                                         # (3,)  raw translation (no whitening)
            print(f'[infer] pose_head (compose_final_T): scale={s_head}, t={t_head}, R first row={R_head[0]}')

            # 4x4 final_T (column-vector convention): [R*diag(s)  t; 0 0 0 1]
            final_T_pred = np.eye(4, dtype=np.float64)
            final_T_pred[:3, :3] = R_head * s_head[None, :]                                # scale each column
            final_T_pred[:3, 3]  = t_head

            # [2026-06-20] 统一 pose 误差导出（lora & pretrained 都算）：用 actual_final_T_gt
            # = norm_T @ w2c（数据派生真值，与模型无关）当 GT，分解 R/s/t 比预测。这样官方权重
            # （gt_latent=None）也能拿到 pose 误差，做公平对比。写 pose_error.json 供聚合。
            def _decompose_final_T(M):
                A = np.asarray(M, dtype=np.float64)[:3, :3]
                s = np.linalg.norm(A, axis=0)                       # 每列范数 = 各轴 scale
                R = A / np.clip(s, 1e-9, None)[None, :]
                return R, s, np.asarray(M, dtype=np.float64)[:3, 3]
            try:
                _Rp, _sp, _tp = _decompose_final_T(final_T_pred)
                _Rg, _sg, _tg = _decompose_final_T(actual_final_T_gt)
                _Rrel = _Rp.T @ _Rg
                _rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(_Rrel) - 1) / 2, -1, 1))))
                _scale_ratio = float(np.mean(_sp) / max(np.mean(_sg), 1e-9))
                _trans_l2 = float(np.linalg.norm(_tp - _tg))
                pose_err = {
                    'rotation_deg_err': _rot_deg,
                    'scale_pred_mean': float(np.mean(_sp)),
                    'scale_gt_mean': float(np.mean(_sg)),
                    'scale_ratio_pred_over_gt': _scale_ratio,
                    'trans_l2_err': _trans_l2,
                    't_pred': _tp.tolist(), 't_gt': _tg.tolist(),
                    'mode': 'pretrained' if use_pretrained_only else 'lora',
                }
                with open(os.path.join(args.out_dir, 'pose_error.json'), 'w') as f:
                    json.dump(pose_err, f, indent=2)
                print(f'[infer] pose_error vs (norm_T@w2c): rot={_rot_deg:.1f}deg '
                      f'scale_ratio={_scale_ratio:.2f} trans_l2={_trans_l2:.3f}')
            except Exception as e:
                print(f'[infer] pose_error export failed: {e}')

            # Also compute GT (from gt_latent) for full pose_comparison.txt
            final_T_gt = None; R_gt = s_gt = t_gt = None
            if gt_latent is not None and '6drotation_normalized' in gt_latent:
                rot6d_norm_gt = gt_latent['6drotation_normalized'][0, 0].float().cpu()
                rot6d_gt = rot6d_norm_gt * _R6D_STD + _R6D_MEAN
                R_gt = rotation_6d_to_matrix(rot6d_gt.unsqueeze(0))[0].numpy()
                s_gt = torch.exp(gt_latent['scale'][0, 0].float().cpu()).numpy()
                t_gt = gt_latent['translation'][0, 0].float().cpu().numpy()    # raw translation (no whitening)
                final_T_gt = np.eye(4, dtype=np.float64)
                final_T_gt[:3, :3] = R_gt * s_gt[None, :]
                final_T_gt[:3, 3]  = t_gt

                # [DIAGNOSTIC] compare reconstructed final_T_gt vs actual_final_T_gt
                _diff = np.abs(final_T_gt - actual_final_T_gt)
                print('[DIAG] reconstructed final_T_gt:')
                print(final_T_gt)
                print('[DIAG] actual final_T_gt (norm_T @ w2c):')
                print(actual_final_T_gt)
                print(f'[DIAG] max abs diff (recon vs actual)        = {_diff.max():.6f}')
                print(f'[DIAG] max abs diff in rotation block [:3,:3] = {_diff[:3, :3].max():.6f}')
                print(f'[DIAG] max abs diff in translation [:3, 3]    = {_diff[:3, 3].max():.6f}')

                # [DIAGNOSTIC] compare predicted vs actual GT
                _diff_pred = np.abs(final_T_pred - actual_final_T_gt)
                print(f'[DIAG] max abs diff (final_T_pred vs actual)  = {_diff_pred.max():.6f}')
                print(f'[DIAG] (pred vs actual) row 2 (depth): {final_T_pred[2] - actual_final_T_gt[2]}')

                if args.use_actual_pose:
                    print('[DIAG] *** USING actual_final_T_gt INSTEAD of final_T_pred for projection ***')
                    final_T_pred = actual_final_T_gt.copy()
            # Append full pose info to pose_comparison.txt (stage1-style format)
            try:
                pc_path = os.path.join(args.out_dir, 'pose_comparison.txt')
                with open(pc_path, 'a') as f:
                    f.write('\n=== pose recovery (predicted vs ground-truth) ===\n\n')
                    f.write(f'R_pred:\n{R_head}\n\n')
                    if R_gt is not None: f.write(f'R_gt:\n{R_gt}\n\n')
                    f.write(f's_pred: {s_head}\n')
                    if s_gt is not None: f.write(f's_gt:   {s_gt}\n\n')
                    f.write(f't_pred: {t_head}\n')
                    if t_gt is not None: f.write(f't_gt:   {t_gt}\n\n')
                    f.write(f'final_T_pred:\n{final_T_pred}\n\n')
                    if final_T_gt is not None: f.write(f'final_T_gt:\n{final_T_gt}\n')
                print(f'[infer] appended full pose info to pose_comparison.txt')
            except Exception as e:
                print(f'[infer] could not append pose to pose_comparison.txt: {e}')

            pred_mesh_voxel = pred_mesh if pred_mesh_is_watertight else occ_to_mesh(occ_pred_np)
            if pred_mesh_voxel is None or len(pred_mesh_voxel.vertices) == 0:
                print(f'[infer] pose_head overlay: predicted shape is empty, skipping overlay')
                pred_mesh_voxel = None
                verts_nocs05 = None
                shape_faces = None
            else:
                _vv = np.asarray(pred_mesh_voxel.vertices)
                verts_nocs05 = _vv if pred_mesh_is_watertight else _vv / 64.0              # (V,3) ∈ [0,1]
                shape_faces = np.asarray(pred_mesh_voxel.faces)
            shape_label = 'PRED'

            if verts_nocs05 is not None:
                # NOCS [0,1] --final_T_pred--> doubly-norm cam --inv_norm_T--> true cam-meters
                verts_h = np.concatenate([verts_nocs05, np.ones((len(verts_nocs05), 1))], axis=1)
                verts_doubly_norm = (final_T_pred @ verts_h.T).T[:, :3]
                verts_cam_view0_true = to_cam_meters_view0(verts_doubly_norm)
                print(f'[infer] pose application: final_T_pred -> inv(norm_T) (correct full-chain)')

                # 2-row panel: RGB / mesh @ pose_head
                fig, axes = plt.subplots(2, args.num_views, figsize=(5 * args.num_views, 8))
                if args.num_views == 1:
                    axes = axes[:, None]
                _frame_overlays = []  # 每帧 (img, verts_view, faces, K, vidx) → 干净实心单面板
                for pos, vidx in enumerate(view_indices):
                    img_v_raw = np.array(Image.open(os.path.join(obj_dir, 'images', f'{vidx}.jpg')))
                    cam_v = json.load(open(os.path.join(obj_dir, 'cameras', f'{vidx}.json')))
                    K_v_orig = np.array([
                        [cam_v['intrinsics']['fx'], 0, cam_v['intrinsics']['cx']],
                        [0, cam_v['intrinsics']['fy'], cam_v['intrinsics']['cy']],
                        [0, 0, 1.0],
                    ])
                    w2c_gl_v = np.array(cam_v['extrinsics'], dtype=np.float64)
                    c2w_gl_v = np.linalg.inv(w2c_gl_v)
                    c2w_cv_v = c2w_gl_v @ _flip
                    w2c_cv_v = np.linalg.inv(c2w_cv_v)

                    def to_view_v(verts_cam_view0):
                        # final_T_pred / batch['w2c'] live in the dataset's PyTorch3D
                        # camera frame because dataset.py left-multiplies w2c by
                        # diag(-1,-1,1,1). Camera intrinsics, raw RGB and cameras/*.json
                        # are OpenCV-frame, so convert P3D cam -> OpenCV cam before
                        # going through c2w_cv / w2c_cv_v. Missing this sign flip makes
                        # the pose-head overlay look badly shifted/flipped even when the
                        # predicted pose matrix is numerically close to GT.
                        p3d_to_cv = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float64)
                        verts_h = np.concatenate([verts_cam_view0, np.ones((len(verts_cam_view0), 1))], axis=1)
                        verts_cam0_cv = (p3d_to_cv @ verts_h.T).T
                        verts_world = (c2w_cv_np @ verts_cam0_cv.T).T[:, :3]
                        verts_world_h = np.concatenate([verts_world, np.ones((len(verts_world), 1))], axis=1)
                        return (w2c_cv_v @ verts_world_h.T).T[:, :3]

                    axes[0, pos].imshow(img_v_raw); axes[0, pos].set_title(f'frame {vidx} RGB'); axes[0, pos].axis('off')
                    ray_lut_v = camera_ray_lut(cam_v)
                    render_mesh_overlay(axes[1, pos], img_v_raw, to_view_v(verts_cam_view0_true),
                                        shape_faces, K_v_orig, alpha=0.7,
                                        cmap_name='inferno', ray_lut=ray_lut_v)
                    axes[1, pos].set_title(f'frame {vidx} + {shape_label} mesh @ pose_head')
                    _frame_overlays.append((
                        img_v_raw, to_view_v(verts_cam_view0_true), shape_faces,
                        K_v_orig, ray_lut_v, vidx))
                plt.tight_layout()
                out = os.path.join(args.out_dir, 'all_views_pred_mesh_pose_head_overlay.png')
                plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
                print(f'[infer] saved {out}')

                # 每帧一份干净实心单面板（无标题/坐标轴）→ 三方对比图底栏(多帧)
                _oc = getattr(args, 'overlay_color', None)
                _oc = tuple(float(x) for x in _oc.split(',')) if _oc else (0.62, 0.69, 0.86)
                for _fi, (_imgf, _vertsf, _facesf, _Kf, _rayf, _vidxf) in enumerate(_frame_overlays):
                    figf, axf = plt.subplots(1, 1, figsize=(6, 6 * _imgf.shape[0] / _imgf.shape[1]))
                    render_mesh_overlay(
                        axf, _imgf, _vertsf, _facesf, _Kf, alpha=0.85,
                        solid_color=_oc, ray_lut=_rayf)
                    axf.axis('off')
                    outf = os.path.join(args.out_dir, f'scene_overlay_f{_vidxf}.png')
                    figf.savefig(outf, dpi=130, bbox_inches='tight', pad_inches=0); plt.close(figf)
                    rotate_saved_for_display(outf)
                    if _fi == 0:   # 参考帧 back-compat 名字
                        figf2, axf2 = plt.subplots(1, 1, figsize=(6, 6 * _imgf.shape[0] / _imgf.shape[1]))
                        render_mesh_overlay(
                            axf2, _imgf, _vertsf, _facesf, _Kf, alpha=0.85,
                            solid_color=_oc, ray_lut=_rayf)
                        axf2.axis('off')
                        ref_out = os.path.join(args.out_dir, 'scene_overlay_ref.png')
                        figf2.savefig(ref_out, dpi=130, bbox_inches='tight', pad_inches=0); plt.close(figf2)
                        rotate_saved_for_display(ref_out)
                    print(f'[infer] saved {outf} (clean solid overlay, frame {_vidxf})')

            # log pose_head outputs to file
            with open(os.path.join(args.out_dir, 'pose_head_output.txt'), 'w') as f:
                f.write(f'pose head output (compose_final_T frame, view-0 doubly-normalized):\n')
                f.write(f'  translation = {t_head}\n  scale = {s_head}\n')
                f.write(f'  R (cols = b1,b2,b3 from rotation_6d):\n{R_head}\n')
                f.write(f'  final_T_pred (4x4, col-vec):\n{final_T_pred}\n')

            # ─── XYZ HEAD pose (computed from ret['shape'][:, :, 8:16]) ─────
            # The xyz head is the last 8 channels of the shape latent. It decodes to a per-voxel
            # 3D coord field (1, 3, 64, 64, 64), where each occupied voxel gets a predicted xyz
            # position in the dataset's doubly-normalized cam frame. Fit (s, o) so
            #   NOCS_phys * s + o ≈ predicted_xyz(voxel)
            # → scale_from_xyz = 1/s, translation_from_xyz = o.
            # This is OFTEN more accurate than pose_head because the xyz head sees per-voxel
            # correspondences (least-squares averaged) instead of regressing a single global pose.
            if not use_pretrained_only and ret['shape'].shape[-1] >= 16 and pred_mesh_voxel is not None:
                # Load ss_decoder_xyz weights
                ss_decoder_xyz_path = "/root/jiahao/code/trellis1-VAE/outputs/ss_dense_mv_xyz_v0/ckpts/decoder_step0020000.pt"
                if os.path.exists(ss_decoder_xyz_path):
                    ss_decoder_xyz = SparseStructureDecoderXYZ(
                        out_channels=3,
                        latent_channels=8,
                        num_res_blocks=2,
                        num_res_blocks_middle=2,
                        channels=[512, 128, 32],
                    ).to(device).eval()
                    dec_states = torch.load(ss_decoder_xyz_path, map_location='cpu')
                    ss_decoder_xyz.load_state_dict(dec_states, strict=True)

                    with torch.no_grad():
                        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                            xyz_latent_t = ret['shape'][:, :, 8:16].float()              # (1, 4096, 8)
                            xyz_coord = ss_decoder_xyz(
                                xyz_latent_t.permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16)
                            )                                                            # (1, 3, 64, 64, 64)

                    # Sample at predicted occupancy voxels (from earlier occ_pred)
                    occ_pred_t = torch.from_numpy(occ_pred_np).to(device)                 # (64, 64, 64)
                    pred_coords = torch.nonzero(occ_pred_t > 0.5, as_tuple=False).float() # (M, 3) in [0, 64]
                    if len(pred_coords) > 0:
                        xyz_at_voxels = xyz_coord[0, :,
                                                  pred_coords[:, 0].long(),
                                                  pred_coords[:, 1].long(),
                                                  pred_coords[:, 2].long()].T.float()    # (M, 3)
                        nocs_phys_at_voxels = (pred_coords + 0.5) / 64.0 - 0.5            # (M, 3) ∈ [-0.5, 0.5]
                        # compute_scale_offset (replicated from inference_pipeline_pointmap):
                        c1 = nocs_phys_at_voxels.mean(dim=0)
                        c2 = xyz_at_voxels.mean(dim=0)
                        p1c = nocs_phys_at_voxels - c1
                        p2c = xyz_at_voxels - c2
                        s_xyz = ((p1c * p2c).sum() / (p1c * p1c).sum()).item()
                        o_xyz = (c2 - s_xyz * c1).cpu().numpy()                          # (3,) doubly-norm cam
                        print(f'[infer] xyz_head: s={s_xyz:.4f}, o={o_xyz} (doubly-norm cam frame)')

                        # Convert mesh: NOCS_phys → doubly-norm via (NOCS_phys * s + o)
                        # Voxel is already in HyperSim Z-up (no R_COORD needed).
                        verts_nocs_phys_for_xyz = verts_nocs05 - 0.5
                        verts_doubly_norm = verts_nocs_phys_for_xyz * s_xyz + o_xyz[None, :]
                        # doubly-norm → true cam-meters via inv(norm_T)
                        verts_true_cam_xyz = to_cam_meters_view0(verts_doubly_norm)

                        # render panel: RGB / mesh@pose_head / mesh@xyz_head
                        fig, axes = plt.subplots(3, args.num_views, figsize=(5 * args.num_views, 12))
                        if args.num_views == 1:
                            axes = axes[:, None]
                        for pos, vidx in enumerate(view_indices):
                            img_v_raw = np.array(Image.open(os.path.join(obj_dir, 'images', f'{vidx}.jpg')))
                            cam_v = json.load(open(os.path.join(obj_dir, 'cameras', f'{vidx}.json')))
                            K_v_orig = np.array([
                                [cam_v['intrinsics']['fx'], 0, cam_v['intrinsics']['cx']],
                                [0, cam_v['intrinsics']['fy'], cam_v['intrinsics']['cy']],
                                [0, 0, 1.0],
                            ])
                            w2c_gl_v = np.array(cam_v['extrinsics'], dtype=np.float64)
                            c2w_gl_v = np.linalg.inv(w2c_gl_v)
                            c2w_cv_v = c2w_gl_v @ _flip
                            w2c_cv_v = np.linalg.inv(c2w_cv_v)

                            def to_view_v(verts_cam_view0):
                                verts_h = np.concatenate([verts_cam_view0, np.ones((len(verts_cam_view0), 1))], axis=1)
                                verts_world = (c2w_cv_np @ verts_h.T).T[:, :3]
                                verts_world_h = np.concatenate([verts_world, np.ones((len(verts_world), 1))], axis=1)
                                return (w2c_cv_v @ verts_world_h.T).T[:, :3]

                            axes[0, pos].imshow(img_v_raw); axes[0, pos].set_title(f'frame {vidx} RGB'); axes[0, pos].axis('off')
                            ray_lut_v = camera_ray_lut(cam_v)
                            render_mesh_overlay(
                                axes[1, pos], img_v_raw, to_view_v(verts_cam_view0_true),
                                shape_faces, K_v_orig, alpha=0.7,
                                cmap_name='inferno', ray_lut=ray_lut_v)
                            axes[1, pos].set_title(f'frame {vidx} + mesh @ pose_head')
                            render_mesh_overlay(
                                axes[2, pos], img_v_raw, to_view_v(verts_true_cam_xyz),
                                shape_faces, K_v_orig, alpha=0.7,
                                cmap_name='cool', ray_lut=ray_lut_v)
                            axes[2, pos].set_title(f'frame {vidx} + mesh @ xyz_head (s={1/s_xyz:.2f}, o={o_xyz.round(2)})')
                        plt.tight_layout()
                        out = os.path.join(args.out_dir, 'all_views_pose_head_vs_xyz_head.png')
                        plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
                        print(f'[infer] saved {out}')

                        with open(os.path.join(args.out_dir, 'pose_head_output.txt'), 'a') as f:
                            f.write(f'\n\nXYZ head fit (doubly-norm cam frame):\n')
                            f.write(f'  s = {s_xyz}\n  o = {o_xyz}\n  scale_from_xyz (1/s) = {1/s_xyz}\n')
                else:
                    print(f'[infer] ss_decoder_xyz checkpoint not found at {ss_decoder_xyz_path}, skipping xyz_head')
    else:
        print(f'[infer] canonical.glb or world_pose.npy missing — skipping correct projection')

    # [removed] all_views_mesh_overlay.png (compose_final_T pred-pose projection) and the
    # doubly-normalized 3D-scatter alignment plot. The correct predicted-pose projection is
    # the official pose head: all_views_pred_mesh_pose_head_overlay.png (use_pose_head, above).

    print('[infer] done.')


if __name__ == '__main__':
    main()
