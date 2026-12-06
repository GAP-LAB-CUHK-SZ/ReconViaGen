"""GT-3D-free, scene-size & 3D-coverage adaptive Next-Best-View (NBV) selector for ANY indoor room.

Instead of hardcoding a fixed 8 or 12 views for every room (wasting tokens on tiny 6 m^2 bathrooms
while starving 20-40 m^2 offices, kitchens, and labs), this module:
  1. Backprojects clean training depth maps onto a 0.20 m 3D voxel grid (strictly GT-3D-free!).
  2. Filters out transparent-glass depth bleed via camera-connected 2D interior occupancy to measure
     the TRUE observed room floor area A_m2 and clean interior room_bounds.
  3. Computes per-camera visible 3D voxel sets, 8-way wall-azimuth × quadrant sectors, and observed
     object-anchor coverage (so wall cabinets and side alcoves are NEVER left in a blind spot).
  4. Runs greedy submodular Next-Best-View selection and stops AUTOMATICALLY once cumulative 3D
     surface coverage >= target_cov (default 0.92) and marginal voxel gain < min_gain (default 0.015),
     bounded by room-area-adaptive [K_min, K_max] (e.g. 6-10 for tiny rooms, 12-18 for medium rooms,
     18-24 for large multi-zone rooms).
  5. Splits selected views cleanly into balanced `review` and `detail` lists and supports paginated
     multi-board rendering (<= 6 views per board) so every tile stays crisp and legible.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label as cc_label


def estimate_manhattan_yaw_deg(
    candidate_frames: Sequence[str],
    cams: Dict[str, dict],
    depth_dir: Path,
    K_proj: np.ndarray,
    max_frames: int = 40,
) -> Tuple[float, float]:
    """Estimate dominant horizontal Manhattan wall yaw (degrees in [-45, 45]) strictly from training depth maps.

    Returns (yaw_deg, confidence) where rotating world points by R_z(-yaw_deg) aligns dominant walls
    and rectangular furniture with the canonical +/-X, +/-Y axes. Strictly GT-3D-free!
    """
    frames = [f for f in candidate_frames if f in cams and (depth_dir / f"{f}-z.png").is_file()]
    if not frames:
        return 0.0, 0.0
    stride = max(1, len(frames) // max_frames)
    fx, fy, cx, cy = float(K_proj[0, 0]), float(K_proj[1, 1]), float(K_proj[0, 2]), float(K_proj[1, 2])
    angles_all = []
    for f in frames[::stride]:
        dep = np.asarray(Image.open(depth_dir / f"{f}-z.png"), dtype=np.float32) * 0.001
        ph, pw = dep.shape[:2]
        step = max(4, min(pw, ph) // 96)
        z = dep[::step, ::step]
        if z.shape[0] < 4 or z.shape[1] < 4:
            continue
        ys = (np.arange(z.shape[0], dtype=np.float32) * step)[:, None]
        xs = (np.arange(z.shape[1], dtype=np.float32) * step)[None, :]
        X = (xs - cx) * z / fx
        Y = (ys - cy) * z / fy
        P = np.stack([X, Y, z], axis=-1)
        du = P[1:-1, 2:, :] - P[1:-1, :-2, :]
        dv = P[2:, 1:-1, :] - P[:-2, 1:-1, :]
        zc = z[1:-1, 1:-1]
        valid = (
            (zc > 0.45) & (zc < 5.5)
            & (z[1:-1, 2:] > 0.45) & (z[1:-1, :-2] > 0.45)
            & (z[2:, 1:-1] > 0.45) & (z[:-2, 1:-1] > 0.45)
            & (np.abs(du[..., 2]) < 0.14) & (np.abs(dv[..., 2]) < 0.14)
        )
        if valid.sum() < 40:
            continue
        n_cam = np.cross(du[valid], dv[valid])
        norms = np.linalg.norm(n_cam, axis=-1, keepdims=True)
        ok_n = norms[:, 0] > 1e-6
        if ok_n.sum() < 30:
            continue
        n_cam = n_cam[ok_n] / norms[ok_n]
        p_cam = P[1:-1, 1:-1][valid][ok_n]
        C = np.asarray(cams[f]["C"], dtype=np.float64)
        n_w = n_cam @ C[:3, :3].T
        p_w = p_cam @ C[:3, :3].T + C[:3, 3]
        # Keep vertical wall patches (|n_z| < 0.22, height 0.45..2.3m)
        wall = (np.abs(n_w[:, 2]) < 0.22) & (p_w[:, 2] >= 0.45) & (p_w[:, 2] <= 2.35)
        if wall.sum() < 20:
            continue
        ang = np.degrees(np.arctan2(n_w[wall, 1], n_w[wall, 0])) % 90.0
        angles_all.append(ang)
    if not angles_all:
        return 0.0, 0.0
    all_ang = np.concatenate(angles_all, axis=0)
    if len(all_ang) < 200:
        return 0.0, 0.0
    # 0.5-deg circular histogram over [0, 90) smoothed with a circular Gaussian (sigma=1.5 deg)
    n_bins = 180
    hist, _ = np.histogram(all_ang, bins=n_bins, range=(0.0, 90.0))
    # Circular convolution
    k_idx = np.arange(-9, 10)
    kern = np.exp(-0.5 * (k_idx / 3.0) ** 2)
    kern /= kern.sum()
    padded = np.concatenate([hist[-9:], hist, hist[:9]])
    smooth = np.convolve(padded, kern, mode="valid")
    peak_i = int(np.argmax(smooth))
    # Refine peak with local weighted circular mean within +/- 4 deg
    peak_deg = (peak_i + 0.5) * (90.0 / n_bins)
    diff = ((all_ang - peak_deg + 45.0) % 90.0) - 45.0
    inliers = np.abs(diff) <= 4.0
    conf = float(inliers.mean())
    if inliers.sum() < 50:
        return 0.0, 0.0
    refined = (peak_deg + float(np.median(diff[inliers]))) % 90.0
    if refined > 45.0:
        refined -= 90.0
    return round(float(refined), 2), round(conf, 3)


def estimate_interior_bounds_and_area(
    pts_all: np.ndarray,
    cam_positions: np.ndarray,
    cell_m: float = 0.25,
    pad_m: float = 0.25,
) -> Tuple[List[List[float]], float, np.ndarray]:
    """Compute glass-bleed-resistant interior room_bounds and floor area (m^2) from training depth points.

    Keeps the connected 2D horizontal occupancy component(s) that contain or directly border the
    camera trajectory (within 1.0 m), excluding isolated depth rays that shoot 2-4 m through
    transparent glass doors/windows into outer hallways or courtyards.
    """
    if len(pts_all) < 50:
        lo = np.round(pts_all.min(0), 3).tolist() if len(pts_all) else [0.0, 0.0, 0.0]
        hi = np.round(pts_all.max(0), 3).tolist() if len(pts_all) else [1.0, 1.0, 2.5]
        return [lo, hi], max(1.0, (hi[0] - lo[0]) * (hi[1] - lo[1])), np.ones(len(pts_all), dtype=bool)

    # Focus on structural interior height band for horizontal footprint
    z_lo_all, z_hi_all = np.percentile(pts_all[:, 2], [1, 99])
    z_min_clip = min(float(z_lo_all), 0.0)
    struct = (pts_all[:, 2] >= z_min_clip - 0.10) & (pts_all[:, 2] <= min(float(z_hi_all) + 0.1, 3.6))
    pts_s = pts_all[struct] if struct.sum() > 200 else pts_all

    # 2D occupancy grid over robust percentile span
    x0, y0 = np.percentile(pts_s[:, :2], 0.5, axis=0) - 0.5
    x1, y1 = np.percentile(pts_s[:, :2], 99.5, axis=0) + 0.5
    nx = max(4, int(math.ceil((x1 - x0) / cell_m)) + 1)
    ny = max(4, int(math.ceil((y1 - y0) / cell_m)) + 1)
    ix = np.clip(((pts_s[:, 0] - x0) / cell_m).astype(int), 0, nx - 1)
    iy = np.clip(((pts_s[:, 1] - y0) / cell_m).astype(int), 0, ny - 1)
    counts = np.zeros((nx, ny), dtype=np.int32)
    np.add.at(counts, (ix, iy), 1)

    # Also require cells to be within reasonable range of cameras OR densely connected to camera cells
    # Dense threshold: at least 6 points per 0.25x0.25m column (filters sparse glass-bleed rays)
    occ = counts >= max(4, int(len(pts_s) / max(1, (nx * ny) * 2.5)))
    occ = occ | (counts >= 8)

    # Mark camera footprint cells (dilated by 0.75 m = 3 cells so camera standing near glass connects to interior)
    cam_grid = np.zeros((nx, ny), dtype=bool)
    if len(cam_positions) > 0:
        cx = np.clip(((cam_positions[:, 0] - x0) / cell_m).astype(int), 0, nx - 1)
        cy = np.clip(((cam_positions[:, 1] - y0) / cell_m).astype(int), 0, ny - 1)
        cam_grid[cx, cy] = True
        cam_seed = binary_dilation(cam_grid, iterations=3)
    else:
        cam_seed = occ.copy()

    # Keep only dense occupancy connected to cameras, and also cap distance from camera hull to <= 3.2 m
    # unless supported by very high point density (>= 25 pts/cell, e.g. far solid wall in large room)
    lbl, ncc = cc_label(occ | cam_grid)
    keep_cc = np.zeros_like(occ)
    seed_labels = set(np.unique(lbl[cam_seed & (lbl > 0)]).tolist())
    for cid in seed_labels:
        keep_cc |= (lbl == cid)

    # Distance transform from camera cells to clip thin glass-bleed corridors leaking out through doorways/glass
    if len(cam_positions) > 0 and keep_cc.any():
        # For each occupied cell, check min XY distance to any camera
        gx_coords = x0 + (np.arange(nx) + 0.5) * cell_m
        gy_coords = y0 + (np.arange(ny) + 0.5) * cell_m
        ox_i, oy_i = np.where(keep_cc)
        cell_xy = np.stack([gx_coords[ox_i], gy_coords[oy_i]], axis=1)
        # Min distance to camera trajectory
        dmin_cam = np.min(np.linalg.norm(cell_xy[:, None, :] - cam_positions[None, :, :2], axis=-1), axis=1)
        # Allow up to 4.0 m from nearest camera if solid density, or 2.8 m if sparse (<20 pts)
        c_cnt = counts[ox_i, oy_i]
        # Compute 90th percentile density inside camera-near cells (<2.2m) to calibrate solid wall density
        near_cnt = c_cnt[dmin_cam <= 2.2]
        med_near = float(np.median(near_cnt)) if len(near_cnt) > 10 else 15.0
        valid_cell = (dmin_cam <= 2.4) | ((dmin_cam <= 4.2) & (c_cnt >= max(12, 0.35 * med_near))) | ((dmin_cam <= 6.5) & (c_cnt >= max(25, 0.70 * med_near)))
        clean_grid = np.zeros_like(keep_cc)
        clean_grid[ox_i[valid_cell], oy_i[valid_cell]] = True
        # Re-keep main CC connected to cameras
        lbl2, _ = cc_label(clean_grid | cam_grid)
        keep_cc = np.zeros_like(occ)
        for cid in np.unique(lbl2[cam_grid & (lbl2 > 0)]):
            keep_cc |= (lbl2 == cid)

    if keep_cc.sum() < 8:
        lo = np.round(np.percentile(pts_all, 1, axis=0), 3).tolist()
        hi = np.round(np.percentile(pts_all, 99, axis=0), 3).tolist()
        lo[2] = min(lo[2], 0.0)
        area = float(max(2.0, (hi[0] - lo[0]) * (hi[1] - lo[1])))
        return [lo, hi], round(area, 2), np.ones(len(pts_all), dtype=bool)

    # Dilate by 1 cell (0.25m) to include wall thicknesses cleanly
    keep_dil = binary_dilation(keep_cc, iterations=1)
    area_m2 = float(keep_cc.sum()) * (cell_m * cell_m)

    # Filter all points to interior footprint
    px_i = np.clip(((pts_all[:, 0] - x0) / cell_m).astype(int), 0, nx - 1)
    py_i = np.clip(((pts_all[:, 1] - y0) / cell_m).astype(int), 0, ny - 1)
    in_mask = keep_dil[px_i, py_i]
    pts_in = pts_all[in_mask] if in_mask.sum() > 200 else pts_all

    lo = np.percentile(pts_in, 1, axis=0)
    hi = np.percentile(pts_in, 99, axis=0)
    # Tightly clamp XY to occupied grid envelope + pad_m
    ox_k, oy_k = np.where(keep_cc)
    gx_lo = x0 + float(ox_k.min()) * cell_m - pad_m
    gx_hi = x0 + float(ox_k.max() + 1) * cell_m + pad_m
    gy_lo = y0 + float(oy_k.min()) * cell_m - pad_m
    gy_hi = y0 + float(oy_k.max() + 1) * cell_m + pad_m
    lo_out = [round(max(float(lo[0]), gx_lo), 3), round(max(float(lo[1]), gy_lo), 3), round(min(float(lo[2]), 0.0), 3)]
    hi_out = [round(min(float(hi[0]), gx_hi), 3), round(min(float(hi[1]), gy_hi), 3), round(float(hi[2]), 3)]
    return [lo_out, hi_out], round(max(2.0, area_m2), 2), in_mask


def select_adaptive_nbv_views(
    candidate_frames: Sequence[str],
    cams: Dict[str, dict],
    depth_dir: Path,
    K_proj: np.ndarray,
    anchors: Optional[List[dict]] = None,
    voxel_m: float = 0.22,
    target_cov: float = 0.94,
    min_marginal_gain: float = 0.012,
    k_min_override: Optional[int] = None,
    k_max_override: Optional[int] = None,
    max_depth_m: float = 7.0,
) -> Tuple[List[str], List[str], dict]:
    """Select an adaptive number of review + detail cameras via GT-3D-free 3D voxel & wall-sector NBV.

    Parameters
    ----------
    candidate_frames : clean upright training frames (already disjoint from `select` & `official`).
    cams : dict mapping frame stem -> {"C": 4x4 CV c2w, "pos": (3,), "fwd": (3,), "privacy": Path (opt)}.
    depth_dir : directory containing `<frame>-z.png` (uint16 mm depth maps).
    K_proj : 3x3 pinhole intrinsics matching `<frame>-z.png` resolution.
    anchors : optional list of dicts from `obs_anchors.json` (`id, label, lo, hi`).
    """
    frames = [f for f in candidate_frames if f in cams and (depth_dir / f"{f}-z.png").is_file()]
    if len(frames) <= 6:
        mid = max(1, len(frames) // 2)
        return frames[:mid], frames[mid:], {"mode": "fallback_few_frames", "k_selected": len(frames)}

    fx, fy, cx, cy = float(K_proj[0, 0]), float(K_proj[1, 1]), float(K_proj[0, 2]), float(K_proj[1, 2])
    cam_pos_all = np.array([cams[f]["pos"] for f in frames], dtype=np.float64)

    # Step 1: Backproject subsampled depth from every candidate frame to build interior voxel universe
    per_frame_pts: Dict[str, np.ndarray] = {}
    sample_pool = []
    stride_pool = max(1, len(frames) // 90)
    for fi, f in enumerate(frames):
        dep = np.asarray(Image.open(depth_dir / f"{f}-z.png"), dtype=np.float32) * 0.001
        ph, pw = dep.shape[:2]
        # Subsample regular grid (step=8 px -> ~70x96 = ~6700 rays -> fast!)
        step = max(6, min(pw, ph) // 72)
        sub_z = dep[::step, ::step]
        ys_i, xs_i = np.where((sub_z > 0.35) & (sub_z < max_depth_m))
        if len(xs_i) < 40:
            continue
        xs = (xs_i * step).astype(np.float32)
        ys = (ys_i * step).astype(np.float32)
        zs = sub_z[ys_i, xs_i]
        # Apply privacy mask if available
        priv_p = cams[f].get("privacy")
        if priv_p is not None and Path(priv_p).is_file():
            pm = Image.open(priv_p).convert("L")
            if pm.size != (pw, ph):
                pm = pm.resize((pw, ph), Image.Resampling.NEAREST)
            pm_arr = np.asarray(pm) > 127
            ok_p = pm_arr[ys.astype(int), xs.astype(int)]
            if ok_p.sum() < 40:
                continue
            xs, ys, zs = xs[ok_p], ys[ok_p], zs[ok_p]

        pc = np.stack([(xs - cx) * zs / fx, (ys - cy) * zs / fy, zs], axis=1)
        C = np.asarray(cams[f]["C"], dtype=np.float64)
        pw_pts = pc @ C[:3, :3].T + C[:3, 3]
        per_frame_pts[f] = pw_pts.astype(np.float32)
        if fi % stride_pool == 0:
            sample_pool.append(pw_pts)

    if not per_frame_pts:
        mid = min(6, len(frames) // 2)
        return frames[:mid], frames[mid: 2 * mid], {"mode": "fallback_no_depth", "k_selected": 2 * mid}

    pts_concat = np.concatenate(sample_pool, axis=0) if sample_pool else np.concatenate(list(per_frame_pts.values()), axis=0)
    interior_bounds, area_m2, _ = estimate_interior_bounds_and_area(pts_concat, cam_pos_all)
    rlo = np.asarray(interior_bounds[0], dtype=np.float64)
    rhi = np.asarray(interior_bounds[1], dtype=np.float64)
    rmid = 0.5 * (rlo + rhi)

    # Step 2: Build global observed voxel universe (filter out glass-bleed outside interior_bounds + 0.35m)
    voxel_hits: Dict[Tuple[int, int, int], int] = {}
    frame_voxels: Dict[str, set] = {}
    frame_sectors: Dict[str, set] = {}
    frame_objs: Dict[str, set] = {}

    obj_boxes = []
    for a in (anchors or []):
        lab = str(a.get("label", "")).lower()
        if lab in ("floor", "ceiling", "ceiling_envelope", "wall"):
            continue
        if "lo" in a and "hi" in a:
            obj_boxes.append((int(a["id"]), np.asarray(a["lo"], float) - 0.08, np.asarray(a["hi"], float) + 0.08))

    margin = 0.35
    for f, pts in per_frame_pts.items():
        in_b = (
            (pts[:, 0] >= rlo[0] - margin) & (pts[:, 0] <= rhi[0] + margin)
            & (pts[:, 1] >= rlo[1] - margin) & (pts[:, 1] <= rhi[1] + margin)
            & (pts[:, 2] >= rlo[2] - 0.15) & (pts[:, 2] <= rhi[2] + 0.25)
        )
        p_in = pts[in_b]
        if len(p_in) < 30:
            continue
        vox = np.floor(p_in / voxel_m).astype(np.int32)
        uniq = set(map(tuple, np.unique(vox, axis=0).tolist()))
        frame_voxels[f] = uniq
        for vk in uniq:
            voxel_hits[vk] = voxel_hits.get(vk, 0) + 1

        # Wall/directional sector signature: 8 horizontal azimuth bins × 2x2 spatial quadrant of viewed points
        C = np.asarray(cams[f]["C"], dtype=np.float64)
        fwd = C[:3, 2]
        az = int(((math.degrees(math.atan2(fwd[1], fwd[0])) + 360.0) % 360.0) // 45.0) % 8
        # Which wall quadrants do the wall-height points (0.4m .. 2.3m) fall into?
        wall_p = p_in[(p_in[:, 2] >= 0.35) & (p_in[:, 2] <= min(2.4, rhi[2]))]
        secs = set()
        if len(wall_p) >= 20:
            qx = (wall_p[:, 0] >= rmid[0]).astype(int)
            qy = (wall_p[:, 1] >= rmid[1]).astype(int)
            for qxi in (0, 1):
                for qyi in (0, 1):
                    if int(np.sum((qx == qxi) & (qy == qyi))) >= 25:
                        secs.add((qxi, qyi, az))
        if not secs:
            secs.add((int(C[0, 3] >= rmid[0]), int(C[1, 3] >= rmid[1]), az))
        frame_sectors[f] = secs

        # Which object anchors have >= 12 visible depth hits in this view?
        ovis = set()
        if obj_boxes:
            for oid, olo, ohi in obj_boxes:
                hits_o = (
                    (p_in[:, 0] >= olo[0]) & (p_in[:, 0] <= ohi[0])
                    & (p_in[:, 1] >= olo[1]) & (p_in[:, 1] <= ohi[1])
                    & (p_in[:, 2] >= olo[2]) & (p_in[:, 2] <= ohi[2])
                )
                if int(hits_o.sum()) >= 10:
                    ovis.add(oid)
        frame_objs[f] = ovis

    # Keep reliable voxels observed in >= 2 candidate frames (eliminates single-frame flying pixels)
    min_hit = 2 if len(frame_voxels) >= 12 else 1
    valid_universe = {vk for vk, cnt in voxel_hits.items() if cnt >= min_hit}
    if len(valid_universe) < 50:
        valid_universe = set(voxel_hits.keys())
    for f in list(frame_voxels.keys()):
        frame_voxels[f] &= valid_universe
        if len(frame_voxels[f]) < 10:
            frame_voxels.pop(f, None)

    valid_frames = sorted(frame_voxels.keys())
    if not valid_frames:
        mid = min(6, len(frames) // 2)
        return frames[:mid], frames[mid: 2 * mid], {"mode": "fallback_empty_voxels", "k_selected": 2 * mid}

    all_sectors = set().union(*[frame_sectors[f] for f in valid_frames])
    all_objs = set().union(*[frame_objs[f] for f in valid_frames])
    n_v_total = max(1, len(valid_universe))
    n_s_total = max(1, len(all_sectors))
    n_o_total = max(1, len(all_objs))

    # Step 3: Scene-size adaptive [K_min, K_max]
    # Small 6 m^2 bathroom -> K_min=6, K_max=12 (stops ~6-8)
    # Medium 21 m^2 office -> K_min=12, K_max=22 (stops ~16-18)
    # Large 60-140 m^2 lab/hall -> K_min=16..20, K_max=28..36 (auto sub-zoned!)
    n_obj = len(all_objs)
    k_min = k_min_override if k_min_override is not None else int(np.clip(round(4.0 + area_m2 / 2.8), 6, 18))
    k_max = k_max_override if k_max_override is not None else int(np.clip(round(8.0 + area_m2 / 1.8 + n_obj / 10.0), 10, 36))
    k_max = min(k_max, len(valid_frames))
    k_min = min(k_min, k_max)

    # Step 4: Greedy submodular Next-Best-View selection (1st-view coverage + 2nd-angle parallax + wall sectors + objects)
    chosen: List[str] = []
    cov_v: set = set()
    cov_v2: set = set()  # voxels observed from >= 2 distinct views (stereo/parallax verification)
    cov_s: set = set()
    cov_o: set = set()
    remaining = set(valid_frames)
    trace = []
    stop_reason = "k_max_reached"

    for step in range(k_max):
        best_f = None
        best_score = -1.0
        best_dv = 0.0
        best_dv2 = 0.0
        for f in sorted(remaining):
            fv = frame_voxels[f]
            dv = len(fv - cov_v) / n_v_total
            dv2 = len((fv & cov_v) - cov_v2) / n_v_total
            ds = len(frame_sectors[f] - cov_s) / n_s_total
            do = (len(frame_objs[f] - cov_o) / n_o_total) if all_objs else 0.0
            gain = 1.0 * dv + 0.28 * dv2 + 0.35 * ds + 0.25 * do
            # Mild diversity bonus/penalty so we avoid duplicate viewpoints standing on top of each other
            if chosen:
                C = cams[f]["C"]
                min_pose_sep = min(
                    float(np.linalg.norm(C[:3, 3] - cams[q]["C"][:3, 3])) + 0.9 * (1.0 - float(np.dot(C[:3, 2], cams[q]["C"][:3, 2])))
                    for q in chosen
                )
                div_mult = float(np.clip(0.55 + 0.45 * min(1.0, min_pose_sep / 0.65), 0.55, 1.05))
            else:
                div_mult = 1.0
            score = gain * div_mult
            if score > best_score:
                best_score = score
                best_f = f
                best_dv = dv
                best_dv2 = dv2
        if best_f is None:
            stop_reason = "no_candidates"
            break
        # Check automatic stopping rule AFTER reaching k_min: require both high 1-view AND strong 2-view parallax
        cur_cov = len(cov_v) / n_v_total
        cur_cov2 = len(cov_v2) / n_v_total
        cur_sec_cov = len(cov_s) / n_s_total
        if (
            step >= k_min
            and cur_cov >= target_cov
            and cur_cov2 >= 0.72
            and best_dv < min_marginal_gain
            and best_dv2 < 0.035
            and cur_sec_cov >= 0.90
        ):
            stop_reason = f"coverage_converged(vox1={cur_cov:.3f},vox2={cur_cov2:.3f},sec={cur_sec_cov:.3f},dv={best_dv:.4f})"
            break
        if step >= k_min and best_dv < 0.005 and best_dv2 < 0.015 and len(frame_sectors[best_f] - cov_s) == 0:
            stop_reason = f"marginal_exhausted(vox1={cur_cov:.3f},vox2={cur_cov2:.3f},dv={best_dv:.4f})"
            break

        chosen.append(best_f)
        remaining.remove(best_f)
        cov_v2 |= (cov_v & frame_voxels[best_f])
        cov_v |= frame_voxels[best_f]
        cov_s |= frame_sectors[best_f]
        cov_o |= frame_objs[best_f]
        trace.append({
            "step": step + 1,
            "frame": best_f,
            "dv": round(best_dv, 4),
            "dv2": round(best_dv2, 4),
            "cum_vox_cov": round(len(cov_v) / n_v_total, 4),
            "cum_vox2_cov": round(len(cov_v2) / n_v_total, 4),
            "cum_sec_cov": round(len(cov_s) / n_s_total, 4),
            "cum_obj_cov": round(len(cov_o) / n_o_total, 4) if all_objs else 1.0,
        })

    # Make chosen count even if possible (clean balanced review/detail split) when under k_max and helpful
    if len(chosen) % 2 == 1 and len(chosen) < k_max and remaining:
        best_f = max(sorted(remaining), key=lambda f: len(frame_voxels[f] - cov_v) + 0.3 * len((frame_voxels[f] & cov_v) - cov_v2) + 15 * len(frame_sectors[f] - cov_s))
        chosen.append(best_f)
        cov_v2 |= (cov_v & frame_voxels[best_f])
        cov_v |= frame_voxels[best_f]
        cov_s |= frame_sectors[best_f]
        cov_o |= frame_objs[best_f]

    # Split: first half -> review (broadest global shell coverage), second half -> detail (remaining walls/corners/objects)
    half = (len(chosen) + 1) // 2
    review = chosen[:half]
    detail = chosen[half:]

    report = {
        "mode": "adaptive_3d_voxel_nbv",
        "gt_3d_used": False,
        "observed_area_m2": area_m2,
        "interior_bounds": interior_bounds,
        "total_clean_candidates": len(valid_frames),
        "total_surface_voxels": n_v_total,
        "total_wall_sectors": n_s_total,
        "total_visible_objects": len(all_objs),
        "k_min": k_min,
        "k_max": k_max,
        "k_selected": len(chosen),
        "n_review": len(review),
        "n_detail": len(detail),
        "final_voxel_coverage": round(len(cov_v) / n_v_total, 4),
        "final_voxel_2view_coverage": round(len(cov_v2) / n_v_total, 4),
        "final_sector_coverage": round(len(cov_s) / n_s_total, 4),
        "final_object_coverage": round(len(cov_o) / n_o_total, 4) if all_objs else 1.0,
        "stop_reason": stop_reason,
        "trace": trace,
    }
    return review, detail, report


def partition_large_room_zones(
    room_bounds: Sequence[Sequence[float]],
    area_m2: float,
    cams_list: List[dict],
    anchors: List[dict],
    kept_fg: List[dict],
    zone_area_target: float = 42.0,
    min_large_area: float = 45.0,
    overlap_m: float = 0.60,
) -> Optional[dict]:
    """Automatically partition large scenes (>= 45 m^2) into balanced overlapping spatial sub-zones.

    Returns None for compact/medium rooms (< 45 m^2) so they continue using the fast single-zone path.
    For large rooms (e.g. 131.8 m^2, 18.5 x 7.4 m), splits along the dominant horizontal axis into
    2..4 zones of ~35-50 m^2 each, assigning each zone its own NBV cameras, anchors, and FG clearance
    so every zone gets a crisp ~130 px/m local top-down map and dedicated Stage B module without
    hitting LLM output token caps or anchor truncation!
    """
    if area_m2 < min_large_area or not room_bounds or len(room_bounds) != 2:
        return None
    rlo = np.asarray(room_bounds[0], dtype=np.float64)
    rhi = np.asarray(room_bounds[1], dtype=np.float64)
    span_x, span_y = float(rhi[0] - rlo[0]), float(rhi[1] - rlo[1])
    n_zones = int(np.clip(round(area_m2 / zone_area_target), 2, 4))
    axis = 0 if span_x >= span_y else 1
    axis_name = "X" if axis == 0 else "Y"
    edges = np.linspace(rlo[axis], rhi[axis], n_zones + 1)

    zones = []
    for zi in range(n_zones):
        zlo = rlo.copy()
        zhi = rhi.copy()
        zlo[axis] = float(edges[zi])
        zhi[axis] = float(edges[zi + 1])
        zlo_ov = zlo.copy()
        zhi_ov = zhi.copy()
        zlo_ov[axis] = max(float(rlo[axis]), float(edges[zi]) - overlap_m)
        zhi_ov[axis] = min(float(rhi[axis]), float(edges[zi + 1]) + overlap_m)

        # Assign cameras whose viewing target (pos + 2.2m * fwd) or position falls inside the overlapping zone
        z_cams = []
        for c in cams_list:
            c2w = np.asarray(c["c2w"], dtype=np.float64)
            pos = c2w[:3, 3]
            tgt = pos + 2.2 * c2w[:3, 2]
            in_tgt = (zlo_ov[axis] <= tgt[axis] <= zhi_ov[axis])
            in_pos = (zlo[axis] <= pos[axis] <= zhi[axis])
            if in_tgt or in_pos:
                z_cams.append((abs(float(tgt[axis]) - 0.5 * (zlo[axis] + zhi[axis])), c["frame"]))
        z_cams.sort(key=lambda t: t[0])
        z_cam_frames = [f for _, f in z_cams[:12]]
        # Ensure at least 4 cameras per zone by nearest viewing target fallback
        if len(z_cam_frames) < min(4, len(cams_list)):
            mid_ax = 0.5 * (zlo[axis] + zhi[axis])
            scored_all = []
            for c in cams_list:
                c2w = np.asarray(c["c2w"], dtype=np.float64)
                tgt = c2w[:3, 3] + 2.2 * c2w[:3, 2]
                scored_all.append((abs(float(tgt[axis]) - mid_ax), c["frame"]))
            scored_all.sort(key=lambda t: t[0])
            for _, f in scored_all:
                if f not in z_cam_frames and len(z_cam_frames) < min(6, len(cams_list)):
                    z_cam_frames.append(f)

        # Assign anchors & kept FG whose center falls in [zlo, zhi] (or overlaps significantly)
        z_anc_ids = []
        for a in anchors:
            lab = str(a.get("label", "")).lower()
            if lab in ("floor", "ceiling", "ceiling_envelope"):
                continue
            alo, ahi = np.asarray(a["lo"], float), np.asarray(a["hi"], float)
            actr = 0.5 * (alo[axis] + ahi[axis])
            if (zlo[axis] - 0.25 <= actr <= zhi[axis] + 0.25) or (alo[axis] < zhi[axis] and ahi[axis] > zlo[axis] and (ahi[axis] - alo[axis]) < 0.7 * (rhi[axis] - rlo[axis])):
                z_anc_ids.append(int(a["id"]))

        z_fg_ids = []
        for it in kept_fg:
            flo, fhi = np.asarray(it["bounds"][0], float), np.asarray(it["bounds"][1], float)
            fctr = 0.5 * (flo[axis] + fhi[axis])
            if zlo_ov[axis] <= fctr <= zhi_ov[axis]:
                z_fg_ids.append(int(it["id"]))

        zones.append({
            "zone_id": zi + 1,
            "name": f"zone_{zi + 1:02d}",
            "axis": axis_name,
            "bounds": [np.round(zlo, 3).tolist(), np.round(zhi, 3).tolist()],
            "bounds_with_overlap": [np.round(zlo_ov, 3).tolist(), np.round(zhi_ov, 3).tolist()],
            "area_m2": round(float((zhi[0] - zlo[0]) * (zhi[1] - zlo[1])), 1),
            "frames": z_cam_frames,
            "anchor_ids": sorted(set(z_anc_ids)),
            "fg_ids": sorted(set(z_fg_ids)),
        })

    return {
        "enabled": True,
        "total_area_m2": round(float(area_m2), 2),
        "n_zones": n_zones,
        "split_axis": axis_name,
        "overlap_m": overlap_m,
        "zones": zones,
    }

