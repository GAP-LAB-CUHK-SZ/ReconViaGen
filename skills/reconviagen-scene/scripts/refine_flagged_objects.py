"""Automated GT-3D-free refinement for flagged small-object clusters & transparent stubs.

Triggered automatically whenever `select_best_seed.py` flags any foreground object with:
  - `SEVERE_BLOAT_CLUSTER` (`witness_depth_f_2cm < 0.45`, `witness_freespace_ok < 0.72`, `max_size_ratio > 1.70`)
  - `HIGH_ANISO_SPLIT_OR_FIX` (MARCO registration anisotropy `aniso > 2.2x`)
  - or explicitly passed `--ids` (e.g., `TRUNCATED_REPLACE_OR_RESEED` floating transparent-vessel stubs).

Pipeline (strictly GT-3D-free — uses ONLY training DSLR photos + shared training depth + local SAM3 + n032000_s020000):
  1. Select wide-baseline training DSLR views observing the flagged parent object's 3D box (strictly disjoint from select/official).
  2. Run local SAM3 (`sam3.pt` under `/root/miniconda3/envs/sam3/bin/python`) on cropped ROIs around the object with category-aware prompts to:
     - split merged multi-object clusters into individual sub-instances, AND
     - complete transparent vessels/bottles from RGB where laser depth only hits the opaque paper label.
  3. Associate sub-instances 1-to-1 across training views via Hungarian matching on triangulated 3D vertical axes / centroids, picking wide-baseline training pairs (`>= 18°`).
  4. Run our trained in-house small-object checkpoint (`n032000_s020000`, `epoch=14-step=20000.ckpt`) across 3 seeds (`17, 83, 137`) via `native_pose.py`.
  5. Register each sub-instance with strictly near-isotropic (`aniso <= 1.20x`), gravity-locked (`+Z` up with narrow-neck polarity check for vessels) registration + 24-angle multi-view RGB yaw alignment.
  6. Select the best seed per sub-instance using GT-3D-free multi-view silhouette + RGB + depth + compactness metrics, export room-space `.npz` meshes, and emit a manifest patch (`refined_manifest.json`) superseding the collapsed parent IDs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
import trimesh

SK = Path(__file__).resolve().parent
if str(SK) not in sys.path:
    sys.path.insert(0, str(SK))
from _paths import get_model_env, get_repo, get_sam3_ckpt, get_sam3_py, get_sam3_src

REPO = get_repo()
SAM3_PY = get_sam3_py()
SAM3_CKPT = get_sam3_ckpt()
SAM3_SRC = get_sam3_src()
SAM3D_PY = get_model_env() / "bin/python"

CATEGORY_PROMPTS = {
    "bottle": ["glass bottle", "plastic water bottle", "bottle"],
    "glass": ["glass bottle", "drinking glass", "jar"],
    "jar": ["glass jar", "jar", "bottle"],
    "cup": ["coffee mug", "cup"],
    "mug": ["coffee mug", "cup"],
    "can": ["beverage can", "tin can"],
    "toilet paper": ["toilet paper roll", "paper roll"],
    "tissue": ["tissue box", "toilet paper roll"],
    "soap": ["soap dispenser", "soap bottle"],
    "shampoo": ["shampoo bottle", "bottle"],
    "tool": ["hand tool", "pliers", "screwdriver", "soldering iron"],
    "box": ["cardboard box", "plastic box", "box"],
    "book": ["book"],
    "plate": ["plate", "bowl"],
    "bowl": ["bowl", "dish"],
}

VESSEL_KEYWORDS = ("bottle", "jar", "cup", "mug", "glass", "can", "vase", "flask", "shampoo", "soap", "detergent", "spray")


def prompts_for_label(label: str) -> list[str]:
    low = label.lower()
    for kw, ps in CATEGORY_PROMPTS.items():
        if kw in low:
            return list(ps)
    clean = low.strip() or "object"
    return [clean, "small object"]


def is_vessel_label(label: str) -> bool:
    low = label.lower()
    return any(k in low for k in VESSEL_KEYWORDS)


def load_cameras_from_scene(scene_dir: Path, exclude_frames: set[str]):
    cal = json.loads((scene_dir / "dslr/nerfstudio/transforms_undistorted.json").read_text())
    K = np.array([[cal["fl_x"], 0.0, cal["cx"]], [0.0, cal["fl_y"], cal["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    cams = {}
    for item in cal.get("frames", []):
        if item.get("is_bad"):
            continue
        stem = Path(item["file_path"]).stem
        if stem in exclude_frames:
            continue
        C = swap @ np.asarray(item["transform_matrix"], dtype=np.float64) @ flip
        cams[stem] = {
            "frame": stem,
            "C": C,
            "pos": C[:3, 3],
            "fwd": C[:3, 2],
            "file": scene_dir / "dslr/resized_undistorted_images" / item["file_path"],
            "privacy": scene_dir / "dslr/resized_undistorted_masks" / item["mask_path"],
        }
    return K, int(cal["w"]), int(cal["h"]), cams


def project_box_2d(lo: np.ndarray, hi: np.ndarray, K: np.ndarray, C: np.ndarray, W: int, H: int):
    corners = np.array([
        [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [lo[0], hi[1], lo[2]], [hi[0], hi[1], lo[2]],
        [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [lo[0], hi[1], hi[2]], [hi[0], hi[1], hi[2]],
    ], dtype=np.float64)
    w2c = np.linalg.inv(C)
    pc = corners @ w2c[:3, :3].T + w2c[:3, 3]
    if np.any(pc[:, 2] <= 0.15):
        return None
    uv = (pc @ K.T)
    uv = uv[:, :2] / uv[:, 2:3]
    x0, y0 = uv[:, 0].min(), uv[:, 1].min()
    x1, y1 = uv[:, 0].max(), uv[:, 1].max()
    if x1 < 0 or y1 < 0 or x0 > W or y0 > H:
        return None
    # Require unclipped interior view
    in_w = max(0.0, min(W, x1) - max(0.0, x0))
    in_h = max(0.0, min(H, y1) - max(0.0, y0))
    area = max(1.0, (x1 - x0) * (y1 - y0))
    if (in_w * in_h) / area < 0.85:
        return None
    pad_x = max(40.0, 0.25 * (x1 - x0))
    pad_y = max(40.0, 0.25 * (y1 - y0))
    rx0 = max(0, int(math.floor(x0 - pad_x)))
    ry0 = max(0, int(math.floor(y0 - pad_y)))
    rx1 = min(W, int(math.ceil(x1 + pad_x)))
    ry1 = min(H, int(math.ceil(y1 + pad_y)))
    if rx1 - rx0 < 48 or ry1 - ry0 < 48:
        return None
    return [rx0, ry0, rx1, ry1], float(np.mean(pc[:, 2]))


def select_wide_views(lo: np.ndarray, hi: np.ndarray, K: np.ndarray, W: int, H: int, cams: dict, max_views: int = 12):
    center = 0.5 * (lo + hi)
    cands = []
    for f, c in cams.items():
        res = project_box_2d(lo, hi, K, c["C"], W, H)
        if res is None:
            continue
        roi, depth = res
        if depth > 4.0:
            continue
        vdir = c["pos"] - center
        vdir = vdir / max(1e-9, np.linalg.norm(vdir))
        cands.append((f, roi, depth, vdir))
    if not cands:
        return []
    # Farthest-angle greedy spread starting from clearest close view
    cands.sort(key=lambda x: abs(x[2] - 1.25))
    chosen = [cands.pop(0)]
    while len(chosen) < max_views and cands:
        def min_ang(item):
            return min(math.degrees(math.acos(np.clip(float(np.dot(item[3], ch[3])), -1.0, 1.0))) for ch in chosen)
        best_i = max(range(len(cands)), key=lambda i: min_ang(cands[i]))
        if min_ang(cands[best_i]) < 4.0 and len(chosen) >= 6:
            break
        chosen.append(cands.pop(best_i))
    return [{"frame": f, "roi": roi, "depth": depth} for f, roi, depth, _ in chosen]


def run_sam3_worker(work_json: Path, out_dir: Path, gpu: int):
    """Run SAM3 in its dedicated conda env to split/complete sub-instances on cropped ROIs."""
    worker_py = out_dir / "_sam3_split_worker.py"
    worker_py.write_text(
        f"""import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, {str(SAM3_SRC)!r})
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

jobs = json.loads(Path(sys.argv[1]).read_text())
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

model = build_sam3_image_model(checkpoint_path={str(SAM3_CKPT)!r}, device="cuda")
proc = Sam3Processor(model, confidence_threshold=0.35)

results = {{}}
for job in jobs:
    pid = str(job["parent_id"])
    prompts = job["prompts"]
    per_view = {{}}
    for vw in job["views"]:
        f = vw["frame"]
        rx0, ry0, rx1, ry1 = vw["roi"]
        im = Image.open(vw["image"]).convert("RGB")
        W, H = im.size
        crop = im.crop((rx0, ry0, rx1, ry1))
        cw, ch = crop.size
        state = proc.set_image(crop)
        raw_dets = []
        for pr in prompts:
            out = proc.set_text_prompt(prompt=pr, state=state)
            masks = out.get("masks", [])
            scores = out.get("scores", [])
            if isinstance(masks, torch.Tensor):
                masks = masks.detach().cpu().numpy()
            if isinstance(scores, torch.Tensor):
                scores = scores.detach().cpu().numpy()
            for m, sc in zip(masks, scores):
                mb = np.squeeze(m) > 0.5
                if mb.shape != (ch, cw):
                    mb = np.asarray(Image.fromarray((mb.astype(np.uint8) * 255)).resize((cw, ch), Image.Resampling.NEAREST)) > 127
                area = int(mb.sum())
                if area < 60 or area > 0.72 * cw * ch:
                    continue
                raw_dets.append((float(sc), pr, mb))
        # NMS by mask IoU >= 0.45
        raw_dets.sort(key=lambda x: -x[0])
        kept = []
        for sc, pr, mb in raw_dets:
            dup = False
            for _, _, kb in kept:
                inter = int((mb & kb).sum())
                union = int((mb | kb).sum())
                if union > 0 and inter / union >= 0.45:
                    dup = True
                    break
            if not dup:
                kept.append((sc, pr, mb))
        det_recs = []
        for di, (sc, pr, mb) in enumerate(kept):
            full = np.zeros((H, W), dtype=np.uint8)
            full[ry0:ry1, rx0:rx1] = (mb.astype(np.uint8) * 255)
            mp = out_dir / f"p{{pid}}_{{f}}_d{{di:02d}}.png"
            Image.fromarray(full).save(mp)
            ys, xs = np.where(full > 127)
            det_recs.append({{
                "mask": str(mp),
                "score": round(sc, 4),
                "prompt": pr,
                "area": int(len(xs)),
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            }})
        per_view[f] = det_recs
    results[pid] = per_view
(out_dir / "sam3_detections.json").write_text(json.dumps(results, indent=2))
print(f"SAM3 split finished for {{len(jobs)}} parent objects.", flush=True)
"""
    )
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    subprocess.run([str(SAM3_PY), str(worker_py), str(work_json), str(out_dir)], env=env, check=True)
    return json.loads((out_dir / "sam3_detections.json").read_text())


def triangulate_subinstances(
    parent_lo: np.ndarray,
    parent_hi: np.ndarray,
    per_view_dets: dict,
    cams: dict,
    K: np.ndarray,
    depth_dir: Path,
    W: int,
    H: int,
    support_z: float | None = None,
):
    """Associate 2D SAM3 sub-instance masks across training views into 3D sub-instances (strictly GT-3D-free)."""
    # Estimate 3D ray & depth anchor per detection
    z_base = float(support_z if support_z is not None else parent_lo[2])
    z_mid = 0.5 * (parent_lo[2] + parent_hi[2])
    tracks = []  # each: {"obs": [(frame, det, pt3d, ray_o, ray_d)], "center": np.ndarray}

    view_order = sorted(per_view_dets.keys(), key=lambda f: -len(per_view_dets[f]))
    for f in view_order:
        dets = per_view_dets[f]
        if not dets:
            continue
        C = cams[f]["C"]
        dp = depth_dir / f"{f}-z.png"
        dep_mm = np.asarray(Image.open(dp)) if dp.exists() else None
        dh, dw = dep_mm.shape[:2] if dep_mm is not None else (H, W)
        K_inv = np.linalg.inv(K)

        det_pts = []
        for det in dets:
            m = np.asarray(Image.open(det["mask"])) > 127
            ys, xs = np.where(m)
            # Use bottom-center ray intersected with support plane + median metric depth blend
            u_mid, v_mid = float(np.median(xs)), float(np.median(ys))
            u_bot, v_bot = float(np.median(xs)), float(np.percentile(ys, 92))
            d_cam_mid = K_inv @ np.array([u_mid, v_mid, 1.0])
            d_w_mid = C[:3, :3] @ d_cam_mid
            d_w_mid = d_w_mid / max(1e-9, np.linalg.norm(d_w_mid))
            ro = C[:3, 3]

            # Metric depth estimate inside mask (if non-transparent)
            pt_dep = None
            if dep_mm is not None:
                xs_d = np.clip(np.rint(xs * (dw / W)).astype(int), 0, dw - 1)
                ys_d = np.clip(np.rint(ys * (dh / H)).astype(int), 0, dh - 1)
                zs = dep_mm[ys_d, xs_d].astype(np.float64) * 0.001
                ok = (zs > 0.15) & (zs < 6.0)
                if ok.sum() >= 15:
                    z_med = float(np.median(zs[ok]))
                    p_cam = K_inv @ np.array([u_mid, v_mid, 1.0]) * z_med
                    p_w = C[:3, :3] @ p_cam + ro
                    if np.all(p_w >= parent_lo - 0.18) and np.all(p_w <= parent_hi + 0.18):
                        pt_dep = p_w

            # Ray-plane intersection at support_z (robust for transparent glass/PET bottles!)
            d_cam_bot = K_inv @ np.array([u_bot, v_bot, 1.0])
            d_w_bot = C[:3, :3] @ d_cam_bot
            pt_plane = None
            if abs(d_w_bot[2]) > 0.05:
                t_hit = (z_base - ro[2]) / d_w_bot[2]
                if 0.25 < t_hit < 5.0:
                    p_hit = ro + t_hit * d_w_bot
                    if np.all(p_hit[:2] >= parent_lo[:2] - 0.20) and np.all(p_hit[:2] <= parent_hi[:2] + 0.20):
                        pt_plane = np.array([p_hit[0], p_hit[1], z_mid], dtype=np.float64)

            pt3 = pt_dep if pt_dep is not None else pt_plane
            if pt3 is None:
                continue
            det_pts.append((det, pt3, ro, d_w_mid))

        if not det_pts:
            continue
        if not tracks:
            for det, pt3, ro, rd in det_pts:
                tracks.append({"obs": [(f, det, pt3, ro, rd)], "center": pt3.copy()})
            continue

        # 1-to-1 Hungarian matching by ray-to-track-center distance (XY-weighted)
        cost = np.full((len(det_pts), len(tracks)), 1e3, dtype=np.float64)
        for i, (_, pt3, ro, rd) in enumerate(det_pts):
            for j, tr in enumerate(tracks):
                tc = tr["center"]
                # Perpendicular distance from track center to camera ray
                v = tc - ro
                proj = max(0.0, float(np.dot(v, rd)))
                d_ray = float(np.linalg.norm(v - proj * rd))
                d_xy = float(np.linalg.norm(pt3[:2] - tc[:2]))
                c = 0.65 * d_ray + 0.35 * d_xy
                if d_ray < 0.065 and d_xy < 0.14:
                    cost[i, j] = c
        ri, ci = linear_sum_assignment(cost)
        matched_i = set()
        for i, j in zip(ri, ci):
            if cost[i, j] < 0.12:
                det, pt3, ro, rd = det_pts[i]
                tracks[j]["obs"].append((f, det, pt3, ro, rd))
                pts_all = np.array([o[2] for o in tracks[j]["obs"]])
                tracks[j]["center"] = np.median(pts_all, axis=0)
                matched_i.add(i)
        for i, (det, pt3, ro, rd) in enumerate(det_pts):
            if i not in matched_i:
                tracks.append({"obs": [(f, det, pt3, ro, rd)], "center": pt3.copy()})

    # Keep tracks observed in >= 3 distinct views and refine 3D center via least-squares ray triangulation
    valid_tracks = []
    for tr in tracks:
        if len(tr["obs"]) < 3:
            continue
        A = np.zeros((3, 3), dtype=np.float64)
        b = np.zeros(3, dtype=np.float64)
        for _, _, _, ro, rd in tr["obs"]:
            I_dd = np.eye(3) - np.outer(rd, rd)
            A += I_dd
            b += I_dd @ ro
        try:
            tri = np.linalg.solve(A + 1e-6 * np.eye(3), b)
        except np.linalg.LinAlgError:
            tri = tr["center"]
        if np.all(tri[:2] >= parent_lo[:2] - 0.15) and np.all(tri[:2] <= parent_hi[:2] + 0.15):
            tr["center"] = tri
            valid_tracks.append(tr)
    valid_tracks.sort(key=lambda t: (-len(t["obs"]), t["center"][0], t["center"][1]))
    return valid_tracks


def pick_wide_baseline_pair(track: dict, cams: dict):
    obs = track["obs"]
    tc = track["center"]
    best = None
    for i in range(len(obs)):
        for j in range(i + 1, len(obs)):
            fi, di = obs[i][0], obs[i][1]
            fj, dj = obs[j][0], obs[j][1]
            vi = cams[fi]["pos"] - tc
            vj = cams[fj]["pos"] - tc
            vi = vi / max(1e-9, np.linalg.norm(vi))
            vj = vj / max(1e-9, np.linalg.norm(vj))
            ang = math.degrees(math.acos(np.clip(float(np.dot(vi, vj)), -1.0, 1.0)))
            if ang < 15.0 or ang > 125.0:
                continue
            # Prefer 30-75 deg baseline + high SAM3 scores + clear area
            ang_score = 1.0 - abs(ang - 50.0) / 75.0
            sc = ang_score + 0.4 * (di["score"] + dj["score"]) + 0.2 * min(1.0, min(di["area"], dj["area"]) / 4000.0)
            if best is None or sc > best[0]:
                best = (sc, ang, obs[i], obs[j])
    if best is None and len(obs) >= 2:
        return 10.0, obs[0], obs[1]
    return best[1], best[2], best[3]


def register_near_isotropic_gravity(
    glb_path: Path,
    track: dict,
    cams: dict,
    K: np.ndarray,
    W: int,
    H: int,
    label: str,
    support_z: float,
    max_aniso: float = 1.18,
):
    """Strictly near-isotropic, gravity-locked (+Z up) registration + 24-angle multi-view RGB yaw alignment."""
    scene_or_mesh = trimesh.load(str(glb_path), force="mesh")
    verts = np.asarray(scene_or_mesh.vertices, dtype=np.float64)
    faces = np.asarray(scene_or_mesh.faces, dtype=np.int32)
    if hasattr(scene_or_mesh.visual, "to_color"):
        vc = np.asarray(scene_or_mesh.visual.to_color().vertex_colors)[:, :3].astype(np.float64) / 255.0
    else:
        vc = np.full((len(verts), 3), 0.55, dtype=np.float64)

    # 1. Discrete canonical up-axis (+Y or +Z, with narrow-neck top polarity check for vessels)
    # Canonical GLB from n032000_s020000 is Y-up (Rx(+90) maps +Y -> +Z).
    Rx90 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    v_up = verts @ Rx90.T
    if is_vessel_label(label):
        # Verify narrow neck is at the TOP (+Z); if narrower end is at bottom, flip 180 deg around X
        z0, z1 = v_up[:, 2].min(), v_up[:, 2].max()
        zh = max(1e-6, z1 - z0)
        top_pts = v_up[v_up[:, 2] >= z0 + 0.72 * zh, :2]
        bot_pts = v_up[v_up[:, 2] <= z0 + 0.28 * zh, :2]
        if len(top_pts) > 10 and len(bot_pts) > 10:
            r_top = float(np.percentile(np.linalg.norm(top_pts - top_pts.mean(0), axis=1), 90))
            r_bot = float(np.percentile(np.linalg.norm(bot_pts - bot_pts.mean(0), axis=1), 90))
            if r_top > r_bot * 1.15:
                R_flip = np.diag([1.0, -1.0, -1.0])
                v_up = v_up @ R_flip.T
                Rx90 = R_flip @ Rx90

    # Center XY and set bottom to z=0
    c_xy = 0.5 * (v_up[:, :2].min(0) + v_up[:, :2].max(0))
    z_min = float(v_up[:, 2].min())
    v_norm = v_up.copy()
    v_norm[:, 0] -= c_xy[0]
    v_norm[:, 1] -= c_xy[1]
    v_norm[:, 2] -= z_min
    mesh_h = max(1e-4, float(v_norm[:, 2].max()))
    mesh_w = max(1e-4, float(max(v_norm[:, 0].max() - v_norm[:, 0].min(), v_norm[:, 1].max() - v_norm[:, 1].min())))

    # 2. Estimate real metric height & width from multi-view 2D masks at triangulated center
    tc = track["center"]
    h_ests, w_ests = [], []
    obs_views = track["obs"][:6]
    for f, det, _, _, _ in obs_views:
        C = cams[f]["C"]
        p_cam = np.linalg.inv(C)[:3, :3] @ tc + np.linalg.inv(C)[:3, 3]
        if p_cam[2] <= 0.2:
            continue
        x0, y0, x1, y1 = det["bbox"]
        h_ests.append((y1 - y0) * p_cam[2] / K[1, 1])
        w_ests.append((x1 - x0) * p_cam[2] / K[0, 0])
    target_h = float(np.median(h_ests)) if h_ests else 0.22
    target_w = float(np.median(w_ests)) if w_ests else 0.08

    s_z = target_h / mesh_h
    s_xy_raw = target_w / mesh_w
    # Enforce strictly near-isotropic scale: s_xy within [s_z / max_aniso, s_z * max_aniso]
    s_xy = float(np.clip(s_xy_raw, s_z / max_aniso, s_z * max_aniso))
    aniso = max(s_z / max(1e-9, s_xy), s_xy / max(1e-9, s_z))

    v_scaled = v_norm.copy()
    v_scaled[:, 0] *= s_xy
    v_scaled[:, 1] *= s_xy
    v_scaled[:, 2] *= s_z

    # 3. 24-angle multi-view RGB + silhouette yaw alignment (subsample 1500 vertices for speed)
    sub_idx = np.linspace(0, len(v_scaled) - 1, min(1500, len(v_scaled)), dtype=int)
    vs_sub = v_scaled[sub_idx]
    vc_sub = vc[sub_idx]
    view_cache = []
    for f, det, _, _, _ in obs_views[:4]:
        im_arr = np.asarray(Image.open(cams[f]["file"]).convert("RGB"), dtype=np.float64) / 255.0
        m_arr = np.asarray(Image.open(det["mask"])) > 127
        view_cache.append((np.linalg.inv(cams[f]["C"]), im_arr, m_arr))

    best_yaw = 0.0
    best_score = -1e9
    best_metrics = {}
    t_world = np.array([tc[0], tc[1], support_z], dtype=np.float64)
    for deg in range(0, 360, 15):
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=np.float64)
        pw = vs_sub @ Rz.T + t_world
        ious, rgbs = [], []
        for w2c, im_arr, m_arr in view_cache:
            pc = pw @ w2c[:3, :3].T + w2c[:3, 3]
            ok = pc[:, 2] > 0.15
            if ok.sum() < 20:
                continue
            uv = (pc[ok] @ K.T)
            u = np.rint(uv[:, 0] / uv[:, 2]).astype(int)
            v_px = np.rint(uv[:, 1] / uv[:, 2]).astype(int)
            inb = (u >= 0) & (u < W) & (v_px >= 0) & (v_px < H)
            if inb.sum() < 20:
                continue
            u, v_px = u[inb], v_px[inb]
            in_mask = m_arr[v_px, u]
            hit_frac = float(in_mask.mean())
            ious.append(hit_frac)
            if in_mask.sum() >= 15:
                # Compare front-facing vertex RGB to DSLR pixels inside mask
                obs_rgb = im_arr[v_px[in_mask], u[in_mask]]
                pred_rgb = vc_sub[ok][inb][in_mask]
                rgbs.append(1.0 - float(np.mean(np.abs(obs_rgb - pred_rgb))))
        mean_hit = float(np.mean(ious)) if ious else 0.0
        mean_rgb = float(np.mean(rgbs)) if rgbs else 0.5
        sc = 0.55 * mean_hit + 0.45 * mean_rgb
        if sc > best_score:
            best_score = sc
            best_yaw = rad
            best_metrics = {"mask_hit": round(mean_hit, 4), "rgb_sim": round(mean_rgb, 4), "yaw_deg": deg, "aniso": round(aniso, 4)}

    ca, sa = math.cos(best_yaw), math.sin(best_yaw)
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]], dtype=np.float64)
    v_world = v_scaled @ Rz.T + t_world
    # Full 4x4 transform from canonical GLB to world
    S = np.diag([s_xy, s_xy, s_z, 1.0])
    T_shift = np.eye(4); T_shift[:3, 3] = [-c_xy[0], -c_xy[1], -z_min]
    R_up4 = np.eye(4); R_up4[:3, :3] = Rx90
    R_yaw4 = np.eye(4); R_yaw4[:3, :3] = Rz
    T_w4 = np.eye(4); T_w4[:3, 3] = t_world
    M_world = T_w4 @ R_yaw4 @ S @ T_shift @ R_up4
    return v_world.astype(np.float32), faces.astype(np.int32), (vc * 255.0).clip(0, 255).astype(np.uint8), M_world, best_score, best_metrics


def main():
    ap = argparse.ArgumentParser(description="Automated GT-3D-free SAM3 split + n032000_s020000 multi-seed refinement for flagged objects.")
    ap.add_argument("--scene-dir", type=Path, required=True, help="ScanNet++-format scene root (dslr/, etc.)")
    ap.add_argument("--shared-dir", type=Path, required=True, help="shared_inputs/<sid>/ directory (obs_anchors.json, depth/)")
    ap.add_argument("--selection-json", type=Path, required=True, help="8-signal seed_selection.json from select_best_seed.py")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for split masks, n032000 seeds, and refined .npz meshes")
    ap.add_argument("--ids", type=int, nargs="*", default=None, help="Optional extra parent IDs to force-refine (e.g. transparent stubs)")
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2], help="GPUs for 3-seed n032000_s020000 inference")
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 83, 137])
    ap.add_argument("--max-aniso", type=float, default=1.18)
    ap.add_argument("--dry-run", action="store_true", help="Only list flagged IDs without running SAM3/GPU")
    args = ap.parse_args()

    sel_data = json.loads(args.selection_json.read_text())
    sels = sel_data.get("selections", {})
    items = list(sels.values()) if isinstance(sels, dict) else sels

    auto_flagged = {}
    for it in items:
        flags = set(it.get("flags", []))
        if flags & {"SEVERE_BLOAT_CLUSTER", "HIGH_ANISO_SPLIT_OR_FIX", "TRUNCATED_REPLACE_OR_RESEED"}:
            auto_flagged[int(it["id"])] = {"label": it.get("label", "object"), "flags": sorted(flags)}
    if args.ids:
        obs_anchors = {int(a["id"]): a for a in json.loads((args.shared_dir / "obs_anchors.json").read_text()).get("anchors", [])}
        for fid in args.ids:
            auto_flagged.setdefault(int(fid), {"label": obs_anchors.get(int(fid), {}).get("label", "object"), "flags": ["EXPLICIT_REQUEST"]})

    print(f"[refine_flagged_objects] Flagged parent IDs ({len(auto_flagged)}): {json.dumps(auto_flagged)}", flush=True)
    if args.dry_run or not auto_flagged:
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    obs_anchors = {int(a["id"]): a for a in json.loads((args.shared_dir / "obs_anchors.json").read_text()).get("anchors", [])}
    # Exclude select/official held-out frames strictly
    exclude_frames = set()
    for sp in ("select.json", "official.json"):
        p = args.shared_dir / sp
        if p.exists():
            exclude_frames.update(r["frame"] for r in json.loads(p.read_text()))

    K, W, H, cams = load_cameras_from_scene(args.scene_dir, exclude_frames)
    depth_dir = args.shared_dir / "depth"
    if not depth_dir.exists():
        depth_dir = args.shared_dir / "projection"

    # 1. Build SAM3 split jobs per flagged parent object
    sam3_jobs = []
    parent_boxes = {}
    for pid, info in sorted(auto_flagged.items()):
        anc = obs_anchors.get(pid)
        if anc is None:
            print(f"[refine] Skipping id={pid}: missing from obs_anchors.json", flush=True)
            continue
        lo, hi = np.asarray(anc["lo"], float), np.asarray(anc["hi"], float)
        parent_boxes[pid] = (lo, hi, info["label"])
        views = select_wide_views(lo, hi, K, W, H, cams, max_views=12)
        if len(views) < 3:
            print(f"[refine] Skipping id={pid}: only {len(views)} clean views", flush=True)
            continue
        for vw in views:
            vw["image"] = str(cams[vw["frame"]]["file"])
        sam3_jobs.append({"parent_id": pid, "label": info["label"], "prompts": prompts_for_label(info["label"]), "views": views})

    if not sam3_jobs:
        print("[refine] No eligible flagged objects with >= 3 wide views.", flush=True)
        return

    work_json = args.out_dir / "sam3_jobs.json"
    work_json.write_text(json.dumps(sam3_jobs, indent=2))
    sam3_out = args.out_dir / "sam3_splits"
    dets_by_parent = run_sam3_worker(work_json, sam3_out, gpu=args.gpus[0])

    # 2. Triangulate sub-instances and prepare n032000_s020000 manifests
    sub_records = []
    next_sub_id = 9000
    for pid, (lo, hi, label) in sorted(parent_boxes.items()):
        per_view = dets_by_parent.get(str(pid), {})
        tracks = triangulate_subinstances(lo, hi, per_view, cams, K, depth_dir, W, H, support_z=float(lo[2]))
        print(f"[refine] Parent id={pid} ({label}): discovered {len(tracks)} 3D sub-instances", flush=True)
        for ti, tr in enumerate(tracks):
            ang, ob0, ob1 = pick_wide_baseline_pair(tr, cams)
            sub_id = next_sub_id
            next_sub_id += 1
            sub_records.append({
                "sub_id": sub_id, "parent_id": pid, "label": label,
                "support_z": float(lo[2]), "center": tr["center"].tolist(),
                "baseline_deg": round(ang, 1), "pair": [ob0[0], ob1[0]],
                "masks": [ob0[1]["mask"], ob1[1]["mask"]], "track": tr,
            })

    if not sub_records:
        print("[refine] No valid 3D sub-instances triangulated.", flush=True)
        return

    # 3. Prepare fill_ten/{seed}/tools jobs and run n032000_s020000 across GPUs
    FILL_TOOLS = REPO / "outputs/scannetpp_office_seed_retry/fill_ten"
    import shutil
    procs = []
    for si, seed in enumerate(args.seeds):
        sdir = args.out_dir / f"native-{seed}"
        if sdir.exists():
            shutil.rmtree(sdir)
        sdir.mkdir(parents=True)
        (sdir / "poses").mkdir()
        (sdir / "cases").mkdir()
        (sdir / "cache").mkdir()
        shutil.copytree(FILL_TOOLS / str(seed) / "tools", sdir / "tools", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(SK / "native_pose.py", sdir / "tools" / "native_pose.py")

        manifest = []
        for rec in sub_records:
            tag = f"sub_{rec['sub_id']}"
            cdir = sdir / "cases" / tag
            cdir.mkdir(parents=True, exist_ok=True)
            frames_out = []
            tc = np.asarray(rec["center"], dtype=np.float64)
            for k in (0, 1):
                f = rec["pair"][k]
                cam = cams[f]
                im_full = Image.open(cam["file"]).convert("RGB")
                mk_full = np.asarray(Image.open(rec["masks"][k]))
                W_f, H_f = im_full.size
                ys, xs = np.where(mk_full > 127)
                pad = max(60, round(0.45 * max(int(xs.max() - xs.min()), int(ys.max() - ys.min()))))
                x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
                x1, y1 = min(W_f, int(xs.max()) + pad), min(H_f, int(ys.max()) + pad)
                cw, ch = x1 - x0, y1 - y0
                im_full.crop((x0, y0, x1, y1)).save(cdir / f"{f}.jpg", quality=98)
                Image.fromarray(mk_full[y0:y1, x0:x1]).save(cdir / f"{f}.png")

                dp = depth_dir / f"{f}-z.png"
                dep_half = Image.open(dp)
                W_d, H_d = dep_half.size
                sx, sy = W_f / W_d, H_f / H_d
                dx0, dy0 = max(0, int(round(x0 / sx))), max(0, int(round(y0 / sy)))
                dx1, dy1 = min(W_d, int(round(x1 / sx))), min(H_d, int(round(y1 / sy)))
                dep_arr = np.asarray(dep_half.crop((dx0, dy0, dx1, dy1)).resize((cw, ch), Image.Resampling.NEAREST), dtype=np.uint16).copy()
                # Backfill missing/background depth inside transparent-vessel SAM3 mask with triangulated camera depth
                m_sub = mk_full[y0:y1, x0:x1] > 127
                cam_z = float((np.linalg.inv(cam["C"])[:3, :3] @ tc + np.linalg.inv(cam["C"])[:3, 3])[2])
                cam_z_mm = int(round(cam_z * 1000.0))
                bad_dep = m_sub & ((dep_arr == 0) | (np.abs(dep_arr.astype(np.int32) - cam_z_mm) > 180))
                if bad_dep.any():
                    dep_arr[bad_dep] = np.uint16(max(200, min(60000, cam_z_mm)))
                Image.fromarray(dep_arr).save(cdir / f"{f}-depth.png")

                k_c = K.copy(); k_c[:2, 2] -= [x0, y0]
                frames_out.append({
                    "frame": f, "rgb": f"{f}.jpg", "mask": f"{f}.png", "mask_id": 255,
                    "depth": f"{f}-depth.png", "depth_scale": 0.001, "depth_kind": "z",
                    "K": k_c.tolist(), "c2w": cam["C"].tolist(),
                })
            (cdir / "case.json").write_text(json.dumps({"id": tag, "frames": frames_out}, indent=1))
            manifest.append({
                "tag": tag, "scene": args.scene_dir.name, "instance_id": rec["sub_id"],
                "case": str((cdir / "case.json").resolve()),
                "cache": str((sdir / "cache" / f"{tag}.pt").resolve()),
                "gt_bounds": [[tc[0] - 0.08, tc[1] - 0.08, rec["support_z"]], [tc[0] + 0.08, tc[1] + 0.08, rec["support_z"] + 0.25]],
            })
        (sdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
        gpu = args.gpus[si % len(args.gpus)]
        prefix = Path(os.environ.get("SNPP_MODEL_ENV", "/root/miniconda3/envs/sam3d-objects"))
        lib_root = REPO / "outputs/hyperscene_bbox_remaining_20261114/shared_runtime"
        libs = [
            lib_root / "native/usr/lib/x86_64-linux-gnu",
            lib_root / "viz/usr/lib/x86_64-linux-gnu",
            lib_root / "extra",
            Path("/usr/local/cuda/lib64"),
            prefix / "lib",
        ]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu),
            CONDA_PREFIX=str(prefix),
            CUDA_HOME="/usr/local/cuda",
            LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)),
            LIDRA_SKIP_INIT="1",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            EVAL_CUDA_FRACTION=".7",
            HF_HUB_OFFLINE="1",
            SNPP_BENCH=str(sdir.resolve()),
            SNPP_BENCH_TOOLS=str((FILL_TOOLS.parent / "tools").resolve()),
            SNPP_STAGE2_MANIFEST=str((sdir / "manifest.json").resolve()),
        )
        py_bin = str(prefix / "bin/python")
        cmd_str = (
            f"cd {REPO} && "
            f"{py_bin} {sdir / 'tools' / 'cache.py'} 0 1 && "
            f"{py_bin} {sdir / 'tools' / 'decode.py'} decode 0 1 && "
            f"{py_bin} {SK / 'native_pose.py'} {seed}"
        )
        print(f"[refine] Launching n032000_s020000 seed={seed} on GPU {gpu} ({len(manifest)} sub-instances)...", flush=True)
        procs.append((seed, subprocess.Popen(["bash", "-lc", cmd_str], env=env)))
    for seed, pr in procs:
        rc = pr.wait()
        if rc != 0:
            raise RuntimeError(f"n032000_s020000 seed={seed} failed with exit code {rc}")

    # 4. Near-isotropic gravity-locked registration + multi-seed selection per sub-instance
    reg_dir = args.out_dir / "registered_npz"
    reg_dir.mkdir(parents=True, exist_ok=True)
    winners = []
    superseded = set()
    for rec in sub_records:
        cid = f"sub_{rec['sub_id']}"
        best_cand = None
        for seed in args.seeds:
            glb = args.out_dir / f"native-{seed}" / "stage2_ours" / cid / "canonical_stage2.glb"
            if not glb.exists():
                glb = args.out_dir / f"native-{seed}" / "meshes" / cid / "canonical_stage2.glb"
            if not glb.exists():
                continue
            v_w, f_w, c_w, M_w, sc, met = register_near_isotropic_gravity(
                glb, rec["track"], cams, K, W, H, rec["label"], rec["support_z"], max_aniso=args.max_aniso
            )
            if best_cand is None or sc > best_cand[0]:
                best_cand = (sc, seed, glb, v_w, f_w, c_w, M_w, met)
        if best_cand is None:
            continue
        sc, win_seed, glb, v_w, f_w, c_w, M_w, met = best_cand
        npz_path = reg_dir / f"{rec['sub_id']}.npz"
        np.savez_compressed(npz_path, v=v_w, f=f_w, c=c_w)
        superseded.add(rec["parent_id"])
        winners.append({
            "id": rec["sub_id"],
            "parent_id": rec["parent_id"],
            "label": rec["label"],
            "model": "n032000_s020000",
            "seed": win_seed,
            "npz": str(npz_path),
            "glb": str(glb),
            "matrix_world_from_canonical": M_w.tolist(),
            "score": round(sc, 4),
            "metrics": met,
            "bounds": [np.round(v_w.min(0), 4).tolist(), np.round(v_w.max(0), 4).tolist()],
        })

    summary = {
        "gt_3d_used": False,
        "model": "n032000_s020000",
        "superseded_parent_ids": sorted(superseded),
        "refined_subinstances": winners,
    }
    (args.out_dir / "refined_manifest.json").write_text(json.dumps(summary, indent=2))
    print(f"[refine] Done! Refined {len(winners)} sub-instances superseding parents {sorted(superseded)}.", flush=True)


if __name__ == "__main__":
    main()
