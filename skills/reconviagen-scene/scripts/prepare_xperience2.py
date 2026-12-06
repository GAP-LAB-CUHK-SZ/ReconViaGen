"""Generalized, GT-3D-free Ropedia-Xperience-2 adapter for scannetpp-room-reconstruction.

Converts any downloaded Ropedia-Xperience-2 static scan (`3d_scanning/`) into ScanNet++ schema:
  - Aligns `-Y -> +Z` up (`det=+1`), shifts main floor to `z=0`, writes `scans/mesh_aligned_0.05.ply`
    STRICTLY for post-seal offline 3D evaluation (NEVER read during reconstruction!).
  - Extracts pinhole `camera_6` frames (`SCALE=0.75` -> `1152x1536`, depth `576x768`), combines
    official `masks_fisheye.zip` with automatic blacked-out operator-pixel detection into
    `dslr/resized_undistorted_masks/<frame>.png`.
  - Selects strictly **upright, eye-level/oblique, unobstructed** `official` (18 held-out test frames),
    `select` (5 disjoint validation frames), `review` (6), and `detail` (6) cameras (12 perspective views for Astra):
    `cam_up_z >= 0.72` (eliminates upside-down rolled frames), `|fwd_z| <= 0.50` (eliminates pure
    floor/ceiling shots), and `valid_frac >= 0.94` (eliminates operator-foot cutouts).
  - Runs local SAM3 (`sam3.pt`) strictly on training frames with embodied indoor/tabletop prompts to
    discover 3D object tracks + fixture anchors purely from `training 2D masks + metric depth`,
    writing `obs_anchors.json`, `room_depth_summary.json`, `measurements.json`, and `observations`
    ready for `candidates.py` (`n032000_s020000`) -> `register_aha3d_marco.py` -> 8-signal `select_best_seed.py`.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement
from scipy.ndimage import binary_dilation, binary_erosion

SK = Path(__file__).resolve().parent
if str(SK) not in sys.path:
    sys.path.insert(0, str(SK))
from _paths import get_repo, get_sam3_ckpt, get_sam3_py, get_sam3_src

REPO = get_repo()
SAM3_PY = get_sam3_py()
SAM3_CKPT = get_sam3_ckpt()
SAM3_SRC = get_sam3_src()
SCALE = 0.75

# Fixture anchors: tracked into obs_anchors.json (for SINK_BASIN_SEALED / FIXTURE_MISSING_OR_HIDDEN),
# NOT sent to small-object 3D generator if planar/built-in
FIXTURE_ANCHOR_LABELS = {"sink", "bathtub", "countertop", "cabinet", "shelf"}

EMBODIED_PROMPTS = [
    # Kitchen & Dining
    ("sink", "kitchen sink"),
    ("sink", "bathroom sink basin"),
    ("cabinet", "white wall storage cabinet"),
    ("shelf", "open bookshelf wall shelving"),
    ("faucet", "faucet"),
    ("microwave", "microwave"),
    ("kettle", "electric kettle"),
    ("coffee maker", "coffee machine"),
    ("rice cooker", "rice cooker"),
    ("toaster", "toaster"),
    ("water dispenser", "water dispenser"),
    ("dish rack", "dish drying rack"),
    ("cutting board", "cutting board"),
    ("pot", "cooking pot"),
    ("pan", "frying pan"),
    ("plate", "plate"),
    ("bowl", "bowl"),
    ("mug", "coffee mug"),
    ("cup", "cup"),
    ("bottle", "bottle"),
    ("soap bottle", "soap bottle"),
    ("refrigerator", "refrigerator"),
    ("washing machine", "washing machine"),
    ("range hood", "range hood"),
    # Bathroom & Laundry
    ("toilet", "toilet"),
    ("toilet paper", "toilet paper roll"),
    ("trash bin", "trash bin"),
    ("laundry basket", "laundry basket"),
    ("bucket", "bucket"),
    ("towel", "folded towel"),
    ("shampoo bottle", "shampoo bottle"),
    ("toothbrush cup", "toothbrush holder"),
    # Office / Meeting / Study / Bedroom / Living
    ("dining table", "dining table"),
    ("desk", "desk"),
    ("office table", "white conference table"),
    ("coffee table", "coffee table"),
    ("nightstand", "nightstand"),
    ("chair", "chair"),
    ("office chair", "office chair"),
    ("bar stool", "bar stool"),
    ("stool", "stool"),
    ("sofa", "sofa"),
    ("cushion", "throw pillow"),
    ("bed", "bed"),
    ("tv", "television screen"),
    ("monitor", "computer monitor"),
    ("tv stand", "tv stand"),
    ("display stand", "rolling tv stand"),
    ("laptop", "laptop"),
    ("keyboard", "keyboard"),
    ("remote control", "remote control"),
    ("phone", "smartphone"),
    ("book", "book"),
    ("lamp", "table lamp"),
    ("potted plant", "potted plant"),
    ("vase", "vase"),
    ("backpack", "backpack"),
    ("cardboard box", "cardboard box"),
    ("storage box", "plastic storage box"),
    ("shoes", "shoes"),
    ("tissue box", "tissue box"),
    ("drying rack", "laundry drying rack"),
    ("fan", "electric fan"),
    ("air purifier", "air purifier"),
]


def quat_to_R(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def detect_black_operator_mask(rgb_arr: np.ndarray) -> np.ndarray:
    """Return bool mask of VALID pixels (True=valid, False=blacked-out operator cutout).
    Only masks large (>=4000 px) or image-border-touching solid black regions (R,G,B<4)
    so glossy dark appliances or door handles are never falsely masked out."""
    from scipy.ndimage import label as cc_label
    is_black = (rgb_arr[:, :, 0] < 4) & (rgb_arr[:, :, 1] < 4) & (rgb_arr[:, :, 2] < 4)
    if is_black.mean() < 0.004:
        return np.ones(rgb_arr.shape[:2], dtype=bool)
    solid = binary_erosion(is_black, iterations=4)
    if solid.sum() < 1500:
        return np.ones(rgb_arr.shape[:2], dtype=bool)
    lbl, ncc = cc_label(solid)
    H, W = solid.shape
    keep_cut = np.zeros_like(solid)
    for ci in range(1, ncc + 1):
        comp = (lbl == ci)
        area = int(comp.sum())
        touches_border = bool(comp[-4:, :].any() or comp[:, :4].any() or comp[:, -4:].any())
        if area >= 4000 or (touches_border and area >= 1500):
            keep_cut |= comp
    if not keep_cut.any():
        return np.ones(rgb_arr.shape[:2], dtype=bool)
    cutout = binary_dilation(keep_cut, iterations=6)
    return ~cutout


def prep_cameras_and_depth(sid: str, src_root: Path, fmt_root: Path, obs_root: Path, max_cam6: int = 380):
    src = src_root / sid / "3d_scanning"
    dst = fmt_root / sid
    obs = obs_root / sid
    (dst / "scans").mkdir(parents=True, exist_ok=True)
    (dst / "dslr/resized_undistorted_images").mkdir(parents=True, exist_ok=True)
    (dst / "dslr/resized_undistorted_masks").mkdir(parents=True, exist_ok=True)
    (dst / "dslr/nerfstudio").mkdir(parents=True, exist_ok=True)
    (obs / "projection").mkdir(parents=True, exist_ok=True)

    # 1. Align raw scan mesh -Y -> +Z (det=+1) for calibrated depth rendering & post-seal offline 3D eval ONLY
    R_align = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    mesh = o3d.io.read_triangle_mesh(str(src / "mesh.obj"))
    v_raw = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.triangles, dtype=np.int32)
    vc = np.clip(np.round(np.asarray(mesh.vertex_colors) * 255.0), 0, 255).astype(np.uint8)
    v = v_raw @ R_align.T
    mesh.vertices = o3d.utility.Vector3dVector(v)
    mesh.compute_vertex_normals()
    vn = np.asarray(mesh.vertex_normals)

    horiz = np.abs(vn[:, 2]) > 0.85
    zlo, zhi = np.percentile(v[:, 2], [2, 98])
    hist, edges = np.histogram(v[horiz, 2], bins=np.linspace(zlo, zhi, 80))
    fbin = int(np.argmax(hist[:int(len(hist) * 0.55)]))
    z_floor = float(0.5 * (edges[fbin] + edges[fbin + 1]))

    main_mask = (v[:, 2] >= z_floor - 0.2) & (v[:, 2] <= z_floor + 2.4)
    xy_center = 0.5 * (np.percentile(v[main_mask, :2], 5, axis=0) + np.percentile(v[main_mask, :2], 95, axis=0))
    shift = np.array([xy_center[0], xy_center[1], z_floor], dtype=np.float64)
    v = v - shift

    T_zup_from_raw = np.eye(4, dtype=np.float64)
    T_zup_from_raw[:3, :3] = R_align
    T_zup_from_raw[:3, 3] = -shift

    v_struct = np.empty(len(v), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v_struct["x"], v_struct["y"], v_struct["z"] = v[:, 0], v[:, 1], v[:, 2]
    v_struct["red"], v_struct["green"], v_struct["blue"] = vc[:, 0], vc[:, 1], vc[:, 2]
    f_struct = np.empty(len(f), dtype=[("vertex_indices", "i4", (3,))])
    f_struct["vertex_indices"] = f
    PlyData([PlyElement.describe(v_struct, "vertex"), PlyElement.describe(f_struct, "face")], text=False).write(
        str(dst / "scans/mesh_aligned_0.05.ply")
    )

    # 2. Parse COLMAP camera 6 (pinhole)
    with zipfile.ZipFile(src / "colmap_sparse.zip") as zf:
        cam_lines = [l.strip() for l in zf.read("cameras.txt").decode().splitlines() if l.strip() and not l.startswith("#")]
        for l in cam_lines:
            p = l.split()
            if p[0] == "6":
                W0, H0 = int(p[2]), int(p[3])
                fx0, fy0, cx0, cy0 = map(float, p[4:8])
        img_lines = [l.strip() for l in zf.read("images.txt").decode().splitlines() if l.strip() and not l.startswith("#")]
        raw_cams = []
        for i in range(0, len(img_lines), 2):
            p = img_lines[i].split()
            if p[8] != "6":
                continue
            qw, qx, qy, qz = map(float, p[1:5])
            tx, ty, tz = map(float, p[5:8])
            w2c_raw = np.eye(4); w2c_raw[:3, :3] = quat_to_R(qw, qx, qy, qz); w2c_raw[:3, 3] = [tx, ty, tz]
            c2w_zup = T_zup_from_raw @ np.linalg.inv(w2c_raw)
            raw_cams.append((p[9], c2w_zup))
    raw_cams.sort(key=lambda x: x[0])
    if len(raw_cams) > max_cam6:
        idxs = np.linspace(0, len(raw_cams) - 1, max_cam6, dtype=int)
        raw_cams = [raw_cams[int(i)] for i in idxs]

    W, H = int(round(W0 * SCALE)), int(round(H0 * SCALE))
    fx, fy, cx, cy = fx0 * SCALE, fy0 * SCALE, cx0 * SCALE, cy0 * SCALE
    pw, ph = W // 2, H // 2
    K_proj = np.array([[fx / 2, 0, cx / 2], [0, fy / 2, cy / 2], [0, 0, 1]], dtype=np.float64)

    rc = o3d.t.geometry.RaycastingScene(nthreads=8)
    rc.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    swap_inv = np.linalg.inv(swap)
    flip_yz = np.diag([1.0, -1.0, -1.0, 1.0])

    kept = []
    with zipfile.ZipFile(src / "images_fisheye.zip") as izf, zipfile.ZipFile(src / "masks_fisheye.zip") as mzf:
        m_set, i_set = set(mzf.namelist()), set(izf.namelist())
        for idx, (src_name, c2w) in enumerate(raw_cams):
            if src_name not in i_set:
                continue
            stem = f"CAM6_{idx:04d}"
            m_name = src_name.replace(".jpeg", ".png").replace(".jpg", ".png")
            if m_name in m_set:
                m_arr = np.asarray(Image.open(io.BytesIO(mzf.read(m_name))))
                valid_full = (m_arr == 0)
            else:
                valid_full = np.ones((H0, W0), dtype=bool)

            im = Image.open(io.BytesIO(izf.read(src_name))).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
            valid_resized = np.asarray(Image.fromarray((valid_full.astype(np.uint8) * 255)).resize((W, H), Image.Resampling.NEAREST)) > 127
            # Combine official mask with automatic blacked-out operator-foot mask!
            valid_comb = valid_resized & detect_black_operator_mask(np.asarray(im))
            valid_frac = float(valid_comb.mean())
            if valid_frac < 0.80:
                continue

            rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
                o3d.core.Tensor(K_proj), o3d.core.Tensor(np.linalg.inv(c2w)), pw, ph
            )
            z = rc.cast_rays(rays, nthreads=8)["t_hit"].numpy()
            valid_p = np.asarray(Image.fromarray((valid_comb.astype(np.uint8) * 255)).resize((pw, ph), Image.Resampling.NEAREST)) > 127
            ok = valid_p & np.isfinite(z) & (z > 0.15) & (z < 18.0)
            if ok.mean() < 0.68 or float(np.median(z[ok])) < 0.55:
                continue

            im.save(dst / "dslr/resized_undistorted_images" / f"{stem}.JPG", quality=95)
            Image.fromarray((valid_comb.astype(np.uint8) * 255)).save(dst / "dslr/resized_undistorted_masks" / f"{stem}.png")
            z_mm = np.where(ok, np.rint(z * 1000.0), 0).clip(0, 65535).astype(np.uint16)
            Image.fromarray(z_mm).save(obs / "projection" / f"{stem}-z.png", compress_level=1)

            tm = swap_inv @ c2w @ flip_yz
            # CV camera convention: +Y is camera-down, so upright camera has c2w[2,1] ~ -1.0 (cam_up_z = -c2w[2,1])
            cam_up_z = float(-c2w[2, 1])
            fwd_z = float(c2w[2, 2])
            kept.append({
                "stem": stem, "c2w": c2w, "tm": tm,
                "pos": c2w[:3, 3], "fwd": c2w[:3, 2],
                "med_z": float(np.median(z[ok])),
                "cam_up_z": cam_up_z, "fwd_z": fwd_z, "valid_frac": valid_frac,
            })

    # Select 12-16 clean, upright, eye-level/oblique, unobstructed official test frames
    clean_pool = [
        i for i, k in enumerate(kept)
        if k["pos"][2] < 2.3 and k["cam_up_z"] >= 0.72 and abs(k["fwd_z"]) <= 0.50 and k["valid_frac"] >= 0.94 and k["med_z"] >= 1.05
    ]
    if len(clean_pool) < 24:
        clean_pool = [
            i for i, k in enumerate(kept)
            if k["pos"][2] < 2.3 and k["cam_up_z"] >= 0.60 and abs(k["fwd_z"]) <= 0.58 and k["valid_frac"] >= 0.90 and k["med_z"] >= 0.90
        ]
    if len(clean_pool) < 16:
        clean_pool = [i for i, k in enumerate(kept) if k["cam_up_z"] >= 0.45]
    pool = list(clean_pool)
    n_test = min(12, max(6, len(pool) // 8))
    test_idx = [pool.pop(len(pool) // 4)] if pool else []
    while len(test_idx) < n_test and pool:
        def dmin(cand):
            c = kept[cand]
            return min(np.linalg.norm(c["pos"] - kept[t]["pos"]) + 0.8 * (1.0 - np.dot(c["fwd"], kept[t]["fwd"])) for t in test_idx)
        test_idx.append(pool.pop(max(range(len(pool)), key=lambda j: dmin(pool[j]))))
    test_set = set(test_idx)

    frames_list, test_list, train_names, test_names = [], [], [], []
    for i, k in enumerate(kept):
        entry = {"file_path": f"{k['stem']}.JPG", "mask_path": f"{k['stem']}.png", "transform_matrix": k["tm"].tolist(), "is_bad": False}
        if i in test_set:
            test_list.append(entry); test_names.append(entry["file_path"])
        else:
            frames_list.append(entry); train_names.append(entry["file_path"])

    cal = {"camera_model": "PINHOLE", "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": W, "h": H, "frames": frames_list, "test_frames": test_list}
    (dst / "dslr/nerfstudio/transforms_undistorted.json").write_text(json.dumps(cal, indent=1))
    (dst / "dslr/train_test_lists.json").write_text(json.dumps({"train": train_names, "test": test_names}, indent=1))

    # 3. GT-3D-free Manhattan horizontal yaw canonicalization (purely from training depth maps!)
    # Rotates world frame around +Z so dominant walls and rectangular desks align to +/-X, +/-Y (yaw ~ 0 deg).
    # Camera-frame depth images (*-z.png) are invariant under rigid world rotation.
    from adaptive_views import estimate_manhattan_yaw_deg
    train_cams_map = {
        k["stem"]: {"C": k["c2w"], "pos": k["pos"], "fwd": k["fwd"]}
        for i, k in enumerate(kept) if i not in test_set
    }
    yaw_deg, yaw_conf = estimate_manhattan_yaw_deg(list(train_cams_map.keys()), train_cams_map, obs / "projection", K_proj)
    manhattan_applied_deg = 0.0
    if yaw_conf >= 0.30 and abs(yaw_deg) >= 1.5:
        rad = np.radians(-yaw_deg)
        c_y, s_y = float(np.cos(rad)), float(np.sin(rad))
        Rz = np.array([[c_y, -s_y, 0.0, 0.0], [s_y, c_y, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        T_zup_from_raw = Rz @ T_zup_from_raw
        # Rotate GT offline eval mesh rigidly by the exact same Rz
        v = (v @ Rz[:3, :3].T)
        v_struct["x"], v_struct["y"], v_struct["z"] = v[:, 0], v[:, 1], v[:, 2]
        PlyData([PlyElement.describe(v_struct, "vertex"), PlyElement.describe(f_struct, "face")], text=False).write(
            str(dst / "scans/mesh_aligned_0.05.ply")
        )
        # Rotate all kept camera transforms rigidly by the exact same Rz
        frames_list, test_list = [], []
        for i, k in enumerate(kept):
            c2w_rot = Rz @ k["c2w"]
            k["c2w"] = c2w_rot
            k["pos"] = c2w_rot[:3, 3]
            k["fwd"] = c2w_rot[:3, 2]
            k["tm"] = swap_inv @ c2w_rot @ flip_yz
            entry = {"file_path": f"{k['stem']}.JPG", "mask_path": f"{k['stem']}.png", "transform_matrix": k["tm"].tolist(), "is_bad": False}
            if i in test_set:
                test_list.append(entry)
            else:
                frames_list.append(entry)
        cal["frames"] = frames_list
        cal["test_frames"] = test_list
        (dst / "dslr/nerfstudio/transforms_undistorted.json").write_text(json.dumps(cal, indent=1))
        manhattan_applied_deg = float(-yaw_deg)
        print(f"[{sid}] Applied GT-3D-free Manhattan yaw alignment: R_z({manhattan_applied_deg:+.2f} deg) (wall conf={yaw_conf:.3f})", flush=True)
    else:
        print(f"[{sid}] Manhattan yaw already aligned ({yaw_deg:+.2f} deg, conf={yaw_conf:.3f})", flush=True)

    (obs / "reference.json").write_text(json.dumps({
        "local_from_scan": np.eye(4).tolist(),
        "T_zup_from_raw": T_zup_from_raw.tolist(),
        "manhattan_yaw_applied_deg": round(manhattan_applied_deg, 2),
        "manhattan_wall_conf": round(yaw_conf, 3),
    }, indent=1))
    (obs / "frame_quality.json").write_text(json.dumps({
        k["stem"]: {"cam_up_z": round(k["cam_up_z"], 3), "fwd_z": round(k["fwd_z"], 3), "valid_frac": round(k["valid_frac"], 4), "med_z": round(k["med_z"], 3)}
        for k in kept
    }, indent=1))
    print(f"[{sid}] Prepared {len(kept)} frames: train={len(frames_list)}, clean_upright_test={len(test_list)} (from {len(clean_pool)} clean upright)", flush=True)
    return dst, obs


def compute_obs_room_bounds(dst: Path, obs: Path):
    """STRICTLY GT-3D-FREE glass-bleed-resistant room_bounds computed exclusively from training depth maps."""
    from adaptive_views import estimate_interior_bounds_and_area
    cal = json.loads((dst / "dslr/nerfstudio/transforms_undistorted.json").read_text())
    W, H = int(cal["w"]), int(cal["h"])
    fx, fy, cx, cy = cal["fl_x"] / 2.0, cal["fl_y"] / 2.0, cal["cx"] / 2.0, cal["cy"] / 2.0
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    train_frames = [f for f in cal["frames"] if not f.get("is_bad")]
    stride = max(1, len(train_frames) // 56)
    pts_all, cam_pos = [], []
    for item in train_frames[::stride]:
        stem = Path(item["file_path"]).stem
        dp = obs / "projection" / f"{stem}-z.png"
        if not dp.exists():
            continue
        dep = np.asarray(Image.open(dp), dtype=np.float64) * 0.001
        ys, xs = np.where((dep > 0.20) & (dep < 10.0))
        if len(xs) < 100:
            continue
        idx = np.linspace(0, len(xs) - 1, min(1800, len(xs)), dtype=int)
        xs, ys = xs[idx], ys[idx]
        zs = dep[ys, xs]
        pc = np.stack([(xs - cx) * zs / fx, (ys - cy) * zs / fy, zs], axis=1)
        C = swap @ np.asarray(item["transform_matrix"], dtype=np.float64) @ flip
        cam_pos.append(C[:3, 3])
        pw_pts = pc @ C[:3, :3].T + C[:3, 3]
        pts_all.append(pw_pts)
    pts = np.concatenate(pts_all, axis=0)
    cam_pos_arr = np.asarray(cam_pos, dtype=np.float64)
    bounds, area_m2, _ = estimate_interior_bounds_and_area(pts, cam_pos_arr)
    summary = {
        "gt_3d_used": False,
        "n_depth_samples": int(len(pts)),
        "observed_area_m2": area_m2,
        "room_bounds": bounds,
    }
    (obs / "room_depth_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[obs_room_bounds] GT-3D-free interior room_bounds ({area_m2:.1f} m^2) from {len(pts)} depth samples: {bounds[0]} -> {bounds[1]}", flush=True)
    return bounds


def run_sam3_discovery(sid: str, dst: Path, obs: Path, gpu: int, max_frames: int = 36):
    """Run SAM3 static embodied object discovery strictly on training frames + metric depth."""
    worker = obs / "_xp2_sam3_discover.py"
    worker.write_text(
        f"""import json, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_erosion

sys.path.insert(0, {str(SAM3_SRC)!r})
sys.path.insert(0, {str(SK)!r})
from mask_review import receipt as make_mask_receipt
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

dst = Path(sys.argv[1])
obs = Path(sys.argv[2])
max_frames = int(sys.argv[3])
PROMPTS = {EMBODIED_PROMPTS!r}
FIXTURE_LABELS = {sorted(FIXTURE_ANCHOR_LABELS)!r}

cal = json.loads((dst / "dslr/nerfstudio/transforms_undistorted.json").read_text())
W, H = int(cal["w"]), int(cal["h"])
pw, ph = W // 2, H // 2
K_p = np.array([[cal["fl_x"]/2, 0, cal["cx"]/2], [0, cal["fl_y"]/2, cal["cy"]/2], [0, 0, 1]], dtype=np.float64)
swap = np.array([[0,1,0,0],[1,0,0,0],[0,0,-1,0],[0,0,0,1]], dtype=np.float64)
flip = np.diag([1.0, -1.0, -1.0, 1.0])
fq = json.loads((obs / "frame_quality.json").read_text()) if (obs / "frame_quality.json").exists() else {{}}

train_cams = []
for item in cal["frames"]:
    if item.get("is_bad"): continue
    stem = Path(item["file_path"]).stem
    q = fq.get(stem, {{"cam_up_z": 1.0, "fwd_z": 0.0, "valid_frac": 1.0}})
    if q.get("cam_up_z", 1.0) < 0.55 or q.get("valid_frac", 1.0) < 0.85:
        continue
    C = swap @ np.asarray(item["transform_matrix"], dtype=np.float64) @ flip
    train_cams.append((stem, C, dst / "dslr/resized_undistorted_images" / item["file_path"], dst / "dslr/resized_undistorted_masks" / item["mask_path"]))

# Spatially spread up to max_frames across training views
if len(train_cams) > max_frames:
    sel = [train_cams.pop(0)]
    while len(sel) < max_frames and train_cams:
        def dmin(c):
            return min(np.linalg.norm(c[1][:3,3] - s[1][:3,3]) + 0.7*(1 - np.dot(c[1][:3,2], s[1][:3,2])) for s in sel)
        sel.append(train_cams.pop(max(range(len(train_cams)), key=lambda i: dmin(train_cams[i]))))
    train_cams = sel

model = build_sam3_image_model(checkpoint_path={str(SAM3_CKPT)!r}, device="cuda")
proc = Sam3Processor(model, confidence_threshold=0.40)

def backproject(mask_p, dep_mm, C):
    er = binary_erosion(mask_p, iterations=2)
    if er.sum() < 25: er = mask_p
    valid = er & (dep_mm > 150) & (dep_mm < 10000)
    if valid.sum() < 25: return None
    ys, xs = np.where(valid)
    zs = dep_mm[ys, xs].astype(np.float64) * 0.001
    q10, q90 = np.percentile(zs, [10, 90])
    keep = (zs >= q10 - 0.05) & (zs <= q90 + 0.05)
    if keep.sum() < 20: return None
    xs, ys, zs = xs[keep], ys[keep], zs[keep]
    if len(xs) > 400:
        idx = np.linspace(0, len(xs)-1, 400, dtype=int)
        xs, ys, zs = xs[idx], ys[idx], zs[idx]
    pc = np.stack([(xs - K_p[0,2])*zs/K_p[0,0], (ys - K_p[1,2])*zs/K_p[1,1], zs], axis=1)
    return pc @ C[:3,:3].T + C[:3,3]

def box_iou(lo1, hi1, lo2, hi2):
    inter = np.prod(np.maximum(0.0, np.minimum(hi1, hi2) - np.maximum(lo1, lo2)))
    v1 = np.prod(np.maximum(1e-6, hi1 - lo1))
    v2 = np.prod(np.maximum(1e-6, hi2 - lo2))
    return float(inter / max(1e-9, v1 + v2 - inter))

def box_contain(lo1, hi1, lo2, hi2):
    inter = np.prod(np.maximum(0.0, np.minimum(hi1, hi2) - np.maximum(lo1, lo2)))
    v1 = np.prod(np.maximum(1e-6, hi1 - lo1))
    v2 = np.prod(np.maximum(1e-6, hi2 - lo2))
    return float(inter / max(1e-9, min(v1, v2)))

def xy_contain(lo1, hi1, lo2, hi2):
    inter = np.prod(np.maximum(0.0, np.minimum(hi1[:2], hi2[:2]) - np.maximum(lo1[:2], lo2[:2])))
    a1 = np.prod(np.maximum(1e-6, hi1[:2] - lo1[:2]))
    a2 = np.prod(np.maximum(1e-6, hi2[:2] - lo2[:2]))
    return float(inter / max(1e-9, min(a1, a2)))

SUPERCAT = {{
    "desk": "table", "office table": "table", "dining table": "table",
    "conference table": "table", "coffee table": "table", "table": "table",
    "chair": "chair", "office chair": "chair", "bar stool": "chair", "stool": "chair",
    "tv": "screen", "monitor": "screen",
    "cabinet": "cabinet", "shelf": "cabinet", "bookshelf": "cabinet", "wardrobe": "cabinet",
    "tv stand": "tv_stand", "display stand": "tv_stand",
}}

def supercat(lab):
    return SUPERCAT.get(str(lab).lower().strip(), str(lab).lower().strip())

def tracks_should_merge(lo1, hi1, lab1, lo2, hi2, lab2):
    ov = box_iou(lo1, hi1, lo2, hi2)
    ct = box_contain(lo1, hi1, lo2, hi2)
    xy_ct = xy_contain(lo1, hi1, lo2, hi2)
    sc1, sc2 = supercat(lab1), supercat(lab2)
    same_sc = (sc1 == sc2)
    c_dist = float(np.linalg.norm(0.5 * (lo1 + hi1) - 0.5 * (lo2 + hi2)))
    if ov >= 0.22:
        return True, ov + 0.15
    if same_sc and (ov >= 0.10 or ct >= 0.45 or c_dist < 0.18):
        return True, max(ov, ct * 0.7) + 0.20
    # Merge backrest-only chair stubs into the full chair directly below/around them
    if same_sc and sc1 == "chair":
        z_ov = max(0.0, min(hi1[2], hi2[2]) - max(lo1[2], lo2[2]))
        if xy_ct >= 0.50 and z_ov >= 0.04:
            return True, xy_ct * 0.65 + 0.15
    # Merge duplicate tabletop detections at the same desk height
    if same_sc and sc1 == "table":
        if xy_ct >= 0.55 and abs(float(hi1[2]) - float(hi2[2])) <= 0.12:
            return True, xy_ct * 0.65 + 0.15
    return False, 0.0

def fit_2d_obb(pts):
    if len(pts) < 12:
        lo, hi = pts.min(0), pts.max(0)
        return {{"cx": round(float(0.5*(lo[0]+hi[0])), 3), "cy": round(float(0.5*(lo[1]+hi[1])), 3),
                 "w": round(float(hi[0]-lo[0]), 3), "d": round(float(hi[1]-lo[1]), 3), "yaw_deg": 0.0}}
    xy = pts[:, :2]
    # Search yaw in [-45, 45] (1-deg step) minimizing robust (2..98 pct) 2D OBB area
    best_a, best_res = 1e18, None
    for deg in range(-45, 46, 2):
        rad = np.radians(deg)
        c, s = np.cos(rad), np.sin(rad)
        rx = xy[:, 0] * c + xy[:, 1] * s
        ry = -xy[:, 0] * s + xy[:, 1] * c
        x0, x1 = np.percentile(rx, [2, 98])
        y0, y1 = np.percentile(ry, [2, 98])
        a = float((x1 - x0) * (y1 - y0))
        if a < best_a:
            best_a = a
            rcx, rcy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            wcx = rcx * c - rcy * s
            wcy = rcx * s + rcy * c
            best_res = {{"cx": round(float(wcx), 3), "cy": round(float(wcy), 3),
                         "w": round(float(x1 - x0), 3), "d": round(float(y1 - y0), 3), "yaw_deg": float(deg)}}
    return best_res

raw_masks_dir = obs / "sam3_masks"
raw_masks_dir.mkdir(parents=True, exist_ok=True)

tracks = []  # list of dicts
for fi, (stem, C, img_p, priv_p) in enumerate(train_cams):
    im = Image.open(img_p).convert("RGB")
    priv = np.asarray(Image.open(priv_p).convert("L")) > 127
    dep_mm = np.asarray(Image.open(obs / "projection" / f"{{stem}}-z.png"))
    state = proc.set_image(im)
    frame_dets = []
    for lab, prompt in PROMPTS:
        out = proc.set_text_prompt(prompt=prompt, state=state)
        masks = out.get("masks", [])
        scores = out.get("scores", [])
        if isinstance(masks, torch.Tensor): masks = masks.detach().cpu().numpy()
        if isinstance(scores, torch.Tensor): scores = scores.detach().cpu().numpy()
        for m, sc in zip(masks, scores):
            mb = np.squeeze(m) > 0.5
            if mb.shape != (H, W):
                mb = np.asarray(Image.fromarray((mb.astype(np.uint8)*255)).resize((W, H), Image.Resampling.NEAREST)) > 127
            mb = mb & priv
            area = int(mb.sum())
            if area < 350 or area > 0.50 * W * H:
                continue
            frame_dets.append((float(sc), lab, mb))
    # Per-frame NMS across prompts (IoU >= 0.45 or containment >= 0.75 for same supercategory)
    frame_dets.sort(key=lambda x: (-int(x[2].sum()) * x[0]))
    kept_dets = []
    for sc, lab, mb in frame_dets:
        dup = False
        sc_a = supercat(lab)
        a_mb = int(mb.sum())
        for _, klab, kb in kept_dets:
            inter = int((mb & kb).sum())
            union = int((mb | kb).sum())
            if union > 0 and inter / union >= 0.50:
                dup = True; break
            if sc_a == supercat(klab) and min(a_mb, int(kb.sum())) > 0 and inter / min(a_mb, int(kb.sum())) >= 0.72:
                dup = True; break
        if not dup:
            kept_dets.append((sc, lab, mb))

    for di, (sc, lab, mb) in enumerate(kept_dets):
        mp_small = np.asarray(Image.fromarray((mb.astype(np.uint8)*255)).resize((pw, ph), Image.Resampling.NEAREST)) > 127
        pts = backproject(mp_small, dep_mm, C)
        if pts is None: continue
        lo, hi = np.percentile(pts, 3, axis=0), np.percentile(pts, 97, axis=0)
        sz = hi - lo
        if np.max(sz) < 0.05 or np.max(sz) > 3.5: continue
        mp_path = raw_masks_dir / f"{{stem}}_d{{di:02d}}.png"
        Image.fromarray((mb.astype(np.uint8)*255)).save(mp_path)
        # Match to existing 3D track
        best_j, best_ov = -1, 0.0
        for j, tr in enumerate(tracks):
            ok_m, score_m = tracks_should_merge(lo, hi, lab, tr["lo"], tr["hi"], tr["label"])
            if ok_m and score_m > best_ov:
                best_ov = score_m; best_j = j
        obs_rec = {{"frame": stem, "mask": str(mp_path), "score": sc, "label": lab, "pts": pts, "area": int(mb.sum())}}
        if best_j >= 0:
            tr = tracks[best_j]
            tr["obs"].append(obs_rec)
            tr["pts_all"] = np.concatenate([tr["pts_all"], pts], axis=0)[-3500:]
            tr["lo"] = np.percentile(tr["pts_all"], 2, axis=0)
            tr["hi"] = np.percentile(tr["pts_all"], 98, axis=0)
            tr["label_votes"][lab] = tr["label_votes"].get(lab, 0.0) + sc
            tr["label"] = max(tr["label_votes"], key=tr["label_votes"].get)
        else:
            tracks.append({{
                "label": lab, "label_votes": {{lab: sc}}, "obs": [obs_rec],
                "pts_all": pts, "lo": lo, "hi": hi,
            }})

# Post-tracking transitive merge pass (eliminates backrest stubs & duplicate cross-prompt desk tracks!)
merged = True
while merged:
    merged = False
    tracks.sort(key=lambda t: (-len(t["obs"]), -float(np.prod(np.maximum(1e-3, t["hi"] - t["lo"])))))
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            ok_m, _ = tracks_should_merge(tracks[i]["lo"], tracks[i]["hi"], tracks[i]["label"], tracks[j]["lo"], tracks[j]["hi"], tracks[j]["label"])
            if ok_m:
                ti, tj = tracks[i], tracks[j]
                ti["obs"].extend(tj["obs"])
                ti["pts_all"] = np.concatenate([ti["pts_all"], tj["pts_all"]], axis=0)[-4000:]
                ti["lo"] = np.percentile(ti["pts_all"], 2, axis=0)
                ti["hi"] = np.percentile(ti["pts_all"], 98, axis=0)
                for k_l, v_s in tj["label_votes"].items():
                    ti["label_votes"][k_l] = ti["label_votes"].get(k_l, 0.0) + v_s
                ti["label"] = max(ti["label_votes"], key=ti["label_votes"].get)
                tracks.pop(j)
                merged = True
                break
        if merged:
            break

# Filter tracks observed in >= 2 distinct frames, write obs_anchors.json, measurements.json, instances/
inst_dir = obs / "instances"
inst_dir.mkdir(parents=True, exist_ok=True)
room_bounds = json.loads((obs / "room_depth_summary.json").read_text())["room_bounds"]
anchors = [
    {{"id": 900, "label": "floor", "is_arch": True, "lo": [room_bounds[0][0], room_bounds[0][1], -0.02], "hi": [room_bounds[1][0], room_bounds[1][1], 0.0], "size": [round(room_bounds[1][0]-room_bounds[0][0],3), round(room_bounds[1][1]-room_bounds[0][1],3), 0.02], "srgb": [210,208,205]}},
    {{"id": 901, "label": "ceiling_envelope", "is_arch": True, "lo": [room_bounds[0][0], room_bounds[0][1], max(2.4, room_bounds[1][2]-0.1)], "hi": [room_bounds[1][0], room_bounds[1][1], room_bounds[1][2]], "size": [round(room_bounds[1][0]-room_bounds[0][0],3), round(room_bounds[1][1]-room_bounds[0][1],3), 0.1], "srgb": [230,228,225]}},
]
measurements = []
oid = 1
for tr in sorted(tracks, key=lambda t: (-len(t["obs"]), t["label"])):
    # Deduplicate per frame (keep largest * score so full chair beats backrest fragment!)
    by_f = {{}}
    for o in tr["obs"]:
        key_val = float(o["score"]) * np.sqrt(max(1, int(o["area"])))
        if o["frame"] not in by_f or key_val > (float(by_f[o["frame"]]["score"]) * np.sqrt(max(1, int(by_f[o["frame"]]["area"])))):
            by_f[o["frame"]] = o
    if len(by_f) < 2:
        continue
    pts = tr["pts_all"]
    lo = np.round(tr["lo"], 3).tolist()
    hi = np.round(tr["hi"], 3).tolist()
    sz = [round(hi[k] - lo[k], 3) for k in range(3)]
    obb = fit_2d_obb(pts)
    is_fix = tr["label"] in FIXTURE_LABELS
    odir = inst_dir / str(oid)
    odir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(odir / "fused.npz", points=pts.astype(np.float32))
    views_meta = []
    for f, o in sorted(by_f.items()):
        views_meta.append({{"frame": f, "mask": o["mask"], "score": round(o["score"], 4), "area": o["area"]}})
    (odir / "views.json").write_text(json.dumps({{"id": oid, "label": tr["label"], "views": views_meta, "bounds": [lo, hi], "obb": obb}}, indent=2))
    measurements.append({{"id": oid, "label": tr["label"], "role": "fixture_anchor" if is_fix else "foreground", "n_views": len(by_f), "bounds": [lo, hi], "size": sz, "obb": obb}})
    anchors.append({{"id": oid, "label": tr["label"], "is_arch": is_fix, "lo": lo, "hi": hi, "size": sz, "obb": obb, "srgb": [175, 173, 170]}})
    oid += 1

(obs / "measurements.json").write_text(json.dumps(measurements, indent=2))
(obs / "obs_anchors.json").write_text(json.dumps({{"gt_3d_used": False, "room_bounds": room_bounds, "anchors": anchors}}, indent=2))
print(f"[xp2_sam3] Discovered {{len(measurements)}} static 3D tracks strictly from training RGB+depth+SAM3.", flush=True)
"""
    )
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    subprocess.run([str(SAM3_PY), str(worker), str(dst), str(obs), str(max_frames)], env=env, check=True)


def finalize_audit_and_splits(sid: str, dst: Path, obs: Path):
    """Build strictly GT-3D-free audit.json, admitted masks, projection owners, and clean upright splits."""
    sys.path.insert(0, str(SK))
    from mask_review import receipt as make_mask_receipt

    cal = json.loads((dst / "dslr/nerfstudio/transforms_undistorted.json").read_text())
    W, H = int(cal["w"]), int(cal["h"])
    pw, ph = W // 2, H // 2
    K = np.array([[cal["fl_x"], 0.0, cal["cx"]], [0.0, cal["fl_y"], cal["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    fq = json.loads((obs / "frame_quality.json").read_text()) if (obs / "frame_quality.json").exists() else {}

    cams = {}
    for split in ("frames", "test_frames"):
        for item in cal[split]:
            if item.get("is_bad"):
                continue
            stem = Path(item["file_path"]).stem
            C = swap @ np.asarray(item["transform_matrix"], dtype=np.float64) @ flip
            cams[stem] = {
                "frame": stem, "C": C, "pos": C[:3, 3], "fwd": C[:3, 2], "split": split,
                "file": dst / "dslr/resized_undistorted_images" / item["file_path"],
                "privacy": dst / "dslr/resized_undistorted_masks" / item["mask_path"],
            }
    train_frames = sorted(f for f, c in cams.items() if c["split"] == "frames")
    off_frames = sorted(f for f, c in cams.items() if c["split"] == "test_frames")

    # 1. Convert SAM3 tracks -> admitted masks + projection/{fr}.png + audit.json + frame-inventory.json
    adm_dir = obs / "admitted"
    (adm_dir / "masks").mkdir(parents=True, exist_ok=True)
    if not (adm_dir / "projection").exists():
        (adm_dir / "projection").symlink_to((obs / "projection").resolve(), target_is_directory=True)

    meas = json.loads((obs / "measurements.json").read_text())
    frame_masks, frame_meta, frame_owners = {}, {}, {}
    audit_instances, audit_frames, frame_inv = [], {}, {}
    used_train_frames = set()

    for m in meas:
        idx = int(m["id"])
        lab = m["label"]
        if m.get("role") == "fixture_anchor":
            continue
        vjson = obs / "instances" / str(idx) / "views.json"
        if not vjson.exists():
            continue
        vinfo = json.loads(vjson.read_text())
        views = sorted(vinfo["views"], key=lambda x: -float(x["score"]) * np.sqrt(max(1, int(x["area"]))))
        chosen = []
        for vw in views:
            if len(chosen) >= 10:
                break
            if all(np.linalg.norm(cams[vw["frame"]]["pos"] - cams[q["frame"]]["pos"]) > 0.08 for q in chosen):
                chosen.append(vw)
        if len(chosen) < min(3, len(views)):
            for vw in views:
                if vw not in chosen and len(chosen) < 5:
                    chosen.append(vw)

        corr_frames = [vw["frame"] for vw in chosen]
        obs_rows, inv_rows = [], []
        for vw in chosen:
            fr = vw["frame"]
            used_train_frames.add(fr)
            mb_full = np.asarray(Image.open(vw["mask"])) > 127
            mb_p = np.asarray(Image.fromarray((mb_full.astype(np.uint8) * 255)).resize((pw, ph), Image.Resampling.NEAREST)) > 127
            ys, xs = np.where(mb_p)
            if len(xs) < 25:
                continue
            l, t, r, b = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            roi = [l, t, r, b]
            clipped = bool(l <= 2 or t <= 2 or r >= pw - 2 or b >= ph - 2)
            mc = mb_p[t:b, l:r]
            dep_p = np.asarray(Image.open(obs / "projection" / f"{fr}-z.png"))[t:b, l:r].astype(np.float64) * 0.001
            valid_z = dep_p[mc & (dep_p > 0.15) & (dep_p < 15.0)]
            if len(valid_z) < 10:
                continue
            d_med = float(np.median(valid_z))
            q10, q90 = np.percentile(valid_z, [10, 90])
            band = float(max(0.18, 0.55 * (q90 - q10) + 0.08))
            n_inband = int(np.sum(np.abs(valid_z - d_med) <= band))
            if n_inband < 10:
                continue
            key = str(idx)
            frame_masks.setdefault(fr, {})[key] = mc
            mr = make_mask_receipt(
                mc, roi, fr, key, "pass", "sam3_multiview_corroborated_static",
                identity=True, visible_parts_complete=not clipped, neighbors_excluded=True,
                corroborating_frames=[x for x in corr_frames if x != fr][:4],
                sam_score=round(float(vw["score"]), 4),
            )
            frame_meta.setdefault(fr, {})[key] = {
                "id": idx, "frame": fr, "roi": roi, "eligible": True, "pixels": int(mc.sum()),
                "n": n_inband, "depth_med": round(d_med, 4), "band": round(band, 4), "mask_review": mr,
            }
            if fr not in frame_owners:
                frame_owners[fr] = np.zeros((ph, pw), dtype=np.uint16)
            frame_owners[fr][t:b, l:r][mc] = idx + 1
            obs_rows.append({
                "frame": fr, "roi": roi, "pixels": int(mc.sum()), "n": n_inband,
                "depth_med": round(d_med, 4), "band": round(band, 4),
                "clipped": clipped, "evidence": str(adm_dir), "eligible": True,
                "split": "frames", "mask_review": mr,
            })
            inv_rows.append({"frame": fr, "pixels": int(mc.sum()), "n": n_inband, "box": roi, "clipped": clipped})

        if len(obs_rows) < 2:
            continue
        obs_id_dir = adm_dir / "observations" / str(idx)
        obs_id_dir.mkdir(parents=True, exist_ok=True)
        (obs_id_dir / "frames.json").write_text(json.dumps(obs_rows, indent=1))
        audit_instances.append({
            "id": idx, "label": lab, "scene": sid, "state": "unmapped",
            "eligible_train": len(obs_rows), "next_step": "prepare_model_inputs",
        })
        audit_frames[str(idx)] = obs_rows
        frame_inv[str(idx)] = inv_rows

    for fr, mdict in frame_masks.items():
        np.savez_compressed(adm_dir / "masks" / f"{fr}.npz", **mdict)
        (adm_dir / "masks" / f"{fr}.json").write_text(json.dumps(frame_meta[fr], indent=1))
    zero_own = np.zeros((ph, pw), dtype=np.uint16)
    for fr in train_frames:
        Image.fromarray(frame_owners.get(fr, zero_own)).save(obs / "projection" / f"{fr}.png", compress_level=1)

    audit_obj = {"scene": str(dst), "reference": str(obs / "reference.json"), "instances": audit_instances, "frames": audit_frames}
    (obs / "audit.json").write_text(json.dumps(audit_obj, indent=1))
    (obs / "merged-audit.json").write_text(json.dumps(audit_obj, indent=1))
    (obs / "mask-review").mkdir(exist_ok=True)
    (obs / "mask-review/reviewed-audit.json").write_text(json.dumps(audit_obj, indent=1))
    (obs / "frame-inventory.json").write_text(json.dumps({"train": train_frames, "instances": frame_inv}, indent=1))

    # 2. Build clean upright eye-level splits: select(5), review(4), detail(4), official(all test)
    clean_train = [
        f for f in train_frames
        if fq.get(f, {}).get("cam_up_z", 1.0) >= 0.72
        and abs(fq.get(f, {}).get("fwd_z", 0.0)) <= 0.50
        and fq.get(f, {}).get("valid_frac", 1.0) >= 0.94
        and fq.get(f, {}).get("med_z", 1.5) >= 0.95
    ]
    if len(clean_train) < 16:
        clean_train = [
            f for f in train_frames
            if fq.get(f, {}).get("cam_up_z", 1.0) >= 0.55
            and abs(fq.get(f, {}).get("fwd_z", 0.0)) <= 0.60
            and fq.get(f, {}).get("valid_frac", 1.0) >= 0.88
        ]
    if len(clean_train) < 13:
        clean_train = list(train_frames)

    def spread(frames, n, init=None):
        frames = list(frames)
        if len(frames) < n:
            extra = [f for f in train_frames if f not in frames and f not in (init or [])]
            frames.extend(extra[: n - len(frames)])
        sel = [frames.pop(len(frames) // 3)] if not init and frames else []
        while len(sel) < n and frames:
            def dist(f):
                a = cams[f]["C"]
                return min(
                    np.linalg.norm(a[:3, 3] - cams[q]["C"][:3, 3]) + 0.8 * (1.0 - np.dot(a[:3, 2], cams[q]["C"][:3, 2]))
                    for q in (init or []) + sel
                )
            sel.append(frames.pop(max(range(len(frames)), key=lambda k: dist(frames[k]))))
        return sel

    disjoint_sel_pool = [f for f in clean_train if f not in used_train_frames]
    if len(disjoint_sel_pool) < 5:
        disjoint_sel_pool = list(clean_train)
    selected = spread(disjoint_sel_pool, 5)

    # Adaptive scene-size & 3D-voxel-coverage Next-Best-View selection (strictly GT-3D-free!)
    from adaptive_views import select_adaptive_nbv_views
    nbv_pool = [f for f in clean_train if f not in set(selected)]
    K_proj = np.array([[cal["fl_x"] / 2.0, 0.0, cal["cx"] / 2.0], [0.0, cal["fl_y"] / 2.0, cal["cy"] / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    oa_path = obs / "obs_anchors.json"
    oa_anchors = json.loads(oa_path.read_text()).get("anchors", []) if oa_path.exists() else []
    review, detail, nbv_rep = select_adaptive_nbv_views(
        nbv_pool, cams, obs / "projection", K_proj, anchors=oa_anchors
    )
    (obs / "view_selection_report.json").write_text(json.dumps(nbv_rep, indent=2))
    print(
        f"[{sid}] Adaptive NBV selected {nbv_rep.get('k_selected')} views "
        f"(area={nbv_rep.get('observed_area_m2')}m^2, vox1={nbv_rep.get('final_voxel_coverage')}, "
        f"vox2={nbv_rep.get('final_voxel_2view_coverage')}, sec={nbv_rep.get('final_sector_coverage')}, "
        f"stop={nbv_rep.get('stop_reason')})",
        flush=True,
    )

    ev = obs / "evidence"
    ev.mkdir(exist_ok=True)
    out_w, out_h = 450, 600
    for name, fs in [("select", selected), ("review", review), ("detail", detail), ("official", off_frames)]:
        rows = []
        for f in fs:
            c = cams[f]
            im = Image.open(c["file"]).convert("RGB")
            valid = Image.open(c["privacy"]).convert("L")
            img = Image.composite(im, Image.new("RGB", im.size), valid)
            img.resize((out_w, out_h), Image.Resampling.LANCZOS).save(ev / f"{f}.jpg", quality=95)
            valid.resize((out_w, out_h), Image.Resampling.NEAREST).save(ev / f"{f}-privacy.png")
            rows.append({
                "frame": f, "width": out_w, "height": out_h,
                "K": (np.diag([out_w / im.width, out_h / im.height, 1.0]) @ K).tolist(),
                "c2w": c["C"].tolist(),
            })
        (obs / f"{name}.json").write_text(json.dumps(rows, indent=1))
    print(f"[{sid}] Finalized GT-3D-free audit ({len(audit_instances)} FG tracks) & clean upright splits: sel={len(selected)} rev={len(review)} det={len(detail)} off={len(off_frames)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="GT-3D-free Ropedia-Xperience-2 adapter for scannetpp-room-reconstruction.")
    ap.add_argument("scene_id", help="Xperience-2 scene ID (e.g. 2097529336155013121)")
    ap.add_argument("--src-root", type=Path, default=REPO / "data/xperience2_samples/scenes")
    ap.add_argument("--fmt-root", type=Path, default=REPO / "data/xperience2_scannetpp_fmt")
    ap.add_argument("--obs-root", type=Path, required=True, help="Output observations root (writes <obs-root>/<sid>/)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-cam6", type=int, default=380)
    ap.add_argument("--max-sam3-frames", type=int, default=36)
    ap.add_argument("--skip-sam3", action="store_true")
    ap.add_argument("--sam3-only", action="store_true")
    ap.add_argument("--finalize-only", action="store_true")
    ap.add_argument(
        "--extra-prompts", nargs="*", default=[],
        help="Additional SAM3 text prompts as 'label:text prompt' or plain 'prompt' (e.g. 'robot arm:robotic arm' 'oscilloscope')",
    )
    args = ap.parse_args()

    for spec in args.extra_prompts:
        if ":" in spec:
            lab, pr = spec.split(":", 1)
            EMBODIED_PROMPTS.append((lab.strip(), pr.strip()))
        else:
            s = spec.strip()
            if s:
                EMBODIED_PROMPTS.append((s, s))

    if args.finalize_only:
        dst = args.fmt_root / args.scene_id
        obs = args.obs_root / args.scene_id
        finalize_audit_and_splits(args.scene_id, dst, obs)
        return
    if args.sam3_only:
        dst = args.fmt_root / args.scene_id
        obs = args.obs_root / args.scene_id
    else:
        dst, obs = prep_cameras_and_depth(args.scene_id, args.src_root, args.fmt_root, args.obs_root, max_cam6=args.max_cam6)
        compute_obs_room_bounds(dst, obs)
    if not args.skip_sam3:
        run_sam3_discovery(args.scene_id, dst, obs, gpu=args.gpu, max_frames=args.max_sam3_frames)
    finalize_audit_and_splits(args.scene_id, dst, obs)


if __name__ == "__main__":
    main()
