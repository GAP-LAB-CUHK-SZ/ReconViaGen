#!/usr/bin/env python3
"""v2 $0-API Stage 2 Rescue:
Fixes v1 defects with:
  1. Stage 1 Existing-Furniture 3D Exclusion (never rescues offset fragments of existing chairs,
     microwaves, vacuums, ducts, monitors, or Stage 1 meshes!).
  2. Full-Object SAM3 Prompting + Border-Clip Rejection (eliminates half-cut fragments).
  3. Strict Witness Quality Gate (iou >= 0.50, rgb >= 0.65, d2 >= 0.45, cc_ratio >= 0.70).
  4. Clean $0-API Multi-View Delighting Vertex Albedo Baking on `InHouse_Rescued` so rescued
     small objects have crisp real surface detail instead of blurry raw generator colors!
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SKILL_ROOT = HERE.parents[1]
sys.path.insert(0, str(SKILL_ROOT / "scripts"))
import _paths  # noqa: E402

REPO = _paths.get_repo()
HYBRID_DIR = SKILL_ROOT / "profiles/hybrid-clean-universal"
sys.path.insert(0, str(HYBRID_DIR))

import vlm_rescue_missing as vrm  # noqa: E402

LD_EXTRA = os.environ.get("BLENDER_LD_EXTRA", "")


def _blender_cmd(blender_bin: str, extra_args: list[str]) -> list[str]:
    return (["bash", blender_bin] if blender_bin.endswith(".sh") else [blender_bin]) + extra_args

# Categories owned by Stage 0 / Stage 1 (NEVER rescue partial fragments of these!)
SKIP_LABELS = {
    "wall", "floor", "ceiling", "door", "window", "window frame", "doorframe",
    "curtain", "blinds", "blind", "glass", "railing", "column", "pillar", "beam",
    "remove", "person", "shadow", "unknown",
    "chair", "office chair", "armchair", "stool", "sofa", "couch", "bed", "bedframe",
    "desk", "table", "workbench", "counter", "cabinet", "storage cabinet", "wardrobe",
    "closet", "shelf", "bookshelf", "rack", "microwave", "refrigerator", "fridge",
    "oven", "stove", "sink", "toilet", "bathtub", "washing machine", "dishwasher",
    "vacuum cleaner", "air duct", "duct", "pipe", "cable", "radiator", "heater",
    "monitor", "tv", "television", "whiteboard", "blackboard", "ceiling light", "light",
}

# Blender object name keywords that represent flat architectural / support surfaces
# (missing objects ARE allowed to sit on top of or flush against these!)
SUPPORT_OR_SHELL_KW = (
    "wall", "floor", "ceiling", "slab", "shell", "room", "sill", "windowsill",
    "desk", "table", "top", "counter", "shelf", "board", "whiteboard", "window",
    "door", "frame", "blind", "plinth", "skirt", "molding", "baseboard", "panel",
    "back", "backing", "partition", "radiator", "trunking", "duct", "light",
)

RAYCAST_AND_INVENTORY_SCRIPT = r'''
import bpy, json, sys
import numpy as np
from mathutils import Vector
from pathlib import Path

cams = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
out_npz = Path(sys.argv[sys.argv.index("--") + 2])
out_objs = Path(sys.argv[sys.argv.index("--") + 3])
width = int(sys.argv[sys.argv.index("--") + 4])

scene = bpy.context.scene
for o in scene.objects:
    if o.hide_render:
        o.hide_set(True)
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()

# Export world AABBs of ALL visible Stage 1 meshes for existing-furniture collision exclusion
mesh_boxes = []
for o in scene.objects:
    if o.type != "MESH" or o.hide_render:
        continue
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    ext = [hi[i] - lo[i] for i in range(3)]
    cols = [c.name for c in o.users_collection]
    mesh_boxes.append({"name": o.name, "collections": cols, "lo": lo, "hi": hi, "ext": ext})
out_objs.write_text(json.dumps(mesh_boxes))

res = {}
for c in cams:
    sc = width / float(c["width"])
    h = max(1, int(round(c["height"] * sc)))
    k = np.diag([sc, h / float(c["height"]), 1.0]) @ np.asarray(c["K"], dtype=np.float64)
    pose = np.asarray(c["c2w"], dtype=np.float64)
    origin = Vector(pose[:3, 3])
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(h) + 0.5)
    rays = np.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)), axis=-1).reshape(-1, 3) @ pose[:3, :3].T
    fwd = pose[:3, 2]
    d = np.full(len(rays), np.inf, dtype=np.float32)
    for i, r in enumerate(rays):
        ok, pos, *_ = scene.ray_cast(deps, origin, Vector(r).normalized(), distance=25.0)
        if ok:
            d[i] = (np.asarray(pos) - pose[:3, 3]) @ fwd
    res[c["frame"]] = d.reshape(h, width)
np.savez_compressed(out_npz, **res)
print(f"[RAYCAST+INV OK] {len(res)} frames, {len(mesh_boxes)} Stage1 meshes")
'''


def _is_shell_or_support(m: dict) -> bool:
    nm = m["name"].lower()
    cols = " ".join(m.get("collections", [])).lower()
    ext = m["ext"]
    # Giant architecture or thin large slabs are shells/supports
    if max(ext) > 1.45:
        return True
    if any(k in nm for k in SUPPORT_OR_SHELL_KW):
        return True
    if "architecture" in cols or "shell" in cols or "fenestration" in cols:
        return True
    return False


def _box_overlap_frac(lo_a, hi_a, lo_b, hi_b, pad_b: float = 0.0) -> float:
    lb = lo_b - pad_b
    hb = hi_b + pad_b
    inter = np.maximum(0.0, np.minimum(hi_a, hb) - np.maximum(lo_a, lb))
    iv = float(np.prod(inter))
    va = max(1e-6, float(np.prod(np.maximum(0.01, hi_a - lo_a))))
    return iv / va


def discover_missing_v2(
    scene: str,
    blend_path: Path,
    inputs_dir: Path,
    round_dir: Path,
    cams: dict,
    train_frames: list[str],
    existing_boxes: list[dict],
    gpu: int,
    n_probe_views: int = 24,
    max_objs: int = 8,
    residual_thresh_m: float = 0.060,
    reuse_probe_dir: Path | None = None,
) -> dict:
    t0 = time.time()
    round_dir.mkdir(parents=True, exist_ok=True)
    labels = vrm.rd(inputs_dir / "labels.json") if (inputs_dir / "labels.json").is_file() else {}
    probe_frames = vrm.fps_select(cams, train_frames, n=min(n_probe_views, len(train_frames)))
    cam_sub = [cams[f] for f in probe_frames]

    cam_json = round_dir / "probe_cams.json"
    pred_npz = round_dir / "probe_render_depth.npz"
    objs_json = round_dir / "stage1_meshes.json"
    if (
        reuse_probe_dir is not None
        and (reuse_probe_dir / "probe_cams.json").is_file()
        and (reuse_probe_dir / "probe_render_depth.npz").is_file()
        and (reuse_probe_dir / "stage1_meshes.json").is_file()
    ):
        shutil.copy2(reuse_probe_dir / "probe_cams.json", cam_json)
        shutil.copy2(reuse_probe_dir / "probe_render_depth.npz", pred_npz)
        shutil.copy2(reuse_probe_dir / "stage1_meshes.json", objs_json)
        cam_sub = vrm.rd(cam_json)
        probe_frames = [c["frame"] for c in cam_sub]
        print(f"  [V2.1 REUSE] Reused cached probe raycast + Stage 1 inventory from {reuse_probe_dir}", flush=True)
    else:
        vrm.wr(cam_json, cam_sub)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(RAYCAST_AND_INVENTORY_SCRIPT)
            ray_py = Path(tf.name)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if LD_EXTRA:
            env["LD_LIBRARY_PATH"] = f"{LD_EXTRA}:{env.get('LD_LIBRARY_PATH', '')}"
        try:
            subprocess.run(
                _blender_cmd(
                    str(vrm.BLENDER),
                    [
                        "-b", "-t", "6", "--disable-autoexec", str(blend_path),
                        "--python-exit-code", "1", "-P", str(ray_py),
                        "--", str(cam_json), str(pred_npz), str(objs_json), "240",
                    ],
                ),
                env=env, check=True, stdout=subprocess.DEVNULL,
            )
        finally:
            ray_py.unlink(missing_ok=True)

    s1_meshes = vrm.rd(objs_json)
    # Non-shell existing Stage 1 discrete objects (chairs, microwaves, vacuums, boxes, monitors, etc.)
    s1_existing_fg = [
        (m["name"], np.asarray(m["lo"], float), np.asarray(m["hi"], float))
        for m in s1_meshes
        if not _is_shell_or_support(m) and max(m["ext"]) >= 0.08
    ]
    print(f"  [V2 DEDUP] Loaded {len(s1_existing_fg)} Stage 1 discrete furniture/prop boxes for overlap exclusion", flush=True)

    res_pts_list, res_mid_list = [], []
    cam_depth_cache, cam_res_mask = {}, {}

    with np.load(pred_npz) as preds:
        for c in cam_sub:
            fr = c["frame"]
            d_ren = preds[fr]
            h, w = d_ren.shape
            d_gt = np.asarray(
                Image.open(inputs_dir / c["depth_path"]).resize((w, h), Image.Resampling.NEAREST),
                dtype=np.float32,
            ) * 0.001
            mk_p = inputs_dir / c["mask_path"]
            mk = (
                np.asarray(Image.open(mk_p).resize((w, h), Image.Resampling.NEAREST), dtype=np.int32)
                if mk_p.is_file()
                else np.zeros((h, w), dtype=np.int32)
            )
            cam_depth_cache[fr] = d_gt

            gx = np.abs(np.diff(d_gt, axis=1, prepend=d_gt[:, :1]))
            gy = np.abs(np.diff(d_gt, axis=0, prepend=d_gt[:1, :]))
            smooth = (gx < 0.06) & (gy < 0.06)
            valid_gt = (d_gt > 0.30) & (d_gt < 4.2) & smooth
            missing = valid_gt & ((~np.isfinite(d_ren)) | (d_ren - d_gt >= residual_thresh_m))
            kernel = np.ones((3, 3), np.uint8)
            missing_clean = cv2.morphologyEx(missing.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
            cam_res_mask[fr] = missing_clean

            ys, xs = np.where(missing_clean)
            if len(ys) < 15:
                continue
            z = d_gt[ys, xs].astype(np.float64)
            m_vals = mk[ys, xs]
            keep = np.ones(len(ys), dtype=bool)
            for idx_p, mv in enumerate(m_vals):
                if mv > 1:
                    lb = str(labels.get(str(int(mv) - 1), "")).lower().strip()
                    if lb in SKIP_LABELS:
                        keep[idx_p] = False
            ys, xs, z, m_vals = ys[keep], xs[keep], z[keep], m_vals[keep]
            if len(ys) < 12:
                continue

            sx, sy = w / float(c["width"]), h / float(c["height"])
            K = np.diag([sx, sy, 1.0]) @ np.asarray(c["K"], dtype=np.float64)
            pose = np.asarray(c["c2w"], dtype=np.float64)
            u = xs.astype(np.float64) + 0.5
            v = ys.astype(np.float64) + 0.5
            pts_c = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], axis=1)
            pts_w = pts_c @ pose[:3, :3].T + pose[:3, 3]
            res_pts_list.append(pts_w)
            res_mid_list.append(m_vals)

    if not res_pts_list:
        parsed = {"missing_objects": [], "discovery_frames": probe_frames, "method": "depth_residual_v2_zero_api"}
        vrm.wr(round_dir / "vlm_missing_objects.json", parsed)
        return parsed

    all_pts = np.vstack(res_pts_list)
    all_mids = np.concatenate(res_mid_list)
    vox = 0.016
    keys = np.floor(all_pts / vox).astype(np.int64)
    _, uniq_idx = np.unique(keys, axis=0, return_index=True)
    ds_pts, ds_mids = all_pts[uniq_idx], all_mids[uniq_idx]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(ds_pts)
    cl_ids = np.asarray(pcd.cluster_dbscan(eps=0.055, min_points=22, print_progress=False))
    cam_positions = np.array([np.asarray(cams[f]["c2w"], float)[:3, 3] for f in train_frames])

    candidates = []
    rejected_s1 = 0
    for cid in range(int(cl_ids.max()) + 1):
        sel = cl_ids == cid
        pts_c = ds_pts[sel]
        mids_c = ds_mids[sel]
        if len(pts_c) < 22:
            continue
        lo = np.quantile(pts_c, 0.03, axis=0)
        hi = np.quantile(pts_c, 0.97, axis=0)
        ext = hi - lo
        max_e, min_e = float(ext.max()), float(ext.min())
        # Strict discrete prop dimensions (no paper-thin slivers, no giant furniture)
        if max_e < 0.06 or max_e > 0.72 or min_e < 0.028:
            continue
        if max_e / max(min_e, 1e-4) > 10.0:
            continue
        ctr = 0.5 * (lo + hi)
        if float(np.min(np.linalg.norm(cam_positions - ctr, axis=1))) < 0.38:
            continue

        # Exclude overlap with Stage 0 existing foregrounds
        if any(_box_overlap_frac(lo, hi, np.asarray(eb["bounds"][0], float), np.asarray(eb["bounds"][1], float), pad_b=0.04) > 0.25 for eb in existing_boxes):
            continue

        # CRITICAL V2 FIX: Exclude overlap with ANY existing Stage 1 discrete furniture/prop!
        hit_s1 = False
        for nm_s1, lo_s1, hi_s1 in s1_existing_fg:
            if _box_overlap_frac(lo, hi, lo_s1, hi_s1, pad_b=0.05) > 0.30:
                hit_s1 = True
                break
        if hit_s1:
            rejected_s1 += 1
            continue

        # Check majority training label
        valid_mids = mids_c[mids_c > 1]
        inferred_label = None
        if len(valid_mids) >= 0.35 * len(mids_c):
            vals, cnts = np.unique(valid_mids, return_counts=True)
            top_mv = int(vals[int(np.argmax(cnts))])
            if cnts.max() >= 0.40 * len(valid_mids):
                lb = str(labels.get(str(top_mv - 1), "")).lower().strip()
                if lb in SKIP_LABELS:
                    continue
                if lb and lb != "object":
                    inferred_label = lb

        # Confirm cluster is truly missing in Stage 1 on >=1 probe view (res_hit >= 0.35)
        probe_res_ok = False
        for c in cam_sub:
            fr = c["frame"]
            W0, H0 = int(c["width"]), int(c["height"])
            K = np.asarray(c["K"], dtype=np.float64)
            w2c = np.linalg.inv(np.asarray(c["c2w"], dtype=np.float64))
            pc = pts_c @ w2c[:3, :3].T + w2c[:3, 3]
            if (pc[:, 2] <= 0.30).any():
                continue
            uv = (pc / pc[:, 2:3]) @ K.T
            d_gt = cam_depth_cache[fr]
            hd, wd = d_gt.shape
            u_d = np.clip((uv[:, 0] * wd / W0).astype(int), 0, wd - 1)
            v_d = np.clip((uv[:, 1] * hd / H0).astype(int), 0, hd - 1)
            if float(cam_res_mask[fr][v_d, u_d].mean()) >= 0.35:
                probe_res_ok = True
                break
        if not probe_res_ok:
            continue

        # Project into up to 80 training views (strict 55px border margin -> no clipped objects!)
        check_frames = vrm.fps_select(cams, train_frames, n=min(80, len(train_frames)))
        view_scores = []
        for fr in check_frames:
            c = cams[fr]
            W0, H0 = int(c["width"]), int(c["height"])
            K = np.asarray(c["K"], dtype=np.float64)
            w2c = np.linalg.inv(np.asarray(c["c2w"], dtype=np.float64))
            pc = pts_c @ w2c[:3, :3].T + w2c[:3, 3]
            if (pc[:, 2] <= 0.30).any():
                continue
            uv = (pc / pc[:, 2:3]) @ K.T
            x0, y0 = float(np.quantile(uv[:, 0], 0.02)), float(np.quantile(uv[:, 1], 0.02))
            x1, y1 = float(np.quantile(uv[:, 0], 0.98)), float(np.quantile(uv[:, 1], 0.98))
            # Strict 55px border margin so seed object is NEVER clipped at image edge!
            if x0 < 55 or y0 < 55 or x1 > W0 - 55 or y1 > H0 - 55:
                continue
            bw, bh = x1 - x0, y1 - y0
            if bw < 36 or bh < 36 or bw > 0.60 * W0 or bh > 0.60 * H0:
                continue

            if fr not in cam_depth_cache:
                cam_depth_cache[fr] = np.asarray(Image.open(inputs_dir / c["depth_path"]), dtype=np.float32) * 0.001
            d_gt = cam_depth_cache[fr]
            hd, wd = d_gt.shape
            u_d = np.clip((uv[:, 0] * wd / W0).astype(int), 0, wd - 1)
            v_d = np.clip((uv[:, 1] * hd / H0).astype(int), 0, hd - 1)
            z_obs = d_gt[v_d, u_d]
            vis_frac = float(((z_obs > 0.25) & (np.abs(z_obs - pc[:, 2]) < 0.07)).mean())
            if vis_frac < 0.55:
                continue

            # Generous padding (+16%) so SAM3 snaps to the FULL object, not a partial sliver
            pad_x, pad_y = 0.16 * bw, 0.16 * bh
            nbox = [
                round(max(0.0, (x0 - pad_x) / W0), 4),
                round(max(0.0, (y0 - pad_y) / H0), 4),
                round(min(1.0, (x1 + pad_x) / W0), 4),
                round(min(1.0, (y1 + pad_y) / H0), 4),
            ]
            view_scores.append((bw * bh * vis_frac, fr, nbox))

        if len(view_scores) < 2:
            continue
        view_scores.sort(key=lambda t: -t[0])
        candidates.append({
            "score": sum(s for s, _, _ in view_scores[:4]),
            "label": inferred_label,
            "lo": lo.tolist(),
            "hi": hi.tolist(),
            "n_pts": int(len(pts_c)),
            "views": {fr: nb for _, fr, nb in view_scores[:4]},
        })

    candidates.sort(key=lambda x: -x["score"])
    chosen_cands = candidates[:max_objs]
    missing_objs = []
    for idx, c in enumerate(chosen_cands, 1):
        lb = c["label"]
        name = f"{lb.replace(' ', '_')}_{idx:02d}" if lb else f"missing_prop_{idx:02d}"
        missing_objs.append({
            "id": f"v2_{idx:02d}",
            "name": name,
            "description": f"Clean independent 3D depth-residual prop ({c['n_pts']} pts)",
            "sam3_prompts": [lb] if lb else [],
            "views": c["views"],
        })

    used_views = sorted({fr for o in missing_objs for fr in o["views"]})
    parsed = {
        "missing_objects": missing_objs,
        "discovery_frames": used_views,
        "method": "depth_residual_v2_zero_api",
        "rejected_stage1_overlap": rejected_s1,
        "n_total_clean_clusters": len(candidates),
        "elapsed_s": round(time.time() - t0, 2),
    }
    vrm.wr(round_dir / "vlm_missing_objects.json", parsed)
    print(f"  [V2 DEPTH DISCOVERY] {scene}: {len(missing_objs)}/{len(candidates)} clean props (rejected {rejected_s1} Stage1-overlap fragments) in {parsed['elapsed_s']}s ($0 API)", flush=True)
    return parsed


def build_strict_register_script() -> str:
    """Tighten Witness gate in REGISTER_SELECT_SCRIPT: iou >= 0.55, rgb >= 0.65, d2 >= 0.45, cc >= 0.72."""
    code = vrm.REGISTER_SELECT_SCRIPT
    old = '    passed = (win["iou"] >= 0.32 and win["rgb_sim"] >= 0.45 and not cam_bad)'
    new = (
        '    passed = (win["iou"] >= 0.55 and win["rgb_sim"] >= 0.65 '
        'and win["depth_f2"] >= 0.45 and win["cc_ratio"] >= 0.72 and not cam_bad)'
    )
    assert old in code, "Could not patch Witness gate in REGISTER_SELECT_SCRIPT"
    return code.replace(old, new, 1)


def build_fullobj_sam3_script() -> str:
    """Allow SAM3 to snap to complete object around padded residual box (max_area_ratio=2.2)."""
    code = vrm.SAM3_WORKER_SCRIPT
    old = 'det = segment_box_in_crop(processor, im_full, xyxy, prompts, ref_hist=None, max_area_ratio=1.40, min_biou=0.22)'
    new = 'det = segment_box_in_crop(processor, im_full, xyxy, prompts, ref_hist=None, max_area_ratio=2.20, min_biou=0.25)'
    assert old in code, "Could not patch SAM3 seed segmenter"
    return code.replace(old, new, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--inputs-dir", type=Path, required=True)
    ap.add_argument("--blend", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gpus", type=str, default="0,1,2")
    ap.add_argument("--max-objs", type=int, default=8)
    ap.add_argument("--reuse-probe-dir", type=Path, default=None)
    ap.add_argument("--forbidden-json", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    scene = args.scene
    inputs_dir = args.inputs_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    render_gpu = gpus[0]

    cams = vrm.rd(inputs_dir / "cameras.json")
    fg_cat = vrm.rd(inputs_dir / "foreground_catalog.json")
    forbidden = set()
    for fp in args.forbidden_json:
        if fp.is_file():
            for c in vrm.rd(fp):
                if isinstance(c, dict) and "frame" in c:
                    forbidden.add(c["frame"])
    train_frames = [fr for fr in sorted(cams.keys()) if fr not in forbidden and float(np.array(cams[fr]["c2w"], float)[2, 2]) <= 0.38]
    existing_boxes = [{"label": o["label"], "bounds": o["bounds"]} for o in fg_cat.get("objects", [])]

    r_dir = out_dir / "round1"
    parsed = discover_missing_v2(
        scene, args.blend.resolve(), inputs_dir, r_dir, cams, train_frames, existing_boxes,
        gpu=render_gpu, max_objs=args.max_objs, reuse_probe_dir=args.reuse_probe_dir,
    )
    n_found = len(parsed.get("missing_objects", []))
    all_passing, tri = [], []

    if n_found > 0:
        sam3_cfg = {
            "scene": scene, "inputs_dir": str(inputs_dir), "round_dir": str(r_dir),
            "sam3_repo": str(vrm.SAM3_REPO), "sam3_ckpt": str(vrm.SAM3_CKPT),
            "fill_tools": str(vrm.FILL_TOOLS), "forbidden": sorted(forbidden),
            "existing_boxes": existing_boxes, "id_base": 9200,
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_c, \
             tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
            json.dump(sam3_cfg, tf_c); cfg_p = Path(tf_c.name)
            tf_p.write(build_fullobj_sam3_script()); py_p = Path(tf_p.name)
        env_s = dict(os.environ)
        env_s["CUDA_VISIBLE_DEVICES"] = str(render_gpu)
        env_s.pop("LD_LIBRARY_PATH", None)
        try:
            subprocess.run([vrm.PYTHON_SAM3D, "-u", str(py_p), str(cfg_p)], env=env_s, check=True)
        finally:
            cfg_p.unlink(missing_ok=True); py_p.unlink(missing_ok=True)

        tri = vrm.rd(r_dir / "rescued_objects_triangulated.json")
        if tri:
            vrm.run_3seed_n032000(r_dir, gpus)
            reg_cfg = {"inputs_dir": str(inputs_dir), "round_dir": str(r_dir), "repo": str(REPO)}
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_c, \
                 tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
                json.dump(reg_cfg, tf_c); cfg_p = Path(tf_c.name)
                tf_p.write(build_strict_register_script()); py_p = Path(tf_p.name)
            try:
                subprocess.run([vrm.PYTHON_RECON, "-u", str(py_p), str(cfg_p)], check=True)
            finally:
                cfg_p.unlink(missing_ok=True); py_p.unlink(missing_ok=True)
            winners = vrm.rd(r_dir / "rescued_winners.json")
            all_passing = [w for w in winners if w.get("passed_witness_gate")]

    merged_json = out_dir / "all_rescued_winners.json"
    vrm.wr(merged_json, all_passing)
    out_blend = out_dir / "scene_plus_rescued.blend"
    replaced_map_json = out_dir / "replaced_map.json"
    if all_passing:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
            tf_p.write(vrm.INJECT_BLENDER_SCRIPT); py_p = Path(tf_p.name)
        try:
            subprocess.run(
                _blender_cmd(
                    str(vrm.BLENDER),
                    [
                        "-b", "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
                        "-P", str(py_p), "--", str(args.blend.resolve()), str(merged_json),
                        str(out_blend), str(replaced_map_json),
                    ],
                ),
                check=True,
            )
        finally:
            py_p.unlink(missing_ok=True)
    else:
        shutil.copy2(args.blend.resolve(), out_blend)
        vrm.wr(replaced_map_json, {})

    summary = {
        "scene": scene,
        "discovery_mode": "depth_residual_v2_zero_api",
        "total_vlm_usd": "0",
        "candidates_found": n_found,
        "triangulated": len(tri),
        "total_rescued_passed": len(all_passing),
        "passed_names": [w["name"] for w in all_passing],
        "out_blend": str(out_blend),
    }
    vrm.wr(out_dir / "rescue_summary.json", summary)
    print(f"[V2 STAGE 2 DONE] {scene}: api=$0.00 found={n_found} tri={len(tri)} passed={len(all_passing)} ({summary['passed_names']})", flush=True)


if __name__ == "__main__":
    main()
