#!/usr/bin/env python3
"""Stage 3b ($0 API, 100% Scene-Agnostic, Zero Holdout Leakage):
Per-Object Training-View Local ROI Cycles Render PSNR Audit & Automatic Pruning.

Even after geometry/silhouette Witness gating in Stage 2, a rescued small object may degrade
local real Cycles shading (slight pose/lighting/albedo mismatch). This module:
  1. Collects up to 3 top strictly-training views per rescued object in `InHouse_Rescued`
     (explicitly excluding any `--forbidden-json` holdout frames).
  2. Renders the unique training frames twice under the exact calibrated scene lighting:
     once `with_all` and once `without_all` (`InHouse_Rescued` hidden).
  3. Computes each rescued object's local projected-ROI Cycles PSNR delta (`WITH - WITHOUT`).
  4. Automatically prunes any object with `roi_delta_psnr_db <= min_delta_db` (default `0.0`),
     automatically restores any non-healthy mesh that had been hidden by that pruned object
     (via `replaced_map.json`), and saves `final_pruned.blend` + `per_object_roi_audit.json`.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path("/root/csz/yingbo/reconviagen-scene")
BLENDER = str(REPO / "outputs/scannetpp_demo_supervision_20261125/blender.sh")


def rd(p: Path):
    return json.loads(p.read_text())


def wr(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + "\n")


AUDIT_RENDER_BLENDER = r'''
import bpy, json, sys
from mathutils import Matrix
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(Path(args[0]).read_text())

s = bpy.context.scene
if not s.camera:
    cd = bpy.data.cameras.new("eval_cam")
    s.camera = bpy.data.objects.new("eval_cam", cd)
    s.collection.objects.link(s.camera)
s.camera.animation_data_clear()
s.camera.data.animation_data_clear()
s.render.use_persistent_data = True
s.render.engine = "CYCLES"
s.cycles.samples = int(cfg.get("samples", 20))
s.cycles.use_denoising = True
try:
    pref = bpy.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = "CUDA"
    pref.refresh_devices()
    for d in pref.devices:
        d.use = (d.type == "CUDA")
    s.cycles.device = "GPU" if any(d.use for d in pref.devices) else "CPU"
except Exception:
    s.cycles.device = "CPU"
s.render.film_transparent = False
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGB"
s.render.image_settings.color_depth = "8"

out_dir = Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
cams = cfg["cameras"]
rw = int(cfg.get("width", 840))

def setup_cam(c, w):
    k = c["K"]
    w0, h0 = int(c["width"]), int(c["height"])
    h = max(1, int(round(h0 * w / float(w0))))
    sx, sy = w / float(w0), h / float(h0)
    fx, fy = k[0][0] * sx, k[1][1] * sy
    cx, cy = k[0][2] * sx, k[1][2] * sy
    s.camera.matrix_world = Matrix(c["c2w"]) @ Matrix.Diagonal((1, -1, -1, 1))
    cd = s.camera.data
    cd.type = "PERSP"
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.lens = 36.0 * fx / w
    cd.shift_x = (w / 2.0 - cx) / w
    cd.shift_y = (cy - h / 2.0) * fx / fy / w
    cd.clip_start = 0.01
    cd.clip_end = 200.0
    s.render.pixel_aspect_x = max(1.0, fy / fx)
    s.render.pixel_aspect_y = max(1.0, fx / fy)
    s.render.resolution_x = w
    s.render.resolution_y = h
    s.render.resolution_percentage = 100

col = bpy.data.collections.get("InHouse_Rescued")
rescued_objs = list(col.objects) if col else []

for mode in ("with_all", "without_all"):
    hide = (mode == "without_all")
    for o in rescued_objs:
        o.hide_render = hide
    mdir = out_dir / mode
    mdir.mkdir(exist_ok=True)
    for fr, c in cams.items():
        setup_cam(c, rw)
        s.render.filepath = str(mdir / f"{fr}.png")
        bpy.ops.render.render(write_still=True)

for o in rescued_objs:
    o.hide_render = False
'''


PRUNE_SAVE_BLENDER = r'''
import bpy, json, sys
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
keep_tags = set(json.loads(args[0]))
replaced_map = json.loads(args[1]) if args[1] else {}
out_blend = args[2]

col = bpy.data.collections.get("InHouse_Rescued")
kept, removed, restored = [], [], []
if col:
    for o in list(col.objects):
        tag = o.name.split()[0].split("/")[-1]
        if tag in keep_tags:
            o.hide_render = False
            o.hide_viewport = False
            kept.append(o.name)
        else:
            o.hide_render = True
            o.hide_viewport = True
            removed.append(o.name)
            for orig_name in replaced_map.get(tag, []):
                if orig_name in bpy.data.objects:
                    bpy.data.objects[orig_name].hide_render = False
                    bpy.data.objects[orig_name].hide_viewport = False
                    restored.append(orig_name)

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=True)
print(f"[PRUNE SAVE OK] kept={len(kept)} removed={len(removed)} restored={len(restored)} -> {out_blend}")
'''


def proj_bbox_2d(lo, hi, K, C, W, H):
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=float,
    )
    w2c = np.linalg.inv(C)
    pc = corners @ w2c[:3, :3].T + w2c[:3, 3]
    if (pc[:, 2] <= 0.15).any():
        return None
    uv = (pc / pc[:, 2:3]) @ K.T
    x0, y0 = max(0, int(uv[:, 0].min()) - 8), max(0, int(uv[:, 1].min()) - 8)
    x1, y1 = min(W, int(uv[:, 0].max()) + 8), min(H, int(uv[:, 1].max()) + 8)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    return x0, y0, x1, y1


def load_triangulated_views(rescue_dir: Path) -> dict[str, list[str]]:
    tri_views = {}
    for p in sorted(rescue_dir.rglob("rescued_objects_triangulated.json")):
        for rec in rd(p):
            if "tag" in rec and rec.get("all_views"):
                tri_views[rec["tag"]] = rec["all_views"]
    return tri_views


def main():
    ap = argparse.ArgumentParser(description="Stage 3b: Universal $0-API per-object training ROI Cycles PSNR pruning.")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--inputs-dir", type=Path, required=True)
    ap.add_argument("--rescue-dir", type=Path, required=True)
    ap.add_argument("--blend", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--min-delta-db", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--width", type=int, default=840)
    ap.add_argument("--forbidden-json", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    inputs_dir = args.inputs_dir.resolve()
    rescue_dir = args.rescue_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_blend = out_dir / "final_pruned.blend"

    winners_p = rescue_dir / "all_rescued_winners.json"
    winners = [w for w in rd(winners_p) if w.get("passed_witness_gate")] if winners_p.is_file() else []
    if not winners:
        shutil.copy2(args.blend.resolve(), out_blend)
        wr(out_dir / "prune_summary.json", {
            "scene": args.scene, "n_audited": 0, "n_kept": 0, "n_pruned": 0,
            "final_blend": str(out_blend), "per_object": [],
        })
        print(f"[STAGE 3b PRUNE] {args.scene}: 0 rescued objects, copied blend cleanly -> {out_blend}", flush=True)
        return

    cams = rd(inputs_dir / "cameras.json")
    forbidden = set()
    for fp in args.forbidden_json:
        if fp.is_file():
            for c in rd(fp):
                if isinstance(c, dict) and "frame" in c:
                    forbidden.add(c["frame"])

    tri_views = load_triangulated_views(rescue_dir)
    replaced_map_p = rescue_dir / "replaced_map.json"
    replaced_map = rd(replaced_map_p) if replaced_map_p.is_file() else {}

    # Pick up to 3 top strictly-training views per rescued object
    obj_views = {}
    uniq_frames = set()
    for w in winners:
        tag = w["tag"]
        cand_vs = [fr for fr in tri_views.get(tag, []) if fr in cams and fr not in forbidden]
        if not cand_vs:
            # Fallback: find closest training views projecting object cleanly
            lo, hi = np.array(w["bounds"][0], float), np.array(w["bounds"][1], float)
            ctr = 0.5 * (lo + hi)
            scored = []
            for fr, c in cams.items():
                if fr in forbidden:
                    continue
                C = np.array(c["c2w"], float)
                dist = float(np.linalg.norm(C[:3, 3] - ctr))
                if 0.3 <= dist <= 4.0:
                    bb = proj_bbox_2d(lo, hi, np.array(c["K"], float), C, int(c["width"]), int(c["height"]))
                    if bb is not None:
                        scored.append((dist, fr))
            scored.sort()
            cand_vs = [fr for _, fr in scored[:3]]
        obj_views[tag] = cand_vs[:3]
        uniq_frames.update(obj_views[tag])

    if not uniq_frames:
        shutil.copy2(args.blend.resolve(), out_blend)
        wr(out_dir / "prune_summary.json", {
            "scene": args.scene, "n_audited": len(winners), "n_kept": len(winners), "n_pruned": 0,
            "final_blend": str(out_blend), "per_object": [],
        })
        return

    # Render all unique audit training frames twice (with_all vs without_all)
    cfg = {
        "out_dir": str(out_dir),
        "cameras": {fr: cams[fr] for fr in sorted(uniq_frames)},
        "samples": int(args.samples),
        "width": int(args.width),
    }
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_c, \
         tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
        json.dump(cfg, tf_c); cfg_p = Path(tf_c.name)
        tf_p.write(AUDIT_RENDER_BLENDER); py_p = Path(tf_p.name)
    try:
        subprocess.run(
            ["bash", BLENDER, "-b", "-t", "6", "--disable-autoexec", str(args.blend.resolve()),
             "--python-exit-code", "1", "-P", str(py_p), "--", str(cfg_p)],
            env=env, check=True, stdout=subprocess.DEVNULL,
        )
    finally:
        cfg_p.unlink(missing_ok=True); py_p.unlink(missing_ok=True)

    # Compute per-object local ROI PSNR delta (strictly on training frames)
    results = []
    for w in winners:
        tag = w["tag"]
        lo, hi = np.array(w["bounds"][0], float), np.array(w["bounds"][1], float)
        p_befs, p_afts = [], []
        for fr in obj_views[tag]:
            c = cams[fr]
            im_wi = np.asarray(Image.open(out_dir / "with_all" / f"{fr}.png").convert("RGB"), dtype=np.float32) / 255.0
            im_wo = np.asarray(Image.open(out_dir / "without_all" / f"{fr}.png").convert("RGB"), dtype=np.float32) / 255.0
            H, W, _ = im_wi.shape
            im_gt = np.asarray(
                Image.open(inputs_dir / "images" / f"{fr}.jpg").convert("RGB").resize((W, H), Image.Resampling.LANCZOS),
                dtype=np.float32,
            ) / 255.0
            sx, sy = W / float(c["width"]), H / float(c["height"])
            K_s = np.diag([sx, sy, 1.0]) @ np.array(c["K"], float)
            bb = proj_bbox_2d(lo, hi, K_s, np.array(c["c2w"], float), W, H)
            if bb is None:
                continue
            x0, y0, x1, y1 = bb
            gt_p, wo_p, wi_p = im_gt[y0:y1, x0:x1], im_wo[y0:y1, x0:x1], im_wi[y0:y1, x0:x1]
            mse_wo = float(np.mean((wo_p - gt_p) ** 2))
            mse_wi = float(np.mean((wi_p - gt_p) ** 2))
            p_befs.append(10.0 * math.log10(1.0 / max(mse_wo, 1e-8)))
            p_afts.append(10.0 * math.log10(1.0 / max(mse_wi, 1e-8)))

        d_psnr = float(np.mean(p_afts) - np.mean(p_befs)) if p_afts else 0.0
        keep = (d_psnr > float(args.min_delta_db))
        results.append({
            "tag": tag,
            "name": w["name"],
            "seed": w.get("seed"),
            "witness_iou": w.get("iou"),
            "witness_rgb": w.get("rgb_sim"),
            "witness_d2": w.get("depth_f2"),
            "n_audit_views": len(p_afts),
            "roi_psnr_before": round(float(np.mean(p_befs)), 2) if p_befs else None,
            "roi_psnr_after": round(float(np.mean(p_afts)), 2) if p_afts else None,
            "roi_delta_psnr_db": round(d_psnr, 3),
            "decision": "KEEP" if keep else "PRUNE",
        })

    results.sort(key=lambda r: -r["roi_delta_psnr_db"])
    keep_tags = [r["tag"] for r in results if r["decision"] == "KEEP"]
    pruned_names = [r["name"] for r in results if r["decision"] == "PRUNE"]

    print(f"=== [{args.scene}] PER-OBJECT TRAINING ROI PSNR PRUNING ({len(keep_tags)}/{len(results)} KEPT) ===", flush=True)
    for r in results:
        print(
            f"  [{r['decision']:5s}] {r['tag']} {r['name']:30s} | ROI PSNR: {str(r['roi_psnr_before']):>5s} -> {str(r['roi_psnr_after']):>5s} dB "
            f"(delta={r['roi_delta_psnr_db']:+.3f} dB) | iou={r['witness_iou']} rgb={r['witness_rgb']}",
            flush=True,
        )

    # Save cleanly pruned blend
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
        tf_p.write(PRUNE_SAVE_BLENDER); py_s = Path(tf_p.name)
    try:
        subprocess.run(
            ["bash", BLENDER, "-b", "-t", "4", "--disable-autoexec", str(args.blend.resolve()),
             "--python-exit-code", "1", "-P", str(py_s), "--",
             json.dumps(keep_tags), json.dumps(replaced_map), str(out_blend)],
            check=True,
        )
    finally:
        py_s.unlink(missing_ok=True)

    summary = {
        "scene": args.scene,
        "min_delta_db": float(args.min_delta_db),
        "n_audited": len(results),
        "n_kept": len(keep_tags),
        "n_pruned": len(pruned_names),
        "pruned_names": pruned_names,
        "kept_tags": keep_tags,
        "final_blend": str(out_blend),
        "per_object": results,
    }
    wr(out_dir / "prune_summary.json", summary)
    print(f"[STAGE 3b PRUNE DONE] {args.scene}: kept={len(keep_tags)}/{len(results)} pruned={pruned_names} -> {out_blend}", flush=True)


if __name__ == "__main__":
    main()
