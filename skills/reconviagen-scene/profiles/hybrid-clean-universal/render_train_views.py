#!/usr/bin/env python3
"""Neutral, scene-agnostic GPU Cycles training-view renderer & PBR/FG self-check tool.

Strictly restricted to training split (`inputs/<scene>/cameras.json`, zero holdout access).
Supports arbitrary `--inputs-root` (or `HYBRID_INPUTS_ROOT` env var) so it works on ANY scene/directory.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path("/root/csz/yingbo/reconviagen-scene")
DEFAULT_INPUTS_ROOT = REPO / "outputs/pure_astra_scaling_clean/inputs"
BLENDER = REPO / "outputs/scannetpp_demo_supervision_20261125/blender.sh"

BLENDER_RENDER_AND_DEPTH_SCRIPT = r'''
import bpy, json, math, sys, time
import numpy as np
from mathutils import Matrix, Vector
from pathlib import Path

args = sys.argv[sys.argv.index('--') + 1:]
cfg = json.loads(Path(args[0]).read_text())

s = bpy.context.scene
if not s.camera:
    cd = bpy.data.cameras.new('eval_cam')
    s.camera = bpy.data.objects.new('eval_cam', cd)
    s.collection.objects.link(s.camera)
s.camera.animation_data_clear()
s.camera.data.animation_data_clear()
s.render.use_persistent_data = True
s.render.engine = 'CYCLES'
s.cycles.samples = int(cfg['samples'])
s.cycles.use_denoising = True
try:
    pref = bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type = 'CUDA'
    pref.refresh_devices()
    for d in pref.devices:
        d.use = (d.type == 'CUDA')
    s.cycles.device = 'GPU' if any(d.use for d in pref.devices) else 'CPU'
except Exception:
    s.cycles.device = 'CPU'

s.render.film_transparent = False
s.render.image_settings.file_format = 'PNG'
s.render.image_settings.color_mode = 'RGB'
s.render.image_settings.color_depth = '8'

out_dir = Path(cfg['out_dir'])
out_dir.mkdir(parents=True, exist_ok=True)
scale_w = int(cfg['width'])

for c in cfg['cameras']:
    k = c['K']
    w0, h0 = int(c['width']), int(c['height'])
    w = scale_w
    h = max(1, int(round(h0 * w / float(w0))))
    sx, sy = w / float(w0), h / float(h0)
    fx, fy = k[0][0] * sx, k[1][1] * sy
    cx, cy = k[0][2] * sx, k[1][2] * sy
    obj = s.camera
    obj.matrix_world = Matrix(c['c2w']) @ Matrix.Diagonal((1, -1, -1, 1))
    cd = obj.data
    cd.type = 'PERSP'
    cd.sensor_fit = 'HORIZONTAL'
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
    s.render.filepath = str(out_dir / (c['frame'] + '.png'))
    bpy.ops.render.render(write_still=True)

depth_stats = {}
if cfg.get('check_depth') and cfg.get('depth_npz'):
    for obj in s.objects:
        if obj.hide_render:
            obj.hide_set(True)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    tot = cov = good = 0
    abs_sum = 0.0
    per_frame = {}
    depth_bag = np.load(cfg['depth_npz'])
    dw_target = int(cfg.get('depth_width', 120))
    for c in cfg['cameras']:
        fr = c['frame']
        if fr not in depth_bag:
            continue
        darr = depth_bag[fr].astype(np.float32) * 0.001
        dw = dw_target
        dh = max(1, int(round(c['height'] * dw / float(c['width']))))
        sx, sy = dw / float(c['width']), dh / float(c['height'])
        K = np.diag([sx, sy, 1.0]) @ np.asarray(c['K'], dtype=np.float64)
        pose = np.asarray(c['c2w'], dtype=np.float64)
        orig = Vector(pose[:3, 3])
        fwd = pose[:3, 2]
        uu, vv = np.meshgrid(np.arange(dw) + 0.5, np.arange(dh) + 0.5)
        rays = np.stack(((uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)), axis=-1)
        rays = rays.reshape(-1, 3) @ pose[:3, :3].T
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-9)
        ys = np.clip((np.arange(dh) * darr.shape[0] // dh), 0, darr.shape[0] - 1)
        xs = np.clip((np.arange(dw) * darr.shape[1] // dw), 0, darr.shape[1] - 1)
        gt = darr[np.ix_(ys, xs)].reshape(-1)
        valid = np.where(gt > 0.05)[0]
        ft = int(len(valid)); fc = 0; fg = 0; fabs = 0.0
        for idx in valid:
            hit, pos, *_ = s.ray_cast(deps, orig, Vector(rays[idx]), distance=30.0)
            if hit:
                pd = float((np.asarray(pos) - pose[:3, 3]) @ fwd)
                if pd > 0.05:
                    fc += 1
                    err = abs(pd - float(gt[idx]))
                    fabs += err
                    if err <= 0.05:
                        fg += 1
        tot += ft; cov += fc; good += fg; abs_sum += fabs
        per_frame[fr] = {
            'depth_5cm_pct': round(100.0 * fg / max(ft, 1), 1),
            'depth_l1_cm': round(100.0 * fabs / max(fc, 1), 1) if fc else None,
            'cov_pct': round(100.0 * fc / max(ft, 1), 1),
        }
    depth_stats = {
        'depth_5cm_pct': round(100.0 * good / max(tot, 1), 2),
        'depth_l1_cm': round(100.0 * abs_sum / max(cov, 1), 2) if cov else None,
        'cov_pct': round(100.0 * cov / max(tot, 1), 2),
        'per_frame': per_frame,
    }

LIGHT_KEYWORDS = (
    'light', 'lamp', 'bulb', 'led', 'strip', 'diffuser', 'screen', 'monitor',
    'display', 'tv', 'indicator', 'sky', 'window', 'sun', 'emiss', 'glow',
    'neon', 'fixture', 'louver', 'louvre', 'fluorescent', 'tube',
)
bad_emissive = []
for m in bpy.data.materials:
    if not m.use_nodes or not m.node_tree:
        continue
    mname = m.name.lower()
    if any(k in mname for k in LIGHT_KEYWORDS):
        continue
    bsdf = next((nd for nd in m.node_tree.nodes if nd.type == 'BSDF_PRINCIPLED'), None)
    if bsdf and 'Emission Strength' in bsdf.inputs:
        es = bsdf.inputs['Emission Strength']
        if float(es.default_value) > 0.05 or es.is_linked:
            bad_emissive.append(m.name)
            continue
    if any(nd.type == 'EMISSION' for nd in m.node_tree.nodes):
        bad_emissive.append(m.name)

meshes = [o for o in bpy.data.objects if o.type == 'MESH' and not o.hide_render]
meta = {
    'device': s.cycles.device,
    'view_transform': str(s.view_settings.view_transform),
    'n_mesh_objects': len(meshes),
    'n_verts': int(sum(len(o.data.vertices) for o in meshes)),
    'n_lights': int(sum(1 for o in bpy.data.objects if o.type == 'LIGHT' and not o.hide_render)),
    'n_materials': len(bpy.data.materials),
    'n_images': len(bpy.data.images),
    'n_packed_images': int(sum(1 for im in bpy.data.images if im.packed_file is not None)),
    'exposure': round(float(s.view_settings.exposure), 3),
    'pbr_audit': {
        'non_light_emissive_count': len(bad_emissive),
        'non_light_emissive_samples': bad_emissive[:10],
        'view_transform': str(s.view_settings.view_transform),
        'pass': (len(bad_emissive) == 0 and str(s.view_settings.view_transform) == 'AgX'),
    },
    'inhouse_fg_audit': {
        'healthy_total': len(bpy.data.collections['InHouse_Healthy'].objects) if 'InHouse_Healthy' in bpy.data.collections else 0,
        'healthy_visible': sum(1 for o in bpy.data.collections['InHouse_Healthy'].objects if not o.hide_render) if 'InHouse_Healthy' in bpy.data.collections else 0,
        'suspect_total': len(bpy.data.collections['InHouse_Suspect'].objects) if 'InHouse_Suspect' in bpy.data.collections else 0,
        'suspect_visible': sum(1 for o in bpy.data.collections['InHouse_Suspect'].objects if not o.hide_render) if 'InHouse_Suspect' in bpy.data.collections else 0,
        'rescued_total': len(bpy.data.collections['InHouse_Rescued'].objects) if 'InHouse_Rescued' in bpy.data.collections else 0,
        'rescued_visible': sum(1 for o in bpy.data.collections['InHouse_Rescued'].objects if not o.hide_render) if 'InHouse_Rescued' in bpy.data.collections else 0,
    },
    'depth': depth_stats,
}
(out_dir / '_blender_meta.json').write_text(json.dumps(meta, indent=2))
'''


def fps_select_cameras(train_cams: dict, n: int) -> list[str]:
    names = sorted(train_cams.keys())
    if n >= len(names):
        return names
    vec = np.stack([
        np.r_[np.asarray(train_cams[f]["c2w"], dtype=np.float64)[:3, 3],
              np.asarray(train_cams[f]["c2w"], dtype=np.float64)[:3, 2] * 1.5]
        for f in names
    ])
    chosen = [len(names) // 2]
    dist = np.full(len(names), np.inf)
    for _ in range(max(0, n - 1)):
        d = np.linalg.norm(vec - vec[chosen[-1]], axis=1)
        dist = np.minimum(dist, d)
        dist[chosen[-1]] = -1.0
        chosen.append(int(np.argmax(dist)))
    return [names[i] for i in sorted(chosen)]


def resolve_canonical_inputs(args) -> Path:
    scene_id = args.scene or os.environ.get("PURE_SCENE_ID")
    roots = []
    if args.inputs_root:
        roots.append(Path(args.inputs_root).resolve())
    if os.environ.get("HYBRID_INPUTS_ROOT"):
        roots.append(Path(os.environ["HYBRID_INPUTS_ROOT"]).resolve())
    roots.append(DEFAULT_INPUTS_ROOT.resolve())

    if args.inputs:
        p = Path(args.inputs).resolve()
        if (p / "images").is_dir() and (p / "cameras.json").is_file():
            return p

    if scene_id:
        for r in roots:
            cand = (r / scene_id).resolve()
            if (cand / "images").is_dir() and (cand / "cameras.json").is_file():
                return cand

    local_in = Path(args.inputs or "inputs").resolve()
    if (local_in / "cameras.json").is_file():
        local_keys = set(json.loads((local_in / "cameras.json").read_text()).keys())
        for r in roots:
            if not r.is_dir():
                continue
            for d in sorted(r.glob("*")):
                if (d / "cameras.json").is_file() and (d / "images").is_dir():
                    if set(json.loads((d / "cameras.json").read_text()).keys()) == local_keys:
                        return d.resolve()
    raise FileNotFoundError(
        f"Could not locate canonical training inputs with images/ (scene_id={scene_id}, roots={roots})."
    )


def main():
    ap = argparse.ArgumentParser(description="Neutral GPU Cycles training-view renderer & self-check tool.")
    ap.add_argument("blend", type=Path)
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, default=None)
    ap.add_argument("--inputs-root", type=Path, default=None)
    ap.add_argument("--scene", type=str, default=None)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--check-depth", action="store_true")
    ap.add_argument("--depth-width", type=int, default=120)
    ap.add_argument("--max-boards", type=int, default=8)
    args = ap.parse_args()

    blend = args.blend.resolve()
    assert blend.is_file(), f"Missing blend: {blend}"
    in_dir = resolve_canonical_inputs(args)
    train_cams = json.loads((in_dir / "cameras.json").read_text())

    raw_tokens = []
    for tok in args.frames:
        raw_tokens.extend(t.strip() for t in tok.split(",") if t.strip())
    selected = []
    for tok in raw_tokens:
        if tok == "all":
            selected = sorted(train_cams.keys())
            break
        elif tok.startswith("uniform:"):
            n = int(tok.split(":", 1)[1])
            for fr in fps_select_cameras(train_cams, n):
                if fr not in selected:
                    selected.append(fr)
        else:
            if tok not in train_cams:
                raise ValueError(f"Frame '{tok}' is not in training cameras.json ({len(train_cams)} frames).")
            if tok not in selected:
                selected.append(tok)

    if not selected:
        raise ValueError("No valid training frames selected.")

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cams_list = [dict(train_cams[fr], frame=fr) for fr in selected]

    depth_npz = None
    if args.check_depth:
        bag = {}
        for c in cams_list:
            dp = in_dir / c["depth_path"]
            if dp.is_file():
                bag[c["frame"]] = np.asarray(Image.open(dp), dtype=np.uint16)
        tf_d = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
        depth_npz = Path(tf_d.name)
        tf_d.close()
        np.savez_compressed(depth_npz, **bag)

    cfg = {
        "cameras": cams_list,
        "out_dir": str(out_dir),
        "samples": int(args.samples),
        "width": int(args.width),
        "check_depth": bool(args.check_depth),
        "depth_npz": str(depth_npz) if depth_npz else None,
        "depth_width": int(args.depth_width),
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_c, \
         tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
        json.dump(cfg, tf_c)
        cfg_p = Path(tf_c.name)
        py_p = Path(tf_p.name)
        tf_p.write(BLENDER_RENDER_AND_DEPTH_SCRIPT)

    t0 = time.time()
    try:
        subprocess.run(
            ["bash", str(BLENDER), "-b", "-t", "6", "--disable-autoexec", str(blend),
             "--python-exit-code", "1", "-P", str(py_p), "--", str(cfg_p)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        print("BLENDER RENDER ERROR:", exc.stderr[-2500:], file=sys.stderr)
        raise
    finally:
        cfg_p.unlink(missing_ok=True)
        py_p.unlink(missing_ok=True)
        if depth_npz:
            depth_npz.unlink(missing_ok=True)

    meta = json.loads((out_dir / "_blender_meta.json").read_text())
    per_frame = []
    luma_biases = []
    depth_pf = (meta.get("depth") or {}).get("per_frame") or {}

    for c in cams_list:
        fr = c["frame"]
        rn_p = out_dir / f"{fr}.png"
        gt_p = in_dir / "images" / f"{fr}.jpg"
        rn = np.asarray(Image.open(rn_p).convert("RGB"), dtype=np.float32)
        gt = np.asarray(Image.open(gt_p).convert("RGB").resize((rn.shape[1], rn.shape[0]), Image.Resampling.LANCZOS), dtype=np.float32)
        mse = float(np.mean((rn - gt) ** 2))
        psnr = 99.0 if mse < 1e-9 else float(10.0 * math.log10((255.0 ** 2) / mse))
        lb = float(np.mean(rn) - np.mean(gt))
        luma_biases.append(lb)
        rec = {
            "frame": fr,
            "psnr_db": round(psnr, 3),
            "luma_bias": round(lb, 2),
        }
        if fr in depth_pf:
            rec.update(depth_pf[fr])
        per_frame.append(rec)

    per_frame.sort(key=lambda x: x["psnr_db"])
    psnrs = [r["psnr_db"] for r in per_frame]
    metrics = {
        "n_frames": len(per_frame),
        "elapsed_s": round(time.time() - t0, 2),
        "mean_psnr_db": round(float(np.mean(psnrs)), 3),
        "median_psnr_db": round(float(np.median(psnrs)), 3),
        "min_psnr_db": round(float(np.min(psnrs)), 3),
        "max_psnr_db": round(float(np.max(psnrs)), 3),
        "mean_luma_bias": round(float(np.mean(luma_biases)), 2),
        "depth_5cm_pct": (meta.get("depth") or {}).get("depth_5cm_pct"),
        "depth_l1_cm": (meta.get("depth") or {}).get("depth_l1_cm"),
        "depth_cov_pct": (meta.get("depth") or {}).get("cov_pct"),
        "pbr_audit": meta.get("pbr_audit"),
        "inhouse_fg_audit": meta.get("inhouse_fg_audit"),
        "scene_stats": {
            "device": meta.get("device"),
            "n_mesh_objects": meta.get("n_mesh_objects"),
            "n_verts": meta.get("n_verts"),
            "n_lights": meta.get("n_lights"),
            "n_materials": meta.get("n_materials"),
            "n_images": meta.get("n_images"),
            "n_packed_images": meta.get("n_packed_images"),
            "exposure": meta.get("exposure"),
        },
        "per_frame": per_frame,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # Save worst-first GT|Render comparison boards (4 pairs per board)
    tw, th = 480, 320
    boards = []
    for bi in range(min(args.max_boards, math.ceil(len(per_frame) / 4))):
        chunk = per_frame[bi * 4 : (bi + 1) * 4]
        canvas = Image.new("RGB", (tw * 2 + 12, len(chunk) * (th + 22) + 8), (18, 20, 24))
        dr = ImageDraw.Draw(canvas)
        for ri, r in enumerate(chunk):
            fr = r["frame"]
            y0 = 6 + ri * (th + 22)
            gt_im = Image.open(in_dir / "images" / f"{fr}.jpg").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            rn_im = Image.open(out_dir / f"{fr}.png").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(gt_im, (4, y0 + 18))
            canvas.paste(rn_im, (tw + 8, y0 + 18))
            d_s = f" | d5={r['depth_5cm_pct']}% L1={r['depth_l1_cm']}cm" if "depth_5cm_pct" in r else ""
            dr.text((8, y0 + 2), f"{fr} | PSNR={r['psnr_db']:.2f} dB | luma_bias={r['luma_bias']:+.1f}{d_s}", fill=(255, 226, 120))
        bp = out_dir / f"compare_{bi + 1:02d}.jpg"
        canvas.save(bp, quality=88)
        boards.append(bp.name)

    print(json.dumps({
        "mean_psnr_db": metrics["mean_psnr_db"],
        "median_psnr_db": metrics["median_psnr_db"],
        "mean_luma_bias": metrics["mean_luma_bias"],
        "depth_5cm_pct": metrics["depth_5cm_pct"],
        "depth_l1_cm": metrics["depth_l1_cm"],
        "pbr_audit": metrics["pbr_audit"],
        "inhouse_fg_audit": metrics["inhouse_fg_audit"],
        "boards": boards,
        "worst_5": per_frame[:5],
    }, indent=2))


if __name__ == "__main__":
    main()
