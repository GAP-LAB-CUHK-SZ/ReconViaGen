#!/usr/bin/env python3
"""$0-API Multi-View Delighting Vertex Albedo Baker strictly for `InHouse_Rescued` objects.

Runs AFTER Stage 3 physical PBR calibration (`final_calibrated.blend`) so incident lighting
matches the calibrated scene lights:
  1. Exports all meshes in `InHouse_Rescued` from the calibrated blend.
  2. Renders their top unoccluded training views with Neutral-0.5 white diffuse shader on
     `InHouse_Rescued` under the calibrated scene lights (measuring exact incident illumination).
  3. Delights real training DSLR linear RGB (`srgb_to_linear(I_gt) / max(0.18, I_white_lin / 0.5)`)
     and projects strictly through 3D self-occlusion + metric depth + incidence-angle (`cos > 0.25`)
     gates onto the rescued mesh vertices, transferring smooth median gain to unseen back vertices.
  4. Writes the upgraded crisp vertex colors back into `InHouse_Rescued` inside `baked_rescued.blend`!
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

HERE = Path(__file__).resolve().parent
SKILL_ROOT = HERE.parents[1]
sys.path.insert(0, str(SKILL_ROOT / "scripts"))
import _paths  # noqa: E402

REPO = _paths.get_repo()
BLENDER = str(_paths.get_blender())
LD_EXTRA = os.environ.get("BLENDER_LD_EXTRA", "")


def _blender_cmd(extra_args: list[str]) -> list[str]:
    return (["bash", BLENDER] if BLENDER.endswith(".sh") else [BLENDER]) + extra_args


def srgb_to_lin(u8: np.ndarray) -> np.ndarray:
    x = np.clip(u8.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 0.0031308) ** (1.0 / 2.4) - 0.055)
    return np.clip(np.rint(s * 255.0), 0, 255).astype(np.uint8)


EXPORT_AND_NEUTRAL_RENDER_PY = r'''
import bpy, json, sys
import numpy as np
from mathutils import Matrix
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
cams_json, out_dir = Path(args[0]), Path(args[1])
cams = json.loads(cams_json.read_text())
out_dir.mkdir(parents=True, exist_ok=True)

col = bpy.data.collections.get("InHouse_Rescued")
if not col:
    (out_dir / "rescued_meshes.json").write_text("[]")
    sys.exit(0)

# Neutral 0.35 diffuse material to measure exact calibrated incident lighting on rescued objects
# (0.35 avoids highlight clipping while preserving shadow precision under calibrated exposure!)
nmat = bpy.data.materials.new("Neutral_035_Bake")
nmat.use_nodes = True
nt = nmat.node_tree
bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
bsdf.inputs["Base Color"].default_value = (0.35, 0.35, 0.35, 1.0)
bsdf.inputs["Roughness"].default_value = 0.85
bsdf.inputs["Metallic"].default_value = 0.0

meta = []
for obj in col.objects:
    if obj.type != "MESH" or obj.hide_render:
        continue
    me = obj.data
    v = np.array([obj.matrix_world @ vert.co for vert in me.vertices], dtype=np.float32)
    me.calc_loop_triangles()
    f = np.array([[t.vertices[0], t.vertices[1], t.vertices[2]] for t in me.loop_triangles], dtype=np.int32)
    c_lin = np.full((len(v), 3), 0.35, dtype=np.float32)
    ca = me.color_attributes.get("Col")
    if ca and len(ca.data) == len(v):
        raw = np.zeros(len(v) * 4, dtype=np.float32)
        ca.data.foreach_get("color", raw)
        # FLOAT_COLOR stores linear RGBA directly in Blender!
        c_lin = np.clip(raw.reshape(-1, 4)[:, :3], 0.0, 1.0).astype(np.float32)
    safe_nm = obj.name.replace("/", "_").replace(" ", "_")
    npz_p = out_dir / f"{safe_nm}.npz"
    np.savez_compressed(npz_p, v=v, f=f, c_lin=c_lin)
    meta.append({"name": obj.name, "safe": safe_nm, "npz": str(npz_p)})
    # Swap material to neutral 0.35 diffuse for incident lighting render
    me.materials.clear()
    me.materials.append(nmat)

(out_dir / "rescued_meshes.json").write_text(json.dumps(meta, indent=2))
if not meta:
    sys.exit(0)

# Render Neutral 0.35 pass under the EXACT calibrated exposure of final_calibrated.blend!
s = bpy.context.scene
s.view_settings.view_transform = "Standard"
s.view_settings.look = "None"
# CRITICAL: DO NOT reset s.view_settings.exposure! Keep the scene's calibrated exposure!
if not s.camera:
    cd = bpy.data.cameras.new("bake_cam")
    s.camera = bpy.data.objects.new("bake_cam", cd)
    s.collection.objects.link(s.camera)
s.render.engine = "CYCLES"
s.cycles.samples = 24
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
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGB"
s.render.image_settings.color_depth = "8"

for c in cams:
    k = c["K"]
    w0, h0 = int(c["width"]), int(c["height"])
    w = 876
    h = max(1, int(round(h0 * w / float(w0))))
    sx, sy = w / float(w0), h / float(h0)
    fx, fy, cx, cy = k[0][0] * sx, k[1][1] * sy, k[0][2] * sx, k[1][2] * sy
    s.camera.matrix_world = Matrix(c["c2w"]) @ Matrix.Diagonal((1, -1, -1, 1))
    cd = s.camera.data
    cd.type = "PERSP"; cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0
    cd.lens = 36.0 * fx / w
    cd.shift_x = (w / 2.0 - cx) / w
    cd.shift_y = (cy - h / 2.0) * fx / fy / w
    cd.clip_start = 0.01; cd.clip_end = 100.0
    s.render.resolution_x = w; s.render.resolution_y = h; s.render.resolution_percentage = 100
    s.render.filepath = str(out_dir / f"neutral_{c['frame']}.png")
    bpy.ops.render.render(write_still=True)
print("[NEUTRAL RENDER OK]")
'''

APPLY_BAKED_VC_PY = r'''
import bpy, json, sys
import numpy as np
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
baked_json, out_blend = Path(args[0]), Path(args[1])
items = json.loads(baked_json.read_text())

col = bpy.data.collections.get("InHouse_Rescued")
updated = 0
for it in items:
    obj = bpy.data.objects.get(it["name"])
    if obj is None or obj.type != "MESH":
        continue
    c_lin = np.load(it["baked_c_npy"]).astype(np.float32)
    me = obj.data
    if len(c_lin) != len(me.vertices):
        continue
    ca = me.color_attributes.get("Col")
    if ca is None:
        ca = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    rgba = np.ones((len(c_lin), 4), dtype=np.float32)
    rgba[:, :3] = np.clip(c_lin, 0.0, 1.0)
    ca.data.foreach_set("color", rgba.reshape(-1))
    # Re-link VertexColor("Col") directly to Principled BSDF Base Color (clear pre-bake Stage 3 tint node
    # so delighted physical albedo renders at exact 1.0x gain without double-multiplying!)
    for mat in me.materials:
        if mat and mat.use_nodes and mat.node_tree:
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf:
                vc = next((n for n in nt.nodes if n.type == "VERTEX_COLOR"), None)
                if vc is None:
                    vc = nt.nodes.new("ShaderNodeVertexColor")
                vc.layer_name = "Col"
                for lk in list(bsdf.inputs["Base Color"].links):
                    nt.links.remove(lk)
                nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
                bsdf.inputs["Roughness"].default_value = 0.62
                if "Emission Strength" in bsdf.inputs:
                    bsdf.inputs["Emission Strength"].default_value = 0.0
    updated += 1

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
print(f"[APPLY BAKE OK] updated={updated} -> {out_blend}")
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", type=Path, required=True)
    ap.add_argument("--rescue-dir", type=Path, required=True)
    ap.add_argument("--blend", type=Path, required=True)
    ap.add_argument("--out-blend", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--forbidden-json", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    cams = json.loads((args.inputs_dir / "cameras.json").read_text())
    forbidden = set()
    for fp in args.forbidden_json:
        if fp.is_file():
            for c in json.loads(fp.read_text()):
                if isinstance(c, dict) and "frame" in c:
                    forbidden.add(c["frame"])

    winners = [w for w in json.loads((args.rescue_dir / "all_rescued_winners.json").read_text()) if w.get("passed_witness_gate")]
    if not winners:
        shutil.copy2(args.blend, args.out_blend)
        return

    # Load triangulated per-tag training views from rescued_objects_triangulated.json
    tri_views = {}
    for p in sorted(args.rescue_dir.rglob("rescued_objects_triangulated.json")):
        for rec in json.loads(p.read_text()):
            if "tag" in rec and rec.get("all_views"):
                tri_views[rec["tag"]] = rec["all_views"]

    # Collect union of top strictly-training views observing rescued objects (max 16 views)
    sel_frames = []
    for w in winners:
        for fr in (tri_views.get(w["tag"]) or [])[:4]:
            if fr in cams and fr not in forbidden and fr not in sel_frames:
                sel_frames.append(fr)
    sel_frames = sel_frames[:16]
    if not sel_frames:
        shutil.copy2(args.blend, args.out_blend)
        return
    cam_sub = [cams[fr] for fr in sel_frames]
    cam_json = args.work_dir / "bake_cams.json"
    cam_json.write_text(json.dumps(cam_sub))
    print(f"  [BAKE] Rendering Neutral-0.35 pass on {len(cam_sub)} training views for {len(winners)} rescued objects...", flush=True)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if LD_EXTRA:
        env["LD_LIBRARY_PATH"] = f"{LD_EXTRA}:{env.get('LD_LIBRARY_PATH', '')}"

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(EXPORT_AND_NEUTRAL_RENDER_PY); py1 = Path(tf.name)
    try:
        subprocess.run(
            _blender_cmd(["-b", "-t", "4", "--disable-autoexec", str(args.blend),
                          "--python-exit-code", "1", "-P", str(py1), "--", str(cam_json), str(args.work_dir)]),
            env=env, check=True, stdout=subprocess.DEVNULL,
        )
    finally:
        py1.unlink(missing_ok=True)

    meta = json.loads((args.work_dir / "rescued_meshes.json").read_text())
    if not meta:
        shutil.copy2(args.blend, args.out_blend)
        return

    # Preload training RGB, Neutral-0.5 renders, and training depths
    views = []
    for c in cam_sub:
        fr = c["frame"]
        neu_p = args.work_dir / f"neutral_{fr}.png"
        if not neu_p.is_file():
            continue
        neu_im = np.asarray(Image.open(neu_p).convert("RGB"))
        h, w = neu_im.shape[:2]
        gt_im = np.asarray(Image.open(args.inputs_dir / "images" / f"{fr}.jpg").convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
        dep_im = np.asarray(Image.open(args.inputs_dir / c["depth_path"]).resize((w, h), Image.Resampling.NEAREST), dtype=np.float32) * 0.001
        sx, sy = w / float(c["width"]), h / float(c["height"])
        K = np.diag([sx, sy, 1.0]) @ np.asarray(c["K"], dtype=np.float64)
        c2w = np.asarray(c["c2w"], dtype=np.float64)
        w2c = np.linalg.inv(c2w)
        # Incident irradiance relative to 0.5 albedo (clamped safely)
        neu_lin = srgb_to_lin(neu_im)
        gt_lin = srgb_to_lin(gt_im)
        # Delighted linear albedo: gt_lin / (neu_lin / 0.35) under exact calibrated exposure
        illum = np.maximum(neu_lin / 0.35, 0.12)
        albedo_lin = np.clip(gt_lin / illum, 0.01, 0.96)
        views.append({"fr": fr, "w": w, "h": h, "K": K, "c2w": c2w, "w2c": w2c, "albedo_lin": albedo_lin, "dep": dep_im})

    baked_items = []
    for m in meta:
        d = np.load(m["npz"])
        v, f, c_orig_lin = d["v"].astype(np.float64), d["f"].astype(np.int32), d["c_lin"].astype(np.float32)
        # Compute smooth vertex normals
        om = o3d.geometry.TriangleMesh()
        om.vertices = o3d.utility.Vector3dVector(v)
        om.triangles = o3d.utility.Vector3iVector(f)
        om.compute_vertex_normals()
        vn = np.asarray(om.vertex_normals, dtype=np.float64)

        rc = o3d.t.geometry.RaycastingScene(nthreads=4)
        rc.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))

        acc_rgb = np.zeros((len(v), 3), dtype=np.float64)
        acc_w = np.zeros(len(v), dtype=np.float64)

        for vp in views:
            pc = v @ vp["w2c"][:3, :3].T + vp["w2c"][:3, 3]
            in_front = pc[:, 2] > 0.20
            if not in_front.any():
                continue
            uv = np.zeros((len(v), 2), dtype=np.float64)
            uv[in_front] = ((pc[in_front] / pc[in_front, 2:3]) @ vp["K"].T)[:, :2]
            ui = np.rint(uv[:, 0]).astype(int)
            vi = np.rint(uv[:, 1]).astype(int)
            ok = in_front & (ui >= 2) & (ui < vp["w"] - 2) & (vi >= 2) & (vi < vp["h"] - 2)
            idx_ok = np.where(ok)[0]
            if len(idx_ok) < 20:
                continue

            # Incidence angle check
            cam_pos = vp["c2w"][:3, 3]
            v2c = cam_pos[None, :] - v[idx_ok]
            dist = np.linalg.norm(v2c, axis=1)
            v2c_dir = v2c / np.maximum(dist[:, None], 1e-6)
            cos_th = (vn[idx_ok] * v2c_dir).sum(axis=1)
            good_ang = cos_th > 0.25
            if not good_ang.any():
                continue
            idx_ok = idx_ok[good_ang]
            cos_th = cos_th[good_ang]
            dist = dist[good_ang]
            v2c_dir = v2c_dir[good_ang]

            # Self-occlusion raycast from camera to vertex
            rays_o = np.broadcast_to(cam_pos, (len(idx_ok), 3)).astype(np.float32)
            rays_d = (-v2c_dir).astype(np.float32)
            rays = o3d.core.Tensor(np.hstack([rays_o, rays_d]))
            t_hit = rc.cast_rays(rays)["t_hit"].numpy()
            unocc = np.isfinite(t_hit) & (np.abs(t_hit - dist) < 0.015)

            # Depth agreement with real training depth map
            z_gt = vp["dep"][vi[idx_ok], ui[idx_ok]]
            z_pred = pc[idx_ok, 2]
            dep_ok = (z_gt > 0.20) & (np.abs(z_gt - z_pred) < 0.045)

            valid = unocc & dep_ok
            if valid.sum() < 15:
                continue
            iv = idx_ok[valid]
            wt = (cos_th[valid] ** 3) / np.maximum(dist[valid] ** 2, 0.15)
            pix_lin = vp["albedo_lin"][vi[iv], ui[iv]]
            acc_rgb[iv] += pix_lin * wt[:, None]
            acc_w[iv] += wt

        obs = acc_w > 1e-6
        if obs.sum() >= 30:
            baked_lin = c_orig_lin.astype(np.float64).copy()
            baked_lin[obs] = acc_rgb[obs] / acc_w[obs, None]
            # Smoothly transfer median color gain to unobserved back/bottom vertices
            gain = np.median(baked_lin[obs] / np.maximum(c_orig_lin[obs].astype(np.float64), 0.04), axis=0)
            gain = np.clip(gain, 0.55, 1.85)
            baked_lin[~obs] = np.clip(c_orig_lin[~obs].astype(np.float64) * gain[None, :], 0.01, 0.95)
            c_out_lin = np.clip(baked_lin, 0.01, 0.96).astype(np.float32)
            print(f"  [BAKE OK] {m['name']}: observed={obs.mean()*100:.1f}% verts, gain={np.round(gain,2).tolist()}", flush=True)
        else:
            c_out_lin = c_orig_lin
            print(f"  [BAKE SKIP] {m['name']}: only {obs.sum()} observed verts", flush=True)

        npy_p = args.work_dir / f"{m['safe']}_baked.npy"
        np.save(npy_p, c_out_lin)
        baked_items.append({"name": m["name"], "baked_c_npy": str(npy_p)})

    baked_json = args.work_dir / "baked_manifest.json"
    baked_json.write_text(json.dumps(baked_items, indent=2))
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(APPLY_BAKED_VC_PY); py2 = Path(tf.name)
    try:
        subprocess.run(
            _blender_cmd(["-b", "-t", "4", "--disable-autoexec", str(args.blend),
                          "--python-exit-code", "1", "-P", str(py2), "--", str(baked_json), str(args.out_blend)]),
            env=env, check=True, stdout=subprocess.DEVNULL,
        )
    finally:
        py2.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
