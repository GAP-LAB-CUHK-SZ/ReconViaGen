#!/usr/bin/env python3
"""Stage 3 ($0 API, 100% Scene-Agnostic & Relighting-Pure Physical PBR Calibration):
  1. Enforces strict physical PBR compliance (`AgX`, `non_light_emissive_count == 0`, zero raw photo pasting).
  2. Fits exact PyOpenColorIO `AgX` global camera exposure on training fit views (0 extra renders).
  3. Fits damped per-material scalar linear RGB gains (`[0.55, 1.85]`) on non-light/non-glass materials
     via Open3D raycasting, preserving 100% of Astra's procedural & programmatic PIL textures via
     a clean `ShaderNodeMix(RGBA, MULTIPLY)` scalar tint node when `Base Color` is linked.
  4. Evaluates `before`, `exposure_only`, and `exposure_plus_mat` on DISJOINT training validation views
     (never touching `official.json` or `select.json`) and promotes the best passing variant.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import map_coordinates

REPO = Path("/root/csz/yingbo/reconviagen-scene")
THIS_DIR = Path(__file__).resolve().parent
RENDER_TOOL = THIS_DIR / "render_train_views.py"
BLENDER = str(REPO / "outputs/scannetpp_demo_supervision_20261125/blender.sh")
PYTHON = "/root/miniconda3/envs/reconscenenet/bin/python"

LIGHT_KEYWORDS = (
    "light", "lamp", "bulb", "led", "strip", "diffuser", "screen", "monitor",
    "display", "tv", "indicator", "sky", "window", "sun", "emiss", "glow",
    "neon", "fixture", "louver", "louvre", "fluorescent", "tube", "glass", "mirror", "chrome",
)


def rd(p: Path):
    return json.loads(p.read_text())


def wr(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + "\n")


def fps_select(cams: dict, frames: list[str], n: int) -> list[str]:
    if len(frames) <= n:
        return list(frames)
    vecs = np.stack([
        np.r_[np.array(cams[f]["c2w"], float)[:3, 3], np.array(cams[f]["c2w"], float)[:3, 2] * 1.8]
        for f in frames
    ])
    chosen = [0]
    dist = np.full(len(frames), np.inf)
    for _ in range(n - 1):
        d = np.linalg.norm(vecs - vecs[chosen[-1]], axis=1)
        dist = np.minimum(dist, d)
        dist[chosen[-1]] = -1.0
        chosen.append(int(np.argmax(dist)))
    return [frames[i] for i in sorted(chosen)]


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


BLENDER_SANITIZE_AND_EXPORT = r'''
import bpy, json, sys
import numpy as np
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
in_blend, out_blend, mesh_npz, meta_json, ocio_dir = args[0], args[1], args[2], args[3], Path(args[4])

bpy.ops.wm.open_mainfile(filepath=in_blend)
sc = bpy.context.scene
sc.view_settings.view_transform = "AgX"

# Strip any accidental non-light emissive so strict PBR gate always holds
LIGHT_KW = (
    'light', 'lamp', 'bulb', 'led', 'strip', 'diffuser', 'screen', 'monitor',
    'display', 'tv', 'indicator', 'sky', 'window', 'sun', 'emiss', 'glow',
    'neon', 'fixture', 'louver', 'louvre', 'fluorescent', 'tube',
)
stripped = []
for m in bpy.data.materials:
    if not m.use_nodes or not m.node_tree:
        continue
    if any(k in m.name.lower() for k in LIGHT_KW):
        continue
    bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf and 'Emission Strength' in bsdf.inputs:
        es = bsdf.inputs['Emission Strength']
        if es.is_linked:
            for lk in list(es.links):
                m.node_tree.links.remove(lk)
            es.default_value = 0.0
            stripped.append(m.name)
        elif float(es.default_value) > 0.05:
            es.default_value = 0.0
            stripped.append(m.name)

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=True)

# Export merged visible triangle mesh + per-face material index for Open3D raycasting
deps = bpy.context.evaluated_depsgraph_get()
mat_names = []
mat_to_idx = {}
all_v, all_f, all_m = [], [], []
v_off = 0
for obj in sc.objects:
    if obj.type != "MESH" or obj.hide_render:
        continue
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    if not me or len(me.vertices) == 0:
        if me: ev.to_mesh_clear()
        continue
    me.calc_loop_triangles()
    if len(me.loop_triangles) == 0:
        ev.to_mesh_clear()
        continue
    M = np.array(ev.matrix_world, dtype=np.float64)
    vs = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", vs)
    vs = vs.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    tris = np.empty((len(me.loop_triangles), 3), dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tris.ravel())
    mids = np.empty(len(me.loop_triangles), dtype=np.int32)
    me.loop_triangles.foreach_get("material_index", mids)
    slot_map = []
    for sl in ev.material_slots:
        mn = sl.material.name if sl.material else "__NONE__"
        if mn not in mat_to_idx:
            mat_to_idx[mn] = len(mat_names)
            mat_names.append(mn)
        slot_map.append(mat_to_idx[mn])
    if not slot_map:
        if "__NONE__" not in mat_to_idx:
            mat_to_idx["__NONE__"] = len(mat_names)
            mat_names.append("__NONE__")
        g_mids = np.full(len(tris), mat_to_idx["__NONE__"], dtype=np.int32)
    else:
        sm = np.array(slot_map, dtype=np.int32)
        g_mids = sm[np.clip(mids, 0, len(sm) - 1)]
    all_v.append(vs.astype(np.float32))
    all_f.append(tris + v_off)
    all_m.append(g_mids)
    v_off += len(vs)
    ev.to_mesh_clear()

V = np.vstack(all_v) if all_v else np.zeros((0, 3), dtype=np.float32)
F = np.vstack(all_f) if all_f else np.zeros((0, 3), dtype=np.int32)
FM = np.concatenate(all_m) if all_m else np.zeros((0,), dtype=np.int32)
np.savez_compressed(mesh_npz, v=V, f=F, fm=FM)

# Export exact PyOpenColorIO AgX forward & inverse 3D LUTs
ocio_ok = False
try:
    import PyOpenColorIO as ocio
    cfg = ocio.GetCurrentConfig()
    view_name = str(sc.view_settings.view_transform) or "AgX"
    disp_name = str(sc.display_settings.display_device) or "sRGB"
    N = 33
    grid = np.linspace(0.0, 1.0, N, dtype=np.float32)
    rr, gg, bb = np.meshgrid(grid, grid, grid, indexing="ij")
    pts = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3).copy()
    p_inv = cfg.getProcessor(ocio.DisplayViewTransform(src="Linear Rec.709", display=disp_name, view=view_name, direction=ocio.TRANSFORM_DIR_INVERSE)).getDefaultCPUProcessor()
    inv_pts = pts.copy()
    p_inv.applyRGB(inv_pts)
    np.save(ocio_dir / "ocio_inv.npy", inv_pts.reshape(N, N, N, 3))

    # Forward LUT on log-spaced linear values [0..16] via u = log2(1 + x)/log2(17)
    lin_vals = (17.0 ** grid - 1.0).astype(np.float32)
    lr, lg, lb = np.meshgrid(lin_vals, lin_vals, lin_vals, indexing="ij")
    lpts = np.stack([lr, lg, lb], axis=-1).reshape(-1, 3).copy()
    p_fwd = cfg.getProcessor(ocio.DisplayViewTransform(src="Linear Rec.709", display=disp_name, view=view_name, direction=ocio.TRANSFORM_DIR_FORWARD)).getDefaultCPUProcessor()
    p_fwd.applyRGB(lpts)
    np.save(ocio_dir / "ocio_fwd.npy", np.clip(lpts, 0.0, 1.0).reshape(N, N, N, 3))
    ocio_ok = True
except Exception as exc:
    print("OCIO LUT export warning:", exc)

Path(meta_json).write_text(json.dumps({
    "mat_names": mat_names,
    "base_exposure": float(sc.view_settings.exposure),
    "stripped_emissive": stripped,
    "ocio_ok": ocio_ok,
}, indent=2))
'''


BLENDER_APPLY_CALIB = r'''
import bpy, json, sys
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
in_blend, cfg_json, out_blend = args[0], args[1], args[2]
cfg = json.loads(Path(cfg_json).read_text())

bpy.ops.wm.open_mainfile(filepath=in_blend)
sc = bpy.context.scene
sc.view_settings.view_transform = "AgX"
sc.view_settings.exposure = float(cfg["exposure"])

gains = cfg.get("mat_gains") or {}
applied = 0
for mname, rgb_g in gains.items():
    m = bpy.data.materials.get(mname)
    if not m or not m.use_nodes or not m.node_tree:
        continue
    nt = m.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        continue
    bc = bsdf.inputs["Base Color"]
    gr, gg, gb = float(rgb_g[0]), float(rgb_g[1]), float(rgb_g[2])
    if bc.is_linked:
        src_sock = bc.links[0].from_socket
        # Remove old link and insert pure-scalar Multiply tint node (preserves 100% of PIL/procedural texture!)
        for lk in list(bc.links):
            nt.links.remove(lk)
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.clamp_factor = True
        mix.clamp_result = True
        mix.inputs[0].default_value = 1.0  # Factor
        mix.inputs[7].default_value = (min(1.0, gr), min(1.0, gg), min(1.0, gb), 1.0)
        # If any channel > 1.0, use ShaderNodeVectorMath(MULTIPLY) instead so gains > 1.0 are NOT clamped!
        if max(gr, gg, gb) > 1.0:
            nt.nodes.remove(mix)
            vm = nt.nodes.new("ShaderNodeVectorMath")
            vm.operation = "MULTIPLY"
            vm.inputs[1].default_value = (gr, gg, gb)
            nt.links.new(src_sock, vm.inputs[0])
            nt.links.new(vm.outputs[0], bc)
        else:
            nt.links.new(src_sock, mix.inputs[6])
            nt.links.new(mix.outputs[2], bc)
    else:
        col = list(bc.default_value)
        bc.default_value = (
            min(0.95, max(0.01, col[0] * gr)),
            min(0.95, max(0.01, col[1] * gg)),
            min(0.95, max(0.01, col[2] * gb)),
            col[3],
        )
    applied += 1

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=True)
print(f"[APPLY CALIB] exposure={sc.view_settings.exposure:.3f} mat_gains_applied={applied} -> {out_blend}")
'''


def lookup_lut(lut: np.ndarray, coords01: np.ndarray) -> np.ndarray:
    N = lut.shape[0]
    c = np.clip(coords01, 0.0, 1.0) * (N - 1)
    out = np.empty_like(c, dtype=np.float32)
    pts = c.reshape(-1, 3).T
    for ch in range(3):
        out[..., ch] = map_coordinates(lut[..., ch], pts, order=1, mode="nearest").reshape(c.shape[:-1])
    return out


def fit_ocio_exposure(fit_frames: list[str], rn_dir: Path, inputs_dir: Path, ocio_dir: Path, base_exp: float):
    inv_p, fwd_p = ocio_dir / "ocio_inv.npy", ocio_dir / "ocio_fwd.npy"
    if not (inv_p.is_file() and fwd_p.is_file()):
        return base_exp, 0.0
    lut_inv = np.load(inv_p)
    lut_fwd = np.load(fwd_p)

    lin_rns, gts = [], []
    for fr in fit_frames:
        rn = np.asarray(Image.open(rn_dir / f"{fr}.png").convert("RGB").resize((240, 160), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        gt = np.asarray(Image.open(inputs_dir / "images" / f"{fr}.jpg").convert("RGB").resize((240, 160), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        lin_rns.append(np.maximum(0.0, lookup_lut(lut_inv, rn)))
        gts.append(gt)
    lin_all = np.stack(lin_rns, axis=0)
    gt_all = np.stack(gts, axis=0)

    def eval_de(de: float) -> float:
        scaled = lin_all * (2.0 ** de)
        u = np.clip(np.log2(1.0 + np.clip(scaled, 0.0, 16.0)) / math.log2(17.0), 0.0, 1.0)
        pred = lookup_lut(lut_fwd, u)
        mse = float(np.mean((pred - gt_all) ** 2))
        return 99.0 if mse < 1e-9 else float(-10.0 * math.log10(mse))

    p0 = eval_de(0.0)
    best_de, best_p = 0.0, p0
    for de in np.linspace(-1.4, 1.4, 57):
        p = eval_de(float(de))
        if p > best_p:
            best_p, best_de = p, float(de)
    new_exp = round(float(np.clip(base_exp + best_de, -2.5, 2.5)), 3)
    print(f"  [OCIO EXPOSURE FIT] base={base_exp:.2f} -> best={new_exp:.2f} (de={best_de:+.2f}, est_psnr {p0:.3f} -> {best_p:.3f} dB)", flush=True)
    return new_exp, round(best_p - p0, 3)


def fit_scalar_material_gains(fit_frames: list[str], cams: dict, rn_dir: Path, inputs_dir: Path, mesh_npz: Path, mat_names: list[str]):
    d = np.load(mesh_npz)
    V, F, FM = d["v"], d["f"], d["fm"]
    if len(F) == 0:
        return {}
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(F.astype(np.uint32)))

    ratios_per_mat = {i: [] for i in range(len(mat_names))}
    W_r = 240
    for fr in fit_frames:
        c = cams[fr]
        H_r = max(1, int(round(c["height"] * W_r / float(c["width"]))))
        sx, sy = W_r / float(c["width"]), H_r / float(c["height"])
        K = np.diag([sx, sy, 1.0]) @ np.asarray(c["K"], dtype=np.float64)
        w2c = np.linalg.inv(np.asarray(c["c2w"], dtype=np.float64))
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(w2c), W_r, H_r)
        hit = scene.cast_rays(rays, nthreads=6)
        prim = hit["primitive_ids"].numpy()
        valid = (prim != o3d.t.geometry.RaycastingScene.INVALID_ID) & np.isfinite(hit["t_hit"].numpy())
        if not valid.any():
            continue
        rn = srgb_to_linear(np.asarray(Image.open(rn_dir / f"{fr}.png").convert("RGB").resize((W_r, H_r), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0)
        gt = srgb_to_linear(np.asarray(Image.open(inputs_dir / "images" / f"{fr}.jpg").convert("RGB").resize((W_r, H_r), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0)
        # Skip overexposed highlights and near-black shadow noise
        good_px = valid & (rn.mean(axis=-1) > 0.025) & (rn.mean(axis=-1) < 0.85) & (gt.mean(axis=-1) > 0.025) & (gt.mean(axis=-1) < 0.90)
        if not good_px.any():
            continue
        mids = FM[prim[good_px]]
        r_px = np.clip(gt[good_px] / np.maximum(rn[good_px], 0.02), 0.25, 3.0)
        for mid in np.unique(mids):
            sel = (mids == mid)
            if sel.sum() >= 25:
                ratios_per_mat[int(mid)].append(r_px[sel])

    gains = {}
    for mid, chunks in ratios_per_mat.items():
        if not chunks:
            continue
        mname = mat_names[mid]
        ml = mname.lower()
        # Skip lights, screens, glass, none, and inhouse vertex-colored foregrounds
        if mname == "__NONE__" or ml.startswith("mat_inhouse/") or any(k in ml for k in LIGHT_KEYWORDS):
            continue
        arr = np.vstack(chunks)
        if len(arr) < 120:
            continue
        med = np.median(arr, axis=0)
        # Dampened gain (exponent 0.65 accounts for Cycles multi-bounce amplification)
        g = np.clip(med ** 0.65, 0.58, 1.75)
        if np.max(np.abs(g - 1.0)) >= 0.04:
            gains[mname] = [round(float(x), 4) for x in g]
    print(f"  [SCALAR MAT FIT] fitted {len(gains)} physical material gains (0 raw photos)", flush=True)
    return gains


def render_split(blend: Path, frames: list[str], out_dir: Path, scene: str, inputs_root: Path, gpu: int):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PURE_SCENE_ID"] = scene
    env["HYBRID_INPUTS_ROOT"] = str(inputs_root)
    subprocess.run(
        [PYTHON, str(RENDER_TOOL), str(blend), "--frames", ",".join(frames), "--out", str(out_dir), "--samples", "16", "--width", "720", "--max-boards", "2"],
        env=env, check=True, stdout=subprocess.DEVNULL,
    )
    return rd(out_dir / "metrics.json")


def main():
    ap = argparse.ArgumentParser(description="Stage 3: Universal $0-API Relighting-Pure Physical PBR Calibration.")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--inputs-dir", type=Path, required=True)
    ap.add_argument("--blend", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--forbidden-json", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    scene = args.scene
    inputs_dir = args.inputs_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cams = rd(inputs_dir / "cameras.json")
    forbidden = set()
    for fp in args.forbidden_json:
        if fp.is_file():
            for c in rd(fp):
                if isinstance(c, dict) and "frame" in c:
                    forbidden.add(c["frame"])
    train_pool = [f for f in sorted(cams.keys()) if f not in forbidden]
    # Disjoint training fit (12) + training val (8) views — 100% inside training split!
    fps20 = fps_select(cams, train_pool, min(20, len(train_pool)))
    fit_frames = [f for i, f in enumerate(fps20) if i % 5 not in (1, 3)][:12]
    val_frames = [f for f in fps20 if f not in fit_frames][:8]

    # Step 3.0: Sanitize PBR + export raycast mesh & OCIO LUTs
    sanitized_blend = out_dir / "00_sanitized.blend"
    mesh_npz = out_dir / "scene_mesh.npz"
    meta_json = out_dir / "scene_meta.json"
    ocio_dir = out_dir / "ocio"
    ocio_dir.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(BLENDER_SANITIZE_AND_EXPORT); py_s = Path(tf.name)
    try:
        subprocess.run(
            ["bash", BLENDER, "-b", "-t", "6", "--disable-autoexec", "--python-exit-code", "1",
             "-P", str(py_s), "--", str(args.blend.resolve()), str(sanitized_blend), str(mesh_npz), str(meta_json), str(ocio_dir)],
            check=True, stdout=subprocess.DEVNULL,
        )
    finally:
        py_s.unlink(missing_ok=True)

    meta = rd(meta_json)
    m_fit_0 = render_split(sanitized_blend, fit_frames, out_dir / "render_fit_before", scene, inputs_dir.parent, args.gpu)
    m_val_0 = render_split(sanitized_blend, val_frames, out_dir / "render_val_before", scene, inputs_dir.parent, args.gpu)
    print(f"  [CALIB BEFORE] fit={m_fit_0['mean_psnr_db']:.3f} dB | val={m_val_0['mean_psnr_db']:.3f} dB | pbr_pass={m_val_0['pbr_audit']['pass']}", flush=True)

    # Step 3.1: Fit exact OCIO AgX exposure
    best_exp, _ = fit_ocio_exposure(fit_frames, out_dir / "render_fit_before", inputs_dir, ocio_dir, meta["base_exposure"])

    # Build exposure-only candidate
    exp_blend = out_dir / "01_exposure_only.blend"
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_c, \
         tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
        json.dump({"exposure": best_exp, "mat_gains": {}}, tf_c); c_p = Path(tf_c.name)
        tf_p.write(BLENDER_APPLY_CALIB); p_p = Path(tf_p.name)
    try:
        subprocess.run(
            ["bash", BLENDER, "-b", "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
             "-P", str(p_p), "--", str(sanitized_blend), str(c_p), str(exp_blend)],
            check=True, stdout=subprocess.DEVNULL,
        )
    finally:
        c_p.unlink(missing_ok=True); p_p.unlink(missing_ok=True)

    m_fit_1 = render_split(exp_blend, fit_frames, out_dir / "render_fit_exp", scene, inputs_dir.parent, args.gpu)
    m_val_1 = render_split(exp_blend, val_frames, out_dir / "render_val_exp", scene, inputs_dir.parent, args.gpu)
    print(f"  [CALIB EXP-ONLY] exp={best_exp:.2f} | fit={m_fit_1['mean_psnr_db']:.3f} dB | val={m_val_1['mean_psnr_db']:.3f} dB", flush=True)

    # Step 3.2: Fit pure scalar material RGB gains on post-exposure fit renders
    gains = fit_scalar_material_gains(fit_frames, cams, out_dir / "render_fit_exp", inputs_dir, mesh_npz, meta["mat_names"])
    mat_blend = out_dir / "02_exp_plus_scalar_mat.blend"
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_c, \
         tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
        json.dump({"exposure": best_exp, "mat_gains": gains}, tf_c); c_p = Path(tf_c.name)
        tf_p.write(BLENDER_APPLY_CALIB); p_p = Path(tf_p.name)
    try:
        subprocess.run(
            ["bash", BLENDER, "-b", "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
             "-P", str(p_p), "--", str(sanitized_blend), str(c_p), str(mat_blend)],
            check=True, stdout=subprocess.DEVNULL,
        )
    finally:
        c_p.unlink(missing_ok=True); p_p.unlink(missing_ok=True)

    m_val_2 = render_split(mat_blend, val_frames, out_dir / "render_val_mat", scene, inputs_dir.parent, args.gpu)
    print(f"  [CALIB EXP+MAT] val={m_val_2['mean_psnr_db']:.3f} dB | pbr_pass={m_val_2['pbr_audit']['pass']}", flush=True)

    # Pick highest disjoint training-val PSNR among PBR-passing candidates
    cands = [
        ("before", sanitized_blend, m_val_0),
        ("exposure_only", exp_blend, m_val_1),
        ("exposure_plus_scalar_mat", mat_blend, m_val_2),
    ]
    valid_cands = [x for x in cands if x[2]["pbr_audit"]["pass"]]
    winner_name, winner_blend, winner_m = max(valid_cands or cands, key=lambda x: x[2]["mean_psnr_db"])

    final_blend = out_dir / "final_calibrated.blend"
    shutil.copy2(winner_blend, final_blend)
    mesh_npz.unlink(missing_ok=True)

    summary = {
        "scene": scene,
        "winner": winner_name,
        "exposure": best_exp if winner_name != "before" else meta["base_exposure"],
        "n_mat_gains": len(gains) if winner_name == "exposure_plus_scalar_mat" else 0,
        "stripped_emissive": meta["stripped_emissive"],
        "val_psnr_before": m_val_0["mean_psnr_db"],
        "val_psnr_exp": m_val_1["mean_psnr_db"],
        "val_psnr_mat": m_val_2["mean_psnr_db"],
        "val_psnr_winner": winner_m["mean_psnr_db"],
        "pbr_audit": winner_m["pbr_audit"],
        "inhouse_fg_audit": winner_m["inhouse_fg_audit"],
        "final_blend": str(final_blend),
    }
    wr(out_dir / "calibration_summary.json", summary)
    print(
        f"[STAGE 3 DONE] {scene}: winner={winner_name} val_psnr={m_val_0['mean_psnr_db']:.3f}->{winner_m['mean_psnr_db']:.3f} dB "
        f"pbr_pass={winner_m['pbr_audit']['pass']} -> {final_blend}",
        flush=True,
    )


if __name__ == "__main__":
    main()
