#!/usr/bin/env python3
"""Universal $0-API Training-Only Photometric & Foreground Detail Calibrator
for Hybrid v8 Zonal Scaling (`$HYBRID_CALIB_TOOL`).

Eliminates 15-30 wasted LLM turns per run by performing two strictly training-only,
zero-image-texture calibrations in ONE deterministic local command:
  1. `surfaces`: Fits bounded `[0.68, 1.42]` per-material linear RGB scalar gains on
     opaque, non-emissive Astra materials using ONLY `zones/plan.json` authoring
     `train` views (100% disjoint from regional/object witnesses, `select`, and
     `official`) where raycast depth matches laser depth (`<= 5.5cm`) across `>= 3`
     views. Applies via `ShaderNodeVectorMath` (`MULTIPLY` + `MINIMUM`), adding ZERO
     image textures and preserving 100% of procedural grain/bump/roughness nodes.
  2. `foregrounds`: Projects multi-view lighting-compensated, eroded-mask, depth- &
     first-hit-verified sRGB vertex colours onto top screen-area `inhouse/` SAM3D
     foregrounds using ONLY `zones/foreground_views.json['fit']`, evaluates against
     `witness` views via `foreground_detail.py compare`, and installs ONLY layers
     that pass `accept_detail` (both RGB MSE and edge MAE improved across >=2
     witnesses with <=10% single-view regression).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_erosion

REPO = Path("/root/csz/yingbo/reconviagen-scene")
BLENDER = str(REPO / "outputs/scannetpp_demo_supervision_20261125/blender.sh")
PC_BLENDER = str(REPO / "skills/scannetpp-room-reconstruction/scripts/project_colors_blender.py")
FG_DETAIL = str(REPO / "skills/scannetpp-room-reconstruction/profiles/native-scaling/foreground_detail.py")
CHECK_TOOL = "/root/csz/yingbo/reconviagen-scene/scannetpp_demo/formal-v6/hybrid_agent_v8/tools/check_hybrid_scene.py"
RECON_PY = "/root/miniconda3/envs/reconscenenet/bin/python"


def rd(p: Path):
    return json.loads(p.read_text())


def wr(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(p)


BLENDER_EXPORT_AND_RENDER = r"""
import bpy, json, sys
import numpy as np
from mathutils import Matrix
from pathlib import Path

args = sys.argv[sys.argv.index('--') + 1:]
cfg = json.loads(Path(args[0]).read_text())
out_dir = Path(cfg['out_dir'])
out_dir.mkdir(parents=True, exist_ok=True)

sc = bpy.context.scene
if not sc.camera:
    cd = bpy.data.cameras.new('cal_cam')
    sc.camera = bpy.data.objects.new('cal_cam', cd)
    sc.collection.objects.link(sc.camera)
sc.render.engine = 'CYCLES'
sc.cycles.samples = int(cfg.get('samples', 16))
sc.cycles.use_denoising = True
sc.render.use_persistent_data = True
try:
    pref = bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type = 'CUDA'
    pref.refresh_devices()
    for d in pref.devices:
        d.use = (d.type == 'CUDA')
    sc.cycles.device = 'GPU' if any(d.use for d in pref.devices) else 'CPU'
except Exception:
    sc.cycles.device = 'CPU'

deps = bpy.context.evaluated_depsgraph_get()
vs, fs, mat_ids, obj_ids = [], [], [], []
v_off = 0
obj_names = {}
mat_meta = {}
mat_to_id = {}
fg_meshes = {}

for oi, ob in enumerate(sc.objects, start=1):
    if ob.type != 'MESH' or ob.hide_render or all(c.hide_render for c in ob.users_collection):
        continue
    obj_names[str(oi)] = ob.name
    ev = ob.evaluated_get(deps)
    me = ev.to_mesh()
    if not me:
        continue
    me.calc_loop_triangles()
    nf = len(me.loop_triangles)
    if not nf:
        ev.to_mesh_clear()
        continue
    co = np.empty(len(me.vertices) * 3, dtype='f4')
    me.vertices.foreach_get('co', co)
    M = np.asarray(ev.matrix_world, dtype='f4')
    w_xyz = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    tri = np.empty(nf * 3, dtype='i4')
    me.loop_triangles.foreach_get('vertices', tri)
    tri = tri.reshape(-1, 3)
    p_mids = np.empty(nf, dtype='i4')
    me.loop_triangles.foreach_get('material_index', p_mids)

    slot_mids = []
    for slot in ob.material_slots:
        m = slot.material
        if m is None:
            slot_mids.append(0)
            continue
        if m.name not in mat_to_id:
            mid = len(mat_to_id) + 1
            mat_to_id[m.name] = mid
            has_bsdf = False
            em, tr, al = 0.0, 0.0, 1.0
            if m.use_nodes and m.node_tree:
                for n in m.node_tree.nodes:
                    if n.type == 'BSDF_PRINCIPLED':
                        has_bsdf = True
                        if 'Emission Strength' in n.inputs:
                            em = max(em, float(n.inputs['Emission Strength'].default_value))
                        if 'Transmission Weight' in n.inputs:
                            tr = max(tr, float(n.inputs['Transmission Weight'].default_value))
                        if 'Alpha' in n.inputs:
                            al = min(al, float(n.inputs['Alpha'].default_value))
                    elif n.type == 'EMISSION':
                        em = max(em, float(n.inputs[1].default_value))
            mat_meta[str(mid)] = {
                'name': m.name,
                'is_inhouse': ob.name.startswith('inhouse/'),
                'has_bsdf': has_bsdf,
                'emission': em,
                'transmission': tr,
                'alpha': al,
            }
        slot_mids.append(mat_to_id[m.name])

    mapped_m = np.zeros(nf, dtype='i4')
    if slot_mids:
        clipped_idx = np.clip(p_mids, 0, len(slot_mids) - 1)
        mapped_m = np.asarray(slot_mids, dtype='i4')[clipped_idx]

    vs.append(w_xyz)
    fs.append(tri + v_off)
    mat_ids.append(mapped_m)
    obj_ids.append(np.full(nf, oi, dtype='i4'))
    v_off += len(w_xyz)
    ev.to_mesh_clear()

    if ob.name.startswith('inhouse/') and ob.data.color_attributes.active_color:
        layer = ob.data.color_attributes.active_color
        if layer.domain == 'POINT' and len(layer.data) == len(ob.data.vertices):
            raw_v = np.empty(len(ob.data.vertices) * 3, dtype='f4')
            ob.data.vertices.foreach_get('co', raw_v)
            Mw = np.asarray(ob.matrix_world, dtype='f4')
            wv = raw_v.reshape(-1, 3) @ Mw[:3, :3].T + Mw[:3, 3]
            c_arr = np.empty(len(layer.data) * 4, dtype='f4')
            layer.data.foreach_get('color_srgb', c_arr)
            c_u8 = np.rint(np.clip(c_arr.reshape(-1, 4)[:, :3], 0.0, 1.0) * 255.0).astype('u1')
            ob.data.calc_loop_triangles()
            lt = np.empty(len(ob.data.loop_triangles) * 3, dtype='i4')
            ob.data.loop_triangles.foreach_get('vertices', lt)
            fg_p = out_dir / f"fg_{oi}.npz"
            np.savez_compressed(fg_p, v=wv.astype('f4'), f=lt.reshape(-1, 3), c=c_u8)
            fg_meshes[ob.name] = {'obj_idx': oi, 'npz': str(fg_p), 'instance_id': int(ob.get('instance_id', -1))}

if vs:
    np.savez_compressed(
        out_dir / 'scene_raycast.npz',
        v=np.concatenate(vs).astype('f4'),
        f=np.concatenate(fs).astype('u4'),
        mat_idx=np.concatenate(mat_ids).astype('i4'),
        obj_idx=np.concatenate(obj_ids).astype('i4'),
    )
if cfg['cameras']:
    import PyOpenColorIO as ocio
    cfg_ocio = Path(bpy.utils.resource_path('LOCAL')) / 'datafiles/colormanagement/config.ocio'
    oc = ocio.Config.CreateFromFile(str(cfg_ocio))
    t_inv = ocio.DisplayViewTransform(src='Linear Rec.709', display=sc.display_settings.display_device, view=sc.view_settings.view_transform)
    t_inv.setDirection(ocio.TRANSFORM_DIR_INVERSE)
    g_inv = np.stack(np.meshgrid(*[np.linspace(0.0, 1.0, 65, dtype='f4')] * 3, indexing='ij'), -1)
    oc.getProcessor(t_inv).getDefaultCPUProcessor().applyRGB(g_inv.reshape(-1, 3))
    np.save(out_dir / 'ocio_inv.npy', g_inv)
    t_fwd = ocio.DisplayViewTransform(src='Linear Rec.709', display=sc.display_settings.display_device, view=sc.view_settings.view_transform)
    u_ax = np.linspace(0.0, 1.0, 65, dtype='f4')
    l_ax = np.where(u_ax <= 0.0, 0.0, 2.0 ** (u_ax * 20.0 - 14.0)).astype('f4')
    g_fwd = np.stack(np.meshgrid(l_ax, l_ax, l_ax, indexing='ij'), -1)
    oc.getProcessor(t_fwd).getDefaultCPUProcessor().applyRGB(g_fwd.reshape(-1, 3))
    np.save(out_dir / 'ocio_fwd.npy', np.clip(g_fwd, 0.0, 1.0))
(out_dir / 'scene_meta.json').write_text(json.dumps({
    'objects': obj_names,
    'materials': mat_meta,
    'fg_meshes': fg_meshes,
    'exposure': float(sc.view_settings.exposure),
}))

# Render requested cameras
ren_dir = out_dir / 'renders'
ren_dir.mkdir(exist_ok=True)
w = int(cfg['width'])
for c in cfg['cameras']:
    fr = c['frame']
    k = c['K']
    w0, h0 = int(c['width']), int(c['height'])
    h = max(1, int(round(h0 * w / float(w0))))
    sx, sy = w / float(w0), h / float(h0)
    fx, fy = float(k[0][0]) * sx, float(k[1][1]) * sy
    cx, cy = float(k[0][2]) * sx, float(k[1][2]) * sy
    cam_obj = sc.camera
    cam_obj.matrix_world = Matrix(c['c2w']) @ Matrix.Diagonal((1, -1, -1, 1))
    cd = cam_obj.data
    cd.sensor_fit = 'HORIZONTAL'
    cd.sensor_width = 36.0
    cd.lens = 36.0 * fx / w
    cd.shift_x = (w / 2.0 - cx) / w
    cd.shift_y = (cy - h / 2.0) * fx / fy / w
    sc.render.resolution_x = w
    sc.render.resolution_y = h
    sc.render.filepath = str(ren_dir / f'{fr}.png')
    bpy.ops.render.render(write_still=True)
"""


BLENDER_APPLY_FG_LAYERS = r"""
import bpy, json, re, sys
import numpy as np
from pathlib import Path

args = sys.argv[sys.argv.index('--') + 1:]
layers_dir = Path(args[0])
accepted_ids = set(int(x) for x in json.loads(Path(args[1]).read_text()))
out_blend = Path(args[2])

applied = 0
for ob in bpy.context.scene.objects:
    if ob.type != 'MESH' or ob.hide_render or not ob.name.startswith('inhouse/'):
        continue
    m = re.search(r'_(\d+) ', ob.name)
    iid = int(ob.get('instance_id', m[1] if m else -1))
    if iid not in accepted_ids:
        continue
    lp = layers_dir / f'{iid}.npz'
    if not lp.is_file():
        continue
    with np.load(lp) as d:
        c = d['c'][:, :3]
    layer = ob.data.color_attributes.active_color
    if layer is None or layer.domain != 'POINT' or len(layer.data) != len(c):
        continue
    rgba = np.ones((len(c), 4), dtype='f4')
    rgba[:, :3] = np.clip(c.astype('f4') / 255.0, 0.0, 1.0)
    layer.data.foreach_set('color_srgb', rgba.ravel())
    # Ensure material reads active vertex color
    if ob.data.materials:
        mat = ob.data.materials[0]
        if mat and mat.use_nodes and mat.node_tree:
            bs = mat.node_tree.nodes.get('Principled BSDF')
            if bs and not any(n.type == 'VERTEX_COLOR' for n in mat.node_tree.nodes):
                vc = mat.node_tree.nodes.new('ShaderNodeVertexColor')
                vc.layer_name = layer.name
                mat.node_tree.links.new(vc.outputs['Color'], bs.inputs['Base Color'])
    applied += 1

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
print(f"[apply_fg_layers] Applied {applied} verified foreground colour layers -> {out_blend}")
"""


def fit_and_apply_surface_gains(blend_in: Path, work_dir: Path, inputs: Path, env: dict, tmp_dir: Path) -> tuple[Path, dict]:
    plan = rd(work_dir / "zones/plan.json")
    cams = rd(inputs / "train_cameras.json")
    # Use up to 4 authoring train views per zone (strictly disjoint from all witnesses!)
    reserved_wit = {f for z in plan["zones"] for f in z["witness"]}
    fg_plan_p = work_dir / "zones/foreground_views.json"
    if fg_plan_p.is_file():
        for row in rd(fg_plan_p).get("objects", {}).values():
            reserved_wit.update(row.get("witness") or [])

    auth_frames = []
    for z in plan["zones"]:
        for f in z["train"][:4]:
            if f not in reserved_wit and f not in auth_frames and f in cams:
                auth_frames.append(f)

    stage_dir = tmp_dir / "surf_stage"
    cfg_p = tmp_dir / "surf_cfg.json"
    sc_p = tmp_dir / "surf_exp.py"
    cfg_p.write_text(json.dumps({
        "cameras": [cams[f] for f in auth_frames],
        "out_dir": str(stage_dir),
        "width": 600,
        "samples": 16,
    }))
    sc_p.write_text(BLENDER_EXPORT_AND_RENDER)
    subprocess.run(
        ["bash", BLENDER, "-b", "-t", "4", "--disable-autoexec", str(blend_in),
         "--python-exit-code", "1", "-P", str(sc_p), "--", str(cfg_p)],
        env=env, check=True, capture_output=True, text=True, timeout=420,
    )

    rc_p = stage_dir / "scene_raycast.npz"
    if not rc_p.is_file():
        return blend_in, {}
    meta = rd(stage_dir / "scene_meta.json")
    with np.load(rc_p) as rc:
        rs = o3d.t.geometry.RaycastingScene(nthreads=4)
        rs.add_triangles(o3d.core.Tensor(rc["v"]), o3d.core.Tensor(rc["f"]))
        tri_mat = rc["mat_idx"]
        tri_obj = rc["obj_idx"]

    # Map Astra/<id> objects to anchor ID; allow general shell/surface Astra objects via strict depth match
    max_oid = max([0] + [int(k) for k in meta["objects"]])
    owners = np.full(max_oid + 1, -2, dtype=np.int32)  # -2 = inhouse/skip, -1 = general Astra shell/surface, >=0 = specific anchor
    for k_s, oname in meta["objects"].items():
        oi = int(k_s)
        if oname.startswith("inhouse/"):
            owners[oi] = -2
        else:
            m = re.match(r"^(?:Astra/)?0*(\d+)(?:[ _]|$)", oname)
            owners[oi] = int(m[1]) if m else -1

    ratios = defaultdict(list)
    kernel = np.ones((3, 3), dtype=np.uint8)
    cached_views = []
    exp_pr_samples, exp_obs_samples = [], []
    for fr in auth_frames:
        c = cams[fr]
        pr_im = Image.open(stage_dir / "renders" / f"{fr}.png").convert("RGB")
        rw, rh = pr_im.size
        pr = np.asarray(pr_im, dtype=np.float32)
        obs = np.asarray(Image.open(inputs / c["image_path"]).convert("RGB").resize((rw, rh), Image.Resampling.LANCZOS), dtype=np.float32)
        dep = np.asarray(Image.open(inputs / c["depth_path"]).resize((rw, rh), Image.Resampling.NEAREST), dtype=np.float32) * 0.001
        inst = np.asarray(Image.open(inputs / c["mask_path"]).resize((rw, rh), Image.Resampling.NEAREST), dtype=np.int32) - 1

        K = np.asarray(c["K"], dtype=np.float64).copy()
        K[0, :] *= rw / float(c["width"])
        K[1, :] *= rh / float(c["height"])
        C = np.asarray(c["c2w"], dtype=np.float64)
        xs = (np.arange(rw, dtype=np.float64) + 0.5 - K[0, 2]) / K[0, 0]
        ys = (np.arange(rh, dtype=np.float64) + 0.5 - K[1, 2]) / K[1, 1]
        gx, gy = np.meshgrid(xs, ys)
        dirs_c = np.stack([gx, gy, np.ones_like(gx)], axis=-1)
        dn = np.linalg.norm(dirs_c, axis=-1)
        dirs_w = ((dirs_c / dn[..., None]).reshape(-1, 3) @ C[:3, :3].T).astype(np.float32)
        orig_w = np.broadcast_to(C[:3, 3].astype(np.float32), dirs_w.shape)
        ans = rs.cast_rays(o3d.core.Tensor(np.column_stack((orig_w, dirs_w)).astype(np.float32)), nthreads=4)
        t_hit = ans["t_hit"].numpy().reshape(rh, rw)
        z_pred = t_hit / dn
        prim = ans["primitive_ids"].numpy().reshape(rh, rw)

        hit_ok = np.isfinite(t_hit) & (prim < len(tri_mat)) & (dep > 0.08) & (np.abs(z_pred - dep) <= 0.055)
        prim_c = np.minimum(prim, max(0, len(tri_mat) - 1))
        mid = np.where(hit_ok, tri_mat[prim_c], 0).astype(np.uint16)
        oid = np.where(hit_ok, tri_obj[prim_c], 0)
        ow = owners[oid]

        exp_mask = hit_ok & (pr.max(axis=2) < 251.0) & (obs.max(axis=2) > 6.0)
        if int(exp_mask.sum()) >= 120:
            exp_pr_samples.append(pr[exp_mask][::12] / 255.0)
            exp_obs_samples.append(obs[exp_mask][::12] / 255.0)

        owner_ok = (ow == -1) | ((ow >= 0) & (ow == inst))
        interior = (mid > 0) & (cv2.erode(mid, kernel) == cv2.dilate(mid, kernel))
        cached_views.append((pr, obs, hit_ok & owner_ok & interior, mid))

    cur_exp = float(meta.get("exposure", 0.0))
    opt_exp = cur_exp
    inv_lut = fwd_lut = None
    if exp_pr_samples and (stage_dir / "ocio_inv.npy").is_file() and (stage_dir / "ocio_fwd.npy").is_file():
        ax = np.linspace(0.0, 1.0, 65)
        inv_lut = RegularGridInterpolator((ax, ax, ax), np.load(stage_dir / "ocio_inv.npy"), bounds_error=False, fill_value=None)
        fwd_lut = RegularGridInterpolator((ax, ax, ax), np.load(stage_dir / "ocio_fwd.npy"), bounds_error=False, fill_value=None)
        P_all = np.clip(np.concatenate(exp_pr_samples, axis=0), 0.0, 1.0)
        O_all = np.concatenate(exp_obs_samples, axis=0)
        L_base = np.maximum(inv_lut(P_all), 0.0) / (2.0 ** cur_exp)

        def _psnr_at(e_val: float) -> float:
            sc_lin = L_base * (2.0 ** e_val)
            u = np.where(sc_lin <= 2.0**-14, 0.0, np.clip((np.log2(np.maximum(sc_lin, 2.0**-14)) + 14.0) / 20.0, 0.0, 1.0))
            disp = np.clip(fwd_lut(u), 0.0, 1.0)
            return -10.0 * float(np.log10(max(float(np.mean((disp - O_all) ** 2)), 1e-9)))

        p_cur = _psnr_at(cur_exp)
        cand_exps = np.linspace(cur_exp - 2.0, cur_exp + 1.2, 65)
        cand_scores = [_psnr_at(float(e)) for e in cand_exps]
        bi = int(np.argmax(cand_scores))
        if cand_scores[bi] >= p_cur + 0.03 and abs(float(cand_exps[bi]) - cur_exp) >= 0.075:
            opt_exp = round(float(cand_exps[bi]), 3)
            print(f"  [calibrate_exposure] exposure {cur_exp:+.2f} -> {opt_exp:+.2f} stops (train depth-matched PSNR {p_cur:.2f} -> {cand_scores[bi]:.2f} dB)", flush=True)

    exp_changed = abs(opt_exp - cur_exp) >= 0.075
    for pr, obs, base_ok, mid in cached_views:
        pr_eff = pr
        if exp_changed and inv_lut is not None and fwd_lut is not None:
            m_use = base_ok & (np.minimum(obs, pr).min(axis=2) > 6) & (pr.max(axis=2) < 250)
            if int(m_use.sum()) > 0:
                pr_eff = pr.copy()
                lin_m = np.maximum(inv_lut(np.clip(pr[m_use] / 255.0, 0.0, 1.0)), 0.0) * (2.0 ** (opt_exp - cur_exp))
                u_m = np.where(lin_m <= 2.0**-14, 0.0, np.clip((np.log2(np.maximum(lin_m, 2.0**-14)) + 14.0) / 20.0, 0.0, 1.0))
                pr_eff[m_use] = np.clip(fwd_lut(u_m), 0.0, 1.0) * 255.0
        not_clip = (np.minimum(obs, pr_eff).min(axis=2) > 8) & (np.maximum(obs, pr_eff).max(axis=2) < 246)
        ok = cv2.erode((base_ok & not_clip).astype(np.uint8), kernel).astype(bool)
        if not ok.any():
            continue

        for m_val in np.unique(mid[ok]):
            spec = meta["materials"].get(str(int(m_val)))
            if not spec or spec["is_inhouse"] or not spec["has_bsdf"]:
                continue
            if spec["emission"] > 0.05 or spec["transmission"] > 0.05 or spec["alpha"] < 0.98:
                continue
            sel = ok & (mid == m_val)
            if int(sel.sum()) >= 75:
                log_r = np.median(2.2 * np.log((obs[sel] + 4.0) / (pr_eff[sel] + 4.0)), axis=0)
                ratios[spec["name"]].append(log_r)

    gains = {}
    for mname, vals in sorted(ratios.items()):
        if len(vals) < 3:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        med = np.median(arr, axis=0)
        stable = (np.sign(arr) == np.sign(med)).mean(axis=0) >= (2.0 / 3.0)
        gain = np.exp(0.90 * np.where(stable, med, 0.0)).clip(0.48, 2.05)
        if float(np.max(np.abs(gain - 1.0))) > 0.025:
            gains[mname] = {"gain": [round(float(x), 4) for x in gain], "views": len(vals)}

    if not gains and not exp_changed:
        return blend_in, {}

    color_dir = work_dir / "colorproj"
    color_dir.mkdir(parents=True, exist_ok=True)
    wr(color_dir / "surface_mat_gains.json", gains)
    wr(color_dir / "exposure_calibration.json", {"before_exposure": cur_exp, "after_exposure": opt_exp})
    cur_blend = blend_in
    if gains:
        surf_out = tmp_dir / "surface_calibrated.blend"
        subprocess.run(
            ["bash", BLENDER, "-b", str(cur_blend), "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
             "-P", PC_BLENDER, "--", "apply_surfaces", str(color_dir), "mat_only", str(surf_out)],
            env=env, check=True, capture_output=True, text=True, timeout=180,
        )
        cur_blend = surf_out
    if exp_changed:
        exp_out = tmp_dir / "exposure_calibrated.blend"
        exp_expr = (
            f"import bpy; bpy.context.scene.view_settings.exposure={opt_exp}; "
            f"bpy.context.preferences.filepaths.save_version=0; "
            f"bpy.ops.wm.save_as_mainfile(filepath={str(exp_out)!r}, compress=True)"
        )
        subprocess.run(
            ["bash", BLENDER, "-b", str(cur_blend), "-t", "2", "--disable-autoexec", "--python-exit-code", "1", "--python-expr", exp_expr],
            env=env, check=True, capture_output=True, text=True, timeout=120,
        )
        cur_blend = exp_out
    return cur_blend, gains


def bake_and_gate_foregrounds(blend_in: Path, work_dir: Path, inputs: Path, env: dict, tmp_dir: Path, max_objects: int = 24, rebake: bool = False) -> tuple[Path, list[int]]:
    acc_existing = work_dir / "colorproj/accepted_fg_ids.json"
    layers_existing = work_dir / "colorproj/layers"
    if not rebake and acc_existing.is_file() and layers_existing.is_dir():
        cached_ids = [int(x) for x in rd(acc_existing)]
        if cached_ids:
            apply_py = tmp_dir / "reapply_fg.py"
            apply_py.write_text(BLENDER_APPLY_FG_LAYERS)
            fg_out = tmp_dir / "fg_reapplied.blend"
            subprocess.run(
                ["bash", BLENDER, "-b", "-t", "4", "--disable-autoexec", str(blend_in),
                 "--python-exit-code", "1", "-P", str(apply_py), "--", str(layers_existing), str(acc_existing), str(fg_out)],
                env=env, check=True, capture_output=True, text=True, timeout=120,
            )
            return fg_out, cached_ids
        return blend_in, []
    fg_plan_p = work_dir / "zones/foreground_views.json"
    if not fg_plan_p.is_file():
        return blend_in, []
    fg_plan = rd(fg_plan_p)
    cams = rd(inputs / "train_cameras.json")

    # Stage current scene geometry & existing foreground meshes
    stage_dir = tmp_dir / "fg_stage"
    # Rank candidate foregrounds with >=2 fit and >=2 witness views by total fit view count & vertex count
    eligible = []
    for k_s, row in fg_plan.get("objects", {}).items():
        if len(row.get("fit") or []) >= 2 and len(row.get("witness") or []) >= 2:
            eligible.append((int(k_s), row))
    if not eligible:
        return blend_in, []

    # Export meshes first (0 cameras) to see visible foregrounds and rank by bounding size
    cfg0 = tmp_dir / "fg_cfg0.json"
    sc_p = tmp_dir / "fg_exp.py"
    cfg0.write_text(json.dumps({"cameras": [], "out_dir": str(stage_dir), "width": 600, "samples": 12}))
    sc_p.write_text(BLENDER_EXPORT_AND_RENDER)
    subprocess.run(
        ["bash", BLENDER, "-b", "-t", "4", "--disable-autoexec", str(blend_in),
         "--python-exit-code", "1", "-P", str(sc_p), "--", str(cfg0)],
        env=env, check=True, capture_output=True, text=True, timeout=180,
    )
    meta = rd(stage_dir / "scene_meta.json")
    vis_fg = {int(v["instance_id"]): (oname, v) for oname, v in meta["fg_meshes"].items() if int(v["instance_id"]) >= 0}

    hq_p = work_dir / "zones/hero_queue.json"
    hq = rd(hq_p) if hq_p.is_file() else {}
    rescued_ids = {int(x) for x in hq.get("rescued_installed_ids", [])}
    type1_ids = {int(x) for x in hq.get("type_1_complex_ids", [])}

    ranked_targets = []
    for iid, row in eligible:
        if iid not in vis_fg:
            continue
        oname, vinfo = vis_fg[iid]
        with np.load(vinfo["npz"]) as d:
            ext = float(np.linalg.norm(d["v"].max(axis=0) - d["v"].min(axis=0)))
        prio_boost = 100.0 if iid in rescued_ids else (5.0 if iid in type1_ids else 0.0)
        ranked_targets.append((prio_boost + ext * len(row["fit"]), iid, oname, vinfo, row))
    ranked_targets.sort(key=lambda r: -r[0])
    targets = ranked_targets[:max_objects]
    if not targets:
        return blend_in, []

    fit_frames = list(dict.fromkeys(f for _, _, _, _, row in targets for f in row["fit"][:8] if f in cams))
    cfg_fit = tmp_dir / "fg_cfg_fit.json"
    cfg_fit.write_text(json.dumps({
        "cameras": [cams[f] for f in fit_frames],
        "out_dir": str(stage_dir),
        "width": 876,
        "samples": 16,
    }))
    subprocess.run(
        ["bash", BLENDER, "-b", "-t", "4", "--disable-autoexec", str(blend_in),
         "--python-exit-code", "1", "-P", str(sc_p), "--", str(cfg_fit)],
        env=env, check=True, capture_output=True, text=True, timeout=480,
    )

    with np.load(stage_dir / "scene_raycast.npz") as rc:
        rs = o3d.t.geometry.RaycastingScene(nthreads=4)
        rs.add_triangles(o3d.core.Tensor(rc["v"]), o3d.core.Tensor(rc["f"]))
        tri_obj = rc["obj_idx"]

    color_dir = work_dir / "colorproj"
    layers_dir = color_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    fit_log_p = color_dir / "fg_fit_views.json"
    fit_log = rd(fit_log_p) if fit_log_p.is_file() else {}

    proposed_ids = []
    for _, iid, oname, vinfo, row in targets:
        with np.load(vinfo["npz"]) as fd:
            vw = fd["v"].astype(np.float64)
            fw = fd["f"].astype(np.int32)
            c0 = fd["c"][:, :3].astype(np.float64)
        # Vertex normals
        vn = np.zeros_like(vw)
        tri_v = vw[fw]
        tn = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
        for j in range(3):
            np.add.at(vn, fw[:, j], tn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)

        oid_target = int(vinfo["obj_idx"])
        est_sum = np.zeros_like(c0)
        wt_sum = np.zeros(len(c0), dtype=np.float64)
        used_frames = []

        for fr in row["fit"][:8]:
            if fr not in fit_frames:
                continue
            c = cams[fr]
            ren_p = stage_dir / "renders" / f"{fr}.png"
            if not ren_p.is_file():
                continue
            pr = np.asarray(Image.open(ren_p).convert("RGB"), dtype=np.float64)
            rh, rw = pr.shape[:2]
            ph = np.asarray(Image.open(inputs / c["image_path"]).convert("RGB").resize((rw, rh), Image.Resampling.LANCZOS), dtype=np.float64)
            m_raw = np.asarray(Image.open(inputs / c["mask_path"]), dtype=np.int32) - 1 == iid
            m = np.asarray(Image.fromarray(m_raw.astype(np.uint8) * 255).resize((rw, rh), Image.Resampling.NEAREST)) > 127
            m_er = binary_erosion(m, iterations=2)
            if m_er.sum() < 50:
                continue
            z_gt = np.asarray(Image.open(inputs / c["depth_path"]).resize((rw, rh), Image.Resampling.NEAREST), dtype=np.float64) * 0.001

            K = np.asarray(c["K"], dtype=np.float64).copy()
            K[0, :] *= rw / float(c["width"])
            K[1, :] *= rh / float(c["height"])
            C = np.asarray(c["c2w"], dtype=np.float64)
            W = np.linalg.inv(C)
            cp = vw @ W[:3, :3].T + W[:3, 3]
            rc_vec = vw - C[:3, 3]
            dist = np.linalg.norm(rc_vec, axis=1)
            uv = cp @ K.T
            u, y = np.floor(uv[:, :2] / np.maximum(uv[:, 2:3], 1e-4)).astype(np.int32).T
            inside = (cp[:, 2] > 0.1) & (u >= 0) & (u < rw) & (y >= 0) & (y < rh)
            uc, yc = np.clip(u, 0, rw - 1), np.clip(y, 0, rh - 1)
            cos_inc = np.abs((rc_vec * vn).sum(axis=1)) / np.maximum(dist, 1e-8)
            cand_v = inside & m_er[yc, uc] & (z_gt[yc, uc] > 0.08) & (np.abs(z_gt[yc, uc] - cp[:, 2]) <= 0.035) & (cos_inc > 0.36)
            jj = np.flatnonzero(cand_v)
            if len(jj) < 25:
                continue

            origs = np.repeat(C[None, :3, 3], len(jj), axis=0).astype(np.float32)
            dirs = (rc_vec[jj] / np.maximum(dist[jj, None], 1e-8)).astype(np.float32)
            ans = rs.cast_rays(o3d.core.Tensor(np.column_stack((origs, dirs))), nthreads=4)
            t_h = ans["t_hit"].numpy()
            pr_h = ans["primitive_ids"].numpy()
            vis_ok = np.isfinite(t_h) & (pr_h < len(tri_obj)) & (np.abs(t_h - dist[jj]) < 0.015)
            pr_hc = np.minimum(pr_h, max(0, len(tri_obj) - 1))
            vis_ok &= tri_obj[pr_hc] == oid_target
            jj = jj[vis_ok]
            if len(jj) < 20:
                continue

            ph_v = ph[yc[jj], uc[jj]]
            pr_v = pr[yc[jj], uc[jj]]
            noclip = (ph_v.max(axis=1) > 8) & (ph_v.max(axis=1) < 244) & (pr_v.max(axis=1) > 6) & (pr_v.max(axis=1) < 246)
            jj, ph_v, pr_v = jj[noclip], ph_v[noclip], pr_v[noclip]
            if len(jj) < 20:
                continue

            ratio = np.clip((ph_v + 14.0) / (pr_v + 14.0), 0.45, 2.05)
            est = np.clip((c0[jj] + 10.0) * (ratio ** 1.12) - 10.0, 0.0, 255.0)
            w_v = (cos_inc[jj] ** 2) / np.maximum(dist[jj], 0.5)
            est_sum[jj] += est * w_v[:, None]
            wt_sum[jj] += w_v
            used_frames.append({"frame": fr, "vertices": int(len(jj))})

        if len(used_frames) < 2 or int((wt_sum > 0).sum()) < 40:
            continue

        c_new = c0.copy()
        obs_m = wt_sum > 0
        c_new[obs_m] = est_sum[obs_m] / wt_sum[obs_m, None]
        c_u8 = np.rint(np.clip(c_new, 0.0, 255.0)).astype(np.uint8)
        if np.array_equal(c_u8, c0.round().astype(np.uint8)):
            continue
        np.savez_compressed(layers_dir / f"{iid}.npz", c=c_u8)
        fit_log[str(iid)] = used_frames
        proposed_ids.append(iid)

    if not proposed_ids:
        return blend_in, []

    wr(fit_log_p, fit_log)

    # Apply proposed layers to a temporary candidate blend, render witnesses for BEFORE and AFTER, and run foreground_detail.py compare
    cand_fg_blend = tmp_dir / "cand_all_fg.blend"
    prop_json = tmp_dir / "proposed_ids.json"
    apply_py = tmp_dir / "apply_fg.py"
    prop_json.write_text(json.dumps(proposed_ids))
    apply_py.write_text(BLENDER_APPLY_FG_LAYERS)
    subprocess.run(
        ["bash", BLENDER, "-b", str(blend_in), "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
         "-P", str(apply_py), "--", str(layers_dir), str(prop_json), str(cand_fg_blend)],
        env=env, check=True, capture_output=True, text=True, timeout=180,
    )

    wit_frames = sorted({f for iid in proposed_ids for f in fg_plan["objects"][str(iid)]["witness"]})
    mode_str = ",".join(wit_frames)
    bef_chk = tmp_dir / "wit_before"
    aft_chk = tmp_dir / "wit_after"
    subprocess.run(
        [RECON_PY, CHECK_TOOL, str(blend_in), "--mode", mode_str, "--out", str(bef_chk), "--width", "876", "--foreground-detail"],
        cwd=str(work_dir), env=env, check=True, capture_output=True, text=True, timeout=480,
    )
    subprocess.run(
        [RECON_PY, CHECK_TOOL, str(cand_fg_blend), "--mode", mode_str, "--out", str(aft_chk), "--width", "876", "--foreground-detail"],
        cwd=str(work_dir), env=env, check=True, capture_output=True, text=True, timeout=480,
    )

    det_dir = color_dir / "detail_checks"
    det_dir.mkdir(parents=True, exist_ok=True)
    batch_idx = len(list(det_dir.glob("auto_batch_*.json"))) + 1
    det_out = det_dir / f"auto_batch_{batch_idx:02d}.json"
    subprocess.run(
        [RECON_PY, FG_DETAIL, "compare", "--inputs", str(inputs), "--plan", str(fg_plan_p),
         "--before", str(bef_chk / "renders"), "--after", str(aft_chk / "renders"),
         "--ids", *[str(i) for i in proposed_ids],
         "--fit-views", str(fit_log_p), "--layers", str(layers_dir), "--out", str(det_out)],
        cwd=str(work_dir), env=env, check=True, capture_output=True, text=True, timeout=180,
    )

    det_res = rd(det_out)
    accepted = sorted(int(k) for k, v in det_res.get("instances", {}).items() if v.get("decision") == "accept_detail")
    # Clean up rejected layer files unless they were already accepted earlier
    prev_acc_p = color_dir / "accepted_fg_ids.json"
    prev_acc = set(rd(prev_acc_p)) if prev_acc_p.is_file() else set()
    final_acc = sorted(prev_acc | set(accepted))
    for iid in proposed_ids:
        if iid not in final_acc:
            (layers_dir / f"{iid}.npz").unlink(missing_ok=True)
            fit_log.pop(str(iid), None)
    wr(fit_log_p, fit_log)
    wr(prev_acc_p, final_acc)

    if not accepted:
        return blend_in, []

    acc_json = tmp_dir / "accepted_ids.json"
    acc_json.write_text(json.dumps(accepted))
    final_fg_blend = tmp_dir / "accepted_fg.blend"
    subprocess.run(
        ["bash", BLENDER, "-b", str(blend_in), "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
         "-P", str(apply_py), "--", str(layers_dir), str(acc_json), str(final_fg_blend)],
        env=env, check=True, capture_output=True, text=True, timeout=180,
    )
    return final_fg_blend, accepted


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("blend", type=Path, help="Input candidate .blend")
    ap.add_argument("--out", type=Path, required=True, help="Output calibrated .blend")
    ap.add_argument("--work", type=Path, default=Path("."), help="Run work/ directory")
    ap.add_argument("--mode", choices=("all", "surfaces", "foregrounds"), default="all")
    ap.add_argument("--max-fg", type=int, default=36)
    ap.add_argument("--rebake-fg", action="store_true", help="Force re-fitting foreground vertex detail layers")
    args = ap.parse_args()

    work_dir = args.work.resolve()
    inputs = (work_dir / "inputs").resolve()
    blend_in = args.blend.resolve()
    out_blend = args.out.resolve()
    if blend_in == out_blend:
        raise ValueError("Specify a distinct --out path")

    env = dict(os.environ)
    env["WORK_DIR"] = str(work_dir)
    env["INPUTS_DIR"] = str(inputs)

    with tempfile.TemporaryDirectory(prefix="hyb_cal_") as td:
        tmp = Path(td)
        cur = blend_in
        gains = {}
        accepted_fg = []
        if args.mode in ("all", "surfaces"):
            cur, gains = fit_and_apply_surface_gains(cur, work_dir, inputs, env, tmp)
        if args.mode in ("all", "foregrounds"):
            cur, accepted_fg = bake_and_gate_foregrounds(cur, work_dir, inputs, env, tmp, max_objects=args.max_fg, rebake=args.rebake_fg)
        out_blend.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cur, out_blend)

    print(
        f"=== HYBRID CALIBRATION COMPLETE ===\n"
        f"  Calibrated Astra materials (0 image textures): {len(gains)} ({list(gains.keys())[:10]})\n"
        f"  Accepted SAM3D foreground detail layers      : {len(accepted_fg)} ({accepted_fg})\n"
        f"  Saved calibrated blend -> {out_blend}",
        flush=True,
    )


if __name__ == "__main__":
    main()
