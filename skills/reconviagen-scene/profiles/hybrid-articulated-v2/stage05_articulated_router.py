#!/usr/bin/env python3
"""Stage 0.5: Articulated Object Classifier & Joint-Spec Router (~$0.015 API).

Adds a dedicated articulated-object routing step between Stage 0 (`base_foregrounds.blend`)
and Stage 1 (`run_hybrid_clean.py`):
  1. Harvests candidate articulated objects from BOTH:
       (a) Installed `InHouse` foregrounds (`foreground_catalog.json`) matching articulated/appliance/vague labels
       (b) Room-level architectural/furniture 2D masks (`masks/` + `depth/` + `labels.json`) such as
           cabinets, drawers, wardrobes, nightstands, doors, windows, fridges, microwaves, washers
  2. Renders a single crisp numbered visual crop board (`articulated_candidates_board.jpg`).
  3. Runs ONE metered GPT-6.2-Astra call (~$0.015) to classify each candidate into:
       - `gpt_articulated`: rigid/planar articulated objects (doors, drawers, cabinets, nightstands,
         microwaves, fridges, ovens, washers, laptops, flip-lid bins) -> routed to GPT with explicit joint specs!
       - `keep_inhouse`: curved/organic swivel chairs, complex robots/instruments, or rigid props -> kept in Track A!
  4. Removes ONLY the `gpt_articulated` in-house meshes from `base_foregrounds.blend`, writes clean
     `inputs_art/<scene>/base_foregrounds.blend`, updated `foreground_catalog.json`, and
     `articulated_manifest.json` for Stage 1 GPT articulated authoring.
"""
import argparse
import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from decimal import Decimal as D
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SKILL_ROOT = HERE.parents[1]
sys.path.insert(0, str(SKILL_ROOT / "scripts"))
import _paths  # noqa: E402

REPO = _paths.get_repo()
BLENDER = str(_paths.get_blender())
LD_EXTRA = os.environ.get("BLENDER_LD_EXTRA", "")
_ASTRA = _paths.get_astra_config()
AUTH_CMD = _ASTRA.get("auth_command")
ENDPOINT = _ASTRA["endpoint"]
MODEL = _ASTRA["model"]


def _blender_cmd(extra_args: list[str]) -> list[str]:
    return (["bash", BLENDER] if BLENDER.endswith(".sh") else [BLENDER]) + extra_args


def _get_api_token() -> str:
    if AUTH_CMD:
        return subprocess.check_output(AUTH_CMD, cwd=str(REPO), text=True).strip()
    tok = os.environ.get("ROOM_REVIEW_TOKEN") or os.environ.get("OPENAI_API_KEY") or ""
    if not tok:
        raise RuntimeError("Set ASTRA_AUTH_CMD, ROOM_REVIEW_TOKEN, or OPENAI_API_KEY for Stage 0.5 VLM routing.")
    return tok.strip()
RATE_IN_UNCACHED = D("0.000010")
RATE_IN_CACHED = D("0.000001")
RATE_OUT = D("0.000040")

# Strictly rigid-box / planar functional articulated objects ONLY!
# Chairs, stools, sofas, beds, binders, frames, and curved appliances are NEVER articulated/hinged candidates.
HIGH_ART_RE = re.compile(
    r"\b("
    r"cabinet|ecabinet|drawer|drawers|wardrobe|closet|dresser|nightstand|cupboard|"
    r"locker|file\s+cabinet|chest|microwave|oven|fridge|refrigerator|"
    r"washing\s+machine|dishwasher|door|window|laptop|toilet|"
    r"trash\s*(can|bin)?|dustbin|garbage\s*(can|bin)?|bin"
    r")\b",
    re.IGNORECASE,
)
MINOR_ART_RE = re.compile(
    r"\b(laptop|toilet|trash\s*(can|bin)?|dustbin|garbage\s*(can|bin)?|bin)\b",
    re.IGNORECASE,
)
HARD_NON_ART_RE = re.compile(
    r"\b("
    r"chair|stool|sofa|couch|armchair|recliner|bench|bed|bedframe|table|desk|"
    r"binder|folder|toilet\s+paper|toilet\s+brush|door\s*frame|doorframe|"
    r"window\s*frame|windowsill|window\s+sill|curtain|blinds|"
    r"coffee|espresso|printer|rice\s+cooker|kettle|handle|knob"
    r")\b",
    re.IGNORECASE,
)


def is_articulated_candidate_label(label: str, major_only: bool = False) -> bool:
    lb = str(label or "").strip()
    if not lb or HARD_NON_ART_RE.search(lb):
        return False
    if major_only and MINOR_ART_RE.search(lb):
        return False
    return bool(HIGH_ART_RE.search(lb))


def min_area_rect_xy(pts_xy: np.ndarray) -> tuple[float, float, float, float, float]:
    """Exact rotating-calipers 2D minimum-area OBB on XY points -> (cx, cy, w, d, yaw_deg)."""
    from scipy.spatial import ConvexHull
    if len(pts_xy) < 4:
        lo, hi = pts_xy.min(axis=0), pts_xy.max(axis=0)
        c = 0.5 * (lo + hi); s = hi - lo
        return float(c[0]), float(c[1]), float(s[0]), float(s[1]), 0.0
    try:
        hp = pts_xy[ConvexHull(pts_xy).vertices]
    except Exception:
        lo, hi = pts_xy.min(axis=0), pts_xy.max(axis=0)
        c = 0.5 * (lo + hi); s = hi - lo
        return float(c[0]), float(c[1]), float(s[0]), float(s[1]), 0.0
    best_area, best = 1e18, None
    n = len(hp)
    for i in range(n):
        e = hp[(i + 1) % n] - hp[i]
        ang = math.atan2(e[1], e[0])
        ca, sa = math.cos(-ang), math.sin(-ang)
        rot = hp @ np.array([[ca, -sa], [sa, ca]]).T
        lo, hi = rot.min(axis=0), rot.max(axis=0)
        ext = hi - lo
        area = float(ext[0] * ext[1])
        if area < best_area:
            best_area = area
            ctr_rot = 0.5 * (lo + hi)
            ca2, sa2 = math.cos(ang), math.sin(ang)
            ctr = ctr_rot @ np.array([[ca2, -sa2], [sa2, ca2]]).T
            best = (float(ctr[0]), float(ctr[1]), float(ext[0]), float(ext[1]), float(math.degrees(ang) % 180.0))
    return best


def compute_physical_obb(
    pts: np.ndarray,
    cam_positions: np.ndarray,
    label: str,
    z_floor: float,
    room_xy_lo: np.ndarray,
    room_xy_hi: np.ndarray,
) -> dict:
    """Compute outlier-trimmed 2D OBB + camera-facing front_normal + floor grounding + wall-depth completion."""
    lo2, hi2 = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
    inlier = np.all((pts >= lo2) & (pts <= hi2), axis=1)
    pts_in = pts[inlier] if inlier.sum() >= 20 else pts
    cpos_in = cam_positions[inlier] if (len(cam_positions) == len(pts) and inlier.sum() >= 20) else cam_positions

    lb = label.lower()
    # Architectural wall-backed fixtures align to the room's Manhattan wall axes (0/90 deg);
    # using unconstrained rotating calipers on an L-shaped corner cloud causes diagonal skew!
    is_manhattan_fixture = any(
        k in lb for k in (
            "cabinet", "ecabinet", "wardrobe", "closet", "dresser", "door", "window",
            "refrigerator", "fridge", "oven", "dishwasher", "washing",
        )
    )
    if is_manhattan_fixture:
        xy_lo, xy_hi = pts_in[:, :2].min(axis=0), pts_in[:, :2].max(axis=0)
        cx, cy = float(0.5 * (xy_lo[0] + xy_hi[0])), float(0.5 * (xy_lo[1] + xy_hi[1]))
        w, d = float(xy_hi[0] - xy_lo[0]), float(xy_hi[1] - xy_lo[1])
        yaw = 0.0
    else:
        cx, cy, w, d, yaw = min_area_rect_xy(pts_in[:, :2])
    if d > w:
        w, d = d, w
        yaw = (yaw + 90.0) % 180.0

    # Front normal pointing toward average observing camera (snapped to the OBB face normal)
    v2c = cpos_in[:, :2].mean(axis=0) - np.array([cx, cy]) if len(cpos_in) else np.array([0.0, 1.0])
    v2c /= max(1e-6, float(np.linalg.norm(v2c)))
    rad = math.radians(yaw)
    u_w = np.array([math.cos(rad), math.sin(rad)])      # width axis
    u_d = np.array([-math.sin(rad), math.cos(rad)])     # depth axis
    if abs(float(np.dot(v2c, u_d))) >= abs(float(np.dot(v2c, u_w))):
        fn = u_d if float(np.dot(v2c, u_d)) >= 0 else -u_d
        front_w, depth_d = w, d
    else:
        fn = u_w if float(np.dot(v2c, u_w)) >= 0 else -u_w
        front_w, depth_d = d, w
        yaw = (yaw + 90.0) % 180.0

    z0, z1 = float(pts_in[:, 2].min()), float(pts_in[:, 2].max())
    is_floor_standing = (
        ("window" not in lb)
        and ("microwave" not in lb)
        and ("laptop" not in lb)
        and ((z0 - z_floor) < 0.72)
    )
    z0_fix = float(z_floor) if is_floor_standing else z0

    # Wall-depth completion for shallow front-face-only cabinets/wardrobes/appliances
    d_fix = depth_d
    cx_fix, cy_fix = cx, cy
    wall_completed = False
    if any(k in lb for k in ("cabinet", "ecabinet", "wardrobe", "closet", "dresser", "nightstand", "refrigerator", "fridge", "oven", "dishwasher", "washing")) and depth_d < 0.30:
        t_wall = 0.52
        for axis, bmin, bmax in [(0, float(room_xy_lo[0]), float(room_xy_hi[0])), (1, float(room_xy_lo[1]), float(room_xy_hi[1]))]:
            dn = -float(fn[axis])
            if abs(dn) > 0.35:
                target = bmax if dn > 0 else bmin
                t = (target - (cx if axis == 0 else cy)) / dn
                if 0.18 < t < 0.85:
                    t_wall = min(t_wall, t)
        d_fix = max(depth_d, min(0.62, t_wall + depth_d * 0.5))
        shift = 0.5 * (d_fix - depth_d)
        cx_fix = cx - float(fn[0]) * shift
        cy_fix = cy - float(fn[1]) * shift
        wall_completed = (d_fix - depth_d) > 0.04

    # Reconstruct world AABB of the completed OBB
    rad2 = math.radians(yaw)
    uw2 = np.array([math.cos(rad2), math.sin(rad2)]) * (0.5 * front_w)
    ud2 = np.array([float(fn[0]), float(fn[1])]) * (0.5 * d_fix)
    corners = np.array([
        [cx_fix, cy_fix] + sx * uw2 + sy * ud2
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
    ])
    lo_fix = [round(float(corners[:, 0].min()), 3), round(float(corners[:, 1].min()), 3), round(z0_fix, 3)]
    hi_fix = [round(float(corners[:, 0].max()), 3), round(float(corners[:, 1].max()), 3), round(z1, 3)]
    return {
        "bounds": [lo_fix, hi_fix],
        "obb_center": [round(cx_fix, 3), round(cy_fix, 3), round(0.5 * (z0_fix + z1), 3)],
        "obb_size_cm": [round(front_w * 100, 1), round(d_fix * 100, 1), round((z1 - z0_fix) * 100, 1)],
        "yaw_deg": round(yaw, 1),
        "front_normal": [round(float(fn[0]), 3), round(float(fn[1]), 3), 0.0],
        "sits_on_floor": bool(is_floor_standing),
        "wall_depth_completed": bool(wall_completed),
        "size_cm": [round(front_w * 100, 1), round(d_fix * 100, 1), round((z1 - z0_fix) * 100, 1)],
    }


def _decimate_one_mesh(task: tuple[str, int]) -> tuple[str, bool, int, int, float]:
    """0.6 mm Open3D quadric decimation preserving POINT vertex colors via cKDTree."""
    npz_p, max_tris = task
    from scipy.spatial import cKDTree
    import open3d as o3d
    d = np.load(npz_p)
    v, f, col = d["v"].astype(np.float64), d["f"].astype(np.int32), d["col"].astype(np.float32)
    if len(f) <= max_tris:
        return npz_p, False, len(f), len(f), 0.0
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    m2 = m.simplify_quadric_decimation(target_number_of_triangles=int(max_tris))
    v2 = np.ascontiguousarray(np.asarray(m2.vertices), dtype=np.float32)
    f2 = np.ascontiguousarray(np.asarray(m2.triangles), dtype=np.int32)
    if len(v2) < 20 or len(f2) < 10:
        return npz_p, False, len(f), len(f), 0.0
    dists, idx = cKDTree(v).query(v2, k=1)
    col2 = np.ascontiguousarray(col[idx], dtype=np.float32)
    np.savez(npz_p, v=v2, f=f2, col=col2)
    return npz_p, True, len(f), len(f2), float(dists.mean() * 1000.0)


def decimate_base_foregrounds_blend(blend_path: Path):
    """Apply parallel 0.6 mm Open3D quadric decimation (42k/26k/14k) to inhouse/ meshes inside base_foregrounds.blend."""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{LD_EXTRA}:{env.get('LD_LIBRARY_PATH', '')}"
    orig_mb = blend_path.stat().st_size / (1024 * 1024)
    with tempfile.TemporaryDirectory(prefix="qem06_") as td:
        td_p = Path(td)
        meta_p = td_p / "meta.json"
        export_py = td_p / "export.py"
        import_py = td_p / "import.py"
        export_py.write_text(r'''
import bpy, json, sys
import numpy as np
from pathlib import Path
cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
bpy.ops.wm.open_mainfile(filepath=cfg["blend"])
items = []
for i, o in enumerate(bpy.data.objects):
    if o.type != "MESH" or not o.name.startswith("inhouse/"): continue
    me = o.data
    nv = len(me.vertices)
    if nv < 50: continue
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    v = np.empty(nv * 3, dtype=np.float32); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
    max_ext = float(np.max(v.max(axis=0) - v.min(axis=0)))
    max_tris = 42000 if max_ext >= 1.2 else (26000 if max_ext >= 0.45 else 14000)
    if nt <= max_tris: continue
    f = np.empty(nt * 3, dtype=np.int32); me.loop_triangles.foreach_get("vertices", f); f = f.reshape(-1, 3)
    ca = me.color_attributes[0] if len(me.color_attributes) > 0 else None
    col = np.ones((nv, 4), dtype=np.float32)
    ca_name = ca.name if ca else "Col"
    if ca and ca.domain == "POINT" and len(ca.data) == nv:
        tmp = np.empty(nv * 4, dtype=np.float32); ca.data.foreach_get("color", tmp); col = tmp.reshape(-1, 4)
    p = Path(cfg["td"]) / f"{i:04d}.npz"
    np.savez(p, v=v, f=f, col=col)
    items.append({"name": o.name, "npz": str(p), "max_tris": max_tris, "ca_name": ca_name})
Path(cfg["meta"]).write_text(json.dumps(items))
''')
        import_py.write_text(r'''
import bpy, json, sys
import numpy as np
from pathlib import Path
cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
bpy.ops.wm.open_mainfile(filepath=cfg["blend"])
by_name = {o.name: o for o in bpy.data.objects if o.type == "MESH"}
for it in cfg["items"]:
    o = by_name.get(it["name"])
    if not o or not it.get("ok"): continue
    d = np.load(it["npz"])
    old_me = o.data
    new_me = bpy.data.meshes.new(old_me.name + "_qem")
    new_me.from_pydata(d["v"].tolist(), [], d["f"].tolist())
    new_me.update()
    nca = new_me.color_attributes.new(name=it["ca_name"], type="FLOAT_COLOR", domain="POINT")
    nca.data.foreach_set("color", d["col"].ravel())
    for mat in old_me.materials:
        new_me.materials.append(mat)
    for p in new_me.polygons:
        p.use_smooth = True
    o.data = new_me
    bpy.data.meshes.remove(old_me)

# Apply category-aware physical semantic PBR defaults (metallic/roughness/coat) to inhouse/ meshes
def _infer_pbr(name_low):
    if any(k in name_low for k in ("robot", "arm", "metal", "steel", "chrome", "kettle", "lamp", "tripod", "microscope", "machine", "equipment", "pipe", "faucet", "tap")):
        return 0.42, 0.32, 0.15
    if any(k in name_low for k in ("monitor", "tv", "laptop", "computer", "pc", "printer", "coffee", "espresso", "speaker", "camera", "console", "keyboard", "mouse")):
        return 0.12, 0.28, 0.25
    if any(k in name_low for k in ("sofa", "couch", "chair", "armchair", "pillow", "cushion", "bed", "backpack", "bag", "plush", "toy", "towel", "clothes", "jacket")):
        return 0.0, 0.82, 0.0
    if any(k in name_low for k in ("bottle", "cup", "mug", "bowl", "plate", "pot", "vase", "jar", "jug", "bucket", "bin", "trash")):
        return 0.0, 0.34, 0.18
    if any(k in name_low for k in ("box", "carton", "wood", "basket", "plant", "flower", "book", "paper", "cardboard", "folder", "binder")):
        return 0.0, 0.72, 0.0
    return 0.0, 0.50, 0.0

for o in bpy.data.objects:
    if o.type != "MESH" or not o.name.startswith("inhouse/"):
        continue
    met, rou, coat = _infer_pbr(o.name.lower())
    for mat in o.data.materials:
        if not mat or not mat.use_nodes or not mat.node_tree:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Metallic"].default_value = met
            bsdf.inputs["Roughness"].default_value = rou
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = coat

bpy.ops.wm.save_as_mainfile(filepath=cfg["blend"])
''')
        cfg_e = td_p / "cfg_e.json"
        cfg_e.write_text(json.dumps({"blend": str(blend_path), "td": str(td_p), "meta": str(meta_p)}))
        subprocess.run(_blender_cmd(["-b", "--disable-autoexec", "--python-exit-code", "1", "-P", str(export_py), "--", str(cfg_e)]), env=env, check=True, stdout=subprocess.DEVNULL)
        items = json.loads(meta_p.read_text())
        if not items:
            return
        tasks = [(it["npz"], it["max_tris"]) for it in items]
        errs = []
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4, len(tasks))) as pool:
            for it, (_, ok, f0, f1, err_mm) in zip(items, pool.map(_decimate_one_mesh, tasks)):
                it["ok"] = ok
                if ok:
                    errs.append(err_mm)
        cfg_i = td_p / "cfg_i.json"
        cfg_i.write_text(json.dumps({"blend": str(blend_path), "items": items}))
        subprocess.run(_blender_cmd(["-b", "--disable-autoexec", "--python-exit-code", "1", "-P", str(import_py), "--", str(cfg_i)]), env=env, check=True, stdout=subprocess.DEVNULL)
        new_mb = blend_path.stat().st_size / (1024 * 1024)
        mean_err = float(np.mean(errs)) if errs else 0.0
        print(f"[STAGE 0.5 QEM 0.6mm] decimated {len(errs)}/{len(items)} meshes (mean_err={mean_err:.3f}mm) | {orig_mb:.1f} MB -> {new_mb:.1f} MB ({orig_mb/max(new_mb,0.1):.1f}x smaller)", flush=True)


def encode_jpg(path: Path, max_dim: int = 1280, quality: int = 86) -> str:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if max(w, h) > max_dim:
        sc = max_dim / float(max(w, h))
        im = im.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def proj_bbox_2d(lo, hi, K, C, W, H):
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    w2c = np.linalg.inv(C)
    pc = corners @ w2c[:3, :3].T + w2c[:3, 3]
    if (pc[:, 2] <= 0.20).any():
        return None
    uv = (pc / pc[:, 2:3]) @ K.T
    x0, y0 = float(uv[:, 0].min()), float(uv[:, 1].min())
    x1, y1 = float(uv[:, 0].max()), float(uv[:, 1].max())
    ix0, iy0 = max(0, int(x0)), max(0, int(y0))
    ix1, iy1 = min(W, int(x1)), min(H, int(y1))
    if ix1 - ix0 < 36 or iy1 - iy0 < 36:
        return None
    vis = ((ix1 - ix0) * (iy1 - iy0)) / max(1.0, (x1 - x0) * (y1 - y0))
    if vis < 0.65:
        return None
    ctr_z = float(pc[:, 2].mean())
    return (ix0, iy0, ix1, iy1), vis * (ix1 - ix0) * (iy1 - iy0) / max(0.5, ctr_z)


def best_crop_for_box(lo, hi, cams: dict, img_dir: Path, dep_dir: Path):
    best_sc, best_info = -1.0, None
    for fr, c in cams.items():
        W, H = int(c["width"]), int(c["height"])
        K, C = np.asarray(c["K"], float), np.asarray(c["c2w"], float)
        res = proj_bbox_2d(lo, hi, K, C, W, H)
        if res is None:
            continue
        bb, sc = res
        # Prefer mid-distance unobstructed views
        ctr = 0.5 * (lo + hi)
        dist = float(np.linalg.norm(C[:3, 3] - ctr))
        if dist < 0.45 or dist > 4.5:
            continue
        if sc > best_sc:
            best_sc = sc
            best_info = (fr, bb, W, H)
    if best_info is None:
        return None, None
    fr, (x0, y0, x1, y1), W, H = best_info
    im = Image.open(img_dir / f"{fr}.jpg").convert("RGB")
    bw, bh = x1 - x0, y1 - y0
    pad_x, pad_y = int(0.30 * bw), int(0.30 * bh)
    cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    cx1, cy1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
    crop = im.crop((cx0, cy0, cx1, cy1)).copy()
    dr = ImageDraw.Draw(crop)
    dr.rectangle([x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0], outline=(0, 240, 255), width=4)
    return fr, crop


def extract_room_mask_articulated(
    inputs_dir: Path, cams: dict, labels: dict, existing_inhouse_boxes: list, major_only: bool = False
) -> tuple[list[dict], dict[int, dict], float, np.ndarray, np.ndarray]:
    """Find room-level articulated furniture/fixtures + exact OBBs & room floor/walls from 40 training RGB-D frames."""
    frs = sorted(cams.keys())
    step = max(1, len(frs) // 40)
    sub = frs[::step][:40]

    floor_z, wall_xy = [], []
    inst_pts: dict[int, list] = {}
    inst_cam: dict[int, list] = {}
    for fr in sub:
        c = cams[fr]
        dp = inputs_dir / c["depth_path"]
        mp = inputs_dir / c["mask_path"]
        if not (dp.is_file() and mp.is_file()):
            continue
        dep = np.asarray(Image.open(dp), dtype=np.float32) * 0.001
        hd, wd = dep.shape
        mk = np.asarray(Image.open(mp).resize((wd, hd), Image.Resampling.NEAREST), dtype=np.int32)
        st = max(1, min(hd, wd) // 72)
        ys, xs = np.mgrid[0:hd:st, 0:wd:st]
        z, m = dep[ys, xs], mk[ys, xs]
        ok = (z > 0.25) & (z < 6.0) & (m > 0)
        if not ok.any():
            continue
        sx, sy = wd / float(c["width"]), hd / float(c["height"])
        K = np.diag([sx, sy, 1.0]) @ np.asarray(c["K"], float)
        pose = np.asarray(c["c2w"], float)
        u, v, zz, mm = xs[ok] + 0.5, ys[ok] + 0.5, z[ok], m[ok]
        pc = np.stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz], axis=1)
        pw = pc @ pose[:3, :3].T + pose[:3, 3]
        cam_pos = pose[:3, 3]
        for uid in np.unique(mm):
            lb = str(labels.get(str(int(uid) - 1), "")).lower().strip()
            pts_u = pw[mm == uid]
            if lb == "floor":
                floor_z.append(pts_u[:, 2])
            elif lb == "wall":
                wall_xy.append(pts_u[:, :2])
            if is_articulated_candidate_label(lb, major_only=major_only):
                inst_pts.setdefault(int(uid), []).append(pts_u)
                inst_cam.setdefault(int(uid), []).append(np.repeat(cam_pos[None, :], len(pts_u), axis=0))

    z_floor = float(np.percentile(np.concatenate(floor_z), 50)) if floor_z else 0.0
    if wall_xy:
        wxy = np.concatenate(wall_xy, axis=0)
        room_lo, room_hi = np.percentile(wxy, 2, axis=0), np.percentile(wxy, 98, axis=0)
    else:
        room_lo, room_hi = np.array([-10.0, -10.0]), np.array([10.0, 10.0])

    out = []
    obb_by_id: dict[int, dict] = {}
    for uid, plist in inst_pts.items():
        pts = np.vstack(plist)
        cpos = np.vstack(inst_cam[uid])
        if len(pts) < 35:
            continue
        lb = str(labels.get(str(uid - 1), "cabinet")).strip()
        geom = compute_physical_obb(pts, cpos, lb, z_floor, room_lo, room_hi)
        obb_by_id[int(uid - 1)] = geom
        lo, hi = np.asarray(geom["bounds"][0], float), np.asarray(geom["bounds"][1], float)
        ext = hi - lo
        if float(ext.max()) < 0.22:
            continue
        dup = False
        for ilo, ihi in existing_inhouse_boxes:
            inter = np.maximum(0.0, np.minimum(hi, ihi) - np.maximum(lo, ilo))
            iv = float(np.prod(inter))
            vmin = max(1e-5, min(float(np.prod(np.maximum(0.02, ext))), float(np.prod(np.maximum(0.02, ihi - ilo)))))
            if iv / vmin > 0.35:
                dup = True
                break
        if dup:
            continue
        out.append({
            "source": "room_mask",
            "id": int(uid - 1),
            "object_name": None,
            "tier": "track_b_room",
            "label": lb,
            **geom,
        })
    out.sort(key=lambda x: -max(x["size_cm"]))
    return out, obb_by_id, z_floor, room_lo, room_hi


REMOVE_INHOUSE_BLENDER_PY = r'''
import bpy, json, sys
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
in_blend, out_blend, drop_names_json = args[0], args[1], args[2]
drop_names = set(json.loads(drop_names_json))

bpy.ops.wm.open_mainfile(filepath=in_blend)
removed = []
for obj in list(bpy.data.objects):
    if obj.name in drop_names:
        removed.append(obj.name)
        bpy.data.objects.remove(obj, do_unlink=True)

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=True)
print(f"[STAGE 0.5 REMOVE OK] removed={len(removed)} ({removed}) -> {out_blend}")
'''


def call_vlm_classifier(scene: str, board_path: Path, cand_table: list[dict]) -> tuple[dict, D]:
    token = _get_api_token()
    img_url = encode_jpg(board_path, max_dim=960, quality=84)

    prompt = (
        f"Stage 0.5 Articulated Router for `{scene}`. Classify EACH numbered cyan-box crop concisely (<=10 words per reason).\n"
        "POLICY:\n"
        "- `route = 'gpt_articulated'`: ONLY rigid/planar hinged-door, sliding-drawer, sliding-door/window, or flip-lid objects "
        "(cabinets, wardrobes, dressers, nightstands, refrigerators, microwaves, ovens, dishwashers, washers, hinged room doors, operable windows, laptops, flip-lid trash bins).\n"
        "- `route = 'keep_inhouse'`: open-top lidless bins/baskets, fixed frames, curved/non-hinged items, clutter, chairs/seating (chairs are NEVER hinged/articulated).\n"
        "STRICT JSON ONLY:\n"
        '{"decisions": [{"idx": int, "label": str, "is_articulated": bool, '
        '"articulation_kind": "hinged_door"|"sliding_drawer"|"hinged_and_drawer"|"flip_lid"|"sliding_door_or_window"|"rigid", '
        '"route": "gpt_articulated"|"keep_inhouse", "reason": str, '
        '"movable_parts": [{"part_name": str, "joint_type": "revolute"|"prismatic", "hinge_or_slide_desc": str, "open_range": str}]}]}\n'
        f"Candidates:\n{json.dumps(cand_table)}"
    )

    body = {
        "model": MODEL,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": img_url},
            ],
        }],
        "max_output_tokens": 2000,
        "reasoning": {"effort": "low"},
        "service_tier": "default",
        "store": False,
    }
    res, hdrs = None, {}
    last_err = None
    for attempt in range(3):
        req = urllib.request.Request(
            ENDPOINT + "/responses",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
                "session-id": str(uuid.uuid4()),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                res = json.load(resp)
                hdrs = dict(resp.headers.items())
            break
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:500]
            last_err = RuntimeError(f"HTTP {e.code}: {err_txt}")
            print(f"[stage05] attempt {attempt+1} failed: {last_err}", flush=True)
            time.sleep(2 * (attempt + 1))
        except Exception as e:
            last_err = e
            print(f"[stage05] attempt {attempt+1} error: {e}", flush=True)
            time.sleep(2 * (attempt + 1))
    if res is None:
        raise last_err

    usage = res.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    cached_tok = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    calc_usd = D(max(0, in_tok - cached_tok)) * RATE_IN_UNCACHED + D(cached_tok) * RATE_IN_CACHED + D(out_tok) * RATE_OUT
    hdr_cost = None
    for k, v in hdrs.items():
        if k.lower() == "x-litellm-response-cost":
            try:
                hdr_cost = D(str(v))
            except Exception:
                pass
    usd = hdr_cost if (hdr_cost is not None and hdr_cost > 0) else calc_usd

    txt = ""
    for it in res.get("output") or []:
        if it.get("type") == "message":
            for c in it.get("content") or []:
                if c.get("text"):
                    txt += c["text"]
    txt = txt.strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    parsed = json.loads(txt)
    return parsed, usd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--src-inputs-dir", type=Path, required=True)
    ap.add_argument("--out-inputs-dir", type=Path, required=True)
    ap.add_argument("--decimate", action="store_true", help="Apply parallel 0.6mm Open3D quadric decimation to base_foregrounds.blend")
    ap.add_argument("--major-only", action="store_true", help="Route only major rigid fixtures (cabinets/fridges/microwaves/ovens/dishwashers/doors/windows), keeping small laptops/bins in Track A")
    args = ap.parse_args()

    src = args.src_inputs_dir.resolve()
    dst = args.out_inputs_dir.resolve()
    dst.mkdir(parents=True, exist_ok=True)

    cams = json.loads((src / "cameras.json").read_text())
    labels = json.loads((src / "labels.json").read_text()) if (src / "labels.json").is_file() else {}
    fg_cat = json.loads((src / "foreground_catalog.json").read_text())

    # 1. Harvest InHouse candidates + Room-level articulated candidates with exact 2D OBB + floor/wall completion
    inhouse_boxes = [
        (np.asarray(o["bounds"][0], float), np.asarray(o["bounds"][1], float))
        for o in fg_cat.get("objects", [])
    ]
    room_cands, obb_by_id, z_floor, room_lo, room_hi = extract_room_mask_articulated(
        src, cams, labels, inhouse_boxes, major_only=args.major_only
    )

    high_cands = []
    for o in fg_cat.get("objects", []):
        lo, hi = np.asarray(o["bounds"][0], float), np.asarray(o["bounds"][1], float)
        ext = hi - lo
        lb = str(o.get("label", "")).strip()
        if float(ext.max()) < 0.18:
            continue
        if not is_articulated_candidate_label(lb, major_only=args.major_only):
            continue
        geom = obb_by_id.get(int(o["id"]))
        if geom is None:
            # Fallback to grounded AABB if depth mask didn't have enough samples
            is_fs = ("window" not in lb.lower() and "microwave" not in lb.lower() and "laptop" not in lb.lower() and (float(lo[2]) - z_floor) < 0.72)
            z0 = float(z_floor) if is_fs else float(lo[2])
            z1 = float(hi[2])
            geom = {
                "bounds": [[round(float(lo[0]), 3), round(float(lo[1]), 3), round(z0, 3)], [round(float(hi[0]), 3), round(float(hi[1]), 3), round(z1, 3)]],
                "obb_center": [round(float(0.5*(lo[0]+hi[0])), 3), round(float(0.5*(lo[1]+hi[1])), 3), round(0.5*(z0+z1), 3)],
                "obb_size_cm": [round(float(ext[0])*100, 1), round(float(ext[1])*100, 1), round((z1-z0)*100, 1)],
                "yaw_deg": 0.0,
                "front_normal": [0.0, 1.0, 0.0],
                "sits_on_floor": bool(is_fs),
                "wall_depth_completed": False,
                "size_cm": [round(float(ext[0])*100, 1), round(float(ext[1])*100, 1), round((z1-z0)*100, 1)],
            }
        high_cands.append({
            "source": "inhouse",
            "id": o["id"],
            "object_name": o["object_name"],
            "tier": o["tier"],
            "label": o["label"],
            **geom,
        })

    candidates = high_cands[:8] + room_cands[:8]
    candidates = candidates[:14]

    # 2. Extract crisp crops & build single numbered candidate board
    valid_cands = []
    crops = []
    for c in candidates:
        lo, hi = np.asarray(c["bounds"][0], float), np.asarray(c["bounds"][1], float)
        fr, crop = best_crop_for_box(lo, hi, cams, src / "images", src / "depth")
        if crop is None:
            continue
        c["ref_frame"] = fr
        c["idx"] = len(valid_cands) + 1
        valid_cands.append(c)
        crops.append(crop)

    cols = 4
    rows = max(1, math.ceil(len(valid_cands) / cols))
    tw, th = 300, 260
    board = Image.new("RGB", (cols * tw, 36 + rows * (th + 26)), (18, 20, 24))
    dr = ImageDraw.Draw(board)
    dr.text((10, 10), f"Stage 0.5 Articulated Candidates: {args.scene} ({len(valid_cands)} items)", fill=(255, 225, 120))
    for i, (c, cr) in enumerate(zip(valid_cands, crops)):
        r, col = divmod(i, cols)
        x0, y0 = col * tw, 36 + r * (th + 26)
        dr.text((x0 + 6, y0 + 4), f"#{c['idx']} [{c['source']}] {c['label']} {c['size_cm']}cm", fill=(120, 245, 255) if c["source"] == "inhouse" else (255, 210, 130))
        cr_r = cr.copy(); cr_r.thumbnail((tw - 10, th - 6))
        board.paste(cr_r, (x0 + (tw - cr_r.width) // 2, y0 + 24 + (th - 6 - cr_r.height) // 2))
    board_p = dst / "articulated_candidates_board.jpg"
    board.save(board_p, quality=88)

    cand_table = [
        {"idx": c["idx"], "source": c["source"], "label": c["label"], "size_cm": c["size_cm"], "tier": c["tier"]}
        for c in valid_cands
    ]

    if valid_cands:
        parsed, usd = call_vlm_classifier(args.scene, board_p, cand_table)
    else:
        parsed, usd = {"decisions": []}, D("0")

    dec_by_idx = {int(d["idx"]): d for d in parsed.get("decisions", []) if "idx" in d}

    # 3. Partition decisions -> reroute `inhouse` gpt_articulated out of base_foregrounds.blend, keep everything else!
    drop_object_names = []
    articulated_manifest = []
    kept_inhouse_decisions = []

    for c in valid_cands:
        d = dec_by_idx.get(c["idx"]) or {}
        route = d.get("route", "keep_inhouse")
        kind = d.get("articulation_kind", "rigid")
        # Hard safety guard: NEVER drop organic_swivel chairs or complex robots from Track A!
        if kind in ("organic_swivel", "complex_robot", "rigid"):
            route = "keep_inhouse"
        entry = {
            "idx": c["idx"],
            "source": c["source"],
            "id": c["id"],
            "label": c["label"],
            "bounds": c["bounds"],
            "obb_center": c.get("obb_center"),
            "obb_size_cm": c.get("obb_size_cm", c["size_cm"]),
            "yaw_deg": c.get("yaw_deg", 0.0),
            "front_normal": c.get("front_normal", [0.0, 1.0, 0.0]),
            "sits_on_floor": c.get("sits_on_floor", False),
            "wall_depth_completed": c.get("wall_depth_completed", False),
            "size_cm": c["size_cm"],
            "ref_frame": c["ref_frame"],
            "is_articulated": bool(d.get("is_articulated", False)),
            "articulation_kind": kind,
            "route": route,
            "reason": d.get("reason", ""),
            "movable_parts": d.get("movable_parts") or [],
        }
        if route == "gpt_articulated":
            if c["source"] == "inhouse" and c["object_name"]:
                drop_object_names.append(c["object_name"])
            articulated_manifest.append(entry)
        else:
            kept_inhouse_decisions.append(entry)

    # Physically materialize (hardlink files so .resolve() stays strictly inside out_inputs_dir with 0 extra disk!)
    def _mirror_tree(sp: Path, dp: Path):
        if dp.is_symlink() or dp.is_file():
            dp.unlink()
        elif dp.is_dir():
            shutil.rmtree(dp)
        if sp.is_dir():
            dp.mkdir(parents=True, exist_ok=True)
            for f in sp.iterdir():
                if f.is_file():
                    try:
                        os.link(f.resolve(), dp / f.name)
                    except OSError:
                        shutil.copy2(f.resolve(), dp / f.name)
        elif sp.is_file():
            try:
                os.link(sp.resolve(), dp)
            except OSError:
                shutil.copy2(sp.resolve(), dp)

    for item in ("cameras.json", "labels.json", "depth", "masks", "images"):
        sp = src / item
        if sp.exists():
            _mirror_tree(sp, dst / item)

    # Update base_foregrounds.blend & foreground_catalog.json
    out_blend = dst / "base_foregrounds.blend"
    if drop_object_names:
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{LD_EXTRA}:{env.get('LD_LIBRARY_PATH', '')}"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(REMOVE_INHOUSE_BLENDER_PY); py_p = Path(tf.name)
        try:
            subprocess.run(
                _blender_cmd(["-b", "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
                 "-P", str(py_p), "--", str(src / "base_foregrounds.blend"), str(out_blend), json.dumps(drop_object_names)]),
                env=env, check=True,
            )
        finally:
            py_p.unlink(missing_ok=True)
    else:
        shutil.copy2(src / "base_foregrounds.blend", out_blend)

    if args.decimate:
        decimate_base_foregrounds_blend(out_blend)

    drop_set = set(drop_object_names)
    new_objs = [o for o in fg_cat.get("objects", []) if o.get("object_name") not in drop_set]
    new_fg_cat = dict(fg_cat)
    new_fg_cat["objects"] = new_objs
    new_fg_cat["counts"] = {
        "healthy": sum(1 for o in new_objs if o.get("tier") == "healthy"),
        "suspect": sum(1 for o in new_objs if o.get("tier") == "suspect"),
    }
    (dst / "foreground_catalog.json").write_text(json.dumps(new_fg_cat, indent=2) + "\n")

    manifest_doc = {
        "scene": args.scene,
        "z_floor": round(float(z_floor), 3),
        "room_xy_bounds": [np.round(room_lo, 3).tolist(), np.round(room_hi, 3).tolist()],
        "stage05_api_usd": str(usd),
        "n_candidates_evaluated": len(valid_cands),
        "n_inhouse_rerouted_to_gpt": len(drop_object_names),
        "inhouse_rerouted_names": drop_object_names,
        "n_articulated_for_gpt": len(articulated_manifest),
        "articulated_objects": articulated_manifest,
        "kept_inhouse_decisions": kept_inhouse_decisions,
    }
    (dst / "articulated_manifest.json").write_text(json.dumps(manifest_doc, indent=2) + "\n")

    print(
        f"[STAGE 0.5 DONE] {args.scene}: usd=${usd:.4f} | eval={len(valid_cands)} | "
        f"gpt_articulated={len(articulated_manifest)} (rerouted_inhouse={len(drop_object_names)}: {[e['label'] for e in articulated_manifest if e['source']=='inhouse']}) | "
        f"kept_inhouse={len(kept_inhouse_decisions)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
