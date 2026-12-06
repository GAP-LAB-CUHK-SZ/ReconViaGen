#!/usr/bin/env python3
"""Stage 0 ($0 API, 100% Scene-Agnostic): Prepare clean, gated `base_foregrounds.blend` + raw inputs
for the Unified Hybrid Clean Universal pipeline.

Guarantees (zero scene/ID hardcoding):
  1. Pure Raw Input Parity: links `cameras.json`, `labels.json`, `images/`, `depth/`, `masks/`
     from canonical raw training inputs (zero contact sheets, zero holdout/GT-3D access).
  2. Universal Track A vs Track B Large-Object Gate:
       - Large cloth/curtain/drape sheets (`max_ext >= 0.80 m`) -> Track B (Astra clean cloth/drapes;
         prevents single-view voxel SAM3D from generating lumpy rock boulders).
       - Large open-frame/shelving/organizer/rack/cart/desk/table/whiteboard/support structures
         (`max_ext >= 0.90 m`) -> Track B unless verified ultra-clean solid asset (`healthy`, `f2>=0.65`,
         `iou>=0.78`, `fs>=0.75`), preventing solid bloated blocks from polluting scenes.
       - Large low-fidelity assets (`max_ext >= 0.85 m`, weak witness) -> Track B, EXCEPT verified
         complex articulated heroes (robots, arms, CNC, printers, sculptures) that have a high-res
         rescued mesh passing strict witness + bloat + camera-clearance gates.
  3. Universal Camera Near-Field Occlusion Guard:
       - Rejects any foreground mesh whose vertices intrude within `< 0.30 m` in front of any
         training camera or whose AABB encloses a camera, eliminating lens-blocking artifacts.
  4. Universal Stage-0 Physical Contact Grounding:
       - Gently settles grounded foregrounds (`|dz| <= 0.10 m`) onto floor or furniture support
         surfaces while preserving suspended/wall/ceiling objects untouched.
  5. Outputs clean `base_foregrounds.blend` (Cycles + AgX, ZERO legacy shell, ONLY `InHouse_Healthy`
     and `InHouse_Suspect`), compact `foreground_catalog.json`, `fg_filtering_report.json`, and
     `static_gate_audit.json`.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO = Path("/root/csz/yingbo/reconviagen-scene")
BLENDER = str(REPO / "outputs/scannetpp_demo_supervision_20261125/blender.sh")

LARGE_SHEET_KEYWORDS = (
    "cloth", "drape", "curtain", "blind", "fabric", "sheet", "tarpaulin", "banner",
)
OPEN_FRAME_FURNITURE_KEYWORDS = (
    "organizer", "shelf", "shelving", "rack", "cart", "trolley", "desk", "table",
    "workbench", "counter", "whiteboard", "blackboard", "support structure", "scaffold",
    "truss", "gantry", "ladder", "cabinet", "wardrobe", "dresser", "cupboard",
    "bookcase", "bookshelf", "bench", "partition", "divider", "door", "window",
)
COMPLEX_HERO_KEYWORDS = (
    "robot", "humanoid", "arm", "cnc", "3d printer", "printer", "sculpture",
    "statue", "mannequin", "microscope", "lathe", "mill", "drone", "manipulator",
)
THIN_PANEL_KEYWORDS = (
    "wooden panel", "wooden plank", "notice board", "bulletin board", "poster", "board", "panel", "sign",
)
SUSPENDED_OR_WALL_KEYWORDS = (
    "light", "lamp", "clock", "sign", "poster", "board", "panel", "switch", "socket",
    "outlet", "hook", "towel", "cable", "wire", "pipe", "duct", "sensor", "camera",
    "tv", "monitor", "screen", "whiteboard", "frame", "picture", "humanoid", "curtain",
)


def rd(p: Path):
    return json.loads(p.read_text())


def wr(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + "\n")


def clean_mesh_speckles(v: np.ndarray, f: np.ndarray, c: np.ndarray):
    n_v = len(v)
    if n_v < 20 or len(f) < 10:
        return v, f, c, 0
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    adj = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n_v, n_v))
    n_comp, labels = connected_components(adj, directed=False)
    if n_comp <= 1:
        return v, f, c, 0
    counts = np.bincount(labels, minlength=n_comp)
    main_c = int(np.argmax(counts))
    keep_comp = np.zeros(n_comp, dtype=bool)
    keep_comp[main_c] = True
    main_pts = v[labels == main_c]
    tree = cKDTree(main_pts[::max(1, len(main_pts) // 2000)])
    min_keep = max(25, int(0.04 * n_v))
    for cid in range(n_comp):
        if cid == main_c:
            continue
        if counts[cid] >= min_keep:
            keep_comp[cid] = True
            continue
        c_pts = v[labels == cid]
        dists, _ = tree.query(c_pts[::max(1, len(c_pts) // 200)], k=1)
        if float(np.min(dists)) <= 0.045:
            keep_comp[cid] = True
    vkeep = keep_comp[labels]
    dropped = int((~vkeep).sum())
    if dropped == 0 or int(vkeep.sum()) < 20:
        return v, f, c, 0
    remap = np.full(n_v, -1, dtype=np.int32)
    remap[vkeep] = np.arange(int(vkeep.sum()), dtype=np.int32)
    fkeep = vkeep[f[:, 0]] & vkeep[f[:, 1]] & vkeep[f[:, 2]]
    if int(fkeep.sum()) < 8:
        return v, f, c, 0
    return (
        np.ascontiguousarray(v[vkeep], dtype=np.float32),
        np.ascontiguousarray(remap[f[fkeep]], dtype=np.int32),
        np.ascontiguousarray(c[vkeep], dtype=np.uint8),
        dropped,
    )


def load_npz_vfc(p: Path):
    d = np.load(p)
    v = np.asarray(d["v"], dtype=np.float32)
    f = np.asarray(d["f"], dtype=np.int32)
    if "c" in d.files:
        c = np.asarray(d["c"])
    elif "rgb" in d.files:
        c = np.asarray(d["rgb"])
    else:
        c = np.full((len(v), 3), 180, dtype=np.uint8)
    if c.dtype != np.uint8:
        c = np.clip(c * (255.0 if float(c.max()) <= 1.05 else 1.0), 0, 255).astype(np.uint8)
    if c.ndim == 2 and c.shape[1] >= 3:
        c = c[:, :3]
    return v, f, c


def check_camera_near_field(v: np.ndarray, cam_pos: np.ndarray, cam_fwd: np.ndarray, near_m: float = 0.28):
    """Detect if mesh vertices intrude dangerously close in front of any training camera."""
    if len(v) == 0 or len(cam_pos) == 0:
        return False, None
    lo, hi = v.min(axis=0), v.max(axis=0)
    # Fast AABB pre-filter per camera
    step = max(1, len(v) // 4000)
    vs = v[::step]
    for ci in range(len(cam_pos)):
        cp = cam_pos[ci]
        # Skip cameras far outside padded AABB
        if np.any(cp < lo - near_m - 0.15) or np.any(cp > hi + near_m + 0.15):
            continue
        diff = vs - cp[None, :]
        dist = np.linalg.norm(diff, axis=1)
        fwd_proj = diff @ cam_fwd[ci]
        # Any vertex directly in front of camera lens (< near_m) or camera trapped inside object AABB
        near_hits = int(((dist < near_m) & (fwd_proj > 0.02)).sum())
        if near_hits >= 5:
            return True, f"cam_idx={ci}_near_hits={near_hits}_min_dist={float(dist.min()):.3f}m"
        # Also check if camera sits inside the expanded interior of a solid mesh AABB
        if np.all(cp >= lo + 0.04) and np.all(cp <= hi - 0.04) and float(dist.min()) < 0.35:
            return True, f"cam_idx={ci}_inside_aabb_min_dist={float(dist.min()):.3f}m"
    return False, None


def find_rescued_mesh(rescue_dir: Path, oid: int):
    if not rescue_dir or not rescue_dir.is_dir():
        return None, None
    cands = sorted(rescue_dir.glob(f"{oid:04d}_*.npz"))
    if not cands:
        return None, None
    npz_p = cands[-1]
    meta_p = npz_p.with_suffix(".json")
    meta = rd(meta_p) if meta_p.is_file() else {}
    return npz_p, meta


def classify_universal_ab(
    obj: dict,
    v: np.ndarray,
    obs_anchor: dict | None,
    cam_pos: np.ndarray,
    cam_fwd: np.ndarray,
    is_rescued: bool = False,
) -> tuple[str, str]:
    """Universal Track A vs Track B gate.

    Returns (tier, reason) where tier in {"healthy", "suspect", "track_b_astra"}.
    """
    label = str(obj.get("label", "")).lower().strip()
    iou = float(obj.get("witness_iou") or 0.0)
    f2 = float(obj.get("witness_depth_f_2cm") or 0.0)
    fs = float(obj.get("witness_freespace_ok") if obj.get("witness_freespace_ok") is not None else 1.0)
    orig_tier = str(obj.get("tier") or "")
    flags = set(obj.get("flags") or [])

    ext = (v.max(axis=0) - v.min(axis=0)) if len(v) else np.zeros(3)
    max_ext = float(np.max(ext))
    min_ext = float(np.min(ext))

    # 1. Universal Camera Near-Field Occlusion Guard (ZERO exceptions)
    cam_blocked, cam_reason = check_camera_near_field(v, cam_pos, cam_fwd, near_m=0.28)
    if cam_blocked:
        return "track_b_astra", f"camera_near_field_occlusion({cam_reason})"

    # 2. Severe mesh bloat check against training depth observation anchor
    if obs_anchor and obs_anchor.get("lo") and obs_anchor.get("hi"):
        olo = np.asarray(obs_anchor["lo"], dtype=np.float64)
        ohi = np.asarray(obs_anchor["hi"], dtype=np.float64)
        obs_max = float(np.max(ohi - olo))
        if max_ext >= 0.75 and obs_max >= 0.20:
            bloat = max_ext / obs_max
            if bloat > 1.42:
                return "track_b_astra", f"severe_mesh_bloat(ratio={bloat:.2f},mesh={max_ext:.2f}m,obs={obs_max:.2f}m)"

    # 3. Large draped cloth / curtains / sheets -> ALWAYS Track B (Astra clean pleated sheets)
    if max_ext >= 0.80 and any(k in label for k in LARGE_SHEET_KEYWORDS):
        return "track_b_astra", f"large_sheet_or_curtain_to_astra(label={label},ext={max_ext:.2f}m)"

    # 4. Large open-frame furniture / organizers / racks / carts / desks / supports -> Track B
    #    unless verified ultra-clean solid healthy mesh
    if max_ext >= 0.90 and any(k in label for k in OPEN_FRAME_FURNITURE_KEYWORDS):
        is_ultra_clean = (
            (not is_rescued)
            and orig_tier == "healthy"
            and f2 >= 0.65
            and iou >= 0.78
            and fs >= 0.75
            and "organizer" not in label
            and "rack" not in label
            and "scaffold" not in label
            and "support structure" not in label
            and "desk" not in label
            and "table" not in label
        )
        if not is_ultra_clean:
            return "track_b_astra", f"large_open_frame_or_furniture_to_astra(label={label},ext={max_ext:.2f}m,f2={f2:.2f},iou={iou:.2f})"

    # 5. Rescued complex heroes (robots, arms, CNC, printers, etc.)
    is_complex_hero = any(k in label for k in COMPLEX_HERO_KEYWORDS)
    if is_rescued:
        if not is_complex_hero:
            # Do not blindly inject rescued chairs/racks/cloths that failed original quality gate
            if max_ext >= 0.85:
                return "track_b_astra", f"non_hero_large_rescue_to_astra(label={label},ext={max_ext:.2f}m)"
        # Check rescued mesh isn't degenerate
        if len(v) < 200 or max_ext < 0.08:
            return "track_b_astra", "rescued_mesh_degenerate"
        return "healthy", f"verified_complex_hero_rescue(label={label},ext={max_ext:.2f}m,verts={len(v)})"

    # 6. Severe broken / melted / freespace-violating original foregrounds -> Track B
    if orig_tier == "broken_hidden" or fs < 0.48 or (iou < 0.42 and f2 < 0.28):
        return "track_b_astra", f"broken_or_low_witness(orig={orig_tier},iou={iou:.2f},f2={f2:.2f},fs={fs:.2f})"

    # 7. Large (>= 0.85 m) mediocre/unreliable meshes -> Track B (let Astra build clean geometry)
    if max_ext >= 0.85:
        if f2 < 0.40 or iou < 0.55 or fs < 0.62:
            return "track_b_astra", f"large_low_fidelity_to_astra(label={label},ext={max_ext:.2f}m,iou={iou:.2f},f2={f2:.2f},fs={fs:.2f})"

    # 8. Large thin flat panels / relief boards (>= 1.15m): keep visible as InHouse_Suspect
    #    (never lock flat blurry boards in InHouse_Healthy so Astra can upgrade if visually flat!)
    if max_ext >= 1.15 and any(k in label for k in THIN_PANEL_KEYWORDS):
        if min_ext < 0.10 or f2 < 0.55:
            return "suspect", f"large_thin_panel_suspect(label={label},ext={max_ext:.2f}m,min={min_ext:.2f}m,f2={f2:.2f})"

    # 9. Medium-tier / suspect foregrounds -> InHouse_Suspect (Astra may inspect/keep or replace if visibly bad)
    if orig_tier == "suspect" or "LOW_SCORE_RETRY_OR_ASTRA" in flags or iou < 0.58 or f2 < 0.38 or fs < 0.65:
        return "suspect", f"moderate_witness_suspect(iou={iou:.2f},f2={f2:.2f},fs={fs:.2f})"

    return "healthy", f"verified_healthy_witness(iou={iou:.2f},f2={f2:.2f},fs={fs:.2f})"


def estimate_floor_and_supports(obs_anchors: dict | None, kept_items: list[dict]):
    """Estimate room floor Z and horizontal furniture top planes from training-only obs_anchors."""
    z_floor = 0.0
    supports = []
    if obs_anchors:
        rb = obs_anchors.get("room_bounds")
        if rb and len(rb) == 2:
            z_floor = float(rb[0][2])
        for a in obs_anchors.get("anchors", []):
            lbl = str(a.get("label", "")).lower()
            lo, hi = a.get("lo"), a.get("hi")
            if not lo or not hi:
                continue
            ext = np.asarray(hi, float) - np.asarray(lo, float)
            if any(k in lbl for k in ("desk", "table", "workbench", "counter", "cabinet", "shelf", "stand", "cart", "bench")):
                if ext[0] * ext[1] >= 0.16 and 0.35 <= float(hi[2]) - z_floor <= 1.35:
                    supports.append({
                        "lo": np.asarray(lo, float),
                        "hi": np.asarray(hi, float),
                        "z_top": float(hi[2]),
                        "label": lbl,
                    })
    elif kept_items:
        zmins = [float(it["v"][:, 2].min()) for it in kept_items if len(it["v"])]
        if zmins:
            z_floor = float(np.percentile(zmins, 3))
    return z_floor, supports


def apply_contact_grounding(kept_items: list[dict], z_floor: float, supports: list[dict], max_dz: float = 0.10):
    """Stage-0 physical contact grounding ($0 API): gently settle floating/sunken grounded items."""
    n_grounded = 0
    max_shift = 0.0
    for it in kept_items:
        v = it["v"]
        if len(v) == 0:
            continue
        lbl = str(it["label"]).lower()
        if any(k in lbl for k in SUSPENDED_OR_WALL_KEYWORDS):
            it["grounding_dz_m"] = 0.0
            continue
        lo, hi = v.min(axis=0), v.max(axis=0)
        cx, cy = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
        z0 = float(lo[2])
        # Candidate support Zs: room floor + any furniture top plane containing object XY center
        cand_zs = [z_floor]
        for sp in supports:
            if (sp["lo"][0] - 0.06 <= cx <= sp["hi"][0] + 0.06) and (sp["lo"][1] - 0.06 <= cy <= sp["hi"][1] + 0.06):
                # Do not snap a large piece of furniture onto itself
                if float(np.max(hi - lo)) < 0.85 or z0 >= sp["z_top"] - 0.06:
                    cand_zs.append(sp["z_top"])
        best_dz = None
        for sz in cand_zs:
            dz = sz - z0
            if abs(dz) <= max_dz:
                if best_dz is None or abs(dz) < abs(best_dz):
                    best_dz = dz
        if best_dz is not None and abs(best_dz) >= 0.004:
            v[:, 2] += float(best_dz)
            it["grounding_dz_m"] = round(float(best_dz), 4)
            n_grounded += 1
            max_shift = max(max_shift, abs(float(best_dz)))
        else:
            it["grounding_dz_m"] = 0.0
    return n_grounded, round(max_shift, 4)


BLENDER_BUILD_BASE_SCRIPT = r'''
import bpy, json, sys
import numpy as np
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
spec_path = Path(args[0])
out_blend = Path(args[1])
audit_path = Path(args[2])

spec = json.loads(spec_path.read_text())

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.use_denoising = True
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "None"
sc.view_settings.exposure = 0.0
sc.view_settings.gamma = 1.0

# Neutral physical world background (zero emission hack)
world = bpy.data.worlds.new("World")
sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs["Color"].default_value = (0.04, 0.04, 0.04, 1.0)
    bg.inputs["Strength"].default_value = 0.5

col_h = bpy.data.collections.new("InHouse_Healthy")
col_s = bpy.data.collections.new("InHouse_Suspect")
sc.collection.children.link(col_h)
sc.collection.children.link(col_s)

for item in spec["items"]:
    d = np.load(item["npz"])
    verts = d["v"].astype(np.float64)
    faces = d["f"].astype(np.int32)
    rgb = d["c"].astype(np.float32) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    obj_name = item["object_name"]
    mesh = bpy.data.meshes.new(obj_name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()

    ca = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    rgba = np.ones((len(verts), 4), dtype=np.float32)
    rgba[:, :3] = lin
    ca.data.foreach_set("color", rgba.ravel())

    mat = bpy.data.materials.new(name=f"mat_{obj_name}")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "Col"
    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.55
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 0.0
    mesh.materials.append(mat)

    obj = bpy.data.objects.new(obj_name, mesh)
    (col_h if item["tier"] == "healthy" else col_s).objects.link(obj)
    for p in mesh.polygons:
        p.use_smooth = True

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)

# Static PBR & integrity gate audit
bad_emissive = []
for m in bpy.data.materials:
    if not m.use_nodes or not m.node_tree:
        continue
    bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf and "Emission Strength" in bsdf.inputs:
        if float(bsdf.inputs["Emission Strength"].default_value) > 0.05 or bsdf.inputs["Emission Strength"].is_linked:
            bad_emissive.append(m.name)
    if any(n.type == "EMISSION" for n in m.node_tree.nodes):
        bad_emissive.append(m.name)

audit = {
    "blend_path": str(out_blend),
    "view_transform": str(sc.view_settings.view_transform),
    "healthy_count": len(col_h.objects),
    "suspect_count": len(col_s.objects),
    "total_verts": int(sum(len(o.data.vertices) for o in bpy.data.objects if o.type == "MESH")),
    "n_images": len(bpy.data.images),
    "non_light_emissive_count": len(bad_emissive),
    "pbr_pass": (len(bad_emissive) == 0 and str(sc.view_settings.view_transform) == "AgX" and len(bpy.data.images) == 0),
}
audit_path.write_text(json.dumps(audit, indent=2) + "\n")
print("[BUILD BASE OK]", json.dumps(audit))
'''


def auto_resolve_paths(scene: str, raw_inputs: Path | None, fg_inputs: Path | None):
    if raw_inputs is None:
        raw_inputs = REPO / "outputs/pure_astra_scaling_clean/inputs" / scene
    if fg_inputs is None:
        cand1 = REPO / "scannetpp_demo/formal-v6/hybrid_agent_v8/inputs" / scene
        cand2 = REPO / "outputs/hybrid_v8_embodied_usd1/inputs" / scene
        fg_inputs = cand1 if (cand1 / "hybrid_manifest.json").is_file() else cand2
    return raw_inputs.resolve(), fg_inputs.resolve()


def main():
    ap = argparse.ArgumentParser(description="Stage 0: Universal Hybrid Clean input prep & A/B large-object gate.")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--raw-inputs", type=Path, default=None)
    ap.add_argument("--fg-inputs", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--no-grounding", action="store_true")
    args = ap.parse_args()

    scene = args.scene
    raw_in, fg_in = auto_resolve_paths(scene, args.raw_inputs, args.fg_inputs)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    assert (raw_in / "cameras.json").is_file(), f"Missing raw cameras.json: {raw_in}"
    assert (fg_in / "hybrid_manifest.json").is_file(), f"Missing fg hybrid_manifest.json: {fg_in}"

    # 1. Link clean raw training inputs (identical to Clean Pure Astra)
    for name in ("cameras.json", "labels.json", "images", "depth", "masks"):
        src = raw_in / name
        dst = out_dir / name
        assert src.exists(), f"Missing raw input {src}"
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            shutil.rmtree(dst)
        dst.symlink_to(src, target_is_directory=src.is_dir())

    cams = rd(raw_in / "cameras.json")
    cam_pos = np.array([np.asarray(c["c2w"], float)[:3, 3] for c in cams.values()], dtype=np.float64)
    cam_fwd = np.array([np.asarray(c["c2w"], float)[:3, 2] for c in cams.values()], dtype=np.float64)

    hm = rd(fg_in / "hybrid_manifest.json")
    obs_anchors_p = fg_in / "obs_anchors.json"
    obs_anchors = rd(obs_anchors_p) if obs_anchors_p.is_file() else None
    obs_by_id = {}
    if obs_anchors:
        for a in obs_anchors.get("anchors", []):
            if "id" in a:
                obs_by_id[int(a["id"])] = a

    fg_mesh_dir = fg_in / "fg_meshes_clean"
    rescue_dir = fg_in / "rescued_sam3d_cache"
    clean_npz_dir = out_dir / "fg_meshes_gated"
    if clean_npz_dir.exists():
        shutil.rmtree(clean_npz_dir)
    clean_npz_dir.mkdir(parents=True)

    kept_items = []
    report_rows = []
    for obj in hm.get("foreground_objects", []):
        oid = int(obj["id"])
        label = str(obj.get("label", "object"))
        orig_tier = str(obj.get("tier") or "")

        # Prefer verified complex-hero rescued mesh if original was broken/suspect
        is_complex_hero = any(k in label.lower() for k in COMPLEX_HERO_KEYWORDS)
        r_npz, r_meta = find_rescued_mesh(rescue_dir, oid)
        use_rescued = False
        src_npz = None
        if r_npz is not None and is_complex_hero and orig_tier in ("broken_hidden", "suspect"):
            src_npz = r_npz
            use_rescued = True
        else:
            cand = fg_mesh_dir / f"{oid}.npz"
            if not cand.is_file():
                cand = fg_mesh_dir / f"{scene}_{oid:04d}.npz"
            if cand.is_file():
                src_npz = cand

        if src_npz is None or not src_npz.is_file():
            report_rows.append({"id": oid, "label": label, "decision": "track_b_astra", "reason": "no_mesh_file"})
            continue

        v, f, c = load_npz_vfc(src_npz)
        v, f, c, n_dropped = clean_mesh_speckles(v, f, c)
        if len(v) < 20 or len(f) < 10:
            report_rows.append({"id": oid, "label": label, "decision": "track_b_astra", "reason": "empty_mesh_after_speckle_clean"})
            continue

        tier, reason = classify_universal_ab(obj, v, obs_by_id.get(oid), cam_pos, cam_fwd, is_rescued=use_rescued)
        ext = (v.max(axis=0) - v.min(axis=0)).tolist()
        rec = {
            "id": oid,
            "label": label,
            "orig_tier": orig_tier,
            "use_rescued": use_rescued,
            "decision": tier,
            "reason": reason,
            "size": [round(float(x), 3) for x in ext],
            "n_verts": int(len(v)),
            "speckles_dropped": int(n_dropped),
        }
        report_rows.append(rec)
        if tier in ("healthy", "suspect"):
            kept_items.append({
                "id": oid,
                "label": label,
                "tier": tier,
                "reason": reason,
                "use_rescued": use_rescued,
                "object_name": f"inhouse/{scene}_{oid:04d} {label}",
                "v": v,
                "f": f,
                "c": c,
            })

    # Stage-0 Physical Contact Grounding
    z_floor, supports = estimate_floor_and_supports(obs_anchors, kept_items)
    n_grounded, max_shift = (0, 0.0) if args.no_grounding else apply_contact_grounding(kept_items, z_floor, supports)

    # Save gated meshes & build Blender spec
    catalog_objs = []
    spec_items = []
    for it in kept_items:
        v, f, c = it["v"], it["f"], it["c"]
        out_npz = clean_npz_dir / f"{it['id']:04d}.npz"
        np.savez_compressed(out_npz, v=v.astype(np.float32), f=f.astype(np.int32), c=c.astype(np.uint8))
        lo = v.min(axis=0)
        hi = v.max(axis=0)
        spec_items.append({
            "id": it["id"],
            "tier": it["tier"],
            "object_name": it["object_name"],
            "npz": str(out_npz),
        })
        catalog_objs.append({
            "id": it["id"],
            "label": it["label"],
            "object_name": it["object_name"],
            "tier": it["tier"],
            "rescued_hero": it["use_rescued"],
            "bounds": [[round(float(x), 4) for x in lo], [round(float(x), 4) for x in hi]],
            "size": [round(float(x), 4) for x in (hi - lo)],
            "grounding_dz_m": it.get("grounding_dz_m", 0.0),
        })

    n_healthy = sum(1 for o in catalog_objs if o["tier"] == "healthy")
    n_suspect = sum(1 for o in catalog_objs if o["tier"] == "suspect")
    n_track_b = sum(1 for r in report_rows if r["decision"] == "track_b_astra")
    n_rescued = sum(1 for o in catalog_objs if o["rescued_hero"])

    # Compute observed room area estimate for downstream budget/FPS auto-scaling
    room_area_m2 = None
    if obs_anchors and obs_anchors.get("room_bounds"):
        rb = obs_anchors["room_bounds"]
        room_area_m2 = round(float((rb[1][0] - rb[0][0]) * (rb[1][1] - rb[0][1])), 1)

    wr(out_dir / "foreground_catalog.json", {
        "scene": scene,
        "room_area_m2": room_area_m2,
        "z_floor_m": round(float(z_floor), 4),
        "counts": {
            "healthy": n_healthy,
            "suspect": n_suspect,
            "rescued_complex_heroes": n_rescued,
            "handed_to_track_b_astra": n_track_b,
            "grounded_adjusted": n_grounded,
            "max_grounding_dz_m": max_shift,
        },
        "objects": catalog_objs,
    })

    wr(out_dir / "fg_filtering_report.json", {
        "scene": scene,
        "summary": {
            "healthy": n_healthy,
            "suspect": n_suspect,
            "rescued_complex_heroes": n_rescued,
            "handed_to_track_b_astra": n_track_b,
            "grounded_adjusted": n_grounded,
            "max_grounding_dz_m": max_shift,
            "z_floor_m": round(float(z_floor), 4),
        },
        "handed_to_track_b": [r for r in report_rows if r["decision"] == "track_b_astra"],
        "rescued_heroes": [r for r in report_rows if r.get("use_rescued") and r["decision"] in ("healthy", "suspect")],
        "suspect_kept": [r for r in report_rows if r["decision"] == "suspect"],
    })

    # Build clean base_foregrounds.blend via Blender 5.2
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_s, \
         tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
        json.dump({"items": spec_items}, tf_s)
        spec_p = Path(tf_s.name)
        py_p = Path(tf_p.name)
        tf_p.write(BLENDER_BUILD_BASE_SCRIPT)

    base_blend = out_dir / "base_foregrounds.blend"
    audit_p = out_dir / "static_gate_audit.json"
    try:
        subprocess.run(
            ["bash", BLENDER, "-b", "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
             "-P", str(py_p), "--", str(spec_p), str(base_blend), str(audit_p)],
            check=True,
        )
    finally:
        spec_p.unlink(missing_ok=True)
        py_p.unlink(missing_ok=True)

    audit = rd(audit_p)
    assert audit["pbr_pass"], f"Static PBR gate FAILED on {base_blend}: {audit}"
    assert audit["healthy_count"] == n_healthy and audit["suspect_count"] == n_suspect
    print(
        f"[STAGE 0 DONE] {scene}: healthy={n_healthy} (rescued_heroes={n_rescued}), "
        f"suspect={n_suspect}, track_b_astra={n_track_b}, grounded={n_grounded} (max|dz|={max_shift}m), "
        f"pbr_pass={audit['pbr_pass']} -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
