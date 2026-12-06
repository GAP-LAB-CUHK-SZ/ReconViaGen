#!/usr/bin/env python3
"""Universal, scene-agnostic prominent large-object discovery, survey summary,
and close-up witness A/B evaluation for Hybrid budget scaling (USD 3+).

Zero hardcoded object IDs, category hacks, or scene names:
  1. `prepare`: scans training-only masks, metric depth, `obs_anchors.json`, and
     `hybrid_manifest.json` to:
       - write `zones/survey_summary.json` (wall/floor/ceiling planes + per-zone
         anchor & foreground geometry specs so Turn 1 needs zero ad-hoc bash surveys),
       - identify `rescue_sam3d_candidates` (prominent non-planar broken/low-F2cm
         SAM3D foregrounds eligible for $0-API local full-res multi-pair rescue),
       - build `zones/hero_queue.json` + `zones/hero_crops/hero_<ID>.jpg` ranking
         the top screen-area-dominant non-shell objects across the room with
         explicit per-object API spend caps (`max_object_usd`) and 2-attempt stall
         limits so extra budget upgrades ALL major scene objects instead of
         dumping budget onto one asset.
  2. `eval`: renders a hero object's reserved training witness close-ups on GPU
     Cycles, checks physical support/attachment contact, and compares `[DSLR |
     Before | After]` on eroded interior silhouette, 5cm depth, and close-up PSNR.
"""
import argparse
import json
import math
import os
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import binary_erosion

SHELL_LABELS = {"wall", "floor", "ceiling", "ceiling_envelope", "remove"}
TRUE_ARCH_SKIP_RESCUE = {
    "wall", "floor", "ceiling", "ceiling_envelope", "curtain", "blinds",
    "window", "windowsill", "door", "doorframe", "cable duct", "pipe",
    "ceiling light", "column", "heater", "metal scaffold", "ceiling bracket",
}
TYPE_2_PARAMETRIC_LABELS = {
    "wall", "floor", "ceiling", "ceiling_envelope", "curtain", "blinds",
    "window", "windowsill", "door", "doorframe", "cable duct", "pipe",
    "ceiling light", "column", "heater", "metal scaffold", "ceiling bracket",
    "desk", "table", "office table", "rolling table", "storage cabinet",
    "file cabinet", "cabinet", "kitchen cabinet", "whiteboard",
    "mobile whiteboard", "rolling whiteboards", "ventilation pipe", "heat pipe",
    "bookshelf", "shelf", "counter", "bench", "sink", "refrigerator",
}
TYPE_1_COMPLEX_KEYWORDS = (
    "robot", "humanoid", "arm", "cnc", "3d printer", "chair", "stool", "sofa",
    "cloth", "pillow", "backpack", "bag", "plant", "organizer", "relief",
    "sculpture", "statue", "lamp", "vacuum", "tripod", "bike", "helmet",
    "equipment", "instrument", "panel", "notice board", "poster", "plank",
    "keyboard", "mouse", "bottle", "cup", "bowl", "shoe", "coat", "hanger",
)
TYPE_3_BOXY_KEYWORDS = (
    "server rack", "rolling cart", "tool cart", "cart", "rack", "support structure",
    "monitor", "pc", "computer", "printer", "cardboard box", "box", "crate", "bin",
    "trash", "microwave", "oven", "appliance",
)
BLENDER_DEFAULT = "/root/csz/yingbo/reconviagen-scene/outputs/scannetpp_demo_supervision_20261125/blender.sh"


def measure_geometry_and_texture(aid: int, anc: dict, inputs: Path, cams: dict, top_frames: list[str]) -> dict:
    """Compute universal training-only geometric complexity & RGB texture gradient energy."""
    obb_res_p90 = 0.0
    relief_std_m = 0.0
    t_ratio = 1.0
    cp = inputs / anc.get("cloud_path", f"obs_clouds/{aid}.npy")
    if cp.is_file():
        try:
            pts = np.load(cp)
            if len(pts) >= 30:
                if len(pts) > 2500:
                    pts = pts[::max(1, len(pts) // 2500)]
                mu = pts.mean(axis=0)
                xc = pts - mu
                evals, evecs = np.linalg.eigh(np.cov(xc.T))
                order = np.argsort(evals)[::-1]
                evals = np.maximum(evals[order], 1e-9)
                evecs = evecs[:, order]
                t_ratio = float(math.sqrt(evals[2] / evals[0]))
                proj = xc @ evecs
                p_lo = np.percentile(proj, 2, axis=0)
                p_hi = np.percentile(proj, 98, axis=0)
                # Distance of each observed point to nearest of the 6 fitted OBB faces
                d_faces = np.minimum(np.abs(proj - p_lo[None, :]), np.abs(p_hi[None, :] - proj))
                d_min = d_faces.min(axis=1)
                obb_res_p90 = float(np.percentile(d_min, 90))
                # For thin/board-like objects, measure 3D surface relief perpendicular to main plane
                relief_std_m = float(np.std(proj[:, 2]))
        except Exception:
            pass

    tex_grad = 0.0
    grads = []
    for fr in top_frames[:2]:
        c = cams.get(fr)
        if not c:
            continue
        ip = inputs / c["image_path"]
        mp = inputs / c["mask_path"]
        if not ip.is_file() or not mp.is_file():
            continue
        try:
            m_arr = np.asarray(Image.open(mp), dtype=np.int32) - 1 == aid
            if int(m_arr.sum()) < 200:
                continue
            ys, xs = np.where(m_arr)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            im = Image.open(ip).convert("L")
            if im.size != (m_arr.shape[1], m_arr.shape[0]):
                im = im.resize((m_arr.shape[1], m_arr.shape[0]), Image.Resampling.BILINEAR)
            crop = np.asarray(im, dtype=np.float32)[y0:y1, x0:x1]
            sub_m = binary_erosion(m_arr[y0:y1, x0:x1], iterations=2)
            if int(sub_m.sum()) < 80 or crop.shape[0] < 5 or crop.shape[1] < 5:
                continue
            gx = np.abs(np.diff(crop, axis=1))[:-1, :]
            gy = np.abs(np.diff(crop, axis=0))[:, :-1]
            gmag = np.hypot(gx, gy)
            valid_g = sub_m[:-1, :-1]
            if int(valid_g.sum()) >= 50:
                grads.append(float(np.mean(gmag[valid_g])))
        except Exception:
            pass
    if grads:
        tex_grad = float(np.mean(grads))

    return {
        "obb_res_p90_m": round(obb_res_p90, 4),
        "relief_std_m": round(relief_std_m, 4),
        "thickness_ratio": round(t_ratio, 4),
        "tex_grad_energy": round(tex_grad, 2),
    }


def classify_archetype_and_route(label: str, tier: str, f2: float | None, geom_tex: dict, budget: float) -> tuple[str, str]:
    """Budget-tiered universal A/B routing:
      - Type I (complex 3D / articulated / 3D relief / high-texture boards) -> Track A (in-house recon + multi-view texture)
      - Type II (large rectilinear architectural / parametric furniture)    -> Track B (Astra native Blender)
      - Type III (boxy equipment frames) -> Track A at <=$6; selective Track B frame upgrade at >=$10 if f2 < 0.40.
    """
    low = label.lower().strip()
    obb_r = float(geom_tex.get("obb_res_p90_m", 0.0))
    relief = float(geom_tex.get("relief_std_m", 0.0))
    t_rat = float(geom_tex.get("thickness_ratio", 1.0))
    t_grad = float(geom_tex.get("tex_grad_energy", 0.0))

    # Pure architectural / parametric furniture with no foreground mesh -> Track B
    if tier == "uninstalled_astra":
        if low in TYPE_2_PARAMETRIC_LABELS:
            return "type_2_parametric_arch_furn", "track_b_astra_parametric"
        # Thin decorative / 3D-relief boards with strong relief or texture stay flagged for texture-rich craft
        if t_rat < 0.12 and (relief >= 0.012 or t_grad >= 18.0):
            return "type_1_complex_or_relief", "track_b_textured_relief_panel"
        return "type_2_parametric_arch_furn", "track_b_astra_parametric"

    # Existing foreground meshes (healthy / suspect / broken_hidden):
    is_boxy_class = any(k in low for k in TYPE_3_BOXY_KEYWORDS)
    is_complex_class = any(k in low for k in TYPE_1_COMPLEX_KEYWORDS)
    is_relief_or_graphic_board = (t_rat < 0.14) and (relief >= 0.010 or t_grad >= 15.0)
    is_geom_complex = obb_r >= 0.042

    if is_complex_class or is_relief_or_graphic_board or (is_geom_complex and not is_boxy_class):
        return "type_1_complex_or_relief", "track_a_recon_texture"

    if is_boxy_class or low in TYPE_2_PARAMETRIC_LABELS:
        if budget <= 6.0:
            return "type_3_boxy_equipment_hybrid", "track_a_recon_texture"
        if tier in ("broken_hidden", "suspect") and (f2 is None or f2 < 0.40):
            return "type_3_boxy_equipment_hybrid", "track_b_selective_frame_upgrade"
        return "type_3_boxy_equipment_hybrid", "track_a_recon_texture"

    return "type_1_complex_or_relief", "track_a_recon_texture"


def rd(path: Path):
    return json.loads(path.read_text())


def wr(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def infer_support_mode(label: str, lo: list[float], hi: list[float], z_floor: float, z_ceil: float) -> str:
    low = label.lower()
    z0, z1 = float(lo[2]), float(hi[2])
    if any(k in low for k in ("ceiling", "chandelier", "duct", "gantry", "hoist", "overhead")):
        return "ceiling_mounted"
    if z1 >= z_ceil - 0.22 and z0 > z_floor + 1.25:
        return "ceiling_mounted"
    if z0 <= z_floor + 0.14:
        return "floor_standing"
    if any(k in low for k in ("poster", "board", "switch", "socket", "shelf", "curtain", "blinds", "window", "clock", "extinguisher")):
        return "wall_or_frame_mounted"
    if any(k in low for k in ("robot", "hoist", "suspended")) and z0 > z_floor + 0.14:
        return "suspended_or_stand_mounted"
    return "elevated_surface_or_mounted"


def choose_diverse_views(frame_areas: dict[str, int], cams: dict, center: np.ndarray, k: int, min_deg: float = 14.0) -> list[str]:
    if not frame_areas or k <= 0:
        return []
    dirs = {}
    for fr in frame_areas:
        vec = np.asarray(cams[fr]["c2w"], dtype=np.float64)[:3, 3] - center
        dirs[fr] = vec / max(float(np.linalg.norm(vec)), 1e-8)
    chosen: list[str] = []
    pool = set(frame_areas.keys())
    cos_lim = math.cos(math.radians(min_deg))
    while pool and len(chosen) < k:
        valid = [f for f in pool if all(float(dirs[f] @ dirs[g]) <= cos_lim for g in chosen)] if chosen else list(pool)
        if not valid:
            valid = list(pool)
        def sc(f):
            div = min((1.0 - float(dirs[f] @ dirs[g]) for g in chosen), default=1.0)
            return math.sqrt(float(frame_areas[f])) * (0.25 + 0.75 * min(1.0, div))
        best = max(sorted(valid), key=sc)
        chosen.append(best)
        pool.remove(best)
    return chosen


def render_hero_reference_board(
    inputs: Path,
    cams: dict,
    ident: int,
    label: str,
    ref_frames: list[str],
    meta_line: str,
    out_jpg: Path,
):
    tiles = []
    for fr in ref_frames[:3]:
        c = cams[fr]
        rgb = Image.open(inputs / c["image_path"]).convert("RGB")
        msk = np.asarray(Image.open(inputs / c["mask_path"]), dtype=np.int32) - 1 == ident
        if msk.shape[::-1] != rgb.size:
            msk_im = Image.fromarray((msk.astype(np.uint8) * 255)).resize(rgb.size, Image.Resampling.NEAREST)
            msk = np.asarray(msk_im) > 127
        ys, xs = np.where(msk)
        if len(xs) < 25:
            continue
        w, h = rgb.size
        pad = int(round(0.12 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)))
        box = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1))
        arr = np.asarray(rgb, dtype=np.float32)
        dimmed = arr.copy()
        dimmed[~msk] = dimmed[~msk] * 0.42 + 36.0
        crop = Image.fromarray(np.clip(dimmed, 0, 255).astype(np.uint8)).crop(box)
        tiles.append((fr, int(msk.sum()), crop))
    if not tiles:
        return None
    tw, th = 340, 300
    canvas = Image.new("RGB", (tw * len(tiles), th + 48), "#141821")
    dr = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    dr.text((8, 6), f"Hero #{ident} ({label}) | {meta_line}", fill="#fde047", font=font)
    for idx, (fr, px_n, crop) in enumerate(tiles):
        contained = ImageOps.contain(crop, (tw - 12, th - 26), method=Image.Resampling.LANCZOS)
        x0 = idx * tw + (tw - contained.width) // 2
        y0 = 26 + (th - 26 - contained.height) // 2
        canvas.paste(contained, (x0, y0))
        dr.text((idx * tw + 8, th + 26), f"{fr} ({px_n:,} mask px)", fill="#e2e8f0", font=font)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=88)
    return str(out_jpg)


def prepare(inputs: Path, zones_path: Path, budget: float, out_path: Path):
    cams = rd(inputs / "train_cameras.json")
    splits = rd(inputs / "eval_splits.json")
    plan = rd(zones_path)
    manifest = rd(inputs / "hybrid_manifest.json")
    obs = rd(inputs / "obs_anchors.json")
    room_summary = rd(inputs / "room_depth_summary.json") if (inputs / "room_depth_summary.json").is_file() else {}
    priors_path = zones_path.parent.parent / "material_inputs/object_color_priors.json"
    priors = rd(priors_path) if priors_path.is_file() else {}

    anc_by_id = {int(a["id"]): a for a in obs["anchors"]}
    fg_by_id = {int(r["id"]): r for r in manifest["foreground_objects"]}
    owner_zone = {}
    for z in plan["zones"]:
        for aid in z["owned_ids"]:
            owner_zone[int(aid)] = z["name"]

    rb = manifest["room_bounds"]
    z_floor = float(rb[0][2])
    z_ceil = float(rb[1][2])

    # 1. Measure exact screen-area prominence across full48 + per-frame unclipped mask areas across all train views
    px_full48 = Counter()
    tot_valid_px = 0
    for fr in splits["full48"]:
        mp = inputs / cams[fr]["mask_path"]
        ip = inputs / cams[fr]["image_path"]
        if not mp.is_file():
            continue
        m_arr = np.asarray(Image.open(mp), dtype=np.int32) - 1
        tot_valid_px += int(m_arr.size)
        ids, cnts = np.unique(m_arr[m_arr >= 0], return_counts=True)
        for iid, c in zip(ids, cnts):
            px_full48[int(iid)] += int(c)

    reserved_zone_witness = {f for z in plan["zones"] for f in z["witness"]}
    per_inst_views = defaultdict(dict)
    per_inst_unclipped = defaultdict(dict)
    for fr, cam in sorted(cams.items()):
        mp = inputs / cam["mask_path"]
        if not mp.is_file():
            continue
        m_arr = np.asarray(Image.open(mp), dtype=np.int32) - 1
        h, w = m_arr.shape
        ids, cnts = np.unique(m_arr[m_arr >= 0], return_counts=True)
        border_ids = set(np.unique(np.concatenate([m_arr[:3, :].ravel(), m_arr[-3:, :].ravel(), m_arr[:, :3].ravel(), m_arr[:, -3:].ravel()])))
        for iid, c in zip(ids, cnts):
            if int(c) >= 350:
                per_inst_views[int(iid)][fr] = int(c)
                if int(iid) not in border_ids and int(c) >= 900:
                    per_inst_unclipped[int(iid)][fr] = int(c)

    # 2. Rank all non-shell anchors by screen prominence & identify local SAM3D rescue candidates + Astra Hero Queue
    scored_objects = []
    rescue_candidates = []
    for aid, anc in sorted(anc_by_id.items()):
        label = str(anc.get("label", "")).strip()
        low = label.lower()
        if low in SHELL_LABELS:
            continue
        share = float(px_full48[aid]) / max(1, tot_valid_px)
        n_views = len(per_inst_views[aid])
        sz = [float(x) for x in anc.get("size", [0.0, 0.0, 0.0])]
        max_dim = max(sz) if sz else 0.0
        min_dim = min(sz) if sz else 0.0
        vol = sz[0] * sz[1] * sz[2] if len(sz) == 3 else 0.0
        if share < 0.0008 and max_dim < 0.45:
            continue

        fg = fg_by_id.get(aid)
        tier = fg["tier"] if fg else "uninstalled_astra"
        iou = float(fg["witness_iou"]) if fg else None
        f2 = float(fg["witness_depth_f_2cm"]) if fg else None
        fs = float(fg.get("witness_freespace_ok", 1.0)) if fg else None

        # Weight broken/uninstalled/suspect higher than already-healthy in-house objects
        need_mult = (
            1.45 if tier == "broken_hidden"
            else 1.25 if tier == "uninstalled_astra"
            else 1.20 if (tier == "suspect" and (f2 or 0.0) < 0.38)
            else 0.85 if tier == "suspect"
            else 0.55
        )
        prominence = share * (0.5 + 0.5 * min(1.0, n_views / 8.0)) * need_mult
        support_mode = infer_support_mode(label, anc["lo"], anc["hi"], z_floor, z_ceil)
        swatch = priors.get(str(aid), {}).get("dark_mid_light_srgb")
        top_fr = [f for f, _ in sorted(per_inst_views[aid].items(), key=lambda kv: -kv[1])[:2]]
        geom_tex = measure_geometry_and_texture(aid, anc, inputs, cams, top_fr)
        archetype, route = classify_archetype_and_route(label, tier, f2, geom_tex, budget)

        rec = {
            "id": aid,
            "label": label,
            "zone": owner_zone.get(aid, "zone_1"),
            "tier": tier,
            "archetype": archetype,
            "route": route,
            "geom_texture_signals": geom_tex,
            "screen_pixel_share": round(share, 5),
            "visible_train_views": n_views,
            "prominence_score": round(prominence, 6),
            "lo": [round(float(x), 3) for x in anc["lo"]],
            "hi": [round(float(x), 3) for x in anc["hi"]],
            "size": [round(float(x), 3) for x in sz],
            "center": [round(float(x), 3) for x in anc["center"]],
            "yaw_deg": (anc.get("obb") or {}).get("yaw_deg"),
            "support_mode": support_mode,
            "srgb_prior": swatch or anc.get("srgb"),
            "witness_iou": iou,
            "witness_depth_f_2cm": f2,
            "witness_freespace_ok": fs,
        }
        scored_objects.append(rec)

        # Check eligibility for $0-API local full-res multi-pair SAM3D rescue
        is_relief_board = (
            geom_tex["thickness_ratio"] < 0.14
            and (geom_tex["relief_std_m"] >= 0.010 or geom_tex["tex_grad_energy"] >= 15.0)
        )
        min_ratio_ok = (min_dim / max(max_dim, 1e-6)) >= (0.04 if is_relief_board else 0.10)
        if (
            fg is not None
            and low not in TRUE_ARCH_SKIP_RESCUE
            and route == "track_a_recon_texture"
            and tier in ("broken_hidden", "suspect")
            and ((f2 is not None and f2 < 0.38) or tier == "broken_hidden")
            and (share >= 0.0018 or (max_dim >= 0.45 and vol >= 0.05) or is_relief_board)
            and len(per_inst_unclipped[aid]) >= 5
            and max_dim > 0.18
            and min_ratio_ok
        ):
            rescue_candidates.append({
                **rec,
                "unclipped_views": len(per_inst_unclipped[aid]),
                "object_name": fg["object_name"],
                "clean_npz": fg["clean_npz"],
            })

    scored_objects.sort(key=lambda r: (-r["prominence_score"], r["id"]))
    rescue_candidates.sort(key=lambda r: (-r["prominence_score"], r["id"]))

    # Group sibling instances by category label so e.g. 5 curtains or 6 desks don't crowd out unique hero objects;
    # at most 2 standalone hero slots per label, with sibling IDs attached so 1 parametric helper upgrades the whole family!
    siblings_by_label = defaultdict(list)
    for r in scored_objects:
        siblings_by_label[r["label"].lower()].append(r["id"])

    diversified_heroes = []
    label_slot_counts = Counter()
    overflow_heroes = []
    for r in scored_objects:
        lk = r["label"].lower()
        if label_slot_counts[lk] < 2:
            label_slot_counts[lk] += 1
            diversified_heroes.append(r)
        else:
            overflow_heroes.append(r)
    diversified_heroes.extend(overflow_heroes)

    k_hero = 4 if budget <= 3.5 else (8 if budget <= 6.0 else (12 if budget <= 12.0 else 18))
    k_rescue = 4 if budget <= 3.5 else (7 if budget <= 6.0 else 8)
    max_obj_usd = round(min(1.60, max(0.32, 0.085 * float(budget))), 2)

    crops_dir = out_path.parent / "hero_crops"
    hero_queue = []
    for rank_idx, item in enumerate(diversified_heroes[:k_hero], start=1):
        aid = item["id"]
        center = np.asarray(item["center"], dtype=np.float64)
        all_v = per_inst_views[aid]
        # Prefer existing zone witness frames first for hero witness so zero extra training views are withheld unnecessarily
        wit_in_zone = {f: n for f, n in all_v.items() if f in reserved_zone_witness}
        witness = choose_diverse_views(wit_in_zone, cams, center, 3, min_deg=12.0)
        pool_non_wit = {f: n for f, n in all_v.items() if f not in witness and f not in reserved_zone_witness}
        if len(witness) < 2 and len(pool_non_wit) >= 4:
            extra_need = 2 - len(witness)
            extra_w = choose_diverse_views(pool_non_wit, cams, center, extra_need, min_deg=12.0)
            witness.extend(extra_w)
            for ef in extra_w:
                pool_non_wit.pop(ef, None)
        ref_frames = choose_diverse_views(pool_non_wit or all_v, cams, center, 4, min_deg=18.0)
        meta_s = f"zone={item['zone']} route={item['route']} area={item['screen_pixel_share']*100:.2f}% size={item['size']}m {item['support_mode']}"
        board_p = render_hero_reference_board(
            inputs, cams, aid, item["label"], ref_frames, meta_s, crops_dir / f"hero_{aid:04d}.jpg"
        )
        if item["route"] == "track_a_recon_texture":
            strategy = "track_a_keep_sam3d_body_and_texture_add_support_only"
        elif item["route"] == "track_b_selective_frame_upgrade":
            strategy = "track_b_rigid_frame_upgrade_keep_internals_ab"
        else:
            strategy = "track_b_rebuild_multipart_editable_pbr"
        sibs = [sid for sid in siblings_by_label[item["label"].lower()] if sid != aid][:8]
        hero_queue.append({
            "rank": rank_idx,
            **item,
            **({"sibling_ids_same_class": sibs} if sibs else {}),
            "strategy": strategy,
            "max_object_usd": max_obj_usd,
            "max_attempts": 2,
            "reference_frames": ref_frames,
            "witness_frames": witness,
            "reference_board": str(Path(board_p).relative_to(out_path.parent.parent)) if board_p else None,
        })

    # 3. Pre-compute structured survey_summary.json so Turn 1 needs zero exploratory python loops
    zone_summaries = []
    for z in plan["zones"]:
        z_ids = set(int(x) for x in z["owned_ids"])
        z_arch = []
        z_furn = []
        z_broken = []
        z_suspect = []
        for aid in sorted(z_ids):
            anc = anc_by_id.get(aid)
            if not anc or str(anc.get("label", "")).upper() == "REMOVE":
                continue
            fg = fg_by_id.get(aid)
            base_row = {
                "id": aid,
                "label": anc["label"],
                "lo": [round(float(x), 3) for x in anc["lo"]],
                "hi": [round(float(x), 3) for x in anc["hi"]],
                "size": [round(float(x), 3) for x in anc["size"]],
                "yaw": (anc.get("obb") or {}).get("yaw_deg"),
                "srgb": priors.get(str(aid), {}).get("dark_mid_light_srgb", [None, anc.get("srgb"), None])[1] or anc.get("srgb"),
            }
            if fg is None:
                if str(anc["label"]).lower() in {"wall", "floor", "ceiling", "ceiling_envelope", "column", "door", "doorframe", "window", "windowsill", "blinds"}:
                    z_arch.append(base_row)
                else:
                    z_furn.append(base_row)
            elif fg["tier"] == "broken_hidden":
                z_broken.append({**base_row, "reason": fg["tier_reason"]})
            elif fg["tier"] == "suspect":
                z_suspect.append({**base_row, "object_name": fg["object_name"], "iou": fg["witness_iou"], "f2cm": fg["witness_depth_f_2cm"]})
        zone_summaries.append({
            "zone": z["name"],
            "bounds": z["bounds"],
            "train_frames": z["train"],
            "witness_frames_count": len(z["witness"]),
            "uninstalled_arch": z_arch,
            "uninstalled_furniture_mep": z_furn,
            "must_rebuild_broken_fg": z_broken,
            "suspect_fg": z_suspect,
        })

    survey = {
        "scene": manifest["scene"],
        "room_bounds": rb,
        "plane_peaks_xyz_m": room_summary.get("plane_peaks_xyz_m"),
        "z_floor_m": round(z_floor, 3),
        "z_ceiling_m": round(z_ceil, 3),
        "counts": manifest["counts"],
        "zones": zone_summaries,
    }
    wr(out_path.parent / "survey_summary.json", survey)

    type_1_ids = sorted(int(r["id"]) for r in scored_objects if r["archetype"] == "type_1_complex_or_relief")
    track_a_protected_ids = sorted(
        int(r["id"]) for r in scored_objects
        if r["route"] == "track_a_recon_texture" and r["tier"] != "uninstalled_astra"
    )
    payload = {
        "scene": manifest["scene"],
        "budget_usd": budget,
        "max_object_usd": max_obj_usd,
        "max_attempts_per_object": 2,
        "type_1_complex_ids": type_1_ids,
        "track_a_protected_ids": track_a_protected_ids,
        "rescue_sam3d_candidates": rescue_candidates[:k_rescue],
        "hero_queue": hero_queue,
    }
    wr(out_path, payload)
    return payload


BLENDER_HERO_EVAL = r"""
import bpy, json, math, re, sys
import numpy as np
from mathutils import Matrix, Vector
from pathlib import Path

args = sys.argv[sys.argv.index('--') + 1:]
cfg = json.loads(Path(args[0]).read_text())
out_dir = Path(cfg['out_dir'])
out_dir.mkdir(parents=True, exist_ok=True)
target_id = int(cfg['target_id'])

sc = bpy.context.scene
if not sc.camera:
    cd = bpy.data.cameras.new('hero_cam')
    sc.camera = bpy.data.objects.new('hero_cam', cd)
    sc.collection.objects.link(sc.camera)
sc.render.engine = 'CYCLES'
sc.cycles.samples = int(cfg.get('samples', 20))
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

def is_target(ob):
    if ob.hide_render or ob.type != 'MESH':
        return False
    if ob.get('anchor_id') == target_id or ob.get('instance_id') == target_id:
        return True
    return bool(re.match(rf'^(?:inhouse/\w+_|Astra/|Support/)?0*{target_id}(?:[ _]|$)', ob.name))

target_objs = [o for o in sc.objects if is_target(o)]
prev_vp = []
for o in sc.objects:
    if o.hide_render and not o.hide_viewport:
        prev_vp.append(o)
        o.hide_viewport = True
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()

# Check downward support gap excluding own assembly
support_gap_m = None
if target_objs:
    all_pts = []
    target_names = {o.name for o in target_objs}
    for o in target_objs:
        all_pts.extend([o.matrix_world @ Vector(c) for c in o.bound_box])
    min_z = min(p.z for p in all_pts)
    xs = sorted([p.x for p in all_pts])
    ys = sorted([p.y for p in all_pts])
    sample_xy = [(xs[0]*0.7+xs[-1]*0.3, ys[0]*0.7+ys[-1]*0.3),
                 (xs[0]*0.3+xs[-1]*0.7, ys[0]*0.7+ys[-1]*0.3),
                 (xs[0]*0.7+xs[-1]*0.3, ys[0]*0.3+ys[-1]*0.7),
                 (xs[0]*0.3+xs[-1]*0.7, ys[0]*0.3+ys[-1]*0.7),
                 (0.5*(xs[0]+xs[-1]), 0.5*(ys[0]+ys[-1]))]
    gaps = []
    for sx, sy in sample_xy:
        orig = Vector((sx, sy, min_z + 0.04))
        for _ in range(6):
            ok, pos, _, _, hit_o, _ = sc.ray_cast(deps, orig, Vector((0, 0, -1)), distance=3.0)
            if not ok or hit_o is None:
                break
            if hit_o.name in target_names:
                orig = pos + Vector((0, 0, -0.005))
                continue
            gaps.append(float(min_z - pos.z))
            break
    if gaps:
        support_gap_m = round(float(min(gaps, key=lambda g: abs(g))), 4)

w = int(cfg['width'])
ray_depths = {}
ray_hits = {}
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
    sc.render.filepath = str(out_dir / f'{fr}.png')
    bpy.ops.render.render(write_still=True)

    # Raycast inside expanded ROI at half width for exact silhouette/depth
    dw = max(160, w // 2)
    dh = max(1, int(round(h0 * dw / float(w0))))
    K = np.diag([dw / float(w0), dh / float(h0), 1.0]) @ np.asarray(k, dtype=np.float64)
    pose = np.asarray(c['c2w'], dtype=np.float64)
    orig = Vector(pose[:3, 3])
    fwd = pose[:3, 2]
    uu, vv = np.meshgrid(np.arange(dw) + 0.5, np.arange(dh) + 0.5)
    rays = np.stack(((uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)), axis=-1)
    rays = rays.reshape(-1, 3) @ pose[:3, :3].T
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-9)
    dep = np.full(len(rays), np.inf, dtype=np.float32)
    hit_t = np.zeros(len(rays), dtype=np.uint8)
    t_names = {o.name for o in target_objs}
    for i in range(len(rays)):
        ok, pos, _, _, hit_o, _ = sc.ray_cast(deps, orig, Vector(rays[i]), distance=35.0)
        if ok and hit_o is not None:
            z = float((np.asarray(pos) - pose[:3, 3]) @ fwd)
            if z > 0.05:
                dep[i] = z
                if hit_o.name in t_names:
                    hit_t[i] = 1
    ray_depths[fr] = dep.reshape(dh, dw)
    ray_hits[fr] = hit_t.reshape(dh, dw)

for o in prev_vp:
    o.hide_viewport = False
(out_dir / '_meta.json').write_text(json.dumps({
    'target_objects': [o.name for o in target_objs],
    'n_target_objects': len(target_objs),
    'support_gap_m': support_gap_m,
}))
np.savez_compressed(out_dir / '_rays.npz', **{f'd_{k}': v for k, v in ray_depths.items()}, **{f'h_{k}': v for k, v in ray_hits.items()})
"""


def eval_hero(candidate: Path, ident: int, work_dir: Path, out_dir: Path, before: Path | None = None, width: int = 876):
    inputs = (work_dir / "inputs").resolve()
    queue_data = rd(work_dir / "zones/hero_queue.json")
    cams = rd(inputs / "train_cameras.json")
    item = next((r for r in queue_data["hero_queue"] if int(r["id"]) == int(ident)), None)
    if item is None:
        # Fallback: pick up to 3 diverse views from train_cameras where mask exists
        obs = {int(a["id"]): a for a in rd(inputs / "obs_anchors.json")["anchors"]}
        if ident not in obs:
            raise ValueError(f"Unknown instance id={ident}")
        anc = obs[ident]
        f_areas = {}
        for fr, c in cams.items():
            m = np.asarray(Image.open(inputs / c["mask_path"]), dtype=np.int32) - 1 == ident
            if m.sum() >= 350:
                f_areas[fr] = int(m.sum())
        w_frames = choose_diverse_views(f_areas, cams, np.asarray(anc["center"]), 3)
        label = anc["label"]
        support_mode = "unknown"
    else:
        w_frames = item["witness_frames"] or item["reference_frames"][:3]
        label = item["label"]
        support_mode = item["support_mode"]

    if not w_frames:
        raise ValueError(f"No witness frames available for id={ident}")

    cam_recs = [cams[f] for f in w_frames if f in cams]
    blender = os.environ.get("BLENDER", BLENDER_DEFAULT)

    def run_one(blend_p: Path, sub_out: Path):
        sub_out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "cfg.json"
            sc_p = Path(td) / "eval_hero.py"
            cfg_p.write_text(json.dumps({
                "target_id": ident,
                "cameras": cam_recs,
                "out_dir": str(sub_out),
                "width": width,
                "samples": 20,
            }))
            sc_p.write_text(BLENDER_HERO_EVAL)
            subprocess.run(
                ["bash", blender, "-b", "-t", "4", "--disable-autoexec", str(blend_p),
                 "--python-exit-code", "1", "-P", str(sc_p), "--", str(cfg_p)],
                check=True, capture_output=True, text=True, timeout=360,
            )
        meta = rd(sub_out / "_meta.json")
        rays = np.load(sub_out / "_rays.npz")
        stats = {}
        for c in cam_recs:
            fr = c["frame"]
            pr = np.asarray(Image.open(sub_out / f"{fr}.png").convert("RGB"), dtype=np.float32)
            rh, rw = pr.shape[:2]
            gt = np.asarray(Image.open(inputs / c["image_path"]).convert("RGB").resize((rw, rh), Image.Resampling.LANCZOS), dtype=np.float32)
            m_raw = np.asarray(Image.open(inputs / c["mask_path"]), dtype=np.int32) - 1 == ident
            m_rgb = np.asarray(Image.fromarray(m_raw.astype(np.uint8) * 255).resize((rw, rh), Image.Resampling.NEAREST)) > 127
            val_rgb = binary_erosion(m_rgb & (gt.max(axis=2) > 2))
            if not val_rgb.any():
                val_rgb = m_rgb & (gt.max(axis=2) > 2)
            mse = float(np.mean(((pr[val_rgb] - gt[val_rgb]) / 255.0) ** 2)) if val_rgb.any() else 1.0
            psnr = float(-10.0 * math.log10(max(mse, 1e-8)))

            dep_pr = rays[f"d_{fr}"]
            hit_pr = rays[f"h_{fr}"] > 0
            dh, dw = dep_pr.shape
            gt_d_raw = np.asarray(Image.open(inputs / c["depth_path"]), dtype=np.float32) * 0.001
            gt_d = np.asarray(Image.fromarray(gt_d_raw).resize((dw, dh), Image.Resampling.NEAREST))
            m_d = np.asarray(Image.fromarray(m_raw.astype(np.uint8) * 255).resize((dw, dh), Image.Resampling.NEAREST)) > 127
            iou = float((m_d & hit_pr).sum() / max(1, (m_d | hit_pr).sum()))
            d5 = float(((np.abs(dep_pr - gt_d) <= 0.05) & m_d & (gt_d > 0.08)).sum() / max(1, (m_d & (gt_d > 0.08)).sum()))
            stats[fr] = {"psnr_db": round(psnr, 3), "iou": round(iou, 3), "depth_5cm_pct": round(100.0 * d5, 2)}
        rays.close()
        (sub_out / "_rays.npz").unlink(missing_ok=True)
        return meta, stats

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if before is None and (work_dir / "scene.blend").is_file() and candidate.resolve() != (work_dir / "scene.blend").resolve():
        before = work_dir / "scene.blend"

    aft_meta, aft_stats = run_one(candidate.resolve(), out_dir / "after")
    bef_meta, bef_stats = (run_one(before.resolve(), out_dir / "before") if (before and before.is_file()) else (None, None))

    # Render side-by-side close-up comparison board
    cols = 3 if bef_stats else 2
    tw, th = 280, 260
    board = Image.new("RGB", (cols * tw, len(cam_recs) * th + 34), "#141821")
    dr = ImageDraw.Draw(board)
    font = ImageFont.load_default()
    hdrs = ["DSLR Reference", "Before (Current Best)", "After (Candidate)"] if bef_stats else ["DSLR Reference", "Candidate"]
    for ci, htxt in enumerate(hdrs):
        dr.text((ci * tw + 8, 8), htxt, fill="#fde047", font=font)

    for ri, c in enumerate(cam_recs):
        fr = c["frame"]
        aft_im = Image.open(out_dir / "after" / f"{fr}.png").convert("RGB")
        gt_im = Image.open(inputs / c["image_path"]).convert("RGB").resize(aft_im.size, Image.Resampling.LANCZOS)
        m_raw = np.asarray(Image.open(inputs / c["mask_path"]), dtype=np.int32) - 1 == ident
        m_rgb = np.asarray(Image.fromarray(m_raw.astype(np.uint8) * 255).resize(aft_im.size, Image.Resampling.NEAREST)) > 127
        ys, xs = np.where(m_rgb)
        if len(xs) >= 10:
            pad = int(round(0.10 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)))
            box = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(aft_im.width, int(xs.max()) + pad + 1), min(aft_im.height, int(ys.max()) + pad + 1))
        else:
            box = (0, 0, aft_im.width, aft_im.height)
        panels = [(gt_im, f"{fr} GT")]
        if bef_stats:
            bs = bef_stats[fr]
            panels.append((Image.open(out_dir / "before" / f"{fr}.png").convert("RGB"), f"{bs['psnr_db']:.2f}dB IoU={bs['iou']:.2f} d5={bs['depth_5cm_pct']:.0f}%"))
        as_ = aft_stats[fr]
        panels.append((aft_im, f"{as_['psnr_db']:.2f}dB IoU={as_['iou']:.2f} d5={as_['depth_5cm_pct']:.0f}%"))
        for ci, (pim, cap) in enumerate(panels):
            tile = ImageOps.contain(pim.crop(box), (tw - 10, th - 26), method=Image.Resampling.LANCZOS)
            board.paste(tile, (ci * tw + (tw - tile.width) // 2, 34 + ri * th + (th - 26 - tile.height) // 2))
            dr.text((ci * tw + 8, 34 + ri * th + th - 20), cap, fill="#e2e8f0", font=font)
    board_path = out_dir / f"compare_hero_{ident:04d}.jpg"
    board.save(board_path, quality=90)

    aft_mean = {k: round(float(np.mean([v[k] for v in aft_stats.values()])), 3) for k in ("psnr_db", "iou", "depth_5cm_pct")}
    bef_mean = {k: round(float(np.mean([v[k] for v in bef_stats.values()])), 3) for k in ("psnr_db", "iou", "depth_5cm_pct")} if bef_stats else None

    decision = "INSPECTED"
    if bef_mean:
        gain_psnr = aft_mean["psnr_db"] - bef_mean["psnr_db"]
        gain_d5 = aft_mean["depth_5cm_pct"] - bef_mean["depth_5cm_pct"]
        floating_bad = support_mode == "floor_standing" and aft_meta["support_gap_m"] is not None and aft_meta["support_gap_m"] > 0.04
        if not floating_bad and (gain_psnr >= 0.08 or (gain_psnr >= -0.05 and gain_d5 >= 2.5)):
            decision = "ACCEPT_HERO_CANDIDATE"
        else:
            decision = "KEEP_PREVIOUS_OR_REVISE"

    report = {
        "id": ident,
        "label": label,
        "support_mode": support_mode,
        "target_objects": aft_meta["target_objects"],
        "support_gap_m": aft_meta["support_gap_m"],
        "before_mean": bef_mean,
        "after_mean": aft_mean,
        "per_frame_before": bef_stats,
        "per_frame_after": aft_stats,
        "decision": decision,
        "board": str(board_path),
    }
    wr(out_dir / "hero_eval.json", report)
    print(f"=== HERO CHECK #{ident} ({label}) => {decision} ===")
    if bef_mean:
        print(f"  Before: PSNR={bef_mean['psnr_db']:.2f}dB | IoU={bef_mean['iou']:.3f} | Depth5cm={bef_mean['depth_5cm_pct']:.1f}%")
    print(f"  After : PSNR={aft_mean['psnr_db']:.2f}dB | IoU={aft_mean['iou']:.3f} | Depth5cm={aft_mean['depth_5cm_pct']:.1f}% | support_gap={aft_meta['support_gap_m']}m")
    print(f"  Board : {board_path}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="action", required=True)

    p_prep = subs.add_parser("prepare")
    p_prep.add_argument("--inputs", type=Path, required=True)
    p_prep.add_argument("--zones", type=Path, required=True)
    p_prep.add_argument("--budget", type=float, required=True)
    p_prep.add_argument("--out", type=Path, required=True)

    p_eval = subs.add_parser("eval")
    p_eval.add_argument("candidate", type=Path)
    p_eval.add_argument("--id", type=int, required=True)
    p_eval.add_argument("--before", type=Path, default=None)
    p_eval.add_argument("--work", type=Path, default=Path("."))
    p_eval.add_argument("--out", type=Path, required=True)
    p_eval.add_argument("--width", type=int, default=876)

    args = ap.parse_args()
    if args.action == "prepare":
        prepare(args.inputs.resolve(), args.zones.resolve(), args.budget, args.out.resolve())
    else:
        eval_hero(args.candidate, args.id, args.work.resolve(), args.out, args.before, args.width)


if __name__ == "__main__":
    main()
