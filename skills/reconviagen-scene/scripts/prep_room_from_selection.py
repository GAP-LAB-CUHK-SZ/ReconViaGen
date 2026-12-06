"""Generalized GT-3D-free room prep from 8-signal seed_selection.json (+ optional refined_manifest.json).

Works identically for ScanNet++, Ropedia-Xperience-2, and custom RGB-D indoor scenes:
  - Reads ONLY observation-derived `obs_anchors.json` (NEVER GT 3D `raw_arch_anchors.json`).
  - Auto-excludes planar architectural/cabinet categories (built cleanly by metered Astra) and broken
    foregrounds (`selection_score < 0.45`, `witness_iou < 0.25`, or `SEVERE_BLOAT_CLUSTER` unless
    superseded by `refined_manifest.json`).
  - Deduplicates overlapping SAM3 foreground meshes (3D bbox IoU >= 0.35 or containment >= 0.65)
    keeping the higher 8-signal score so meshes never z-fight in Blender.
  - Writes `foreground_manifest.json` (`format: "npz_world"`), `fg_clearance.json`, `obs_anchors.json`,
    `billing.json` (using `_paths.get_astra_config()`), and review/detail photo boards ready for `run_from_scratch.py`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SK = Path(__file__).resolve().parent
if str(SK) not in sys.path:
    sys.path.insert(0, str(SK))
from _paths import get_astra_config

PLANAR_ASTRA_LABELS = {
    "cabinet", "kitchen cabinet", "laboratory cabinet", "bathroom cabinet", "wall cabinet",
    "base cabinet", "storage cabinet", "file cabinet", "server rack",
    "shelf", "bookshelf", "wardrobe", "closet", "counter", "countertop",
    "kitchen counter", "sink", "basin", "bathtub", "ceiling light", "ceiling lamp",
    "door", "doorframe", "window", "mirror", "curtain", "blinds", "radiator", "heater",
    "desk", "office table", "dining table", "conference table", "rolling table", "table",
    "wooden plank", "wooden panel", "notice board", "cable duct", "electrical panel",
    "pipe", "heat pipe", "ventilation pipe", "column", "wall", "floor", "ceiling",
}


def box_overlap_metrics(b1, b2):
    lo1, hi1 = np.asarray(b1[0], float), np.asarray(b1[1], float)
    lo2, hi2 = np.asarray(b2[0], float), np.asarray(b2[1], float)
    inter = np.maximum(0.0, np.minimum(hi1, hi2) - np.maximum(lo1, lo2))
    vi = float(np.prod(inter))
    v1 = max(1e-6, float(np.prod(np.maximum(hi1 - lo1, 1e-3))))
    v2 = max(1e-6, float(np.prod(np.maximum(hi2 - lo2, 1e-3))))
    iou = vi / max(1e-9, v1 + v2 - vi)
    contain = vi / min(v1, v2)
    return iou, contain


def make_photo_board(ev_dir: Path, cams: list, out_path: Path):
    cams = cams[:6]
    if not cams:
        return
    im0 = Image.open(ev_dir / f"{cams[0]['frame']}.jpg")
    portrait = im0.height > im0.width
    cols = 3 if len(cams) >= 5 else 2
    tw, th = ((300, 400) if cols == 3 else (360, 480)) if portrait else ((380, 254) if cols == 3 else (480, 320))
    pad, bar = 8, 22
    rows = (len(cams) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + bar) + (rows + 1) * pad), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    for i, c in enumerate(cams):
        r, col = divmod(i, cols)
        x = pad + col * (tw + pad)
        y = pad + r * (th + bar + pad)
        im = Image.open(ev_dir / f"{c['frame']}.jpg").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + bar))
        c2w = np.asarray(c["c2w"], float)
        pos = np.round(c2w[:3, 3], 2).tolist()
        fwd = np.round(c2w[:3, 2], 2).tolist()
        draw.text((x + 4, y + 3), f"{c['frame']} p={pos} f={fwd}", fill=(230, 232, 236))
    canvas.save(out_path, quality=91)


def make_paginated_photo_boards(ev_dir: Path, all_cams: list, rdir: Path, max_per_board: int = 6) -> list:
    """Paginate ALL adaptive review+detail cameras into crisp <=6-view boards (stage-a-photos-01.jpg, ...)."""
    for old in rdir.glob("stage-a-photos-[0-9][0-9].jpg"):
        old.unlink()
    out_paths = []
    for idx in range(0, len(all_cams), max_per_board):
        chunk = all_cams[idx:idx + max_per_board]
        p = rdir / f"stage-a-photos-{idx // max_per_board + 1:02d}.jpg"
        make_photo_board(ev_dir, chunk, p)
        out_paths.append(p)
    return out_paths


def make_topdown_depth_map(
    obs_dir: Path,
    obs_anc: dict,
    kept_fg: list,
    out_path: Path,
    crop_bounds: list = None,
    only_frames: set = None,
    only_anchor_ids: set = None,
    zone_info: dict = None,
    title_prefix: str = "GT-3D-Free Metric Top-Down (0.5m)",
):
    """Render a crisp two-slice GT-3D-free metric top-down (X, Y) floorplan map from training depth + obs_anchors."""
    rb = crop_bounds if (crop_bounds and len(crop_bounds) == 2) else obs_anc.get("room_bounds")
    if not rb or len(rb) != 2:
        return
    rlo, rhi = np.asarray(rb[0], float), np.asarray(rb[1], float)
    pad_m = 0.45
    x0, x1 = float(rlo[0] - pad_m), float(rhi[0] + pad_m)
    y0, y1 = float(rlo[1] - pad_m), float(rhi[1] + pad_m)
    span_x, span_y = max(1.0, x1 - x0), max(1.0, y1 - y0)
    scale = min(920.0 / span_x, 920.0 / span_y)
    W_img = int(round(span_x * scale)) + 90
    H_img = int(round(span_y * scale)) + 90
    ox, oy = 52, 36

    def w2p(wx, wy):
        px = int(round(ox + (wx - x0) * scale))
        py = int(round(oy + (y1 - wy) * scale))
        return px, py

    canvas = Image.new("RGB", (W_img, H_img), (18, 20, 24))
    arr = np.asarray(canvas).copy()

    # Layer 1: Direct training depth backprojection (wall slice 1.15..2.35m in slate gray + furniture slice 0.35..0.95m in steel blue)
    proj_dir = obs_dir / "projection"
    all_cams = []
    for sp in ("review.json", "detail.json"):
        sp_p = obs_dir / sp
        if sp_p.exists():
            all_cams.extend(json.loads(sp_p.read_text()))
    draw_cams = [c for c in all_cams if (only_frames is None or c["frame"] in only_frames)]
    if proj_dir.is_dir() and draw_cams:
        for c in draw_cams:
            dp = proj_dir / f"{c['frame']}-z.png"
            if not dp.exists():
                continue
            dep = np.asarray(Image.open(dp), dtype=np.float32) * 0.001
            ph, pw = dep.shape[:2]
            K_ev = np.asarray(c["K"], dtype=np.float64)
            sx, sy = pw / max(1.0, float(c["width"])), ph / max(1.0, float(c["height"]))
            fx, fy, cx, cy = K_ev[0, 0] * sx, K_ev[1, 1] * sy, K_ev[0, 2] * sx, K_ev[1, 2] * sy
            step = max(3, min(pw, ph) // 140)
            z = dep[::step, ::step]
            ys_i, xs_i = np.where((z > 0.30) & (z < 7.5))
            if len(xs_i) < 30:
                continue
            xs = (xs_i * step).astype(np.float64)
            ys = (ys_i * step).astype(np.float64)
            zs = z[ys_i, xs_i].astype(np.float64)
            pc = np.stack([(xs - cx) * zs / fx, (ys - cy) * zs / fy, zs], axis=1)
            C = np.asarray(c["c2w"], dtype=np.float64)
            pw_pts = pc @ C[:3, :3].T + C[:3, 3]
            # Wall slice (1.15m .. 2.35m)
            wm = (pw_pts[:, 2] >= 1.15) & (pw_pts[:, 2] <= 2.35)
            if wm.any():
                pxs = np.rint(ox + (pw_pts[wm, 0] - x0) * scale).astype(int)
                pys = np.rint(oy + (y1 - pw_pts[wm, 1]) * scale).astype(int)
                ok = (pxs >= 0) & (pxs < W_img) & (pys >= 0) & (pys < H_img)
                arr[pys[ok], pxs[ok]] = [95, 102, 118]
            # Tabletop / furniture slice (0.35m .. 0.92m)
            fm = (pw_pts[:, 2] >= 0.35) & (pw_pts[:, 2] <= 0.92)
            if fm.any():
                pxs = np.rint(ox + (pw_pts[fm, 0] - x0) * scale).astype(int)
                pys = np.rint(oy + (y1 - pw_pts[fm, 1]) * scale).astype(int)
                ok = (pxs >= 0) & (pxs < W_img) & (pys >= 0) & (pys < H_img)
                arr[pys[ok], pxs[ok]] = [72, 138, 178]
    else:
        for fp in sorted((obs_dir / "instances").glob("*/fused.npz")):
            try:
                pts = np.load(fp)["points"]
            except Exception:
                continue
            if len(pts) == 0:
                continue
            xs = np.rint(ox + (pts[:, 0] - x0) * scale).astype(int)
            ys = np.rint(oy + (y1 - pts[:, 1]) * scale).astype(int)
            ok = (xs >= 0) & (xs < W_img) & (ys >= 0) & (ys < H_img)
            arr[ys[ok], xs[ok]] = [75, 115, 145]

    canvas = Image.fromarray(arr)
    dr = ImageDraw.Draw(canvas)

    # 0.5m (or 1.0m on very large maps) metric grid lines & axis ticks
    step_g = 1.0 if max(span_x, span_y) > 12.0 else 0.5
    gx = np.floor(x0 / step_g) * step_g
    while gx <= x1 + 1e-6:
        px, _ = w2p(gx, y0)
        is_int = abs(gx - round(gx)) < 1e-3
        col = (68, 72, 82) if is_int else (38, 40, 46)
        dr.line([(px, oy), (px, oy + int(round(span_y * scale)))], fill=col, width=1)
        if is_int and (max(span_x, span_y) <= 12.0 or int(round(gx)) % 2 == 0):
            dr.text((px - 10, H_img - 28), f"X={gx:.0f}m", fill=(210, 214, 222))
        gx += step_g
    gy = np.floor(y0 / step_g) * step_g
    while gy <= y1 + 1e-6:
        _, py = w2p(x0, gy)
        is_int = abs(gy - round(gy)) < 1e-3
        col = (68, 72, 82) if is_int else (38, 40, 46)
        dr.line([(ox, py), (ox + int(round(span_x * scale)), py)], fill=col, width=1)
        if is_int and (max(span_x, span_y) <= 12.0 or int(round(gy)) % 2 == 0):
            dr.text((4, py - 6), f"Y={gy:.0f}", fill=(210, 214, 222))
        gy += step_g

    # Room/zone bounds rectangle (cyan)
    p_tl, p_br = w2p(rlo[0], rhi[1]), w2p(rhi[0], rlo[1])
    dr.rectangle([p_tl, p_br], outline=(80, 220, 240), width=2)

    # Optional zone divider overlays on global map (magenta)
    if zone_info and zone_info.get("zones"):
        for z in zone_info["zones"]:
            zlo, zhi = z["bounds"][0], z["bounds"][1]
            ztl, zbr = w2p(zlo[0], zhi[1]), w2p(zhi[0], zlo[1])
            dr.rectangle([ztl, zbr], outline=(235, 110, 235), width=2)
            dr.text((ztl[0] + 6, ztl[1] + 6), f"{z['name']} ({z['area_m2']}m^2)", fill=(245, 150, 245))

    kept_ids = {int(it["id"]) for it in kept_fg}
    # Draw deduplicated observation anchors: orange = Astra (desks/tables/cabinets/fixtures), green = kept in-house FG
    for a in obs_anc.get("anchors", []):
        lab = str(a.get("label", ""))
        if lab in ("floor", "ceiling", "ceiling_envelope", "wall"):
            continue
        aid = int(a["id"])
        if only_anchor_ids is not None and aid not in only_anchor_ids:
            continue
        lo, hi = a["lo"], a["hi"]
        # Skip high ceiling-mounted pipes/lights/trusses (lo_z >= 2.15m) so floor-level top-down maps stay crisp!
        if (aid not in kept_ids) and (float(lo[2]) >= 2.15 or any(w in lab.lower() for w in ("ceiling light", "ceiling lamp", "cable duct", "pipe", "truss"))):
            continue
        if crop_bounds is not None and (hi[0] < rlo[0] - 0.5 or lo[0] > rhi[0] + 0.5 or hi[1] < rlo[1] - 0.5 or lo[1] > rhi[1] + 0.5):
            continue
        tl, br = w2p(lo[0], hi[1]), w2p(hi[0], lo[1])
        is_kept = aid in kept_ids
        col = (85, 225, 130) if is_kept else (255, 175, 75)
        dr.rectangle([tl, br], outline=col, width=2)
        if only_anchor_ids is not None or max(span_x, span_y) <= 10.0 or (hi[0] - lo[0]) * (hi[1] - lo[1]) >= 0.30:
            dr.text((tl[0] + 2, tl[1] + 2), f"{aid}:{lab[:11]}", fill=col)

    # Draw NBV camera positions & viewing arrows (yellow)
    for c in draw_cams:
        c2w = np.asarray(c["c2w"], float)
        px, py = w2p(c2w[0, 3], c2w[1, 3])
        tx, ty = w2p(c2w[0, 3] + 0.45 * c2w[0, 2], c2w[1, 3] + 0.45 * c2w[1, 2])
        dr.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 235, 90))
        dr.line([(px, py), (tx, ty)], fill=(255, 235, 90), width=2)

    dr.text((10, 8), f"{title_prefix} | Gray=Walls Blue=Tables Cyan=Bounds Green=FG Orange=Astra Yellow=NBV Cams", fill=(240, 242, 248))
    canvas.save(out_path, quality=92)


def try_clone_verified_chair(target_id: int, target_label: str, obs_dir: Path, verified_chairs: list, out_dir: Path):
    """Gravity-locked (+Z up) template alignment of a verified n032000_s020000 chair onto an occluded chair's observed depth cloud.

    Strictly GT-3D-free: uses ONLY the room's own verified n032000_s020000 chair mesh + target's training
    depth fused.npz. Accepted ONLY when observed point-to-mesh F@3cm >= 0.45 and dimensions match!
    """
    from scipy.spatial import cKDTree
    fused_p = obs_dir / "instances" / str(target_id) / "fused.npz"
    if not fused_p.exists() or not verified_chairs:
        return None
    pts = np.load(fused_p)["points"].astype(np.float64)
    if len(pts) < 40:
        return None
    t_lo, t_hi = np.percentile(pts, 3, axis=0), np.percentile(pts, 97, axis=0)
    t_sz = t_hi - t_lo
    if float(t_hi[2]) < 0.55 or float(t_hi[2]) > 1.25 or float(max(t_sz[0], t_sz[1])) > 1.15:
        return None

    # Pick highest-scoring verified chair template whose height matches within 25%
    best_tpl = None
    for vc in sorted(verified_chairs, key=lambda x: -(x["score"] + 0.5 * x.get("witness_depth_f_2cm", 0.0))):
        v_sz = np.asarray(vc["bounds"][1], float) - np.asarray(vc["bounds"][0], float)
        if abs(v_sz[2] - float(t_hi[2])) / max(0.4, v_sz[2]) <= 0.25:
            best_tpl = vc
            break
    if best_tpl is None:
        return None

    d_tpl = np.load(best_tpl["npz"])
    v0 = d_tpl["v"].astype(np.float64)
    f0 = d_tpl["f"]
    c0 = d_tpl["c"] if "c" in d_tpl else None
    v0_ctr = np.array([0.5 * (v0[:, 0].min() + v0[:, 0].max()), 0.5 * (v0[:, 1].min() + v0[:, 1].max()), v0[:, 2].min()])
    v_rel = v0 - v0_ctr
    # Uniformly subsample template vertices for fast 36-angle yaw + XY search
    sub_idx = np.linspace(0, len(v_rel) - 1, min(4000, len(v_rel)), dtype=int)
    v_sub = v_rel[sub_idx]
    t_sub = pts[np.linspace(0, len(pts) - 1, min(1200, len(pts)), dtype=int)]
    # Target XY center from upper backrest+seat points (more reliable than sparse wheel legs)
    upper = t_sub[t_sub[:, 2] >= 0.35]
    t_xy = np.median(upper[:, :2], axis=0) if len(upper) >= 20 else np.median(t_sub[:, :2], axis=0)
    t_z0 = float(max(0.0, min(0.03, float(t_lo[2]))))

    best_f3, best_pose = -1.0, None
    for deg in range(0, 360, 10):
        rad = np.radians(deg)
        cs, sn = np.cos(rad), np.sin(rad)
        vr = np.empty_like(v_sub)
        vr[:, 0] = v_sub[:, 0] * cs - v_sub[:, 1] * sn + t_xy[0]
        vr[:, 1] = v_sub[:, 0] * sn + v_sub[:, 1] * cs + t_xy[1]
        vr[:, 2] = v_sub[:, 2] + t_z0
        tree = cKDTree(vr)
        dists, nn = tree.query(t_sub, k=1)
        # Refine XY by 1 trimmed translation step
        inlier = dists < 0.20
        if inlier.sum() < 20:
            continue
        shift_xy = np.median(t_sub[inlier, :2] - vr[nn[inlier], :2], axis=0)
        shift_xy = np.clip(shift_xy, -0.25, 0.25)
        vr[:, :2] += shift_xy
        tree2 = cKDTree(vr)
        d2, _ = tree2.query(t_sub, k=1)
        f3 = float(np.mean(d2 <= 0.035))
        if f3 > best_f3:
            best_f3 = f3
            best_pose = (deg, t_xy + shift_xy, t_z0)

    if best_pose is None or best_f3 < 0.45:
        return None
    deg, final_xy, final_z0 = best_pose
    # Fine yaw search (+/- 8 deg in 2 deg steps)
    for ddeg in range(-8, 9, 2):
        rad = np.radians(deg + ddeg)
        cs, sn = np.cos(rad), np.sin(rad)
        vr = np.empty_like(v_sub)
        vr[:, 0] = v_sub[:, 0] * cs - v_sub[:, 1] * sn + final_xy[0]
        vr[:, 1] = v_sub[:, 0] * sn + v_sub[:, 1] * cs + final_xy[1]
        vr[:, 2] = v_sub[:, 2] + final_z0
        d2, nn = cKDTree(vr).query(t_sub, k=1)
        inlier = d2 < 0.12
        if inlier.sum() >= 20:
            dxy = np.clip(np.median(t_sub[inlier, :2] - vr[nn[inlier], :2], axis=0), -0.08, 0.08)
            vr[:, :2] += dxy
            d3, _ = cKDTree(vr).query(t_sub, k=1)
            f3 = float(np.mean(d3 <= 0.035))
            if f3 > best_f3:
                best_f3 = f3
                best_pose = (deg + ddeg, final_xy + dxy, final_z0)

    deg, final_xy, final_z0 = best_pose
    rad = np.radians(deg)
    cs, sn = np.cos(rad), np.sin(rad)
    v_out = np.empty_like(v_rel, dtype=np.float32)
    v_out[:, 0] = (v_rel[:, 0] * cs - v_rel[:, 1] * sn + final_xy[0]).astype(np.float32)
    v_out[:, 1] = (v_rel[:, 0] * sn + v_rel[:, 1] * cs + final_xy[1]).astype(np.float32)
    v_out[:, 2] = (v_rel[:, 2] + final_z0).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"chair_clone_{target_id:04d}.npz"
    save_kw = {"v": v_out, "f": f0}
    if c0 is not None:
        save_kw["c"] = c0
    np.savez_compressed(out_npz, **save_kw)
    lo = np.round(v_out.min(0), 4).tolist()
    hi = np.round(v_out.max(0), 4).tolist()
    print(f"[chair_clone] Rescued occluded chair id={target_id} ({target_label}) using verified n032000_s020000 id={best_tpl['id']} (yaw={deg}deg, obs_f3.5cm={best_f3:.3f})", flush=True)
    return {
        "id": target_id,
        "tag": f"clone_{target_id:04d}",
        "label": target_label,
        "seed": best_tpl["seed"],
        "job": f"n032000_clone_of_{best_tpl['id']}",
        "score": round(0.65 * best_f3 + 0.25, 4),
        "witness_iou": round(best_f3, 4),
        "witness_depth_f_2cm": round(best_f3, 4),
        "witness_freespace_ok": 0.90,
        "aniso": 1.0,
        "npz": str(out_npz.resolve()),
        "mesh": str(out_npz.resolve()),
        "bounds": [lo, hi],
        "vertices": int(len(v_out)),
        "faces": int(len(f0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sid", required=True)
    ap.add_argument("--obs-dir", type=Path, required=True, help="Contains select/review/detail/official.json, evidence/, obs_anchors.json, projection/")
    ap.add_argument("--fg-dir", type=Path, required=True, help="Contains seed_selection.json and native-{17,83,137}/")
    ap.add_argument("--out-room", type=Path, required=True, help="Output room dir for run_from_scratch.py")
    ap.add_argument("--obs-anchors", type=Path, default=None, help="Override path to obs_anchors.json")
    ap.add_argument("--refined-manifest", type=Path, default=None, help="Optional refined_manifest.json from refine_flagged_objects.py")
    ap.add_argument("--limit-usd", type=str, default="1.00")
    ap.add_argument("--min-score", type=float, default=0.45)
    ap.add_argument("--min-iou", type=float, default=0.25)
    ap.add_argument("--dedup-iou", type=float, default=0.35)
    args = ap.parse_args()

    rdir = args.out_room
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "ledger").mkdir(exist_ok=True)

    for fn in ("select.json", "review.json", "detail.json", "official.json", "reference.json"):
        src = args.obs_dir / fn
        if src.exists():
            shutil.copy2(src, rdir / fn)
    ev_src = args.obs_dir / "evidence"
    ev_dst = rdir / "evidence"
    if ev_dst.exists() and not ev_dst.is_symlink():
        shutil.rmtree(ev_dst)
    if not ev_dst.exists():
        ev_dst.symlink_to(ev_src.resolve(), target_is_directory=True)

    obs_anc_src = args.obs_anchors if args.obs_anchors else (args.obs_dir / "obs_anchors.json")
    obs_anc = json.loads(obs_anc_src.read_text())
    (rdir / "obs_anchors.json").write_text(json.dumps(obs_anc, indent=1))
    if (args.obs_dir / "room_depth_summary.json").exists():
        shutil.copy2(args.obs_dir / "room_depth_summary.json", rdir / "room_depth_summary.json")

    rev_cams_list = json.loads((rdir / "review.json").read_text())
    det_cams_list = json.loads((rdir / "detail.json").read_text())
    make_photo_board(ev_src, rev_cams_list, rdir / "stage-a-photos-review.jpg")
    make_photo_board(ev_src, det_cams_list, rdir / "stage-a-photos-detail.jpg")
    paged_boards = make_paginated_photo_boards(ev_src, rev_cams_list + det_cams_list, rdir, max_per_board=6)
    print(f"[{args.sid}] Generated {len(paged_boards)} paginated Stage A photo boards covering {len(rev_cams_list) + len(det_cams_list)} adaptive views.", flush=True)

    sel_data = json.loads((args.fg_dir / "seed_selection.json").read_text())
    sels = sel_data.get("selections", {})
    rows = list(sels.values()) if isinstance(sels, dict) else sels

    superseded = set()
    refined_items = []
    if args.refined_manifest and args.refined_manifest.exists():
        ref_d = json.loads(args.refined_manifest.read_text())
        superseded = {int(x) for x in ref_d.get("superseded_parent_ids", [])}
        refined_items = ref_d.get("refined_subinstances", [])

    candidates = []
    excluded = []
    for it in sorted(rows, key=lambda x: int(x["id"])):
        iid = int(it["id"])
        lab = str(it.get("label", "object"))
        low = lab.lower().strip()
        flags = set(it.get("flags", []))
        sc = float(it.get("selection_score", it.get("best_score", 0.0)))
        iou = float(it.get("witness_iou", 0.0))
        seed = it.get("selected_seed", it.get("best_seed"))
        job = it.get("selected_job", f"native-{seed}")
        tag = it.get("tag", f"{args.sid}_{iid:04d}")

        if iid in superseded:
            excluded.append({"id": iid, "label": lab, "reason": "superseded_by_refined_subinstances"})
            continue
        if low in PLANAR_ASTRA_LABELS:
            excluded.append({"id": iid, "label": lab, "reason": "planar_astra_category"})
            continue
        if "SEVERE_BLOAT_CLUSTER" in flags:
            excluded.append({"id": iid, "label": lab, "reason": "SEVERE_BLOAT_CLUSTER"})
            continue
        if sc < args.min_score or iou < args.min_iou:
            excluded.append({"id": iid, "label": lab, "reason": f"auto_gtfree_gate(sc={sc:.2f},iou={iou:.2f})"})
            continue

        mpath = args.fg_dir / job / "inspection_aha3d" / tag / "metrics.json"
        if not mpath.exists():
            excluded.append({"id": iid, "label": lab, "reason": "missing_metrics"})
            continue
        m = json.loads(mpath.read_text())
        npz_p = Path(m["mesh"])
        if not npz_p.exists():
            excluded.append({"id": iid, "label": lab, "reason": "missing_npz"})
            continue
        d = np.load(npz_p)
        v = d["v"]
        lo, hi = np.round(v.min(0), 4).tolist(), np.round(v.max(0), 4).tolist()
        sz = [hi[k] - lo[k] for k in range(3)]
        if low in ("desk", "office table", "dining table", "table") and sz[2] < 0.12 and max(sz[0], sz[1]) > 0.40:
            excluded.append({"id": iid, "label": lab, "reason": f"flat_tabletop_slab_only(sz_z={sz[2]:.3f}m)"})
            continue
        FLOOR_STANDING = {"chair", "office chair", "bar stool", "stool", "sofa", "tv stand", "display stand", "trash bin", "laundry basket"}
        rb_z0 = float(obs_anc["room_bounds"][0][2]) if obs_anc.get("room_bounds") else 0.0
        if low in FLOOR_STANDING and ((float(lo[2]) - rb_z0 > 0.42) or (float(lo[2]) - rb_z0 > 0.32 and float(sz[2]) < 0.42)):
            excluded.append({"id": iid, "label": lab, "reason": f"floating_partial_fragment(z0={lo[2]:.3f}m,sz_z={sz[2]:.3f}m)"})
            continue

        candidates.append({
            "id": iid, "tag": tag, "label": lab, "seed": seed, "job": job,
            "score": sc, "witness_iou": iou,
            "witness_depth_f_2cm": float(it.get("witness_depth_f_2cm", 0.0)),
            "witness_freespace_ok": float(it.get("witness_freespace_ok", 0.0)),
            "aniso": float(it.get("aniso", 1.0)),
            "npz": str(npz_p.resolve()),
            "mesh": str(npz_p.resolve()),
            "canonical_mesh": m.get("canonical_mesh"),
            "matrix_world_from_canonical": m.get("matrix_world_from_canonical"),
            "bounds": [lo, hi],
            "vertices": int(len(v)),
            "faces": int(len(d["f"])),
        })

    candidates.sort(key=lambda x: -x["score"])
    kept = []
    for c in candidates:
        dup_of = None
        for k in kept:
            iou3, cont = box_overlap_metrics(c["bounds"], k["bounds"])
            same_or_related = (c["label"].lower() == k["label"].lower()) or (iou3 >= 0.45)
            if (same_or_related and (iou3 >= args.dedup_iou or cont >= 0.65)) or (iou3 >= 0.50):
                dup_of = k["id"]
                break
        if dup_of is not None:
            excluded.append({"id": c["id"], "label": c["label"], "reason": f"duplicate_3d_overlap_with_id_{dup_of}"})
        else:
            kept.append(c)

    for ri in refined_items:
        npz_p = Path(ri["npz"])
        d = np.load(npz_p)
        kept.append({
            "id": int(ri["id"]),
            "tag": f"sub_{ri['id']}",
            "label": ri["label"],
            "seed": ri["seed"],
            "job": "refined_n032000",
            "score": ri["score"],
            "npz": str(npz_p.resolve()),
            "mesh": str(npz_p.resolve()),
            "canonical_mesh": ri.get("glb"),
            "matrix_world_from_canonical": ri.get("matrix_world_from_canonical"),
            "bounds": ri["bounds"],
            "vertices": int(len(d["v"])),
            "faces": int(len(d["f"])),
        })

    kept.sort(key=lambda x: x["id"])

    # Rescue occluded/fragmented office chairs using gravity-locked verified n032000_s020000 chair template from the SAME room
    CHAIR_LABELS = {"chair", "office chair"}
    verified_chairs = [
        k for k in kept
        if k["label"].lower().strip() in CHAIR_LABELS
        and k.get("witness_iou", 0.0) >= 0.60
        and k.get("witness_depth_f_2cm", 0.0) >= 0.40
    ]
    if verified_chairs:
        clone_dir = rdir / "chair_clones"
        # 1) Upgrade badly fragmented/misaligned kept chairs (witness_depth_f_2cm < 0.25)
        for ki, k in enumerate(kept):
            if k["label"].lower().strip() in CHAIR_LABELS and k.get("witness_depth_f_2cm", 1.0) < 0.25:
                rescued = try_clone_verified_chair(k["id"], k["label"], args.obs_dir, verified_chairs, clone_dir)
                if rescued is not None:
                    kept[ki] = rescued
        # 2) Rescue excluded occluded chairs that don't overlap an already-kept chair
        still_excluded = []
        for ex in excluded:
            ex_lab = str(ex.get("label", "")).lower().strip()
            if ex_lab in CHAIR_LABELS and str(ex.get("reason", "")).startswith("auto_gtfree_gate"):
                rescued = try_clone_verified_chair(int(ex["id"]), ex["label"], args.obs_dir, verified_chairs, clone_dir)
                if rescued is not None:
                    dup_c = any(
                        box_overlap_metrics(rescued["bounds"], k["bounds"])[0] >= 0.25
                        or box_overlap_metrics(rescued["bounds"], k["bounds"])[1] >= 0.55
                        for k in kept
                    )
                    if not dup_c:
                        kept.append(rescued)
                        continue
            still_excluded.append(ex)
        excluded = still_excluded
        kept.sort(key=lambda x: x["id"])

    fg_manifest = {
        "scene": args.sid,
        "format": "npz_world",
        "gt_3d_used": False,
        "model": "n032000_s020000",
        "selector": "8-signal_gtfree",
        "items": kept,
    }
    (rdir / "foreground_manifest.json").write_text(json.dumps(fg_manifest, indent=1))
    (rdir / "auto_excluded.json").write_text(json.dumps(excluded, indent=1))

    fg_clearance = []
    for it in kept:
        lo, hi = it["bounds"][0], it["bounds"][1]
        vol = float(max(1e-6, (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])))
        fg_clearance.append({"id": it["id"], "label": it["label"], "lo": lo, "hi": hi, "volume": round(vol, 4)})
    (rdir / "fg_clearance.json").write_text(json.dumps(fg_clearance, indent=1))

    # Automatic large-scene sub-zone partitioning (>= 45 m^2) + high-res per-zone top-down maps
    from adaptive_views import partition_large_room_zones
    rds_p = rdir / "room_depth_summary.json"
    area_m2 = None
    if rds_p.exists():
        area_m2 = json.loads(rds_p.read_text()).get("observed_area_m2")
    if area_m2 is None and obs_anc.get("room_bounds"):
        rb0, rb1 = obs_anc["room_bounds"]
        area_m2 = float(max(2.0, (rb1[0] - rb0[0]) * (rb1[1] - rb0[1])))
    all_nbv_cams = rev_cams_list + det_cams_list
    zone_info = partition_large_room_zones(
        obs_anc.get("room_bounds"), float(area_m2 or 20.0), all_nbv_cams, obs_anc.get("anchors", []), kept
    )
    make_topdown_depth_map(args.obs_dir, obs_anc, kept, rdir / "stage-a-topdown-map.jpg", zone_info=zone_info)
    if zone_info is not None:
        (rdir / "zones.json").write_text(json.dumps(zone_info, indent=1))
        for z in zone_info["zones"]:
            z_name = z["name"]
            z_frames = set(z["frames"])
            z_ancs = set(z["anchor_ids"])
            make_topdown_depth_map(
                args.obs_dir, obs_anc, kept, rdir / f"{z_name}_topdown.jpg",
                crop_bounds=z["bounds_with_overlap"],
                only_frames=z_frames,
                only_anchor_ids=z_ancs,
                title_prefix=f"Zone {z['zone_id']}/{zone_info['n_zones']} ({z['area_m2']}m^2)",
            )
            z_cams = [c for c in all_nbv_cams if c["frame"] in z_frames]
            for bi in range(0, len(z_cams), 6):
                make_photo_board(ev_src, z_cams[bi:bi + 6], rdir / f"{z_name}_photos_{bi // 6 + 1:02d}.jpg")
        print(f"[{args.sid}] Large scene ({area_m2:.1f} m^2) auto-partitioned into {zone_info['n_zones']} overlapping sub-zones ({zone_info['split_axis']}-axis) with per-zone high-res topdown maps!", flush=True)

    eff_limit = args.limit_usd
    if str(eff_limit).lower() == "auto":
        eff_limit = f"{max(1.00, min(4.00, round(float(area_m2 or 20.0) / 40.0, 2))):.2f}"

    astra_cfg = get_astra_config()
    billing = {
        "run_id": f"room_recon_{args.sid}",
        "scene": args.sid,
        "limit_usd": eff_limit,
        "gpu_hour_usd": "0",
        "cpu_worker_hour_usd": "0",
        "include_local_in_limit": False,
        "obs_dir": str(args.obs_dir.resolve()),
        "colorproj_mode": "full",
        "gt_3d_used": False,
        "geometry_source": f"GT-3D-free skill: n032000_s020000 3-seed + 8-signal selector ({len(kept)} foregrounds) + metered Astra shell/fixtures + Stage D colorproj.",
        "review_remaining_reserve": {"final": 0.0, "intermediate": 0.05},
        **astra_cfg,
    }
    (rdir / "billing.json").write_text(json.dumps(billing, indent=1))
    print(f"[{args.sid}] Room ready at {rdir}: kept={len(kept)} foregrounds, excluded={len(excluded)}", flush=True)


if __name__ == "__main__":
    main()
