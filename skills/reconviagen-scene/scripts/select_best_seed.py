"""Strictly GT-3D-free 8-signal multi-seed candidate selector & visual comparison board generator.

Selects the cleanest foreground mesh across seeds (e.g. 17, 83, 137, ...) using ONLY:
  1. Independent witness-view depth F@2cm (mesh raycast depth vs shared training GT depth)
  2. Independent witness-view silhouette IoU (vs shared 2D instance mask)
  3. Free-space carving consistency (penalizes hallucinations protruding into empty space)
  4. Multi-view observed training surface F@2cm (vs masks+depth backprojected cloud)
  5. Mesh topological cleanliness (largest connected component ratio + size consistency + tilt gate)
  6. Cross-seed geometric consensus (mean pairwise symmetric F@2.5cm across candidate seeds)
  7. Registration anisotropy score (penalizes seeds stretched >1.35x to fake IoU)
  8. Witness-view masked RGB appearance similarity (exposure-normalized L1 + correlation vs DSLR)

Zero GT 3D meshes and zero GT 3D bboxes are ever read. Generates side-by-side multi-seed
comparison sheets (`seed_boards/id_XXXX.jpg`) and flags close ties, bloated clusters, or
low-score objects for SAM3 split / retry / Astra fallback.

Usage:
  python select_best_seed.py --room <V3_ROOM> --jobs candidates-17 candidates-83 candidates-137 \
      --out <V3_ROOM>/seed_selection.json
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree


def rd(path: Path):
    return json.loads(path.read_text())


def sample_surface_pts(v: np.ndarray, f: np.ndarray, n: int = 1500, seed: int = 0) -> np.ndarray:
    if len(f) == 0 or len(v) == 0:
        return np.zeros((1, 3), dtype=np.float32)
    tri = v[f]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    tot = float(areas.sum())
    if tot <= 1e-12:
        idx = np.linspace(0, len(v) - 1, min(n, len(v)), dtype=int)
        return v[idx].astype(np.float32)
    probs = areas / tot
    rng = np.random.default_rng(seed)
    fi = rng.choice(len(f), size=n, p=probs)
    u = rng.random(n)
    w = rng.random(n)
    flip = (u + w) > 1.0
    u[flip] = 1.0 - u[flip]
    w[flip] = 1.0 - w[flip]
    pts = tri[fi, 0] + u[:, None] * (tri[fi, 1] - tri[fi, 0]) + w[:, None] * (tri[fi, 2] - tri[fi, 0])
    return pts.astype(np.float32)


def sym_fscore(pts_a: np.ndarray, pts_b: np.ndarray, tau: float = 0.025) -> float:
    ta = cKDTree(pts_a)
    tb = cKDTree(pts_b)
    da, _ = tb.query(pts_a, k=1)
    db, _ = ta.query(pts_b, k=1)
    p = float(np.mean(da <= tau))
    r = float(np.mean(db <= tau))
    return (2.0 * p * r / (p + r)) if (p + r) > 1e-9 else 0.0


def masked_rgb_similarity(dslr_p: Path, ren_p: Path) -> float:
    if not dslr_p.is_file() or not ren_p.is_file():
        return 0.5
    im_d = Image.open(dslr_p).convert("RGB")
    im_r = Image.open(ren_p).convert("RGB")
    if im_d.size != im_r.size:
        im_r = im_r.resize(im_d.size, Image.Resampling.BILINEAR)
    ad = np.asarray(im_d, dtype=np.float32) / 255.0
    ar = np.asarray(im_r, dtype=np.float32) / 255.0
    fg = np.max(np.abs(ar - (220.0 / 255.0)), axis=-1) > 0.035
    if fg.sum() < 25:
        return 0.3
    l1 = float(np.mean(np.abs(ad[fg] - ar[fg])))
    ad_n = ad[fg] / np.maximum(ad[fg].mean(axis=0, keepdims=True), 0.08)
    ar_n = ar[fg] / np.maximum(ar[fg].mean(axis=0, keepdims=True), 0.08)
    l1_norm = float(np.mean(np.abs(np.clip(ad_n, 0, 2.5) - np.clip(ar_n, 0, 2.5)))) / 2.5
    gd = ad[fg].mean(axis=-1)
    gr = ar[fg].mean(axis=-1)
    gd_c = gd - gd.mean()
    gr_c = gr - gr.mean()
    denom = float(np.linalg.norm(gd_c) * np.linalg.norm(gr_c))
    corr01 = 0.5 * ((float(np.dot(gd_c, gr_c) / denom) if denom > 1e-6 else 0.0) + 1.0)
    return float(np.clip(0.40 * (1.0 - 1.5 * l1) + 0.30 * (1.0 - 1.5 * l1_norm) + 0.30 * corr01, 0.0, 1.0))


def compute_aniso(r: dict):
    M = r.get("matrix_world_from_canonical")
    if M is None:
        return 1.0, 1.0
    arr = np.asarray(M, dtype=np.float64)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 1.0, 1.0
    norms = np.linalg.norm(arr[:3, :3], axis=0)
    aniso = float(norms.max() / max(norms.min(), 1e-6))
    aniso_score = float(np.clip(1.0 - max(0.0, math.log(max(aniso, 1.0)) - math.log(1.35)) / math.log(2.5), 0.0, 1.0))
    return round(aniso, 3), round(aniso_score, 4)


def make_seed_board(oid: int, label: str, ranked: list, out_path: Path):
    """Build a horizontal visual comparison board: Witness DSLR | Seed A | Seed B | ..."""
    tile_w, tile_h = 190, 140
    header_h = 34
    cols = 1 + len(ranked)
    canvas = Image.new("RGB", (cols * tile_w, tile_h + header_h), "#f0f0ec")
    dr = ImageDraw.Draw(canvas)

    # Column 0: witness DSLR crop from top candidate
    dslr_path = Path(ranked[0]["_dir"]) / "w0_dslr.jpg"
    dr.text((6, 4), f"ID {oid} ({label[:16]})", fill="black")
    dr.text((6, 18), "Witness DSLR", fill="#333333")
    if dslr_path.is_file():
        im = Image.open(dslr_path).convert("RGB")
        im.thumbnail((tile_w - 8, tile_h - 8))
        canvas.paste(im, (4 + (tile_w - 8 - im.width) // 2, header_h + (tile_h - 8 - im.height) // 2))

    for idx, r in enumerate(ranked, 1):
        x0 = idx * tile_w
        ren_path = Path(r["_dir"]) / "w0_ren.jpg"
        tag = f"{'*' if idx == 1 else ''}s{r['seed']} sel={r['selection_score']:.2f}"
        sub = f"d2={r.get('witness_depth_f_2cm', 0):.2f} iou={r.get('witness_iou', 0):.2f} fs={r.get('witness_freespace_ok', 0):.2f}"
        dr.text((x0 + 4, 4), tag, fill="#0a662a" if idx == 1 else "black")
        dr.text((x0 + 4, 18), sub, fill="#333333")
        if ren_path.is_file():
            im = Image.open(ren_path).convert("RGB")
            im.thumbnail((tile_w - 8, tile_h - 8))
            canvas.paste(im, (x0 + 4 + (tile_w - 8 - im.width) // 2, header_h + (tile_h - 8 - im.height) // 2))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=93)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--room", type=Path, required=True)
    p.add_argument("--jobs", nargs="+", required=True, help="Subdirectory names under --room (e.g. candidates-17 candidates-83)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tie-margin", type=float, default=0.04, help="Flag top-2 margin below this for visual tie-break")
    p.add_argument("--min-score", type=float, default=0.62, help="Flag best selection_score below this for retry/Astra")
    args = p.parse_args()

    by_id = defaultdict(list)
    for job in args.jobs:
        insp = args.room / job / "inspection_aha3d"
        if not insp.is_dir():
            continue
        for tag_dir in sorted(insp.iterdir()):
            mp = tag_dir / "metrics.json"
            if not mp.is_file():
                continue
            m = rd(mp)
            if m.get("gt_3d_used"):
                raise RuntimeError(f"Refusing GT-3D-contaminated metrics in {mp}")
            m["_dir"] = str(tag_dir)
            by_id[int(m["id"])].append(m)

    boards_dir = args.out.parent / "seed_boards"
    selections = []
    needs_review = []
    needs_retry = []

    for oid in sorted(by_id):
        cands = by_id[oid]
        # Enrich each candidate with 3 extra ZERO-GT-3D signals:
        #   6. Cross-seed geometric consensus (pairwise F@2.5cm across candidate seeds)
        #   7. Registration anisotropy score (penalizes >1.35x stretched fits)
        #   8. Witness-view masked RGB similarity (vs witness DSLR crop)
        pts_list = []
        for r in cands:
            aniso, aniso_sc = compute_aniso(r)
            r["_aniso"] = aniso
            r["_aniso_score"] = aniso_sc
            cdir = Path(r["_dir"])
            r["_rgb_sim"] = round(masked_rgb_similarity(cdir / "w0_dslr.jpg", cdir / "w0_ren.jpg"), 4)
            mp_npz = Path(r["mesh"]) if r.get("mesh") else None
            if mp_npz is not None and mp_npz.is_file() and mp_npz.suffix == ".npz":
                d_npz = np.load(mp_npz)
                pts_list.append(sample_surface_pts(np.asarray(d_npz["v"], np.float32), np.asarray(d_npz["f"], np.int32), n=1200, seed=oid))
            else:
                pts_list.append(None)

        n_c = len(cands)
        if n_c >= 2 and all(p is not None for p in pts_list):
            pw = np.zeros((n_c, n_c), dtype=np.float64)
            for i in range(n_c):
                for j in range(i + 1, n_c):
                    sij = sym_fscore(pts_list[i], pts_list[j], tau=0.025)
                    pw[i, j] = pw[j, i] = sij
            for i, r in enumerate(cands):
                r["_cross_seed_f2"] = round(float(np.mean([pw[i, j] for j in range(n_c) if j != i])), 4)
        else:
            for r in cands:
                r["_cross_seed_f2"] = 0.5

        for r in cands:
            base_s = float(r["selection_score"])
            r["_base_selection_score"] = round(base_s, 4)
            r["_score_8sig"] = round(
                0.72 * base_s + 0.10 * r["_cross_seed_f2"] + 0.10 * r["_aniso_score"] + 0.08 * r["_rgb_sim"],
                4,
            )

        # Hard tilt penalty if an upright-locked candidate somehow deviated > 3.5 deg
        def rank_key(r):
            tilt_pen = 0.25 if (r.get("upright_gravity_locked") and float(r.get("tilt_from_z_deg", 0.0)) > 3.5) else 0.0
            topo = r.get("topology") or {}
            clean_r = float(topo.get("clean_body_ratio", topo.get("largest_cc_ratio", 1.0)))
            cc_pen = 0.15 if clean_r < 0.85 else 0.0
            return float(r["_score_8sig"]) - tilt_pen - cc_pen

        ranked = sorted(cands, key=rank_key, reverse=True)
        best = ranked[0]
        margin = round(rank_key(ranked[0]) - rank_key(ranked[1]), 4) if len(ranked) >= 2 else 1.0
        flags = []
        rep_sz = best.get("representative_size_m") or []
        obs_sz = best.get("sensor_observed_size_m") or []
        max_size_ratio = 1.0
        if len(rep_sz) == 3 and len(obs_sz) == 3:
            max_size_ratio = round(
                max(float(rep_sz[k]) / max(float(obs_sz[k]), 0.015) for k in range(3)), 3
            )
        if float(best["selection_score"]) < args.min_score:
            flags.append("LOW_SCORE_RETRY_OR_ASTRA")
        if float(best.get("witness_iou", 0.0)) < 0.60:
            flags.append("LOW_WITNESS_IOU")
        if float(best.get("witness_depth_f_2cm", 0.0)) < 0.50:
            flags.append("LOW_WITNESS_DEPTH_F2CM")
        if float(best.get("witness_freespace_ok", 1.0)) < 0.75:
            flags.append("FREESPACE_PROTRUSION")
        if best["_aniso"] > 2.2:
            flags.append("HIGH_ANISO_SPLIT_OR_FIX")
        if (
            float(best.get("witness_depth_f_2cm", 1.0)) < 0.45
            and float(best.get("witness_freespace_ok", 1.0)) < 0.72
            and max_size_ratio > 1.70
        ):
            flags.append("SEVERE_BLOAT_CLUSTER")
        if float((best.get("topology") or {}).get("largest_cc_ratio", 1.0)) < 0.85:
            flags.append("FRAGMENTED_SPECKLES")
        if margin < args.tie_margin and len(ranked) >= 2:
            flags.append("CLOSE_TIE_VISUAL_CHECK")

        board_path = boards_dir / f"id_{oid:04d}.jpg"
        make_seed_board(oid, best["label"], ranked, board_path)

        entry = {
            "id": oid,
            "tag": best["tag"],
            "label": best["label"],
            "selected_job": best["job"],
            "selected_seed": best["seed"],
            "selection_score": best["_base_selection_score"],
            "selection_score_8sig": best["_score_8sig"],
            "witness_depth_f_2cm": best.get("witness_depth_f_2cm"),
            "witness_iou": best.get("witness_iou"),
            "witness_freespace_ok": best.get("witness_freespace_ok"),
            "obs_f_2cm": (best.get("observed_surface") or {}).get("obs_f_2cm"),
            "cross_seed_f2": best["_cross_seed_f2"],
            "aniso": best["_aniso"],
            "aniso_score": best["_aniso_score"],
            "witness_rgb_sim": best["_rgb_sim"],
            "max_size_ratio": max_size_ratio,
            "largest_cc_ratio": (best.get("topology") or {}).get("largest_cc_ratio"),
            "top2_margin": margin,
            "flags": flags,
            "mesh": best["mesh"],
            "seed_board": str(board_path),
            "all_seeds": [
                {
                    "job": r["job"],
                    "seed": r["seed"],
                    "selection_score": r["_base_selection_score"],
                    "selection_score_8sig": r["_score_8sig"],
                    "witness_depth_f_2cm": r.get("witness_depth_f_2cm"),
                    "witness_iou": r.get("witness_iou"),
                    "witness_freespace_ok": r.get("witness_freespace_ok"),
                    "cross_seed_f2": r["_cross_seed_f2"],
                    "aniso": r["_aniso"],
                    "witness_rgb_sim": r["_rgb_sim"],
                    "largest_cc_ratio": (r.get("topology") or {}).get("largest_cc_ratio"),
                }
                for r in ranked
            ],
        }
        selections.append(entry)
        if "CLOSE_TIE_VISUAL_CHECK" in flags:
            needs_review.append(oid)
        if any(f in flags for f in ("LOW_SCORE_RETRY_OR_ASTRA", "LOW_WITNESS_IOU", "LOW_WITNESS_DEPTH_F2CM", "FRAGMENTED_SPECKLES")):
            needs_retry.append(oid)

    out_obj = {
        "gt_3d_used": False,
        "jobs": args.jobs,
        "total_instances": len(selections),
        "needs_visual_tiebreak_ids": needs_review,
        "needs_retry_or_astra_ids": needs_retry,
        "selections": selections,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2))
    print(f"Selected {len(selections)} instances (GT-3D-free). Close ties: {needs_review}. Retry/Astra flags: {needs_retry}")


if __name__ == "__main__":
    main()
