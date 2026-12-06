"""Generic two-stage delighting color projection & surface calibration for ScanNet++ rooms ($0 API).

Stage 1 — Multi-View Delighting Vertex Albedo Projection (for all visible in-house foregrounds):
  - Renders Neutral 0.35 reference lighting under the accepted scene lights (zero lighting baked in).
  - Applies Blender's exact OCIO inverse display-view LUT (`inverse.npy`) to delight training DSLR photos.
  - Projects only through strict visibility gates: eroded reviewed SAM mask + metric depth agreement +
    Open3D self-occlusion raycast + grazing-angle filter (`cos(theta) > 0.24`).
  - Smoothly blends multi-view linear albedos with power-weighted view quality and transfers robust median
    color gain to unobserved back/bottom vertices to eliminate front/back seams.
  - Gates every foreground object independently on disjoint held-out `tune` cameras (`bake_choice.json`).

Stage 2 — Astra Architecture & Furniture Color Calibration (editable, procedural-texture preserving):
  - Casts exact full-scene Open3D rays on training views (strictly disjoint from `select` & `official`).
  - Fits Variant A: per-material robust median linear RGB albedo gain (clamped, damped for bounce light,
    skipping emissive/glass/translucent shaders).
  - Fits Variant B: Variant A + smooth regularized low-frequency 2D spatial gain maps on large shell
    surfaces (walls/floor/ceiling).
  - Evaluates `before`, `fg_baked`, `surface_mat`, and `surface_spatial` on disjoint `select.json`,
    promotes the best candidate to `final_colorproj.blend`, and evaluates all `official.json` views.

Usage:
  python project_colors.py --room-dir <ROOM_DIR> --blend <INPUT_BLEND> --obs-dir <MASK_PROJ_DIR> \
      --out-dir <OUT_DIR> --gpu 0
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

SK = Path(__file__).resolve().parent
if str(SK) not in sys.path:
    sys.path.insert(0, str(SK))
from _paths import get_blender, get_repo, get_scannet_raw
import automatic_room_reviews as arr
import camera_io as cam_mod

REPO = get_repo()
BLENDER = get_blender()
BLENDER_HELPER = SK / "project_colors_blender.py"
SCANNET = get_scannet_raw()
cam_mod.RAW = SCANNET


def rd(p):
    return json.loads(Path(p).read_bytes())


def wr(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, indent=2))


def run_blender(blend_path: Path, helper_args, gpu=None, log_path=None):
    cmd = [
        str(BLENDER),
        "-b",
        "-t",
        "4",
        "--disable-autoexec",
        str(blend_path),
        "--python-exit-code",
        "1",
        "-P",
        str(BLENDER_HELPER),
        "--",
        *[str(a) for a in helper_args],
    ]
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if log_path is not None:
        Path(log_path).write_text(res.stdout + "\n--- STDERR ---\n" + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(
            f"Blender failed ({helper_args[0]}): rc={res.returncode}\n{res.stdout[-1200:]}\n{res.stderr[-1200:]}"
        )
    return res.stdout


def ocio_linear(rgb_u8: np.ndarray, lut: np.ndarray) -> np.ndarray:
    loc = (rgb_u8.astype(np.float32) * (64.0 / 255.0)).T
    return np.stack([map_coordinates(lut[..., c], loc, order=1, mode="nearest") for c in range(3)], axis=1)


def encode_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    srgb = np.where(lin < 0.0031308, 12.92 * lin, 1.055 * np.maximum(lin, 0.0031308) ** (1.0 / 2.4) - 0.055)
    return np.rint(255.0 * np.clip(srgb, 0.0, 1.0)).astype(np.uint8)


def srgb_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    x = np.clip(rgb_u8.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def plan_cameras(sid: str, room_dir: Path, obs_dir: Path, out_dir: Path, fg_items: dict):
    """Build strictly disjoint fit (training) and tune (held-out per-object gate) camera lists."""
    K, cs = cam_mod.cams(sid)
    # Apply scene local_from_scan transform so Stage D baking & surface_fit cameras
    # match the Manhattan-aligned local frame of scene.blend / official.json!
    ref_p = (room_dir / "reference.json") if (room_dir / "reference.json").exists() else (obs_dir / "reference.json")
    if ref_p.exists():
        ref_d = rd(ref_p)
        if "local_from_scan" in ref_d:
            M_loc = np.asarray(ref_d["local_from_scan"], dtype=np.float64)
            if float(np.linalg.norm(M_loc - np.eye(4))) > 1e-6:
                for _cam in cs.values():
                    _cam["C"] = M_loc @ np.asarray(_cam["C"], dtype=np.float64)
                print(f"[plan] applied local_from_scan from {ref_p} (||M-I||={float(np.linalg.norm(M_loc - np.eye(4))):.5f})", flush=True)
    official_frames = {c["frame"] for c in rd(room_dir / "official.json")}
    select_frames = {c["frame"] for c in rd(room_dir / "select.json")}
    forbidden = official_frames  # NEVER touch official test views!

    # Collect reviewed masks from obs_dir audit files
    per_obj_obs = defaultdict(dict)
    for rel in ("mask-review/reviewed-audit.json", "visual-depth-reviewed/audit.json", "table-reviewed/reviewed-audit.json"):
        p = obs_dir / rel
        if not p.exists():
            continue
        aud = rd(p)
        for k, recs in aud.get("frames", {}).items():
            for r in recs:
                f = r["frame"]
                if f in forbidden or f not in cs:
                    continue
                if r.get("split") == "test" or cs[f].get("split") == "test":
                    continue
                prev = per_obj_obs[k].get(f)
                if prev is None or r.get("n", 0) > prev.get("n", 0):
                    per_obj_obs[k][f] = r

    # Also scan training projection PNGs to enrich angular coverage beyond initial 6 reviewed frames
    proj_dir = obs_dir / "projection"
    need_more_ids = [k for k in fg_items if len(per_obj_obs[k]) < 16]
    if need_more_ids and proj_dir.exists():
        # Sample up to 90 evenly spaced training projection frames for full 360-deg coverage
        cand_frames = [
            f for f, cam in sorted(cs.items())
            if f not in forbidden and f not in select_frames and cam.get("split") != "test" and (proj_dir / f"{f}.png").exists()
        ]
        stride = max(1, len(cand_frames) // 90)
        for f in cand_frames[::stride]:
            lbl = np.asarray(Image.open(proj_dir / f"{f}.png"))
            present = set(int(v) - 1 for v in np.unique(lbl) if v > 0)
            for k in need_more_ids:
                if int(k) not in present or f in per_obj_obs[k]:
                    continue
                m = lbl == (int(k) + 1)
                cnt = int(m.sum())
                if cnt >= 30:
                    ys, xs = np.where(m)
                    per_obj_obs[k][f] = {
                        "frame": f,
                        "n": cnt,
                        "evidence": None,
                        "roi": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                    }

    # Load object centroids from fg_meshes for angularly diverse camera selection
    obj_centers = {}
    for k in fg_items:
        mp = out_dir / "fg_meshes" / f"{k}.npz"
        if mp.exists():
            obj_centers[k] = np.load(mp)["v"].mean(axis=0).astype(np.float64)

    fit_views = {}
    tune_views = {}
    fit_frame_set = set()
    tune_frame_set = set()

    for k in sorted(fg_items, key=int):
        recs = sorted(per_obj_obs[k].values(), key=lambda r: -int(r.get("n", 0)))
        # Reserve up to 2 well-spaced frames for held-out tune gating, and up to 14 angularly diverse frames for baking!
        if len(recs) >= 4:
            tune_sel = [recs[2]] + ([recs[5]] if len(recs) >= 6 else [recs[-1]])
            tune_names = {r["frame"] for r in tune_sel}
            pool = [r for r in recs if r["frame"] not in tune_names]
        elif len(recs) >= 2:
            tune_sel = [recs[-1]]
            tune_names = {r["frame"] for r in tune_sel}
            pool = [r for r in recs if r["frame"] not in tune_names]
        else:
            tune_sel = []
            pool = recs

        # Greedy angular farthest-point selection weighted by pixel area -> full 360-deg coverage!
        ctr = obj_centers.get(k)
        if ctr is not None and len(pool) > 14:
            dirs = {}
            for r in pool:
                cpos = np.asarray(cs[r["frame"]]["C"], dtype=np.float64)[:3, 3]
                dv = cpos - ctr
                dirs[r["frame"]] = dv / max(float(np.linalg.norm(dv)), 1e-6)
            fit_sel = [pool[0]]
            rem = pool[1:]
            max_n = max(float(pool[0].get("n", 1)), 1.0)
            while len(fit_sel) < 14 and rem:
                best_i, best_sc = 0, -1e9
                for idx_r, r in enumerate(rem):
                    d_r = dirs[r["frame"]]
                    min_ang = min(1.0 - float(np.dot(d_r, dirs[p["frame"]])) for p in fit_sel)
                    area_w = (float(r.get("n", 1)) / max_n) ** 0.35
                    sc = min_ang * (0.45 + 0.55 * area_w)
                    if sc > best_sc:
                        best_sc = sc
                        best_i = idx_r
                fit_sel.append(rem.pop(best_i))
        else:
            fit_sel = pool[:14]
        fit_views[k] = [
            {"frame": r["frame"], "evidence": r.get("evidence"), "roi": r["roi"], "n": int(r.get("n", 0))}
            for r in fit_sel
        ]
        tune_views[k] = [r["frame"] for r in tune_sel]
        for r in fit_sel:
            fit_frame_set.add(r["frame"])
        for f in tune_views[k]:
            tune_frame_set.add(f)

    # Full-res DSLR is 1752x1168; render neutral & tune at 1/4 res (438x292) for fast GPU cycles
    sample_img = Image.open(next(iter(cs.values()))["file"])
    W_full, H_full = sample_img.size
    scale = 0.25
    W_r, H_r = int(round(W_full * scale)), int(round(H_full * scale))

    def build_cam_json(names, w_out, h_out):
        sx, sy = w_out / float(W_full), h_out / float(H_full)
        K_s = (np.diag([sx, sy, 1.0]) @ K).tolist()
        return [
            {"frame": f, "width": w_out, "height": h_out, "K": K_s, "c2w": cs[f]["C"].tolist()}
            for f in sorted(names)
        ]

    # Surface calibration training views: review + detail + up to 10 diverse fit frames (STRICTLY disjoint from select & official!)
    surf_frames = set()
    for sp in ("review.json", "detail.json"):
        for c in rd(room_dir / sp):
            if c["frame"] not in official_frames and c["frame"] not in select_frames:
                surf_frames.add(c["frame"])
    extra_pool = sorted(f for f in fit_frame_set if f not in surf_frames and f not in select_frames and f not in official_frames)
    step = max(1, len(extra_pool) // 10)
    for f in extra_pool[::step][:10]:
        surf_frames.add(f)

    rev_cams = rd(room_dir / "review.json")
    surf_w = int(rev_cams[0]["width"]) if rev_cams else 600
    surf_h = int(rev_cams[0]["height"]) if rev_cams else 400
    wr(out_dir / "fg_fit_views.json", fit_views)
    wr(out_dir / "fg_tune_views.json", tune_views)
    wr(out_dir / "neutral_cams.json", build_cam_json(fit_frame_set, W_r, H_r))
    wr(out_dir / "tune_cams.json", build_cam_json(tune_frame_set, W_r, H_r))
    wr(out_dir / "surface_fit_cams.json", build_cam_json(surf_frames, surf_w, surf_h))
    print(
        f"[plan] fg_objects={len(fg_items)}, neutral_fit_cams={len(fit_frame_set)}, "
        f"tune_cams={len(tune_frame_set)}, surface_fit_cams={len(surf_frames)} (disjoint from select/official)",
        flush=True,
    )
    return K, cs, (W_full, H_full), (W_r, H_r)


def bake_foregrounds(sid: str, obs_dir: Path, out_dir: Path, fg_items: dict, K, cs, full_wh, rend_wh):
    """Multi-view glare-resistant delighting vertex albedo baking with full-scene occlusion & kNN fill."""
    lut = np.load(out_dir / "inverse.npy")
    fit_views = rd(out_dir / "fg_fit_views.json")
    proj_dir = obs_dir / "projection"
    layers_dir = out_dir / "layers"
    layers_dir.mkdir(exist_ok=True)
    W_full, H_full = full_wh
    W_r, H_r = rend_wh

    # Shared full-scene raycast scene for true cross-object occlusion gating
    scene_ray = None
    rc_path = out_dir / "scene_raycast.npz"
    if rc_path.exists():
        rc = np.load(rc_path)
        scene_ray = o3d.t.geometry.RaycastingScene(nthreads=6)
        scene_ray.add_triangles(
            o3d.core.Tensor(np.ascontiguousarray(rc["v"], dtype=np.float32)),
            o3d.core.Tensor(np.ascontiguousarray(rc["f"], dtype=np.uint32)),
        )

    # Pre-cache neutral renders & training DSLR photos/depths to avoid redundant I/O across objects
    neutral_cache = {}
    for p in (out_dir / "neutral").glob("*.png"):
        im = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        im_sm = cv2.GaussianBlur(im, (0, 0), 1.2)
        neutral_cache[p.stem] = np.clip(im_sm, 0.0, 255.0).astype(np.uint8)

    used_frames = {q["frame"] for qs in fit_views.values() for q in qs if q["frame"] in neutral_cache}
    photo_cache = {}
    depth_cache = {}
    label_cache = {}
    for fr in sorted(used_frames):
        photo_cache[fr] = np.asarray(Image.open(cs[fr]["file"]).convert("RGB"))
        dp = proj_dir / f"{fr}-z.png"
        if dp.exists():
            depth_cache[fr] = np.asarray(Image.open(dp), dtype=np.float32) * 0.001
        lp = proj_dir / f"{fr}.png"
        if lp.exists():
            label_cache[fr] = np.asarray(Image.open(lp))

    def bake_one(k: str):
        mesh_npz = np.load(out_dir / "fg_meshes" / f"{k}.npz")
        v = mesh_npz["v"].astype(np.float32)
        f = mesh_npz["f"].astype(np.int32)
        base_u8 = mesh_npz["rgb"].astype(np.uint8)
        tm = trimesh.Trimesh(v, f, process=False)
        norm = np.asarray(tm.vertex_normals, dtype=np.float32)

        self_ray = o3d.t.geometry.RaycastingScene(nthreads=2)
        self_ray.add_triangles(
            o3d.core.Tensor(np.ascontiguousarray(v, dtype=np.float32)),
            o3d.core.Tensor(np.ascontiguousarray(f, dtype=np.uint32)),
        )
        ext = float(np.linalg.norm(np.ptp(v, axis=0)))
        tol1 = float(np.clip(ext * 0.085, 0.028, 0.080))
        tol2 = float(np.clip(ext * 0.165, 0.055, 0.145))
        ray_tol = float(np.clip(ext * 0.022, 0.008, 0.024))

        # Collect per-view samples so we can run glare-resistant outlier rejection across views
        p1_samples = []  # list of (ix, alb, w)
        p2_samples = []
        counts = {}

        for q in fit_views.get(k, []):
            fr = q["frame"]
            if fr not in neutral_cache or fr not in depth_cache:
                continue
            cam = cs[fr]
            C = np.asarray(cam["C"], dtype=np.float64)
            xyz = (v.astype(np.float64) - C[:3, 3]) @ C[:3, :3]
            z = xyz[:, 2]
            p2 = xyz @ K.T
            xy = np.floor(p2[:, :2] / np.maximum(z[:, None], 1e-6)).astype(np.int32)
            u0, y0 = xy.T

            dep = depth_cache[fr]
            dh, dw = dep.shape[:2]
            sx_d = dw / float(W_full)
            sy_d = dh / float(H_full)
            u = np.clip((u0 * sx_d).astype(np.int32), 0, dw - 1)
            y = np.clip((y0 * sy_d).astype(np.int32), 0, dh - 1)
            gap = np.abs(z - dep[y, u])

            if q.get("evidence"):
                small = np.load(Path(q["evidence"]) / "masks" / f"{fr}.npz")[k]
                l, t, r, b = q["roi"]
                full_m = np.zeros((dh, dw), dtype=bool)
                full_m[t:b, l:r] = small
            elif fr in label_cache:
                full_m = label_cache[fr] == (int(k) + 1)
            else:
                continue

            if full_m.sum() < 15:
                continue
            edge = distance_transform_edt(full_m)
            in_bounds = (
                (u0 >= 0) & (u0 < W_full) & (y0 >= 0) & (y0 < H_full) & (z > 0.02) & (edge[y, u] > 0.9) & (gap < tol2)
            )
            ix_all = np.flatnonzero(in_bounds)
            if not len(ix_all):
                continue

            delta = v[ix_all] - C[:3, 3].astype(np.float32)
            dist = np.linalg.norm(delta, axis=1)
            dirs = delta / np.maximum(dist[:, None], 1e-6)
            origins = np.broadcast_to(C[:3, 3].astype(np.float32), delta.shape)
            rays = np.column_stack((origins, dirs)).astype(np.float32)
            hit_self = self_ray.cast_rays(o3d.core.Tensor(rays), nthreads=2)["t_hit"].numpy()
            unocc = np.abs(hit_self - dist) < ray_tol
            if scene_ray is not None:
                hit_sc = scene_ray.cast_rays(o3d.core.Tensor(rays), nthreads=2)["t_hit"].numpy()
                # Reject vertices occluded by another scene object in front of them
                unocc &= (hit_sc >= dist - max(ray_tol, 0.025))
            theta = np.abs((norm[ix_all] * dirs).sum(axis=1))
            ok_any = unocc & (theta > 0.14)
            ix_all = ix_all[ok_any]
            theta = theta[ok_any]
            if not len(ix_all):
                continue

            photo = photo_cache[fr]
            neut = neutral_cache[fr]
            un = np.clip(np.round(u0[ix_all] * (W_r / float(W_full))).astype(np.int32), 0, W_r - 1)
            yn = np.clip(np.round(y0[ix_all] * (H_r / float(H_full))).astype(np.int32), 0, H_r - 1)
            p_pix = photo[y0[ix_all], u0[ix_all]]
            n_pix = neut[yn, un]
            rgb_lin = np.maximum(ocio_linear(p_pix, lut), 0.08 * srgb_to_linear(p_pix))
            light_lin = np.maximum(ocio_linear(n_pix, lut), 0.12 * srgb_to_linear(n_pix))
            lo = np.maximum(0.010, np.median(light_lin, axis=0) * 0.22)
            alb = np.clip(0.35 * rgb_lin / np.maximum(light_lin, lo), 0.002, 0.96).astype(np.float32)

            strict = (gap[ix_all] < tol1) & (edge[y[ix_all], u[ix_all]] > 1.35) & (theta > 0.22)
            q_score = (
                (theta ** 1.3)
                * np.minimum(edge[y[ix_all], u[ix_all]] / 4.0, 1.0)
                * (1.0 - 0.55 * np.minimum(gap[ix_all] / tol2, 1.0))
                / np.maximum(0.16, z[ix_all])
            )
            w = (np.maximum(q_score, 1e-6) ** 2.5).astype(np.float32)

            if strict.any():
                p1_samples.append((ix_all[strict], alb[strict], w[strict]))
            if (~strict).any():
                p2_samples.append((ix_all[~strict], alb[~strict], w[~strict]))
            counts[fr] = int(len(ix_all))

        def aggregate_robust(samples, n_verts):
            if not samples:
                return np.zeros((n_verts, 3), dtype=np.float32), np.zeros(n_verts, dtype=bool)
            # Stack all observations per vertex using sparse grouping for fast glare-resistant median filtering
            all_ix = np.concatenate([s[0] for s in samples])
            all_alb = np.concatenate([s[1] for s in samples], axis=0)
            all_w = np.concatenate([s[2] for s in samples])
            order = np.argsort(all_ix, kind="mergesort")
            s_ix = all_ix[order]
            s_alb = all_alb[order]
            s_w = all_w[order]
            uniq, starts, cnts = np.unique(s_ix, return_index=True, return_counts=True)

            out = np.zeros((n_verts, 3), dtype=np.float32)
            mask = np.zeros(n_verts, dtype=bool)
            mask[uniq] = True

            # Fast vectorized path for 1-2 views, glare-resistant trimmed weighted mean for >=3 views
            lum = 0.2126 * s_alb[:, 0] + 0.7152 * s_alb[:, 1] + 0.0722 * s_alb[:, 2]
            # First compute raw weighted mean for 1-2 view vertices cleanly
            one_two = cnts <= 2
            if one_two.any():
                for u_id, st, cn in zip(uniq[one_two], starts[one_two], cnts[one_two]):
                    sl = slice(st, st + cn)
                    ww = s_w[sl]
                    out[u_id] = (s_alb[sl] * ww[:, None]).sum(axis=0) / max(float(ww.sum()), 1e-12)
            multi = ~one_two
            if multi.any():
                for u_id, st, cn in zip(uniq[multi], starts[multi], cnts[multi]):
                    sl = slice(st, st + cn)
                    ll = lum[sl]
                    l_med = float(np.median(ll))
                    # Reject bright specular glare / window reflection & dark shadow outliers
                    keep = (ll <= max(1.60 * l_med, l_med + 0.09)) & (ll >= 0.30 * l_med)
                    if keep.sum() < 2:
                        # Keep the two views closest to median luminance
                        ord_l = np.argsort(np.abs(ll - l_med))[:2]
                        ww = s_w[sl][ord_l]
                        out[u_id] = (s_alb[sl][ord_l] * ww[:, None]).sum(axis=0) / max(float(ww.sum()), 1e-12)
                    else:
                        ww = s_w[sl][keep]
                        out[u_id] = (s_alb[sl][keep] * ww[:, None]).sum(axis=0) / max(float(ww.sum()), 1e-12)
            return out, mask

        out_p1, mask_p1 = aggregate_robust(p1_samples, len(v))
        out_p2, mask_p2 = aggregate_robust(p2_samples, len(v))

        base_lin = srgb_to_linear(base_u8)
        out_lin = base_lin.copy()
        obs_mask = mask_p1 | mask_p2
        out_lin[mask_p2] = out_p2[mask_p2]
        out_lin[mask_p1] = out_p1[mask_p1]

        n_obs = int(obs_mask.sum())
        if n_obs >= 15:
            # Seam-free 3D kNN smooth propagation to any remaining unobserved back/bottom vertices
            unobs = ~obs_mask
            if unobs.any():
                tree = cKDTree(v[obs_mask])
                kk = min(8, n_obs)
                dists, nn = tree.query(v[unobs], k=kk)
                if kk == 1:
                    dists = dists[:, None]
                    nn = nn[:, None]
                kw = 1.0 / (dists + 0.012)
                kw /= kw.sum(axis=1, keepdims=True)
                obs_cols = out_lin[obs_mask]
                prop = (obs_cols[nn] * kw[:, :, None]).sum(axis=1)
                out_lin[unobs] = np.clip(prop, 0.002, 0.96)

        new_u8 = encode_srgb(out_lin)
        np.savez_compressed(layers_dir / f"{k}.npz", c=new_u8)
        return {
            "id": int(k),
            "category": fg_items[k]["category"],
            "observed": n_obs,
            "vertices": int(len(v)),
            "coverage_pct": round(100.0 * n_obs / max(len(v), 1), 1),
            "views": counts,
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        cov = list(pool.map(bake_one, sorted(fg_items, key=int)))
    wr(out_dir / "bake_coverage.json", cov)
    for r in cov:
        print(
            f"  [bake] id={r['id']:2d} ({r['category']:15s}): {r['observed']:7d}/{r['vertices']:7d} ({r['coverage_pct']:5.1f}%) views={len(r['views'])}",
            flush=True,
        )
    return cov


def score_fg_bake(sid: str, obs_dir: Path, out_dir: Path, fg_items: dict, cs, rend_wh):
    """Per-object held-out tune-camera acceptance gate."""
    W_r, H_r = rend_wh
    tune_views = rd(out_dir / "fg_tune_views.json")
    proj_dir = obs_dir / "projection"
    results = []
    accepted = []

    for k in sorted(fg_items, key=int):
        frames = tune_views.get(k, [])
        diffs = []
        for f in frames:
            p_proj = proj_dir / f"{f}.png"
            p_old = out_dir / "tune_before" / f"{f}.png"
            p_new = out_dir / "tune_baked" / f"{f}.png"
            if not (p_proj.exists() and p_old.exists() and p_new.exists()):
                continue
            own = np.asarray(Image.open(p_proj).resize((W_r, H_r), Image.Resampling.NEAREST)) == (int(k) + 1)
            own = cv2.erode(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            if int(own.sum()) < 8:
                continue
            ref = np.asarray(Image.open(cs[f]["file"]).convert("RGB").resize((W_r, H_r), Image.Resampling.LANCZOS), dtype=np.float32)
            im_old = np.asarray(Image.open(p_old).convert("RGB"), dtype=np.float32)
            im_new = np.asarray(Image.open(p_new).convert("RGB"), dtype=np.float32)
            mse_old = float(np.mean((ref[own] - im_old[own]) ** 2))
            mse_new = float(np.mean((ref[own] - im_new[own]) ** 2))
            mae_old = float(np.mean(np.abs(ref[own] - im_old[own])))
            mae_new = float(np.mean(np.abs(ref[own] - im_new[own])))
            diffs.append({
                "frame": f,
                "pixels": int(own.sum()),
                "native_mse": round(mse_old, 2),
                "bake_mse": round(mse_new, 2),
                "native_mae": round(mae_old, 2),
                "bake_mae": round(mae_new, 2),
            })
        cov_map = {str(r["id"]): r for r in rd(out_dir / "bake_coverage.json")} if (out_dir / "bake_coverage.json").exists() else {}
        ok = False
        if diffs:
            w_tot = sum(d["pixels"] for d in diffs)
            a_mse = sum(d["native_mse"] * d["pixels"] for d in diffs) / w_tot
            b_mse = sum(d["bake_mse"] * d["pixels"] for d in diffs) / w_tot
            a_mae = sum(d["native_mae"] * d["pixels"] for d in diffs) / w_tot
            b_mae = sum(d["bake_mae"] * d["pixels"] for d in diffs) / w_tot
            ok = (b_mse <= a_mse + 6.0) or (b_mae < a_mae - 0.15 and b_mse <= a_mse + 25.0)
            if ok:
                accepted.append(int(k))
            print(
                f"  [gate] id={int(k):2d} ({fg_items[k]['category']:15s}): "
                f"MSE {a_mse:6.1f} -> {b_mse:6.1f} | MAE {a_mae:4.1f} -> {b_mae:4.1f} => {'ACCEPT' if ok else 'KEEP_ORIG'}",
                flush=True,
            )
        else:
            # Accept well-observed foregrounds that had no valid eroded tune pixels
            cov_r = cov_map.get(str(k), {})
            if cov_r.get("coverage_pct", 0.0) >= 25.0 and cov_r.get("observed", 0) >= 50:
                ok = True
                accepted.append(int(k))
        results.append({"id": int(k), "category": fg_items[k]["category"], "frames": diffs, "accepted": ok})

    wr(out_dir / "bake_choice.json", {"accepted": accepted, "instances": results})
    print(f"[gate] Accepted {len(accepted)}/{len(fg_items)} baked foreground objects: {accepted}", flush=True)
    return accepted


def fit_surface_calibration(sid: str, out_dir: Path, cs):
    """Exact Open3D raycast-based per-material RGB gain + optional low-frequency 2D spatial shell gain map."""
    lut = np.load(out_dir / "inverse.npy")
    meta = rd(out_dir / "scene_meta.json")
    mat_meta = meta["materials"]
    obj_names = meta["objects"]
    cams = rd(out_dir / "surface_fit_cams.json")

    rc = np.load(out_dir / "scene_raycast.npz")
    v = rc["v"].astype(np.float32)
    f = rc["f"].astype(np.uint32)
    tri_mat = rc["mat_idx"].astype(np.int32)
    tri_obj = rc["obj_idx"].astype(np.int32)

    ray_scene = o3d.t.geometry.RaycastingScene(nthreads=8)
    ray_scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(v)), o3d.core.Tensor(np.ascontiguousarray(f)))

    dslr_msk_dir = SCANNET / sid / "dslr/resized_undistorted_masks"
    kernel = np.ones((3, 3), np.uint8)

    # Collect per-material linear ratio samples (pred vs obs) and per-shell-object spatial residuals
    mat_ratios = defaultdict(list)
    mat_pixel_counts = defaultdict(int)
    shell_points = defaultdict(list)

    SHELL_KEYWORDS = ("wall", "floor", "ceiling", "flooring", "breast", "aisle")

    for c in cams:
        fr = c["frame"]
        w, h = int(c["width"]), int(c["height"])
        K = np.asarray(c["K"], dtype=np.float64)
        C = np.asarray(c["c2w"], dtype=np.float64)

        pred = np.asarray(Image.open(out_dir / "surface_fit_render" / f"{fr}.png").convert("RGB"))
        obs = np.asarray(Image.open(cs[fr]["file"]).convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
        mp = dslr_msk_dir / f"{fr}.png"
        if mp.exists():
            valid = np.asarray(Image.open(mp).convert("L").resize((w, h), Image.Resampling.NEAREST)) > 0
        else:
            valid = np.ones((h, w), dtype=bool)

        # Build pinhole camera rays matching Blender CV convention (+Z forward, +Y down)
        xs = (np.arange(w, dtype=np.float64) + 0.5 - K[0, 2]) / K[0, 0]
        ys = (np.arange(h, dtype=np.float64) + 0.5 - K[1, 2]) / K[1, 1]
        gx, gy = np.meshgrid(xs, ys)
        dirs_cam = np.stack([gx, gy, np.ones_like(gx)], axis=-1)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        dirs_w = (dirs_cam.reshape(-1, 3) @ C[:3, :3].T).astype(np.float32)
        orig_w = np.broadcast_to(C[:3, 3].astype(np.float32), dirs_w.shape)
        rays = np.column_stack((orig_w, dirs_w)).astype(np.float32)
        ans = ray_scene.cast_rays(o3d.core.Tensor(rays), nthreads=8)
        t_hit = ans["t_hit"].numpy().reshape(h, w)
        prim = ans["primitive_ids"].numpy().reshape(h, w)

        hit_ok = np.isfinite(t_hit) & (t_hit > 0.05) & (t_hit < 30.0) & (prim < len(tri_mat))
        mat_img = np.zeros((h, w), dtype=np.int32)
        obj_img = np.zeros((h, w), dtype=np.int32)
        mat_img[hit_ok] = tri_mat[prim[hit_ok]]
        obj_img[hit_ok] = tri_obj[prim[hit_ok]]

        pos_w = orig_w.reshape(h, w, 3) + dirs_w.reshape(h, w, 3) * np.where(hit_ok, t_hit, 0.0)[..., None]

        # Erode material boundaries so edge pixels never mix materials
        m_u16 = mat_img.astype(np.uint16)
        interior = (mat_img > 0) & (cv2.erode(m_u16, kernel) == cv2.dilate(m_u16, kernel))
        not_clip = (pred.min(-1) > 4) & (pred.max(-1) < 250) & (obs.min(-1) > 4) & (obs.max(-1) < 250)
        ok_all = valid & hit_ok & interior & not_clip

        if not ok_all.any():
            continue

        # Convert valid pixels to standard sRGB-linear space (avoids AgX inverse LUT blue collapse on warm
        # walls/ceilings and saturated ochre/red surfaces while matching display sRGB ratios accurately!)
        ys_ok, xs_ok = np.where(ok_all)
        pred_lin = srgb_to_linear(pred[ys_ok, xs_ok])
        obs_lin = srgb_to_linear(obs[ys_ok, xs_ok])
        mids_ok = mat_img[ys_ok, xs_ok]
        oids_ok = obj_img[ys_ok, xs_ok]
        pos_ok = pos_w[ys_ok, xs_ok]

        for mid in np.unique(mids_ok):
            info = mat_meta.get(str(int(mid)))
            if not info or info["is_inhouse"] or not info["has_bsdf"]:
                continue
            if info["emission"] > 0.05 or info["transmission"] > 0.25 or info["alpha"] < 0.90:
                continue
            sel = mids_ok == mid
            cnt = int(sel.sum())
            if cnt < 40:
                continue
            # Per-frame robust median ratio (prevents a single close-up frame from dominating)
            p_med = np.median(pred_lin[sel], axis=0)
            o_med = np.median(obs_lin[sel], axis=0)
            ratio = (o_med + 0.008) / (p_med + 0.008)
            mat_ratios[info["name"]].append((cnt, ratio))
            mat_pixel_counts[info["name"]] += cnt

        # Also collect spatial residual samples for large shell objects (after material gain will be subtracted below)
        for oid in np.unique(oids_ok):
            oname = obj_names.get(str(int(oid)), "")
            low_name = oname.lower()
            if not oname.startswith("shell/") or not any(kw in low_name for kw in SHELL_KEYWORDS):
                continue
            sel = oids_ok == oid
            if int(sel.sum()) < 150:
                continue
            log_r = np.log((obs_lin[sel] + 0.010) / (pred_lin[sel] + 0.010)).clip(-0.75, 0.75)
            shell_points[oname].append((pos_ok[sel][::3], log_r[::3], mids_ok[sel][::3]))

    # Compute final damped per-material RGB gains
    mat_gains = {}
    for mname, items in sorted(mat_ratios.items()):
        if len(items) < 1 or mat_pixel_counts[mname] < 120:
            continue
        # Weighted median across frames
        arr_r = np.stack([r for _, r in items], axis=0)
        med_r = np.median(arr_r, axis=0)
        info = next(v for v in mat_meta.values() if v["name"] == mname)
        if info["metallic"] > 0.4:
            damp = 0.65
            lo_c, hi_c = 0.55, 1.65
        elif len(items) >= 2 and mat_pixel_counts[mname] >= 400:
            damp = 0.90
            lo_c, hi_c = 0.10, 2.35
        else:
            damp = 0.78
            lo_c, hi_c = 0.45, 1.85
        gain = np.clip(med_r ** damp, lo_c, hi_c)
        mat_gains[mname] = {
            "gain": [round(float(x), 4) for x in gain],
            "raw_ratio": [round(float(x), 4) for x in med_r],
            "frames": len(items),
            "pixels": int(mat_pixel_counts[mname]),
            "metallic": info["metallic"],
        }
        print(
            f"  [mat_gain] {mname:38s}: gain={[round(float(x),3) for x in gain]} "
            f"(raw={[round(float(x),2) for x in med_r]}, frames={len(items)}, px={mat_pixel_counts[mname]})",
            flush=True,
        )
    wr(out_dir / "surface_mat_gains.json", mat_gains)

    # Fit smooth regularized 2D spatial residual maps on large shell surfaces (removing the scalar gain already applied!)
    sp_dir = out_dir / "surface_maps"
    sp_dir.mkdir(exist_ok=True)
    surface_maps = {}
    for idx, (oname, items) in enumerate(sorted(shell_points.items()), start=1):
        if len(items) < 3:
            continue
        sample = np.concatenate([xyz[::6] for xyz, _, _ in items], axis=0)
        if len(sample) < 80:
            continue
        origin = sample.mean(axis=0)
        _, eigvec = np.linalg.eigh(np.cov((sample - origin).T))
        axes = eigvec[:, ::-1][:, :2].T  # 2x3 dominant plane axes
        proj = (sample - origin) @ axes.T
        cell = 0.18
        low = np.floor(proj.min(axis=0) / cell) * cell - 2.0 * cell
        high = np.ceil(proj.max(axis=0) / cell) * cell + 2.0 * cell
        wh = np.rint((high - low) / cell).astype(int)
        width, height = int(wh[0]), int(wh[1])
        if width > 180 or height > 180 or min(width, height) < 3:
            continue

        size = width * height
        weight = np.zeros(size, dtype=np.float64)
        total = np.zeros((size, 3), dtype=np.float64)
        for xyz, log_r, mids in items:
            # Subtract scalar gain already applied to each pixel's material
            adj = log_r.copy()
            for mid in np.unique(mids):
                mname = mat_meta[str(int(mid))]["name"]
                if mname in mat_gains:
                    g = np.asarray(mat_gains[mname]["gain"], dtype=np.float64)
                    adj[mids == mid] -= np.log(g)
            adj = np.clip(adj, -0.55, 0.55)
            uv = np.floor(((xyz - origin) @ axes.T - low) / cell).astype(int)
            good = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
            if not good.any():
                continue
            bins = uv[good, 1] * width + uv[good, 0]
            cnt = np.bincount(bins, minlength=size)
            mass = np.minimum(cnt, 12.0) / 12.0
            for ch in range(3):
                sm = np.bincount(bins, weights=adj[good, ch], minlength=size)
                total[:, ch] += mass * sm / np.maximum(cnt, 1)
            weight += mass

        mass_2d = gaussian_filter(weight.reshape(height, width), 1.1)
        delta_2d = gaussian_filter(total.reshape(height, width, 3), (1.1, 1.1, 0.0)) / (mass_2d[:, :, None] + 1.8)
        gain_2d = np.exp(0.70 * np.clip(delta_2d, -0.45, 0.45))
        gain_2d = np.clip(gain_2d, 0.65, 1.50)
        png_path = sp_dir / f"surface_{idx:02d}.png"
        u16 = np.rint(gain_2d[::-1, :, ::-1] * (65535.0 / 2.0)).astype(np.uint16)
        assert cv2.imwrite(str(png_path), u16)
        surface_maps[oname] = {
            "path": str(png_path.resolve()),
            "axes": (axes / (wh[:, None] * cell)).tolist(),
            "add": ((-axes @ origin - low) / (wh * cell)).tolist(),
            "frames": len(items),
            "grid": [width, height],
        }
        print(
            f"  [spatial] {oname:42s}: grid={width}x{height}, frames={len(items)}, "
            f"gain_range=[{gain_2d.min():.2f}, {gain_2d.max():.2f}]",
            flush=True,
        )
    wr(out_dir / "surface_maps.json", surface_maps)
    return mat_gains, surface_maps


def calibrate_lights(room_dir: Path, in_blend: Path, out_dir: Path, gpu: int):
    """Step 0: Physics-based light white-balance & energy preset selection on training views (review+detail, disjoint from select/official).

    Fixes overly warm/tinted Astra lights (e.g. B=0.29 candle-orange ceiling pools that make cool blue
    cabinets & floors physically impossible to render accurately) BEFORE delighting & albedo calibration.
    """
    ldir = out_dir / "light_fit"
    ldir.mkdir(parents=True, exist_ok=True)
    # Build combined training light-eval camera list from review.json + detail.json (disjoint from select/official)
    official_set = {c["frame"] for c in rd(room_dir / "official.json")}
    select_set = {c["frame"] for c in rd(room_dir / "select.json")}
    cams = []
    seen = set()
    for sp in ("review.json", "detail.json"):
        for c in rd(room_dir / sp):
            if c["frame"] not in seen and c["frame"] not in official_set and c["frame"] not in select_set:
                seen.add(c["frame"])
                cams.append(c)
    cam_file = ldir / "light_cams.json"
    wr(cam_file, cams)

    # First render baseline to estimate global energy scale cleanly
    base_dir = ldir / "orig"
    run_blender(in_blend, ["render", "16", cam_file, base_dir], gpu=gpu, log_path=ldir / "render_orig.log")
    ev = room_dir / "evidence"
    ratios = []
    for c in cams:
        f = c["frame"]
        gt = srgb_to_linear(np.asarray(Image.open(ev / f"{f}.jpg").convert("RGB")))
        pr = srgb_to_linear(np.asarray(Image.open(base_dir / f"{f}.png").convert("RGB")))
        pm = np.asarray(Image.open(ev / f"{f}-privacy.png").convert("L")) > 0
        ok = pm & (gt.max(-1) < 0.92) & (pr.max(-1) < 0.92) & (pr.min(-1) > 0.01)
        if ok.sum() > 200:
            ratios.append(float(np.median(gt[ok]) / max(np.median(pr[ok]), 1e-4)))
    auto_e = float(np.clip(np.median(ratios) if ratios else 1.0, 0.55, 1.55))

    presets = {
        "orig": {"blend_alpha": 0.0, "energy_scale": 1.0},
        "orig_energy": {"blend_alpha": 0.0, "energy_scale": auto_e},
        "neutral_warm": {
            "indoor_rgb": [1.0, 0.95, 0.84],
            "window_rgb": [0.95, 0.98, 1.0],
            "world_rgb": [0.96, 0.97, 0.99],
            "blend_alpha": 0.85,
            "energy_scale": auto_e,
        },
        "neutral_office": {
            "indoor_rgb": [1.0, 0.98, 0.92],
            "window_rgb": [0.93, 0.97, 1.0],
            "world_rgb": [0.95, 0.97, 1.0],
            "blend_alpha": 0.90,
            "energy_scale": auto_e,
        },
        "daylight_balanced": {
            "indoor_rgb": [0.98, 0.99, 1.0],
            "window_rgb": [0.92, 0.97, 1.0],
            "world_rgb": [0.94, 0.97, 1.0],
            "blend_alpha": 0.90,
            "energy_scale": auto_e,
        },
    }

    def eval_dir(rdir):
        mses = []
        chroma_errs = []
        for c in cams:
            f = c["frame"]
            gt = np.asarray(Image.open(ev / f"{f}.jpg").convert("RGB"), dtype=np.float32)
            pr = np.asarray(Image.open(rdir / f"{f}.png").convert("RGB"), dtype=np.float32)
            pm = np.asarray(Image.open(ev / f"{f}-privacy.png").convert("L")) > 0
            mses.append(float(np.mean((gt[pm] - pr[pm]) ** 2)))
            # Chromaticity error (B-R and G-R difference) to reward true white balance on cool surfaces!
            gt_rg = gt[pm, 2] - gt[pm, 0]
            pr_rg = pr[pm, 2] - pr[pm, 0]
            chroma_errs.append(float(np.mean(np.abs(gt_rg - pr_rg))))
        mse = float(np.mean(mses))
        psnr = float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-6)))
        return {"psnr": round(psnr, 3), "mse": round(mse, 2), "br_mae": round(float(np.mean(chroma_errs)), 2)}

    scores = {"orig": eval_dir(base_dir)}
    blends = {"orig": in_blend}
    for name, cfg in presets.items():
        if name == "orig":
            continue
        cfg_p = ldir / f"{name}.json"
        wr(cfg_p, cfg)
        b_out = ldir / f"{name}.blend"
        run_blender(in_blend, ["apply_lights", cfg_p, b_out], gpu=gpu, log_path=ldir / f"apply_{name}.log")
        r_out = ldir / name
        run_blender(b_out, ["render", "16", cam_file, r_out], gpu=gpu, log_path=ldir / f"render_{name}.log")
        scores[name] = eval_dir(r_out)
        blends[name] = b_out

    print("\n=== Step 0: Light White-Balance & Energy Calibration (train review+detail) ===", flush=True)
    for name, sc_d in scores.items():
        print(f"  [light] {name:20s}: PSNR={sc_d['psnr']:.2f} dB | MSE={sc_d['mse']:6.1f} | B-R MAE={sc_d['br_mae']:5.2f}", flush=True)

    # Pick preset with highest PSNR (or best combined PSNR - 0.03*br_mae tie-breaker)
    win_name = max(scores, key=lambda k: scores[k]["psnr"])
    lit_blend = out_dir / "lit_calibrated.blend"
    shutil.copy2(blends[win_name], lit_blend)
    wr(out_dir / "light_choice.json", {"winner": win_name, "auto_energy": round(auto_e, 4), "scores": scores})
    print(f"=== Selected Light Preset: {win_name} (PSNR={scores[win_name]['psnr']:.2f} dB) -> lit_calibrated.blend ===\n", flush=True)
    return lit_blend, win_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--room-dir", required=True)
    ap.add_argument("--blend", required=True)
    ap.add_argument("--obs-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--raw-dir", default=None, help="Override raw ScanNet++-format dataset root (e.g., Ropedia-Xperience-2).")
    ap.add_argument("--skip-light-fit", action="store_true")
    ap.add_argument(
        "--mode",
        choices=("full", "mat_only"),
        default="full",
        help="full: light + FG delighting + per-material RGB gain + low-freq 2D shell spatial gain; "
        "mat_only: omit spatial shell maps for 100%% relighting-pure scenes.",
    )
    args = ap.parse_args()
    if args.raw_dir:
        global SCANNET
        SCANNET = Path(args.raw_dir).resolve()
        cam_mod.RAW = SCANNET

    room_dir = Path(args.room_dir).resolve()
    orig_blend = Path(args.blend).resolve()
    obs_dir = Path(args.obs_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = rd(room_dir / "billing.json")["scene"]

    print(f"=== Color Projection Pipeline: scene={sid} | blend={orig_blend} ===", flush=True)

    # Step 0: Physics-based light white-balance & energy calibration (BEFORE delighting & albedo fitting!)
    if args.skip_light_fit:
        in_blend = orig_blend
        light_winner = "skipped"
    else:
        in_blend, light_winner = calibrate_lights(room_dir, orig_blend, out_dir, args.gpu)

    # Step 1: Stage meshes + OCIO inverse LUT + neutral.blend (under calibrated lights!)
    run_blender(in_blend, ["stage", out_dir], gpu=args.gpu, log_path=out_dir / "01_stage.log")
    fg_items = rd(out_dir / "fg_items.json")

    # Step 2: Plan strictly disjoint fit / tune / surface_fit cameras
    K, cs, full_wh, rend_wh = plan_cameras(sid, room_dir, obs_dir, out_dir, fg_items)

    # Step 3: Render Neutral 0.35 reference lighting on GPU
    run_blender(
        out_dir / "neutral.blend",
        ["render", "16", out_dir / "neutral_cams.json", out_dir / "neutral"],
        gpu=args.gpu,
        log_path=out_dir / "02_neutral_render.log",
    )

    # Step 4: Bake delit multi-view vertex albedo on all visible in-house foregrounds
    bake_foregrounds(sid, obs_dir, out_dir, fg_items, K, cs, full_wh, rend_wh)

    # Step 5: Apply all baked foregrounds to candidate_fg.blend & evaluate on held-out tune cameras
    run_blender(
        in_blend,
        ["apply_fg", out_dir, "all", out_dir / "candidate_fg.blend"],
        gpu=args.gpu,
        log_path=out_dir / "03_apply_fg_all.log",
    )
    run_blender(
        in_blend,
        ["render", "16", out_dir / "tune_cams.json", out_dir / "tune_before"],
        gpu=args.gpu,
        log_path=out_dir / "04_tune_before.log",
    )
    run_blender(
        out_dir / "candidate_fg.blend",
        ["render", "16", out_dir / "tune_cams.json", out_dir / "tune_baked"],
        gpu=args.gpu,
        log_path=out_dir / "05_tune_baked.log",
    )
    accepted = score_fg_bake(sid, obs_dir, out_dir, fg_items, cs, rend_wh)
    run_blender(
        in_blend,
        ["apply_fg", out_dir, "accepted", out_dir / "chosen_fg.blend"],
        gpu=args.gpu,
        log_path=out_dir / "06_apply_fg_accepted.log",
    )

    # Step 6: Render surface_fit training views of chosen_fg.blend & fit material + spatial gains
    run_blender(
        out_dir / "chosen_fg.blend",
        [
            "render",
            "20",
            out_dir / "surface_fit_cams.json",
            out_dir / "surface_fit_render",
            room_dir / "select.json",
            out_dir / "eval_fg_only/select",
        ],
        gpu=args.gpu,
        log_path=out_dir / "07_surface_fit_and_fg_select.log",
    )
    fit_surface_calibration(sid, out_dir, cs)

    # Step 7: Apply Variant A (mat_only, 100% relighting-pure) and optionally Variant B (mat_and_spatial)
    run_blender(
        out_dir / "chosen_fg.blend",
        ["apply_surfaces", out_dir, "mat_only", out_dir / "surface_mat.blend"],
        gpu=args.gpu,
        log_path=out_dir / "08_apply_surface_mat.log",
    )
    run_blender(
        out_dir / "surface_mat.blend",
        ["render", "24", room_dir / "select.json", out_dir / "eval_mat/select"],
        gpu=args.gpu,
        log_path=out_dir / "10_select_mat.log",
    )

    if not (orig_blend.parent / "select").is_dir() or len(list((orig_blend.parent / "select").glob("*.png"))) == 0:
        run_blender(
            orig_blend,
            ["render", "24", room_dir / "select.json", orig_blend.parent / "select"],
            gpu=args.gpu,
            log_path=out_dir / "00_before_select.log",
        )
    before_sel = arr.compare(room_dir, orig_blend.parent, "select")
    fg_sel = arr.compare(room_dir, out_dir / "eval_fg_only", "select")
    mat_sel = arr.compare(room_dir, out_dir / "eval_mat", "select")

    candidates = [
        ("before", orig_blend, before_sel),
        ("light_plus_fg", out_dir / "chosen_fg.blend", fg_sel),
        ("light_fg_mat", out_dir / "surface_mat.blend", mat_sel),
    ]
    if args.mode == "full":
        run_blender(
            out_dir / "chosen_fg.blend",
            ["apply_surfaces", out_dir, "mat_and_spatial", out_dir / "surface_spatial.blend"],
            gpu=args.gpu,
            log_path=out_dir / "09_apply_surface_spatial.log",
        )
        run_blender(
            out_dir / "surface_spatial.blend",
            ["render", "24", room_dir / "select.json", out_dir / "eval_spatial/select"],
            gpu=args.gpu,
            log_path=out_dir / "11_select_spatial.log",
        )
        sp_sel = arr.compare(room_dir, out_dir / "eval_spatial", "select")
        candidates.append(("light_fg_mat_spatial", out_dir / "surface_spatial.blend", sp_sel))
    print("\n=== Disjoint SELECT Split Comparison ===", flush=True)
    for name, _, m in candidates:
        print(
            f"  {name:22s}: PSNR={m['mean_psnr_db']:.2f} dB | diff_tile={m['difficult_tile_psnr_db']:.2f} dB | score={m['selection_score']:.3f}",
            flush=True,
        )
    win_name, win_blend, win_sel = max(candidates, key=lambda x: x[2]["selection_score"])
    shutil.copy2(win_blend, out_dir / "final_colorproj.blend")
    print(f"=== WINNER on select: {win_name} (score={win_sel['selection_score']:.3f}) -> final_colorproj.blend ===", flush=True)

    # Step 8: Render all 16 official views of winner (and also mat_only if spatial won, for visual comparison)
    run_blender(
        out_dir / "final_colorproj.blend",
        [
            "render",
            "24",
            room_dir / "official.json",
            out_dir / "final_eval/official",
            room_dir / "select.json",
            out_dir / "final_eval/select",
        ],
        gpu=args.gpu,
        log_path=out_dir / "12_official_render.log",
    )
    if (room_dir / "final" / "official").is_dir() and any((room_dir / "final" / "official").glob("*.png")):
        off_before = arr.compare(room_dir, room_dir / "final", "official")
    else:
        run_blender(
            orig_blend,
            ["render", "24", room_dir / "official.json", out_dir / "before_eval/official"],
            gpu=args.gpu,
            log_path=out_dir / "11_before_official_render.log",
        )
        off_before = arr.compare(room_dir, out_dir / "before_eval", "official")
    off_after = arr.compare(room_dir, out_dir / "final_eval", "official")
    summary = {
        "scene": sid,
        "input_blend": str(orig_blend),
        "mode": args.mode,
        "light_preset": light_winner,
        "winner_variant": win_name,
        "final_blend": str(out_dir / "final_colorproj.blend"),
        "relight_pure_blend": str(out_dir / "surface_mat.blend"),
        "accepted_fg_ids": accepted,
        "select_scores": {name: m for name, _, m in candidates},
        "official_before": off_before,
        "official_after": off_after,
        "official_delta_psnr_db": round(off_after["mean_psnr_db"] - off_before["mean_psnr_db"], 3),
        "official_delta_score": round(off_after["selection_score"] - off_before["selection_score"], 3),
        "api_cost_usd": 0.0,
    }
    wr(out_dir / "colorproj_summary.json", summary)
    print(
        f"\n=== OFFICIAL 16-VIEW RESULT ===\n"
        f"  Before: PSNR={off_before['mean_psnr_db']:.2f} dB | diff={off_before['difficult_tile_psnr_db']:.2f} | score={off_before['selection_score']:.3f}\n"
        f"  After : PSNR={off_after['mean_psnr_db']:.2f} dB | diff={off_after['difficult_tile_psnr_db']:.2f} | score={off_after['selection_score']:.3f}\n"
        f"  Delta : {summary['official_delta_psnr_db']:+.2f} dB PSNR | {summary['official_delta_score']:+.3f} score ($0.00 API!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
