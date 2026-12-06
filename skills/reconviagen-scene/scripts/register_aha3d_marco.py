"""Whole-room foreground registration using the real AHA3D Lite (box_seeds + DA.joint differentiable
silhouette/depth/chamfer optimization) + MARCO (DINOv2 feature matching with gravity_lock=True).

STRICTLY GT-3D-FREE during registration and seed selection:
  - Uses ONLY shared training/witness 2D instance masks + shared GT metric depth + DSLR RGB.
  - NEVER loads GT 3D reference meshes (`reference-instances/{id}.npz`) or GT 3D bboxes.
  - Produces gravity-locked candidate.npz, witness silhouette IoU, witness depth F@2cm,
    observed-surface F@2cm, and multi-view `witness.jpg` visual comparison crops.
"""
import hashlib, importlib.util, json, math, os, sys, traceback
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import open3d as o3d
import torch
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

SK = Path(__file__).resolve().parent
if str(SK) not in sys.path:
    sys.path.insert(0, str(SK))
from _paths import get_repo, get_runtime_search_paths, get_scannet_raw
import camera_io as cam_mod

REPO = get_repo()
cam_mod.RAW = get_scannet_raw()
sys.path[:0] = [str(p) for p in get_runtime_search_paths()]

import align_locked as al
from align_locked import DA, better, aha, MeshRenderer, ObjectData, load_marco, lasa1m
from candidate_pool import select_pools
from geometry_diagnostics import world_vertices
from surfaces import surface_sample, distance, tree, stats

NON_UPRIGHT_LABELS = {"fabric", "towel", "cloth", "curtain"}

def rd(p):
    return json.loads(Path(p).read_bytes())

def score_observed_cloud(t_tree, cloud_pts):
    """GT-3D-free surface agreement against multi-view observed training depth points."""
    if cloud_pts is None or len(cloud_pts) == 0:
        return {"obs_f_2cm": 0.0, "obs_cd_mm": 999.0}
    d_obs_to_mesh = distance(t_tree, cloud_pts.astype(np.float64))
    return {
        "obs_f_2cm": round(float(np.mean(d_obs_to_mesh <= 0.02)), 4),
        "obs_cd_mm": round(float(np.mean(d_obs_to_mesh) * 1000.0), 2),
    }


def mesh_topology_stats(v_world, face):
    """Fast GT-free topological cleanliness check on 1mm-welded vertices (ignores UV-seam splits; detects floating speckles)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    if len(face) == 0 or len(v_world) == 0:
        return {"n_components": 0, "significant_components": 0, "largest_cc_ratio": 0.0, "clean_body_ratio": 0.0}
    # Fast 1D-hashed 1mm vertex welding so UV-seam splits never look like disconnected fragments
    q = np.round(v_world * 1000.0).astype(np.int64) - np.floor(v_world.min(axis=0) * 1000.0).astype(np.int64)
    keys = q[:, 0] * 1_000_000_000_000 + q[:, 1] * 1_000_000 + q[:, 2]
    _, inv = np.unique(keys, return_inverse=True)
    n_u = int(inv.max()) + 1
    f_u = inv[face]
    e0, e1, e2 = f_u[:, 0], f_u[:, 1], f_u[:, 2]
    rows = np.concatenate([e0, e1, e2, e1, e2, e0])
    cols = np.concatenate([e1, e2, e0, e0, e1, e2])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_u, n_u))
    n_cc, labels = connected_components(adj, directed=False)
    face_cc = labels[e0]
    counts = np.bincount(face_cc, minlength=n_cc)
    largest_ratio = float(counts.max() / max(1, len(face)))
    # Clean body ratio: fraction of faces belonging to meaningful solid parts (>= 2% of total faces), ignoring tiny floating speckles
    sig_mask = counts >= max(15, 0.02 * len(face))
    clean_body_ratio = float(counts[sig_mask].sum() / max(1, len(face)))
    return {
        "n_components": int(n_cc),
        "significant_components": int(sig_mask.sum()),
        "largest_cc_ratio": round(largest_ratio, 4),
        "clean_body_ratio": round(clean_body_ratio, 4),
    }

def make_obs_frame(sid, oid, rec, K_dslr, cs):
    """Build an AHA3D Lite / MARCO observation dict from calibrated DSLR photo + reviewed SAM3 mask + depth."""
    f = rec["frame"]
    cam = cs[f]
    ev_root = Path(rec["evidence"])
    l, t, r, b = rec["roi"]
    dep_full = np.asarray(Image.open(ev_root / "projection" / f"{f}-z.png"))
    rgb_full = Image.open(cam["file"]).convert("RGB")
    sx = rgb_full.width / dep_full.shape[1]
    sy = rgb_full.height / dep_full.shape[0]
    # Expand crop slightly around ROI so silhouette borders have breathing room!
    pad = max(14, round(0.22 * max(r - l, b - t)))
    cl = max(0, l - pad); ct = max(0, t - pad)
    cr = min(dep_full.shape[1], r + pad); cb = min(dep_full.shape[0], b + pad)

    # Full-frame binary mask on projection raster, then crop to [cl, ct, cr, cb]
    m_small = np.asarray(np.load(ev_root / "masks" / f"{f}.npz")[str(oid)], bool)
    m_full = np.zeros(dep_full.shape, dtype=np.uint8)
    m_full[t:b, l:r] = m_small.astype(np.uint8)
    m_crop = m_full[ct:cb, cl:cr]
    z_crop = dep_full[ct:cb, cl:cr]

    rl, rt, rr, rb = int(round(cl * sx)), int(round(ct * sy)), int(round(cr * sx)), int(round(cb * sy))
    rgb_crop = np.asarray(rgb_full.crop((rl, rt, rr, rb)))

    # Resize to ~220px max dim (even dims) for fast differentiable rendering & DINOv2 matching
    rw, rh = rr - rl, rb - rt
    rate = 220.0 / max(rw, rh, 1)
    W = max(24, int(round(rw * rate / 2.0)) * 2)
    H = max(24, int(round(rh * rate / 2.0)) * 2)
    K = K_dslr.copy()
    K[0, 2] -= rl
    K[1, 2] -= rt
    K[0] *= W / max(rw, 1)
    K[1] *= H / max(rh, 1)
    C = np.asarray(cam["C"], dtype=np.float64)
    camera = dict(
        K=K.tolist(),
        camera_to_world=C.tolist(),
        world_to_camera=np.linalg.inv(C).tolist(),
        height=H,
        width=W,
    )
    return dict(
        frame_id=int(f[3:]) if f[3:].isdigit() else abs(hash(f)) % 100000,
        rgb=cv2.resize(rgb_crop, (W, H), interpolation=cv2.INTER_AREA),
        mask=cv2.resize(m_crop, (W, H), interpolation=cv2.INTER_NEAREST) > 0,
        raw_depth=cv2.resize(z_crop, (W, H), interpolation=cv2.INTER_NEAREST),
        depth_policy=lasa1m.DEPTH_POLICY,
        camera=camera,
        depth_nominal_size=[W, H],
        depth_K=K.tolist(),
    )

def estimate_discrete_up_axis(rawv, world, face, oid):
    """Estimate the object's upright axis in `world` space using closest discrete canonical axis + flat bottom normal."""
    linear = np.linalg.lstsq(np.column_stack((rawv, np.ones(len(rawv)))), world, rcond=None)[0][:3].T
    u, sigma, vh = np.linalg.svd(linear)
    u[:, -1] *= np.sign(np.linalg.det(u @ vh))
    rot = u @ vh
    best_ax = int(np.argmax(np.abs(rot[2, :])))
    axis = rot[:, best_ax] * (1.0 if rot[2, best_ax] >= 0 else -1.0)
    axis /= max(np.linalg.norm(axis), 1e-9)

    # Also check dominant bottom-face normal near the base (same principle as align_locked.up_cue)
    tri = world[face]
    norm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(norm, axis=1)
    norm /= np.maximum(area, 1e-12)[:, None]
    norm *= np.where(norm[:, 2:] < 0, -1.0, 1.0)
    q = np.quantile(world[:, 2], [0.02, 0.98])
    h = (tri.mean(1)[:, 2] - q[0]) / max(0.005, q[1] - q[0])
    ok = (norm[:, 2] > 0.72) & (area > 1e-10) & (h < 0.30)
    if ok.sum() >= 8:
        N = norm[ok]; wt = area[ok]
        rng = np.random.default_rng(815 + oid)
        pick = N[rng.choice(len(N), size=min(128, len(N)), p=wt / wt.sum())]
        best = max(pick, key=lambda n: wt[N @ n > np.cos(np.deg2rad(8))].sum())
        good = N @ best > np.cos(np.deg2rad(8))
        if wt[good].sum() / wt.sum() >= 0.22:
            cand = (N[good] * wt[good, None]).sum(0)
            cand /= max(np.linalg.norm(cand), 1e-9)
            # Accept bottom-normal refinement if within 20 deg of canonical axis
            if abs(float(cand @ axis)) > np.cos(np.deg2rad(20)):
                axis = cand
    return axis, best_ax

def run_job(sid, src_room, v3_room, job_name, audit_path, model):
    job = v3_room / job_name
    if not (job / "manifest.json").exists():
        print(f"Skipping missing {job_name}", flush=True)
        return
    K, cs = cam_mod.cams(sid)
    official = {f for f, c in cs.items() if c["split"] != "frames"}
    audit = rd(audit_path)
    labels = {r["id"]: r["label"] for r in audit["instances"]}
    vis = rd(src_room / "frame-inventory.json")["instances"]
    hold = {c["frame"] for c in rd(src_room / "select.json")}
    rows = rd(job / "manifest.json")

    for row in rows:
        i = row["instance_id"]
        tag = row["tag"]
        lbl = labels.get(i, "object")
        upright = lbl.lower() not in NON_UPRIGHT_LABELS
        out = job / "inspection_aha3d" / tag
        out.mkdir(exist_ok=True, parents=True)
        if (out / "metrics.json").is_file():
            continue
        src = job / "stage2_ours" / tag / "canonical_stage2.glb"
        if not src.exists():
            continue
        try:
            can = trimesh.load(src, force="mesh", process=False)
            rawv = np.asarray(can.vertices, dtype=np.float64)
            face = np.asarray(can.faces, dtype=np.int32)
            rgb = np.asarray(can.visual.vertex_colors, dtype=np.uint8)[:, :3].copy()

            W = np.array(rd(job / "cache" / (tag + ".json"))["world"])
            factor = rd(src.parent / "done.json")["factor"]
            pose = rd(job / "poses" / (tag + ".json"))
            world = world_vertices(rawv @ (np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) * factor).T, W, pose)
            center = (world.min(0) + world.max(0)) / 2.0

            # Build simplified proxy mesh for MeshRenderer + MARCO/DA.joint
            m_o3d = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(world - center), o3d.utility.Vector3iVector(face))
            m_o3d.vertex_colors = o3d.utility.Vector3dVector(np.ascontiguousarray(rgb, dtype="f8") / 255.0)
            voxel_sz = max(0.00018, float(np.linalg.norm(np.ptp(world, axis=0))) / 100.0)
            m_o3d = m_o3d.simplify_vertex_clustering(voxel_sz)
            vs = np.ascontiguousarray(m_o3d.vertices, dtype="f4")
            fs = np.ascontiguousarray(m_o3d.triangles, dtype="i4")
            col = np.ascontiguousarray(m_o3d.vertex_colors, dtype="f4")
            vfull = world - center

            # Level mesh cleanly along its discrete up-axis into local +Z frame (for upright objects)
            if upright:
                axis, _ = estimate_discrete_up_axis(rawv, world, face, i)
                xx = np.array([1.0, 0.0, 0.0])
                if abs(axis[0]) > 0.9:
                    xx = np.array([0.0, 1.0, 0.0])
                xx = xx - axis * float(xx @ axis)
                xx /= max(np.linalg.norm(xx), 1e-9)
                basis = np.column_stack((xx, np.cross(axis, xx), axis))
                vs = np.ascontiguousarray(vs @ basis, dtype="f4")
                vfull = vfull @ basis
                init = np.eye(4)
                init[:3, :3] = basis
                init[:3, 3] = center
                initial = DA.upright(init, vs)
            else:
                initial = np.eye(4)
                initial[:3, 3] = center

            # Gather top 6 reviewed training frames for AHA3D Lite + MARCO
            views_meta = rd(job / "cases" / tag / "views.json")
            used = set(views_meta["train_used"])
            recs = [r for r in audit["frames"][str(i)] if r["frame"] in used]
            recs.sort(key=lambda r: -r.get("n", 0))
            recs = recs[:6]
            frames = [make_obs_frame(sid, i, r, K, cs) for r in recs]
            obs = DA.Observations([dict(fr, raw_depth=fr["raw_depth"][::2, ::2]) for fr in frames], "cuda:0")
            clouds = [a["cloud"] for a in obs.items if len(a["cloud"]) > 0]
            cloud = np.concatenate(clouds, axis=0)
            lo, hi = np.quantile(cloud, [0.01, 0.99], axis=0)
            box = dict(R=np.eye(3), center=(lo + hi) / 2.0, size=np.maximum(hi - lo, 0.008))

            renderer = MeshRenderer(vs, fs, col, device="cuda:0")
            data = ObjectData(sid, f"{i}_{job_name}", vs, fs, col, initial, frames, {})

            # 1. MARCO (DINOv2 feature matching with gravity_lock!)
            try:
                cfg, res = better.refine(data, initial, model, renderer, out / "matches", "point3d_90", gravity_lock=upright)
            except Exception as exc:
                res = dict(status="failed", reason=repr(exc))
            M = np.asarray(res["T"], dtype=np.float64) if res.get("status") == "complete" else initial

            # 2. AHA3D Lite box_seeds + DA.joint differentiable silhouette/depth/chamfer optimization!
            seeds = aha.box_seeds(SimpleNamespace(vertices=vs, box=box), M if res.get("status") == "complete" else initial)
            cand = dict(base=initial, marco=M, **seeds)
            evals = {}
            for k_name, T_c in cand.items():
                ev = DA.evaluate(renderer, T_c, obs)
                evals[k_name] = float(ev["score"]) if np.isfinite(ev.get("score", np.nan)) else (float(ev["cd"]) if np.isfinite(ev.get("cd", np.nan)) else 1e5)

            best_seed = min(seeds.keys(), key=lambda k_n: evals[k_n])
            samples = DA.mesh_samples(vs, fs, n=12000)
            for key in [best_seed, "base", "marco"]:
                nm = key + "_joint"
                try:
                    T_j, _ = DA.joint(renderer, cand[key], obs, vs, samples, steps=50, box=box)
                    cand[nm] = T_j
                    ev = DA.evaluate(renderer, T_j, obs)
                    evals[nm] = float(ev["score"]) if np.isfinite(ev.get("score", np.nan)) else 1e5
                except Exception:
                    cand[nm] = cand[key]
                    evals[nm] = evals[key]

            _, winner_key = select_pools(evals, res.get("status") == "complete")
            T_win = np.asarray(cand[winner_key], dtype=np.float64)
            v_world = (vfull @ T_win[:3, :3].T + T_win[:3, 3]).astype("f4")

            # Verify gravity tilt on T_win
            z_axis = T_win[:3, 2]
            tilt_deg = float(np.degrees(np.arctan2(np.linalg.norm(z_axis[:2]), abs(z_axis[2]))))

            # Recover full world-from-canonical matrix
            A = np.column_stack([rawv, np.ones(len(rawv))])
            T_full = np.linalg.lstsq(A, v_world, rcond=None)[0].T
            err = float(np.max(np.abs(A @ T_full.T - v_world)))
            np.savez_compressed(out / "candidate.npz", v=v_world, f=face, c=rgb)

            # STRICTLY GT-3D-FREE selection metrics using ONLY shared 2D masks + shared GT depth:
            t_tree = tree(v_world, face)
            obs_metrics = score_observed_cloud(t_tree, cloud)
            topo = mesh_topology_stats(v_world, face)

            witnesses = list(views_meta["witness"])
            witness_mode = "independent"
            alternatives = [r for r in vis[str(i)] if r["frame"] not in used | official | hold | set(witnesses) and not r["clipped"]]
            for r in sorted(alternatives, key=lambda q: -q["pixels"]):
                if len(witnesses) >= 3:
                    break
                if all(np.linalg.norm(cs[r["frame"]]["C"][:3, 3] - cs[q]["C"][:3, 3]) > 0.12 for q in witnesses):
                    witnesses.append(r["frame"])
            if not witnesses:
                # Fallback 1: allow clipped non-used training observations
                clipped_alt = [r for r in vis[str(i)] if r["frame"] not in used | official | hold]
                witnesses = [r["frame"] for r in sorted(clipped_alt, key=lambda q: -q["pixels"])[:2]]
                if witnesses:
                    witness_mode = "clipped_independent"
            if not witnesses:
                # Fallback 2: track has only 2 views (both used for inference) -> evaluate on admitted training views (never official/hold)
                used_alt = [r for r in vis[str(i)] if r["frame"] in used and r["frame"] not in official | hold]
                witnesses = [r["frame"] for r in sorted(used_alt, key=lambda q: -q["pixels"])[:2]]
                if witnesses:
                    witness_mode = "admitted_fallback"
            witnesses = witnesses[:3]

            panels = []
            checks = []
            for f_w in witnesses:
                cam = cs[f_w]
                owners = np.asarray(Image.open(src_room / "projection" / (f_w + ".png")))
                own = owners == i + 1
                sy, sx = np.where(own)
                if not len(sy):
                    continue
                lx, ty, rx, by = map(int, (max(0, sx.min() - 12), max(0, sy.min() - 12), min(owners.shape[1], sx.max() + 13), min(owners.shape[0], sy.max() + 13)))
                k_w = np.diag([0.5, 0.5, 1.0]) @ K
                k_w[:2, 2] -= [lx, ty]
                ww, hh = rx - lx, by - ty
                rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(k_w), o3d.core.Tensor(np.linalg.inv(cam["C"])), ww, hh)
                hit = t_tree.cast_rays(rays, nthreads=2)
                z = hit["t_hit"].numpy()
                vismask = own[ty:by, lx:rx]
                dep = np.array(Image.open(src_room / "projection" / (f_w + "-z.png")), dtype=float)[ty:by, lx:rx] * 0.001
                good = np.isfinite(z) & ((dep <= 0) | (z <= dep + 0.035) | vismask)
                vis_depth = vismask & (dep > 0)
                match = good & vis_depth
                iou = float((good & vismask).sum() / max(1, (good | vismask).sum()))
                # Free-space carving check: candidate protruding into confirmed empty space in front of background depth
                bg_known = (~vismask) & (dep > 0)
                carve_viol = np.isfinite(z) & bg_known & (z < dep - 0.025)
                fs_viol_rate = float(carve_viol.sum() / max(1, (good | vismask).sum()))
                fs_ok = max(0.0, 1.0 - 2.0 * fs_viol_rate)
                # Independent witness-frame depth F@2cm (replaces GT 3D mesh F@2cm with zero GT 3D leakage!)
                if vis_depth.sum() > 0:
                    depth_hit_2cm = match & (np.abs(z - dep) <= 0.02)
                    depth_f2cm = float(depth_hit_2cm.sum() / vis_depth.sum())
                    depth_mae_mm = float(np.mean(np.abs(z[match] - dep[match])) * 1000.0) if match.any() else 999.0
                else:
                    depth_f2cm = 0.0
                    depth_mae_mm = 999.0
                checks.append(dict(
                    frame=f_w,
                    iou=round(iou, 4),
                    depth_f_2cm=round(depth_f2cm, 4),
                    depth_mae_mm=round(depth_mae_mm, 2),
                    freespace_viol_rate=round(fs_viol_rate, 4),
                    freespace_ok=round(fs_ok, 4),
                    pixels=int(vismask.sum()),
                ))
                pix = np.full((hh, ww, 3), 220, "u1")
                ix = hit["primitive_ids"].numpy()[good]
                uv = hit["primitive_uvs"].numpy()[good]
                bary = np.column_stack([1 - uv.sum(axis=1), uv])
                pix[good] = np.clip((rgb[face[ix]] * bary[:, :, None]).sum(1), 0, 255).astype("u1")
                im = Image.open(cam["file"]).convert("RGB")
                priv = Image.open(cam["privacy"]).convert("L")
                im = Image.composite(im, Image.new("RGB", im.size), priv).crop((2 * lx, 2 * ty, 2 * rx, 2 * by))
                rr = Image.fromarray(pix)
                im.thumbnail((180, 125)); rr.thumbnail((180, 125))
                panels.append((f_w, im, rr))

            if panels:
                panels[0][1].save(out / "w0_dslr.jpg", quality=92)
                panels[0][2].save(out / "w0_ren.jpg", quality=92)
                # Full multi-view witness contact sheet for visual seed review
                pw = max(max(a.width, b.width) for _, a, b in panels)
                ph = sum(max(a.height, b.height) + 22 for _, a, b in panels)
                sheet = Image.new("RGB", (2 * pw + 12, ph), "#eeeeea")
                dr = ImageDraw.Draw(sheet)
                y_off = 0
                for fname, im_w, ren_w in panels:
                    dr.text((4, y_off + 2), f"{fname} DSLR", fill="black")
                    dr.text((pw + 10, y_off + 2), "candidate", fill="black")
                    sheet.paste(im_w, (4, y_off + 18))
                    sheet.paste(ren_w, (pw + 10, y_off + 18))
                    y_off += max(im_w.height, ren_w.height) + 22
                sheet.save(out / "witness.jpg", quality=93)

            rep_size = (np.quantile(v_world, 0.99, axis=0) - np.quantile(v_world, 0.01, axis=0)).tolist()
            obs_size = (hi - lo).tolist()
            wi = float(np.mean([c["iou"] for c in checks])) if checks else 0.0
            wd_f2 = float(np.mean([c["depth_f_2cm"] for c in checks])) if checks else 0.0
            w_fs = float(np.mean([c["freespace_ok"] for c in checks])) if checks else 0.5
            # Penalize gross dimension collapse/explosion relative to multi-view observed cloud
            sz_ratios = np.array(rep_size) / np.maximum(np.array(obs_size), 0.015)
            sz_pen = float(np.mean(np.clip(1.0 - np.maximum(0.0, np.abs(np.log(np.clip(sz_ratios, 0.2, 5.0))) - 0.25), 0.0, 1.0)))
            topo_score = 0.65 * float(topo["clean_body_ratio"]) + 0.35 * sz_pen
            # 100% GT-3D-free 5-signal seed selection score (mild 0.90x calibration when only self-views available)
            w_mult = 0.90 if witness_mode == "admitted_fallback" else 1.0
            sel_score = w_mult * (
                0.35 * wd_f2
                + 0.25 * wi
                + 0.15 * w_fs
                + 0.15 * float(obs_metrics["obs_f_2cm"])
                + 0.10 * topo_score
            )
            report = dict(
                id=i, tag=tag, label=lbl, job=job_name,
                seed=int(rd(job / "model-check.json")["seed"]),
                registration="AHA3D_Lite_DA_joint+MARCO_gravity_lock",
                gt_3d_used=False,
                witness_mode=witness_mode,
                aha_selected=winner_key,
                marco_status=res.get("status"),
                upright_gravity_locked=upright,
                tilt_from_z_deg=round(tilt_deg, 4),
                representative_size_m=[round(x, 3) for x in rep_size],
                sensor_observed_size_m=[round(x, 3) for x in obs_size],
                world_z_min=round(float(v_world[:, 2].min()), 3),
                canonical_mesh=str(src),
                mesh_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                matrix_world_from_canonical=T_full.tolist(),
                max_vertex_residual_m=err,
                vertices=len(v_world), faces=len(face),
                topology=topo,
                size_consistency=round(sz_pen, 4),
                observed_surface=obs_metrics, witness=checks,
                witness_iou=round(wi, 4),
                witness_depth_f_2cm=round(wd_f2, 4),
                witness_freespace_ok=round(w_fs, 4),
                selection_score=round(sel_score, 4),
                mesh=str(out / "candidate.npz"),
            )
            (out / "metrics.json").write_text(json.dumps(report, indent=1))
            print(f"[{job_name:10s}] id={i:2d} {lbl:15s} win={winner_key:11s} marco={res.get('status'):8s} tilt={tilt_deg:.2f}d wd_f2={wd_f2:.2f} iou={wi:.2f} fs={w_fs:.2f} cc={topo['largest_cc_ratio']:.2f} sel={sel_score:.3f}", flush=True)
        except Exception:
            print(f"ERROR [{job_name}] id={i} {lbl}: {traceback.format_exc()[-500:]}", flush=True)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Usage: register_aha3d_marco.py <sid> <src_room> <v3_room> <job1:audit1> [job2:audit2 ...]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    sid = sys.argv[1]
    src_room = Path(sys.argv[2]).resolve()
    v3_room = Path(sys.argv[3]).resolve()
    model, proof = load_marco("cuda:0")
    for spec_arg in sys.argv[4:]:
        jn, ap = spec_arg.split(":", 1)
        run_job(sid, src_room, v3_room, jn, Path(ap), model)
