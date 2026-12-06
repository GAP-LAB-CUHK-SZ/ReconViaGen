#!/usr/bin/env python3
"""Universal, scene-agnostic $0-API local multi-pair full-resolution SAM3D rescue
for prominent broken/low-F2cm foregrounds in Hybrid budget scaling (USD 3+).

Generalizes full-resolution clean-crop multi-pair `n032000_s020000` regeneration +
AHA3D/MARCO registration + bounded smooth local depth alignment (`<= 3.5cm`) to ANY
scene (`020312de8d`, `724c40236c`, `2267ee32f3`, `ada5304e41`, `d918af9c5f`, etc.)
without hardcoded object IDs or coordinates:
  1. Reads `zones/hero_queue.json['rescue_sam3d_candidates']` (ranked automatically
     by screen-area prominence).
  2. Reserves strictly training-only `pair_a`, `pair_b`, `registration`, and
     `selection` views (disjoint from all regional & object witnesses, `select`,
     and `official`).
  3. Cleans boundary background bleed using multi-view depth + observed free-space
     consistency inside the anchor's observed 3D bounds (`[lo - 0.18m, hi + 0.18m]`).
  4. Runs 3-seed (`17, 83, 137`) `n032000_s020000` + `AHA3D+MARCO` + bounded smooth
     surface alignment (`<= 3.5cm`), caching neutral training-only outputs by
     input-config SHA256 so repeated budget tiers reuse identical local shapes cleanly.
  5. Installs a rescued mesh into `material_inputs/base_foregrounds.blend` +
     `native_generation_receipt.json` ONLY if it beats the baseline `clean_npz` on
     held-out training `selection` views AND satisfies `iou >= 0.62, depth2 >= 0.35,
     free >= 0.72`.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d
from numpy.linalg import inv
from PIL import Image
from scipy.ndimage import binary_erosion, laplace
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO = Path("/root/csz/yingbo/reconviagen-scene")
V4_TRACKB = Path("/root/csz/yingbo/reconviagen-scene/scannetpp_demo/formal-v4/trackB_scandepth")
V4_TOOLS = Path("/root/csz/yingbo/reconviagen-scene/scannetpp_demo/formal-v4/tools")
SAM3D_PY = "/root/miniconda3/envs/sam3d-objects/bin/python"
RECON_PY = "/root/miniconda3/envs/reconscenenet/bin/python"
BLENDER = "/root/csz/yingbo/reconviagen-scene/outputs/scannetpp_demo_supervision_20261125/blender.sh"
GLSHIM = str(REPO / "outputs/remesh_bench_20260930/glshim")
RUNTIME_LIB = "/root/csz/yingbo/aha3d_rgb_from_empty_20261120/tools_runtime/lib"


def rd(p: Path):
    return json.loads(p.read_text())


def wr(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(p)


def mask_bbox(mask: np.ndarray, pad_frac: float = 0.0):
    ys, xs = np.where(mask)
    h, w = mask.shape
    span = max(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1))
    p = int(round(pad_frac * span))
    return (
        max(0, int(xs.min()) - p),
        max(0, int(ys.min()) - p),
        min(w, int(xs.max()) + p + 1),
        min(h, int(ys.max()) + p + 1),
    )


def score_mesh_on_views(mesh_vfc, frames: list[str], ident: int, inputs: Path, cams: dict) -> dict:
    v, f, _ = mesh_vfc
    if len(v) < 20 or len(f) < 10 or not frames:
        return {"iou": 0.0, "depth2": 0.0, "free": 0.0, "rank": 0.0}
    rs = o3d.t.geometry.RaycastingScene(nthreads=4)
    rs.add_triangles(
        o3d.core.Tensor(np.ascontiguousarray(v, dtype=np.float32)),
        o3d.core.Tensor(np.ascontiguousarray(f, dtype=np.uint32)),
    )
    ious, d2s, frees = [], [], []
    for fr in frames:
        c = cams[fr]
        m_full = np.asarray(Image.open(inputs / c["mask_path"]), dtype=np.int32) - 1 == ident
        if m_full.sum() < 80:
            continue
        z_full = np.asarray(Image.open(inputs / c["depth_path"]), dtype=np.float32) * 0.001
        mh, mw = m_full.shape
        K = np.asarray(c["K"], dtype=np.float64).copy()
        K[0, :] *= mw / float(c["width"])
        K[1, :] *= mh / float(c["height"])
        l, t, r, b = mask_bbox(m_full, 0.16)
        K[0, 2] -= l
        K[1, 2] -= t
        C = np.asarray(c["c2w"], dtype=np.float64)
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(K), o3d.core.Tensor(inv(C)), int(r - l), int(b - t)
        )
        zh = rs.cast_rays(rays, nthreads=4)["t_hit"].numpy()
        m = m_full[t:b, l:r]
        z = z_full[t:b, l:r]
        good = np.isfinite(zh) & ((z <= 0) | (zh <= z + 0.035) | m)
        match = good & m & (z > 0)
        un = max(1, int((m | good).sum()))
        iou = float((good & m).sum() / un)
        d2 = float((match & (np.abs(zh - z) <= 0.02)).sum() / max(1, int((m & (z > 0)).sum())))
        free = float(max(0.0, 1.0 - 2.0 * (np.isfinite(zh) & (~m) & (z > 0) & (zh < z - 0.025)).sum() / un))
        ious.append(iou)
        d2s.append(d2)
        frees.append(free)
    if not ious:
        return {"iou": 0.0, "depth2": 0.0, "free": 0.0, "rank": 0.0}
    mi, md, mf = float(np.mean(ious)), float(np.mean(d2s)), float(np.mean(frees))
    return {"iou": round(mi, 4), "depth2": round(md, 4), "free": round(mf, 4), "rank": round(0.48 * md + 0.37 * mi + 0.15 * mf, 4)}


def build_depth_cloud(frames: list[str], ident: int, inputs: Path, cams: dict, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    pts = []
    lo_pad, hi_pad = lo - 0.18, hi + 0.18
    for fr in frames:
        c = cams[fr]
        m = np.asarray(Image.open(inputs / c["mask_path"]), dtype=np.int32) - 1 == ident
        z = np.asarray(Image.open(inputs / c["depth_path"]), dtype=np.float32) * 0.001
        mh, mw = m.shape
        valid = binary_erosion(m) & (z > 0.08)
        if valid.sum() < 30:
            continue
        K = np.asarray(c["K"], dtype=np.float64).copy()
        K[0, :] *= mw / float(c["width"])
        K[1, :] *= mh / float(c["height"])
        C = np.asarray(c["c2w"], dtype=np.float64)
        ys, xs = np.where(valid)
        d = z[ys, xs]
        xyz = np.stack([(xs + 0.5 - K[0, 2]) / K[0, 0] * d, (ys + 0.5 - K[1, 2]) / K[1, 1] * d, d], axis=-1) @ C[:3, :3].T + C[:3, 3]
        in_box = np.all((xyz >= lo_pad) & (xyz <= hi_pad), axis=1)
        if in_box.any():
            pts.append(xyz[in_box])
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    all_p = np.concatenate(pts, axis=0)
    _, uniq = np.unique(np.round(all_p / 0.008).astype(np.int32), axis=0, return_index=True)
    return all_p[uniq].astype(np.float32)


def cleanup_and_deform(mesh_vfc, cloud: np.ndarray):
    v, f, c = mesh_vfc
    used, ff = np.unique(f, return_inverse=True)
    v = v[used]
    c = c[used]
    f = ff.reshape(-1, 3).astype(np.int32)
    _, idx = np.unique(np.round(v / 0.001).astype(np.int32), axis=0, return_inverse=True)
    ix = idx[f]
    g = coo_matrix((np.ones(ix.size), (ix.ravel(), np.roll(ix, 1, axis=1).ravel())), shape=(int(idx.max()) + 1,) * 2)
    _, labels = connected_components(g, directed=False)
    fl = labels[ix[:, 0]]
    cnt = np.bincount(fl)
    keep = cnt[fl] >= max(12, round(len(f) * 0.0006))
    if len(cloud) >= 50:
        dist = cKDTree(cloud).query(v)[0]
        keep |= (cnt[fl] >= 7) & (dist[f].mean(axis=1) < 0.018)
    f = f[keep]
    u, ff = np.unique(f, return_inverse=True)
    v, f, c = v[u], ff.reshape(-1, 3).astype(np.int32), c[u]

    if len(cloud) < 80 or len(v) < 40 or len(f) < 20:
        return v.astype(np.float32), f, c

    # Two-stage bounded smooth deformation (coarse 6.4cm -> fine <= 3.5cm clamp)
    def deform_once(v_in: np.ndarray, spacing: float, max_total: float):
        v0 = np.asarray(v_in, dtype=np.float64)
        vc = v0.copy()
        lo_c, hi_c = v0.min(axis=0) - 0.12, v0.max(axis=0) + 0.12
        cl = cloud[np.all((cloud >= lo_c) & (cloud <= hi_c), axis=1)]
        if len(cl) < 50:
            return v0
        _, ind = np.unique(np.round(v0 / spacing).astype(np.int32), axis=0, return_index=True)
        nodes = v0[ind]
        if len(nodes) < 8:
            return v0
        nt = cKDTree(nodes)
        ct = cKDTree(cl)
        k_v = min(6, len(nodes))
        k_n = min(8, len(nodes))
        dist, ids = nt.query(v0, k=k_v)
        if k_v == 1:
            dist, ids = dist[:, None], ids[:, None]
        w = np.exp(-0.5 * (dist / (spacing * 0.63)) ** 2)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
        nd, nn = nt.query(nodes, k=k_n)
        if k_n == 1:
            nd, nn = nd[:, None], nn[:, None]
        nw = np.exp(-0.5 * (nd / spacing) ** 2)
        nw /= np.maximum(nw.sum(axis=1, keepdims=True), 1e-9)

        dv = np.zeros_like(nodes)
        rng = np.random.default_rng(42)
        tri = v0[f]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        area_sum = float(area.sum())
        if area_sum <= 1e-9:
            return v0
        si = rng.choice(len(f), size=min(20000, max(2000, len(f))), p=area / area_sum)
        fs = f[si]
        uv = rng.random((len(si), 2))
        over = uv.sum(axis=1) > 1.0
        uv[over] = 1.0 - uv[over]
        bar = np.column_stack((1.0 - uv.sum(axis=1), uv))
        parent = nt.query((v0[fs] * bar[:, :, None]).sum(axis=1))[1]

        for step in range(16):
            surf = (vc[fs] * bar[:, :, None]).sum(axis=1)
            da, ia = ct.query(surf)
            db, ib = cKDTree(surf).query(cl)
            d = np.r_[da, db]
            vec = np.vstack((cl[ia] - surf, cl - surf[ib]))
            key = np.r_[parent, parent[ib]]
            wt = np.minimum(1.0, 0.035 / np.maximum(d, 1e-4)) * (d < (0.12 if step < 5 else 0.08))
            wt[len(da):] *= 1.2
            cnt_w = np.bincount(key, weights=wt, minlength=len(nodes))
            off = np.stack([np.bincount(key, weights=wt * vec[:, j], minlength=len(nodes)) for j in range(3)], axis=-1) / (cnt_w[:, None] + 3.0)
            off = np.clip(off, -0.02, 0.02)
            dv += 0.72 * off
            dv = 0.75 * dv + 0.25 * (dv[nn] * nw[:, :, None]).sum(axis=1)
            dv *= 0.985
            lens = np.linalg.norm(dv, axis=1)
            dv *= np.minimum(1.0, max_total / np.maximum(lens, 1e-9))[:, None]
            vc = v0 + (dv[ids] * w[:, :, None]).sum(axis=1)
        return vc

    v_coarse = deform_once(v, 0.064, 0.11)
    v_fine = deform_once(v_coarse, 0.034, 0.035)
    delta = v_fine - v_coarse
    d_len = np.linalg.norm(delta, axis=1)
    delta *= np.minimum(1.0, 0.035 / np.maximum(d_len, 1e-9))[:, None]
    return (v_coarse + delta).astype(np.float32), f, c


def select_rescue_splits(ident: int, inputs: Path, cams: dict, center: np.ndarray, excluded: set[str]):
    """Select angularly diverse unclipped sharp views for 2 generation pairs, registration, and held-out selection."""
    rows = []
    for fr, c in sorted(cams.items()):
        if fr in excluded:
            continue
        m = np.asarray(Image.open(inputs / c["mask_path"]), dtype=np.int32) - 1 == ident
        px = int(m.sum())
        if px < 900:
            continue
        l, t, r, b = mask_bbox(m, 0.0)
        mh, mw = m.shape
        if l <= 3 or t <= 3 or r >= mw - 3 or b >= mh - 3:
            continue
        z = np.asarray(Image.open(inputs / c["depth_path"]), dtype=np.float32) * 0.001
        zcov = float((z[m] > 0.08).mean())
        if zcov < 0.45:
            continue
        rgb_g = np.asarray(Image.open(inputs / c["image_path"]).convert("L").resize((mw, mh), Image.Resampling.BILINEAR), dtype=np.float32)
        er = binary_erosion(m)
        sharp = float(laplace(rgb_g)[er if er.any() else m].std())
        vec = np.asarray(c["c2w"], dtype=np.float64)[:3, 3] - center
        vec_u = vec / max(float(np.linalg.norm(vec)), 1e-8)
        rows.append({"frame": fr, "px": px, "zcov": zcov, "sharp": sharp, "dir": vec_u, "q": math.sqrt(px) * zcov * (0.6 + 0.4 * min(2.0, sharp / 12.0))})

    if len(rows) < 6:
        return None
    rows.sort(key=lambda r: -r["q"])

    # Reserve 3 angularly diverse selection views first (disjoint from generation & registration!)
    sel = []
    rem = list(rows)
    while rem and len(sel) < 3:
        cand = [r for r in rem if all(float(r["dir"] @ s["dir"]) <= math.cos(math.radians(18.0)) for s in sel)] or rem
        # Pick good-coverage views from positions 1, 3, 5 so top-sharpest remain available for pair generation
        pick = cand[min(1, len(cand) - 1)] if len(cand) > 3 else cand[0]
        sel.append(pick)
        rem.remove(pick)

    if len(rem) < 3:
        return None

    # Build up to 2 diverse wide-baseline pairs (`>= 22 deg` stereo baseline)
    p1_a = rem[0]
    p1_b_pool = [r for r in rem[1:] if float(r["dir"] @ p1_a["dir"]) <= math.cos(math.radians(22.0))] or rem[1:]
    p1_b = p1_b_pool[0]
    pairs = {"pair_a": [p1_a["frame"], p1_b["frame"]]}

    rem2 = [r for r in rem if r["frame"] not in pairs["pair_a"]]
    if len(rem2) >= 2:
        p2_a = rem2[0]
        p2_b_pool = [r for r in rem2[1:] if float(r["dir"] @ p2_a["dir"]) <= math.cos(math.radians(22.0))]
        if p2_b_pool:
            pairs["pair_b"] = [p2_a["frame"], p2_b_pool[0]["frame"]]
        else:
            pairs["pair_b"] = [p1_a["frame"], p2_a["frame"]]

    fit_frames = list(dict.fromkeys([f for pr in pairs.values() for f in pr] + [r["frame"] for r in rem[:8]]))
    sel_frames = [s["frame"] for s in sel]
    return {"pairs": pairs, "registration": fit_frames[:10], "selection": sel_frames}


def run_worker_stage(stage: str, rooms: list[Path], gpu: int, log_path: Path):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    if stage == "register":
        exe = RECON_PY
        env["LD_LIBRARY_PATH"] = f"{RUNTIME_LIB}:{GLSHIM}:{env.get('LD_LIBRARY_PATH', '')}"
        script_code = (
            "import runpy, sys\n"
            f"mod = runpy.run_path({repr(str(V4_TOOLS / 'v4_05_register_aha3d_worker.py'))})\n"
            "mod['main']()\n"
        )
        cmd = [exe, "-u", "-c", script_code, "--rooms", *[str(r) for r in rooms], "--worker-id", f"rescue_g{gpu}_reg"]
    else:
        exe = SAM3D_PY
        env["CONDA_PREFIX"] = "/root/miniconda3/envs/sam3d-objects"
        env["LIDRA_SKIP_INIT"] = "1"
        env["LD_LIBRARY_PATH"] = f"{GLSHIM}:/root/miniconda3/envs/sam3d-objects/lib:{env.get('LD_LIBRARY_PATH', '')}"
        script_code = (
            "import runpy, sys\n"
            f"mod = runpy.run_path({repr(str(V4_TOOLS / 'v4_04_run_n032000_3seed.py'))})\n"
            "mod['main']()\n"
        )
        cmd = [exe, "-u", "-c", script_code, "--stage", stage, "--rooms", *[str(r) for r in rooms], "--worker-id", f"rescue_g{gpu}_{stage}"]

    with log_path.open("a") as lf:
        subprocess.run(cmd, cwd=str(REPO), env=env, stdout=lf, stderr=subprocess.STDOUT, check=True, timeout=1800)


def prepare_case_files(
    scene: str,
    ident: int,
    label: str,
    splits_cfg: dict,
    inputs: Path,
    cams: dict,
    lo: np.ndarray,
    hi: np.ndarray,
    v4_scene_dir: Path,
    rescue_work: Path,
) -> list[Path]:
    T = np.asarray(rd(v4_scene_dir / "reference.json")["local_from_scan"], dtype=np.float64)
    tag = f"{scene}_{ident:04d}"
    lo_pad, hi_pad = lo - 0.22, hi + 0.22
    fit_frames = splits_cfg["registration"]
    room_dirs = []

    for pname, pair in splits_cfg["pairs"].items():
        room = rescue_work / "runs" / pname
        case_dir = room / "cases" / tag
        case_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("reference.json", "select.json", "merged-audit.json", "frame-inventory.json", "projection"):
            dst = room / fn
            if not dst.exists() and (v4_scene_dir / fn).exists():
                dst.symlink_to((v4_scene_dir / fn).resolve())

        frame_rows = []
        for fr in pair:
            c = cams[fr]
            rgb = Image.open(inputs / c["image_path"]).convert("RGB")
            m = np.asarray(Image.open(inputs / c["mask_path"]), dtype=np.int32) - 1 == ident
            z = np.asarray(Image.open(inputs / c["depth_path"]), dtype=np.uint16)
            mh, mw = m.shape
            rw, rh = rgb.size
            scale_x, scale_y = rw / float(mw), rh / float(mh)
            K = np.asarray(c["K"], dtype=np.float64).copy()
            Kh = K.copy()
            Kh[0, :] *= mw / float(c["width"])
            Kh[1, :] *= mh / float(c["height"])

            ys, xs = np.nonzero(m)
            dep = z[ys, xs].astype(np.float64) * 0.001
            C = np.asarray(c["c2w"], dtype=np.float64)
            xyz = np.stack([(xs + 0.5 - Kh[0, 2]) / Kh[0, 0] * dep, (ys + 0.5 - Kh[1, 2]) / Kh[1, 1] * dep, dep], axis=-1) @ C[:3, :3].T + C[:3, 3]

            yes = np.zeros(len(ys), dtype=np.int32)
            no = np.zeros(len(ys), dtype=np.int32)
            for q in fit_frames:
                if q == fr:
                    continue
                cq = cams[q]
                mq = np.asarray(Image.open(inputs / cq["mask_path"]), dtype=np.int32) - 1 == ident
                zq = np.asarray(Image.open(inputs / cq["depth_path"]), dtype=np.float32) * 0.001
                W = inv(np.asarray(cq["c2w"], dtype=np.float64))
                cp = xyz @ W[:3, :3].T + W[:3, 3]
                uv = cp @ Kh.T
                uv2 = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
                u, v_px = np.floor(uv2).astype(np.int32).T
                ok = (u >= 0) & (u < mw) & (v_px >= 0) & (v_px < mh) & (cp[:, 2] > 0.05)
                uc, vc = np.clip(u, 0, mw - 1), np.clip(v_px, 0, mh - 1)
                yes += ok & mq[vc, uc]
                no += ok & (~mq[vc, uc]) & (zq[vc, uc] > 0.08) & (cp[:, 2] < zq[vc, uc] - 0.06)

            in_bounds = np.all((xyz >= lo_pad) & (xyz <= hi_pad), axis=1)
            keep = (dep > 0.05) & (no < 3) & ((yes >= 1) | (no == 0)) & in_bounds
            clean = m.copy() if int(keep.sum()) < 150 else np.zeros_like(m)
            if int(keep.sum()) >= 150:
                clean[ys[keep], xs[keep]] = True

            l, t, r, b = mask_bbox(clean, 0.0)
            side = int(math.ceil(1.32 * max(b - t, r - l)))
            cx, cy = (l + r) // 2, (t + b) // 2
            bb = (
                max(0, int(round(scale_x * (cx - side // 2)))),
                max(0, int(round(scale_y * (cy - side // 2)))),
                min(rw, int(round(scale_x * (cx - side // 2 + side)))),
                min(rh, int(round(scale_y * (cy - side // 2 + side)))),
            )
            rgb.crop(bb).save(case_dir / f"{fr}.png")
            Image.fromarray(clean.astype(np.uint8) * 255).resize((rw, rh), Image.Resampling.NEAREST).crop(bb).save(case_dir / f"{fr}_mask.png")
            Image.fromarray(z).resize((rw, rh), Image.Resampling.NEAREST).crop(bb).save(case_dir / f"{fr}_z.png")
            Kc = K.copy()
            Kc[0, 2] -= bb[0]
            Kc[1, 2] -= bb[1]
            frame_rows.append({
                "frame": fr,
                "rgb": f"{fr}.png",
                "mask": f"{fr}_mask.png",
                "depth": f"{fr}_z.png",
                "mask_id": 255,
                "depth_kind": "z",
                "depth_scale": 0.001,
                "K": Kc.tolist(),
                "c2w": (inv(T) @ C).tolist(),
                "crop_native_px": list(bb),
                "mask_before": int(m.sum()),
                "mask_after": int(clean.sum()),
            })

        wr(case_dir / "case.json", {"id": tag, "frames": frame_rows})
        wr(case_dir / "views.json", {"pair": pair, "train_used": fit_frames, "witness": splits_cfg["selection"]})
        for seed in (17, 83, 137):
            jdir = room / f"native-{seed}"
            jdir.mkdir(parents=True, exist_ok=True)
            if not (jdir / "cases").exists():
                (jdir / "cases").symlink_to(room / "cases")
            wr(jdir / "manifest.json", [{
                "tag": tag,
                "scene": scene,
                "instance_id": ident,
                "label": label,
                "case": str(case_dir / "case.json"),
                "cache": str(jdir / "cache" / f"{tag}.pt"),
            }])
        room_dirs.append(room)
    return room_dirs


BLENDER_INSTALL_RESCUED = r"""
import bpy, json, sys
import numpy as np
from pathlib import Path

args = sys.argv[sys.argv.index('--') + 1:]
updates = json.loads(Path(args[0]).read_text())
sc = bpy.context.scene
susp_coll = bpy.data.collections.get('InHouse_Suspect')
brk_coll = bpy.data.collections.get('InHouse_Broken_Hidden')

for row in updates:
    ob = bpy.data.objects.get(row['object_name'])
    if ob is None or ob.type != 'MESH':
        continue
    dat = np.load(row['npz_path'])
    vs = np.ascontiguousarray(dat['v'], dtype='f4')
    fs = np.ascontiguousarray(dat['f'], dtype='i4')
    cs = dat['c'][:, :3].astype('f4')
    if cs.max() > 1.5:
        cs = cs / 255.0

    old_mats = [m for m in ob.data.materials]
    me = bpy.data.meshes.new(ob.name + '_rescued')
    me.vertices.add(len(vs))
    me.vertices.foreach_set('co', vs.ravel())
    me.loops.add(fs.size)
    me.loops.foreach_set('vertex_index', fs.ravel())
    me.polygons.add(len(fs))
    me.polygons.foreach_set('loop_start', np.arange(0, fs.size, 3, dtype='i4'))
    me.polygons.foreach_set('use_smooth', np.ones(len(fs), dtype=bool))
    me.update(calc_edges=True)

    col_attr = me.color_attributes.new(name='Color', type='BYTE_COLOR', domain='POINT')
    rgba = np.column_stack([np.clip(cs, 0.0, 1.0), np.ones(len(cs), dtype='f4')]).astype('f4')
    col_attr.data.foreach_set('color_srgb', rgba.ravel())

    # Ensure active vertex color shader is wired
    mat = bpy.data.materials.new(f"Foreground {row['id']} rescued")
    mat.use_nodes = True
    bs = mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Roughness'].default_value = 0.56
    vc = mat.node_tree.nodes.new('ShaderNodeVertexColor')
    vc.layer_name = 'Color'
    mat.node_tree.links.new(vc.outputs['Color'], bs.inputs['Base Color'])
    me.materials.append(mat)

    ob.data = me
    ob.matrix_world.identity()
    ob['native_generation_sha256'] = row['sha256']
    ob['hybrid_tier'] = 'suspect'
    ob['witness_iou'] = float(row['iou'])
    ob['witness_depth_f_2cm'] = float(row['depth2'])
    ob.hide_render = False
    ob.hide_viewport = False
    if brk_coll and ob.name in brk_coll.objects:
        brk_coll.objects.unlink(ob)
    if susp_coll and ob.name not in susp_coll.objects:
        susp_coll.objects.link(ob)

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_mainfile(compress=True)
print(f"[rescue_prominent_sam3d] Installed {len(updates)} rescued SAM3D meshes into base_foregrounds.blend")
"""


def run_rescue(scene: str, inputs: Path, work_dir: Path, gpu: int):
    run_dir = work_dir.parent
    hero_p = work_dir / "zones/hero_queue.json"
    if not hero_p.is_file():
        return []
    hero_data = rd(hero_p)
    candidates = hero_data.get("rescue_sam3d_candidates") or []
    if not candidates:
        return []

    v4_scene_dir = V4_TRACKB / scene
    if not (v4_scene_dir / "reference.json").is_file():
        return []
    T = np.asarray(rd(v4_scene_dir / "reference.json")["local_from_scan"], dtype=np.float64)
    cams = rd(inputs / "train_cameras.json")
    zones_plan = rd(work_dir / "zones/plan.json")
    fg_plan = rd(work_dir / "zones/foreground_views.json")

    excluded = {f for z in zones_plan["zones"] for f in z["witness"]}
    for rec in fg_plan.get("objects", {}).values():
        excluded.update(rec.get("witness") or [])

    cache_root = inputs / "rescued_sam3d_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    gen_sources_dir = run_dir / "generated_sources"
    gen_sources_dir.mkdir(parents=True, exist_ok=True)

    receipt_p = run_dir / "native_generation_receipt.json"
    receipt = rd(receipt_p) if receipt_p.is_file() else {"objects": {}}
    installed_updates = []

    for cand in candidates:
        ident = int(cand["id"])
        label = cand["label"]
        obj_name = cand["object_name"]
        center = np.asarray(cand["center"], dtype=np.float64)
        lo = np.asarray(cand["lo"], dtype=np.float64)
        hi = np.asarray(cand["hi"], dtype=np.float64)

        splits_cfg = select_rescue_splits(ident, inputs, cams, center, excluded)
        if not splits_cfg:
            continue

        cfg_key = hashlib.sha256(json.dumps({"scene": scene, "id": ident, "splits": splits_cfg}, sort_keys=True).encode()).hexdigest()[:16]
        cached_npz = cache_root / f"{ident:04d}_{cfg_key}.npz"
        cached_meta = cache_root / f"{ident:04d}_{cfg_key}.json"
        lock_file = cache_root / f"{ident:04d}_{cfg_key}.lock"

        # Score baseline clean_npz on the exact same held-out training selection views
        base_dat = np.load(inputs / cand["clean_npz"])
        base_mesh = (np.asarray(base_dat["v"], dtype=np.float32), np.asarray(base_dat["f"], dtype=np.int32), np.asarray(base_dat["c"])[:, :3])
        base_sc = score_mesh_on_views(base_mesh, splits_cfg["selection"], ident, inputs, cams)

        best_info = None
        best_mesh = None

        with lock_file.open("w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            if cached_npz.is_file() and cached_meta.is_file():
                best_info = rd(cached_meta)
                cdat = np.load(cached_npz)
                best_mesh = (cdat["v"], cdat["f"], cdat["c"])
            else:
                rescue_work = work_dir / "checks" / f"sam3d_rescue_{ident:04d}"
                room_dirs = prepare_case_files(scene, ident, label, splits_cfg, inputs, cams, lo, hi, v4_scene_dir, rescue_work)
                log_p = rescue_work / "worker.log"
                try:
                    for stg in ("cache", "pose", "decode", "register"):
                        run_worker_stage(stg, room_dirs, gpu, log_p)
                except Exception as exc:
                    print(f"[rescue_prominent_sam3d] Warning: SAM3D worker failed on #{ident} ({label}): {exc}", flush=True)
                    continue

                cloud = build_depth_cloud(splits_cfg["registration"], ident, inputs, cams, lo, hi)
                cand_npzs = sorted(rescue_work.glob("runs/*/native-*/inspection_aha3d/*/candidate.npz"))
                scored_pool = []
                for cp in cand_npzs:
                    with np.load(cp) as raw_d:
                        v_loc = raw_d["v"] @ T[:3, :3].T + T[:3, 3]
                        f_loc = raw_d["f"]
                        c_loc = raw_d["c"][:, :3]
                        if c_loc.dtype != np.uint8:
                            c_loc = np.rint(c_loc * (255.0 if c_loc.max() <= 1.5 else 1.0)).clip(0, 255).astype(np.uint8)
                    refined = cleanup_and_deform((v_loc, f_loc, c_loc), cloud)
                    sc = score_mesh_on_views(refined, splits_cfg["selection"], ident, inputs, cams)
                    scored_pool.append((sc["rank"], sc, str(cp.relative_to(rescue_work)), refined))

                if not scored_pool:
                    continue
                scored_pool.sort(key=lambda r: -r[0])
                _, best_sc, best_src, best_mesh = scored_pool[0]
                best_info = {
                    "id": ident,
                    "label": label,
                    "source": best_src,
                    "splits": splits_cfg,
                    "baseline_selection": base_sc,
                    "rescued_selection": best_sc,
                }
                tmp_npz = cache_root / f"{ident:04d}_{cfg_key}.{os.getpid()}.tmp.npz"
                np.savez_compressed(tmp_npz, v=best_mesh[0].astype(np.float32), f=best_mesh[1].astype(np.int32), c=best_mesh[2].astype(np.uint8))
                tmp_npz.replace(cached_npz)
                wr(cached_meta, best_info)

        resc_sc = best_info["rescued_selection"]
        print(
            f"[rescue_prominent_sam3d] #{ident} ({label}): baseline(rank={base_sc['rank']:.3f}, iou={base_sc['iou']:.3f}, d2={base_sc['depth2']:.3f}) "
            f"-> rescued(rank={resc_sc['rank']:.3f}, iou={resc_sc['iou']:.3f}, d2={resc_sc['depth2']:.3f}, free={resc_sc['free']:.3f})",
            flush=True,
        )

        # Strict acceptance gate: must genuinely beat baseline AND clear geometric fidelity bar
        if (
            resc_sc["rank"] > base_sc["rank"] + 0.04
            and resc_sc["iou"] >= 0.62
            and resc_sc["depth2"] >= 0.35
            and resc_sc["free"] >= 0.72
        ):
            dst_npz = gen_sources_dir / f"{ident}.npz"
            np.savez_compressed(dst_npz, v=best_mesh[0].astype(np.float32), f=best_mesh[1].astype(np.int32), c=best_mesh[2].astype(np.uint8))
            sha = hashlib.sha256(dst_npz.read_bytes()).hexdigest()
            receipt["objects"][obj_name] = {
                "relative_path": str(dst_npz.relative_to(run_dir)),
                "sha256": sha,
                "canonical": best_info["source"],
                "input_model": "n032000_s020000 pose + Stage2 native colour + bounded depth alignment",
                "baseline_selection": base_sc,
                "rescued_selection": resc_sc,
            }
            installed_updates.append({
                "id": ident,
                "label": label,
                "object_name": obj_name,
                "npz_path": str(dst_npz),
                "sha256": sha,
                "iou": resc_sc["iou"],
                "depth2": resc_sc["depth2"],
            })

    if installed_updates:
        wr(receipt_p, receipt)
        base_blend = work_dir / "material_inputs/base_foregrounds.blend"
        with tempfile.TemporaryDirectory() as td:
            up_json = Path(td) / "updates.json"
            sc_py = Path(td) / "install_rescued.py"
            up_json.write_text(json.dumps(installed_updates))
            sc_py.write_text(BLENDER_INSTALL_RESCUED)
            subprocess.run(
                ["bash", BLENDER, "-b", str(base_blend), "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
                 "-P", str(sc_py), "--", str(up_json)],
                check=True, capture_output=True, text=True,
            )

        # Update hero_queue.json & survey_summary.json so the agent sees these objects are already visible high-IoU SAM3D bodies!
        resc_ids = {u["id"]: u for u in installed_updates}
        for row in hero_data.get("hero_queue", []):
            if int(row["id"]) in resc_ids:
                u = resc_ids[int(row["id"])]
                row["tier"] = "rescued_sam3d_visible"
                row["witness_iou"] = u["iou"]
                row["witness_depth_f_2cm"] = u["depth2"]
                row["strategy"] = "keep_sam3d_body_align_and_add_support_or_detail_ab"
        hero_data["rescued_installed_ids"] = sorted(resc_ids.keys())
        wr(hero_p, hero_data)

        surv_p = work_dir / "zones/survey_summary.json"
        if surv_p.is_file():
            surv = rd(surv_p)
            for z in surv.get("zones", []):
                kept_brk = []
                for b in z.get("must_rebuild_broken_fg", []):
                    if int(b["id"]) in resc_ids:
                        u = resc_ids[int(b["id"])]
                        z.setdefault("suspect_fg", []).append({
                            "id": b["id"], "label": b["label"], "lo": b["lo"], "hi": b["hi"],
                            "size": b["size"], "yaw": b.get("yaw"), "srgb": b.get("srgb"),
                            "object_name": u["object_name"], "iou": u["iou"], "f2cm": u["depth2"],
                            "note": "Rescued high-IoU local SAM3D body ALREADY VISIBLE in base_foregrounds.blend! Keep visible & add physical supports/attachments only.",
                        })
                    else:
                        kept_brk.append(b)
                z["must_rebuild_broken_fg"] = kept_brk
            wr(surv_p, surv)

    return installed_updates


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    run_rescue(args.scene, args.inputs.resolve(), args.work.resolve(), args.gpu)


if __name__ == "__main__":
    main()
