#!/usr/bin/env python3
"""v4 Step 1B: Distributed multi-node AHA3D Lite (box_seeds + 50-step DA.joint) + MARCO (DINOv2)
+ Discrete-Axis Gravity Lock (+Z up) registration worker.

Runs in /root/miniconda3/envs/reconscenenet/bin/python (with glshim env.sh on cuhk-01).
Directly reuses yingbo's `register_aha3d_marco.py` functions with atomic flock queueing so 20+ H100s
register all 4 rooms x 3 seeds concurrently with ZERO duplication and ZERO GT 3D reads!
"""
import argparse
import fcntl
import gc
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import open3d as o3d
import torch
import trimesh
from PIL import Image, ImageDraw

REPO = Path(os.environ.get("RECONVIAGEN_REPO", Path(__file__).resolve().parents[2])).resolve()
V4_ROOT = Path(os.environ.get("AHA3D_WORK_ROOT", REPO / "outputs/scene_runs")).resolve()
SK = REPO / "skills/reconviagen-scene/scripts"


def rd(p: Path):
    return json.loads(Path(p).read_text())


def wr(p: Path, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(p)


def claim_next(lock_dir: Path, items, is_done_fn):
    lock_dir.mkdir(parents=True, exist_ok=True)
    for item in items:
        if is_done_fn(item):
            continue
        lf = lock_dir / f"{item['lock_key']}.lock"
        f = lf.open("a+")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            continue
        if is_done_fn(item):
            fcntl.flock(f, fcntl.LOCK_UN)
            f.close()
            continue
        return item, f
    return None, None


def release_lock(f):
    try:
        fcntl.flock(f, fcntl.LOCK_UN)
    finally:
        f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 83, 137])
    ap.add_argument("--worker-id", default=f"{os.uname().nodename}_p{os.getpid()}")
    args = ap.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(2)

    # Load yingbo's exact register_aha3d_marco module
    spec = importlib.util.spec_from_file_location("reg_mod", SK / "register_aha3d_marco.py")
    reg = importlib.util.module_from_spec(spec)
    sys.modules["reg_mod"] = reg
    spec.loader.exec_module(reg)

    model, _ = reg.load_marco("cuda:0")
    print(f"[aha3d:{args.worker_id}] MARCO + AHA3D Lite loaded on CUDA", flush=True)

    # Preload per-room lightweight metadata
    room_ctx = {}
    items = []
    for r_rel in args.rooms:
        r_dir = Path(r_rel)
        if not r_dir.is_absolute():
            r_dir = V4_ROOT / r_rel
        ref = rd(r_dir / "reference.json")
        sid = ref["scene"]
        K, cs = reg.cam_mod.cams(sid)
        official = {f for f, c in cs.items() if c["split"] != "frames"}
        hold = {c["frame"] for c in rd(r_dir / "select.json")}
        audit = rd(r_dir / "merged-audit.json")
        labels = {int(r["id"]): r["label"] for r in audit["instances"]}
        vis = rd(r_dir / "frame-inventory.json")["instances"]
        room_key = f"{r_dir.parent.name}__{r_dir.name}"
        room_ctx[room_key] = dict(
            sid=sid, r_dir=r_dir, K=K, cs=cs, official=official, hold=hold,
            audit=audit, labels=labels, vis=vis,
        )
        for seed in args.seeds:
            jdir = r_dir / f"native-{seed}"
            mp = jdir / "manifest.json"
            if not mp.is_file():
                continue
            for row in rd(mp):
                tag = row["tag"]
                out = jdir / "inspection_aha3d" / tag
                items.append(dict(
                    room_key=room_key,
                    seed=int(seed),
                    job_name=f"native-{seed}",
                    jdir=str(jdir),
                    tag=tag,
                    oid=int(row["instance_id"]),
                    out=str(out),
                    metrics_path=str(out / "metrics.json"),
                    src_glb=str(jdir / "stage2_ours" / tag / "canonical_stage2.glb"),
                    pose_path=str(jdir / "poses" / f"{tag}.json"),
                    cache_json=str(jdir / "cache" / f"{tag}.json"),
                    lock_key=f"{room_key}_s{seed}_{tag}",
                ))

    lock_dir = V4_ROOT / "locks/aha3d"
    fail_dir = V4_ROOT / "failures/aha3d"
    decode_fail = V4_ROOT / "failures/decode"
    cache_fail = V4_ROOT / "failures/cache"
    pose_fail = V4_ROOT / "failures/pose"
    fail_dir.mkdir(parents=True, exist_ok=True)

    def is_done(r):
        return (
            Path(r["metrics_path"]).is_file()
            or (fail_dir / f"{r['lock_key']}.json").is_file()
            or (decode_fail / f"{r['lock_key']}.json").is_file()
            or (cache_fail / f"{r['lock_key']}.json").is_file()
            or (pose_fail / f"{r['lock_key']}.json").is_file()
        )

    print(f"[aha3d:{args.worker_id}] Total registration items: {len(items)}", flush=True)
    done = failed = 0

    while True:
        ready = [
            r for r in items
            if Path(r["src_glb"]).is_file() and Path(r["pose_path"]).is_file() and Path(r["cache_json"]).is_file()
            and not is_done(r)
        ]
        row, lk = claim_next(lock_dir, ready, is_done)
        if row is None:
            if not any(not is_done(r) for r in items):
                break
            time.sleep(3)
            continue

        t0 = time.time()
        ctx = room_ctx[row["room_key"]]
        sid = ctx["sid"]
        src_room = ctx["r_dir"]
        K, cs = ctx["K"], ctx["cs"]
        official, hold = ctx["official"], ctx["hold"]
        audit, labels, vis = ctx["audit"], ctx["labels"], ctx["vis"]
        jdir = Path(row["jdir"])
        tag = row["tag"]
        i = row["oid"]
        out = Path(row["out"])
        out.mkdir(parents=True, exist_ok=True)
        lbl = labels.get(i, "object")
        upright = lbl.lower() not in reg.NON_UPRIGHT_LABELS

        try:
            can = trimesh.load(row["src_glb"], force="mesh", process=False)
            rawv = np.asarray(can.vertices, dtype=np.float64)
            face = np.asarray(can.faces, dtype=np.int32)
            if hasattr(can.visual, "vertex_colors") and can.visual.vertex_colors is not None and len(can.visual.vertex_colors) == len(rawv):
                rgb = np.asarray(can.visual.vertex_colors, dtype=np.uint8)[:, :3].copy()
            else:
                rgb = np.full((len(rawv), 3), 180, dtype=np.uint8)

            W = np.asarray(rd(Path(row["cache_json"]))["world"], dtype=np.float64)
            factor = float(rd(Path(row["src_glb"]).parent / "done.json")["factor"])
            pose = rd(Path(row["pose_path"]))
            world = reg.world_vertices(rawv @ (np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) * factor).T, W, pose)
            center = (world.min(0) + world.max(0)) / 2.0

            m_o3d = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(world - center), o3d.utility.Vector3iVector(face))
            m_o3d.vertex_colors = o3d.utility.Vector3dVector(np.ascontiguousarray(rgb, dtype="f8") / 255.0)
            voxel_sz = max(0.00018, float(np.linalg.norm(np.ptp(world, axis=0))) / 100.0)
            m_o3d = m_o3d.simplify_vertex_clustering(voxel_sz)
            vs = np.ascontiguousarray(m_o3d.vertices, dtype="f4")
            fs = np.ascontiguousarray(m_o3d.triangles, dtype="i4")
            col = np.ascontiguousarray(m_o3d.vertex_colors, dtype="f4")
            vfull = world - center

            # Discrete-axis gravity lock (+Z up) for upright categories
            if upright:
                axis, _ = reg.estimate_discrete_up_axis(rawv, world, face, i)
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
                initial = reg.DA.upright(init, vs)
            else:
                initial = np.eye(4)
                initial[:3, 3] = center

            views_meta = rd(jdir / "cases" / tag / "views.json")
            used = set(views_meta["train_used"])
            recs = [r for r in audit["frames"][str(i)] if r["frame"] in used]
            recs.sort(key=lambda r: -r.get("n", 0))
            recs = recs[:6]
            frames = [reg.make_obs_frame(sid, i, r, K, cs) for r in recs]
            obs = reg.DA.Observations([dict(fr, raw_depth=fr["raw_depth"][::2, ::2]) for fr in frames], "cuda:0")
            clouds = [a["cloud"] for a in obs.items if len(a["cloud"]) > 0]
            if not clouds:
                raise RuntimeError("No observed depth cloud for object")
            cloud = np.concatenate(clouds, axis=0)
            lo, hi = np.quantile(cloud, [0.01, 0.99], axis=0)
            box = dict(R=np.eye(3), center=(lo + hi) / 2.0, size=np.maximum(hi - lo, 0.008))

            renderer = reg.MeshRenderer(vs, fs, col, device="cuda:0")
            data = reg.ObjectData(sid, f"{i}_{row['job_name']}", vs, fs, col, initial, frames, {})

            # 1. MARCO (DINOv2 feature matching with gravity_lock!)
            try:
                _, res = reg.better.refine(data, initial, model, renderer, out / "matches", "point3d_90", gravity_lock=upright)
            except Exception as exc:
                res = dict(status="failed", reason=repr(exc))
            M = np.asarray(res["T"], dtype=np.float64) if res.get("status") == "complete" else initial

            # 2. AHA3D Lite: box_seeds + 50-step DA.joint differentiable silhouette/depth/chamfer optimization!
            seeds_c = reg.aha.box_seeds(SimpleNamespace(vertices=vs, box=box), M if res.get("status") == "complete" else initial)
            cand = dict(base=initial, marco=M, **seeds_c)
            evals = {}
            for k_name, T_c in cand.items():
                ev = reg.DA.evaluate(renderer, T_c, obs)
                evals[k_name] = float(ev["score"]) if np.isfinite(ev.get("score", np.nan)) else (float(ev["cd"]) if np.isfinite(ev.get("cd", np.nan)) else 1e5)

            best_seed = min(seeds_c.keys(), key=lambda k_n: evals[k_n])
            samples = reg.DA.mesh_samples(vs, fs, n=12000)
            for key in (best_seed, "base", "marco"):
                nm = key + "_joint"
                try:
                    T_j, _ = reg.DA.joint(renderer, cand[key], obs, vs, samples, steps=50, box=box)
                    cand[nm] = T_j
                    ev = reg.DA.evaluate(renderer, T_j, obs)
                    evals[nm] = float(ev["score"]) if np.isfinite(ev.get("score", np.nan)) else 1e5
                except Exception:
                    cand[nm] = cand[key]
                    evals[nm] = evals[key]

            _, winner_key = reg.select_pools(evals, res.get("status") == "complete")
            T_win = np.asarray(cand[winner_key], dtype=np.float64)
            v_world = (vfull @ T_win[:3, :3].T + T_win[:3, 3]).astype("f4")

            z_axis = T_win[:3, 2]
            tilt_deg = float(np.degrees(np.arctan2(np.linalg.norm(z_axis[:2]), abs(z_axis[2]))))

            A = np.column_stack([rawv, np.ones(len(rawv))])
            T_full = np.linalg.lstsq(A, v_world, rcond=None)[0].T
            err = float(np.max(np.abs(A @ T_full.T - v_world)))
            np.savez_compressed(out / "candidate.npz", v=v_world, f=face, c=rgb)

            # Strictly GT-3D-free 5-signal scoring on independent witness views
            t_tree = reg.tree(v_world, face)
            obs_metrics = reg.score_observed_cloud(t_tree, cloud)
            topo = reg.mesh_topology_stats(v_world, face)

            witnesses = list(views_meta.get("witness", []))
            alternatives = [
                r for r in vis.get(str(i), [])
                if r["frame"] not in used | official | hold | set(witnesses) and not r.get("clipped", False)
            ]
            for r in sorted(alternatives, key=lambda q: -q["pixels"]):
                if len(witnesses) >= 3:
                    break
                if all(np.linalg.norm(cs[r["frame"]]["C"][:3, 3] - cs[q]["C"][:3, 3]) > 0.12 for q in witnesses):
                    witnesses.append(r["frame"])
            witness_fallback = False
            if not witnesses:
                witnesses = list(views_meta["train_used"])[:2]
                witness_fallback = True
            witnesses = witnesses[:3]

            panels = []
            checks = []
            for f_w in witnesses:
                cam = cs[f_w]
                owners = np.asarray(Image.open(src_room / "projection" / f"{f_w}.png"))
                own = owners == (i + 1)
                if own.sum() < 15:
                    continue
                yy, xx_p = np.where(own)
                lx = max(0, int(xx_p.min()) - 14)
                rx = min(owners.shape[1], int(xx_p.max()) + 15)
                ty = max(0, int(yy.min()) - 14)
                by = min(owners.shape[0], int(yy.max()) + 15)
                ww, hh = rx - lx, by - ty
                k_w = np.diag([0.5, 0.5, 1.0]) @ K
                k_w[0, 2] -= lx
                k_w[1, 2] -= ty
                rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
                    o3d.core.Tensor(k_w), o3d.core.Tensor(np.linalg.inv(cam["C"])), ww, hh
                )
                hit = t_tree.cast_rays(rays, nthreads=2)
                z = hit["t_hit"].numpy()
                vismask = own[ty:by, lx:rx]
                dep = np.asarray(Image.open(src_room / "projection" / f"{f_w}-z.png"), dtype=float)[ty:by, lx:rx] * 0.001
                good = np.isfinite(z) & ((dep <= 0) | (z <= dep + 0.035) | vismask)
                vis_depth = vismask & (dep > 0)
                match = good & vis_depth
                iou = float((good & vismask).sum() / max(1, (good | vismask).sum()))
                bg_known = (~vismask) & (dep > 0)
                carve_viol = np.isfinite(z) & bg_known & (z < dep - 0.025)
                fs_viol_rate = float(carve_viol.sum() / max(1, (good | vismask).sum()))
                fs_ok = max(0.0, 1.0 - 2.0 * fs_viol_rate)
                if vis_depth.sum() > 0:
                    depth_hit_2cm = match & (np.abs(z - dep) <= 0.02)
                    depth_f2cm = float(depth_hit_2cm.sum() / vis_depth.sum())
                    depth_mae_mm = float(np.mean(np.abs(z[match] - dep[match])) * 1000.0) if match.any() else 999.0
                else:
                    depth_f2cm = 0.0
                    depth_mae_mm = 999.0
                checks.append(dict(
                    frame=f_w, iou=round(iou, 4), depth_f_2cm=round(depth_f2cm, 4),
                    depth_mae_mm=round(depth_mae_mm, 2), freespace_viol_rate=round(fs_viol_rate, 4),
                    freespace_ok=round(fs_ok, 4), pixels=int(vismask.sum()),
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
                im.thumbnail((180, 125))
                rr.thumbnail((180, 125))
                panels.append((f_w, im, rr))

            if panels:
                panels[0][1].save(out / "w0_dslr.jpg", quality=92)
                panels[0][2].save(out / "w0_ren.jpg", quality=92)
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
            sz_ratios = np.array(rep_size) / np.maximum(np.array(obs_size), 0.015)
            sz_pen = float(np.mean(np.clip(1.0 - np.maximum(0.0, np.abs(np.log(np.clip(sz_ratios, 0.2, 5.0))) - 0.25), 0.0, 1.0)))
            topo_score = 0.65 * float(topo["clean_body_ratio"]) + 0.35 * sz_pen
            sel_score = (
                0.35 * wd_f2
                + 0.25 * wi
                + 0.15 * w_fs
                + 0.15 * float(obs_metrics["obs_f_2cm"])
                + 0.10 * topo_score
            )
            # Compute anisotropy ratio from T_win linear part (for 8-signal selector & flagged split!)
            sv = np.linalg.svd(T_win[:3, :3], compute_uv=False)
            aniso = float(sv[0] / max(sv[-1], 1e-6))

            metrics = dict(
                id=i,
                tag=tag,
                label=lbl,
                job=row["job_name"],
                seed=int(row["seed"]),
                upright=upright,
                gt_3d_used=False,
                winner_key=winner_key,
                marco_status=res.get("status", "failed"),
                tilt_deg=round(tilt_deg, 3),
                aniso=round(aniso, 3),
                matrix_fit_err=round(err, 6),
                matrix_world_from_canonical=T_full.tolist(),
                mesh=str(out / "candidate.npz"),
                reported_size_m=[round(x, 4) for x in rep_size],
                sensor_observed_size_m=[round(x, 4) for x in obs_size],
                observed_surface=obs_metrics,
                witness_fallback=witness_fallback,
                witness_iou=round(wi, 4),
                witness_depth_f_2cm=round(wd_f2, 4),
                witness_freespace_ok=round(w_fs, 4),
                obs_f_2cm=obs_metrics["obs_f_2cm"],
                obs_cd_mm=obs_metrics["obs_cd_mm"],
                topology=topo,
                topo_score=round(topo_score, 4),
                selection_score=round(sel_score, 4),
                checks=checks,
                seconds=round(time.time() - t0, 2),
            )
            wr(out / "metrics.json", metrics)
            done += 1
            if done <= 3 or done % 15 == 0:
                print(f"[aha3d:{args.worker_id}] {row['lock_key']} ({lbl}) win={winner_key} sel={sel_score:.3f} wi={wi:.2f} df2={wd_f2:.2f} tilt={tilt_deg:.2f} ({time.time()-t0:.1f}s) [done={done}]", flush=True)
            del can, m_o3d, renderer, obs, data, t_tree
            torch.cuda.empty_cache()
        except Exception as exc:
            wr(fail_dir / f"{row['lock_key']}.json", dict(lock_key=row["lock_key"], error=repr(exc), trace=traceback.format_exc()[-1800:]))
            failed += 1
            print(f"[aha3d:{args.worker_id}] {row['lock_key']} FAIL: {exc!r}", flush=True)
            torch.cuda.empty_cache()
        finally:
            release_lock(lk)
            gc.collect()

    print(f"[aha3d:{args.worker_id}] COMPLETE done={done} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
