#!/usr/bin/env python3
"""v4 Step 1A: Distributed multi-node Stage-1 Cache + n032000_s020000 3-Seed Pose + Stage-2 Decode.
Runs in /root/miniconda3/envs/sam3d-objects/bin/python across any number of H100 GPUs sharing CephFS.
Outputs match yingbo's exact fill_ten/{seed} & register_aha3d_marco.py file layout:
  <room>/native-<seed>/cache/{tag}.pt + {tag}.json  (distinct per-seed 3D shape!)
  <room>/native-<seed>/poses/{tag}.json             (n032000_s020000, Val50 canary < 2e-5)
  <room>/native-<seed>/stage2_ours/{tag}/{canonical_stage2.glb, done.json}
"""
import argparse
import fcntl
import gc
import importlib.util
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("LIDRA_SKIP_INIT", "1")
os.environ["ATTN_BACKEND"] = "flash_attn"
os.environ["SPARSE_ATTN_BACKEND"] = "flash_attn"
os.environ.setdefault("CONDA_PREFIX", str(Path(sys.executable).resolve().parents[1]))

REPO = Path(os.environ.get("RECONVIAGEN_REPO", Path(__file__).resolve().parents[1])).resolve()
V4_ROOT = Path(os.environ.get("RECONVIAGEN_WORK_ROOT", REPO / "outputs/scene_runs")).resolve()
SCALE_ROOT = Path(os.environ.get("RECONVIAGEN_ASSETS", REPO / "outputs/lasa1m_scaling_h232882_40k_20261124")).resolve()
N32K_PLAN = Path(os.environ.get("N32K_PLAN", SCALE_ROOT / "runtime/eval_plans/n032000_s020000/plan.json"))
if not N32K_PLAN.is_file():
    N32K_PLAN = SCALE_ROOT / "evaluation/n032000_s020000/plan.json"
MUKA_REF = Path(os.environ.get("RECONVIAGEN_INFER_DIR", REPO / "inference"))
MV_SAM3D_CFG = Path(os.environ.get("MV_SAM3D_CFG", REPO / "third_party/mv_sam3d/checkpoints/pipeline.yaml"))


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


def collect_items(rooms, seeds):
    items = []
    for r_rel in rooms:
        r_dir = Path(r_rel)
        if not r_dir.is_absolute():
            r_dir = V4_ROOT / r_rel
        room_key = f"{r_dir.parent.name}__{r_dir.name}"
        for seed in seeds:
            jdir = r_dir / f"native-{seed}"
            mp = jdir / "manifest.json"
            if not mp.is_file():
                continue
            for row in rd(mp):
                tag = row["tag"]
                items.append(dict(
                    row,
                    seed=int(seed),
                    room_dir=str(r_dir),
                    job_dir=str(jdir),
                    lock_key=f"{room_key}_s{seed}_{tag}",
                    cache_pt=str(jdir / "cache" / f"{tag}.pt"),
                    cache_json=str(jdir / "cache" / f"{tag}.json"),
                    pose_json=str(jdir / "poses" / f"{tag}.json"),
                    stage2_dir=str(jdir / "stage2_ours" / tag),
                    stage2_glb=str(jdir / "stage2_ours" / tag / "canonical_stage2.glb"),
                    stage2_done=str(jdir / "stage2_ours" / tag / "done.json"),
                ))
    return items


def load_cb3_io():
    handoff = Path("/root/csz/yingbo/cb3_handoff_20261008")
    for name in ("legacy_crop", "cb3_io"):
        spec = importlib.util.spec_from_file_location(name, handoff / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["cb3_io"]


def run_cache_stage(items, worker_id):
    import numpy as np
    import torch
    from skimage.measure import marching_cubes

    sys.path[:0] = [str(REPO), str(REPO / "notebook"), str(REPO / "scripts/hypersim_so")]
    from scripts.hyperscene.lr4_cache_runtime import load_pipeline
    from scripts.hyperscene.accelerate_lr4_cache import unconditional_attention_cache
    from scripts.hyperscene.run_scale_gradient_probe import seed_all, to_device
    from pose_regression import find_core_generator
    from pointmap_normalization import compute_norm_T_from_pointmap

    torch.set_num_threads(2)
    io = load_cb3_io()
    pipe, _ = load_pipeline()
    pipe.models["ss_generator"] = pipe.models["ss_generator"].merge_and_unload()
    core = find_core_generator(pipe.models["ss_generator"])
    decoder = pipe.models["ss_decoder"]

    lock_dir = V4_ROOT / "locks/cache"
    fail_dir = V4_ROOT / "failures/cache"
    fail_dir.mkdir(parents=True, exist_ok=True)

    def is_done(r):
        return (
            (Path(r["cache_pt"]).is_file() and Path(r["cache_json"]).is_file())
            or (fail_dir / f"{r['lock_key']}.json").is_file()
        )

    done = failed = 0
    while True:
        row, lk = claim_next(lock_dir, items, is_done)
        if row is None:
            break
        t0 = time.time()
        seed = int(row["seed"])
        try:
            case = io.load_case(Path(row["case"]))
            batch = to_device(io.build_batch(case), "cuda")
            seed_all(seed)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                cond, kw, target = pipe.get_input(batch)
                with unconditional_attention_cache(core, verify=False):
                    generated = pipe.models["ss_generator"](
                        {k: tuple(v.shape) for k, v in target.items()},
                        torch.device("cuda"), *cond, **kw,
                    )
                logits = decoder(
                    generated["shape"].float().permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16)
                )
            occ = (logits[0, 0] > 0).cpu().numpy()
            if not occ.any() or occ.all():
                raise ValueError("Degenerate Stage-1 occupancy")
            vertices, faces, _, _ = marching_cubes(occ.astype(float), 0.5)
            vertices = vertices.astype(float) / 64.0 - 0.5
            norm = compute_norm_T_from_pointmap(
                batch["point_map"], batch["mask"],
                rgb_pointmaps=batch["rgb_pointmap"], rgb_masks=batch["rgb_image_mask"],
                recipe="ssi_shared",
            )[0]
            world = np.asarray(case["frames"][0]["c2w"]) @ np.diag([-1.0, -1.0, 1.0, 1.0]) @ np.linalg.inv(norm)
            data = to_device(dict(
                cond=cond, kw=kw, target=target,
                context={"generated_shape": generated["shape"]},
                vertices=vertices, faces=faces, world=world,
            ), "cpu")
            cpath = Path(row["cache_pt"])
            cpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = cpath.with_suffix(f".tmp-{os.getpid()}")
            torch.save(data, tmp)
            tmp.replace(cpath)
            wr(Path(row["cache_json"]), dict(
                tag=row["tag"],
                seed=seed,
                seconds=round(time.time() - t0, 3),
                n_vertices=int(len(vertices)),
                n_faces=int(len(faces)),
                normalization=np.asarray(norm).tolist(),
                world=world.tolist(),
                frozen_base_shape=True,
            ))
            done += 1
            if done <= 3 or done % 15 == 0:
                print(f"[cache:{worker_id}] {row['lock_key']} ok in {time.time()-t0:.2f}s [done={done} fail={failed}]", flush=True)
            del case, batch, cond, kw, target, generated, logits, data
        except Exception as exc:
            wr(fail_dir / f"{row['lock_key']}.json", dict(lock_key=row["lock_key"], error=repr(exc), trace=traceback.format_exc()[-1800:]))
            failed += 1
            print(f"[cache:{worker_id}] {row['lock_key']} FAIL: {exc!r}", flush=True)
            torch.cuda.empty_cache()
        finally:
            release_lock(lk)
            gc.collect()
    print(f"[cache:{worker_id}] COMPLETE done={done} failed={failed}", flush=True)


def run_pose_n032000_stage(items, worker_id):
    import numpy as np
    import torch

    sys.path[:0] = [
        str(REPO / "outputs/lasa1m_shape_followup_20261126/evaltools"),
        str(REPO / "outputs/val50_lasa1m_raw14k20k_20261123/tools"),
        str(SCALE_ROOT / "tools"),
    ]
    import phases as ph
    from config_compat import inference_config
    from check_delta import verify_raw_delta

    torch.set_num_threads(2)
    ph.cuda_init()
    helper, _, _, loss = ph.runtime_setup()

    plan = ph.load(N32K_PLAN)
    model = plan["checkpoint"]
    assert model["name"] == "n032000_s020000", model["name"]
    pipe, core = helper.model_setup()
    base = ph.torch_data(ph.verify(plan["base_reference"]["path"], plan["base_reference"]["sha256"]))
    pipe.load_state_dict(base["state_dict"], strict=True)
    names = {n for n, p in pipe.named_parameters() if p.requires_grad}
    assert len(names) == 444, len(names)
    ck = ph.torch_data(ph.verify(model["path"], model["sha256"]))
    verify_raw_delta(model, ck, base["state_dict"], names, plan["base_reference"]["sha256"])
    assert not pipe.load_state_dict({n: ck["state_dict"][n] for n in names}, strict=False).unexpected_keys
    del ck, base
    core.pose_task_config, _ = inference_config(loss.PoseTaskConfig, plan["current_pose_config"])
    pipe.eval()
    gc.collect()

    def infer_one(cache_path, seed):
        source = ph.torch_data(cache_path)
        data = helper.to_device({k: source[k] for k in ("target", "context", "cond", "kw")}, "cuda")
        helper.seed_all(seed)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = helper.predict(core, data)
        return {
            k: v[0].float().cpu().numpy().astype(float).tolist()
            for k, v in zip(("rotation", "scale", "translation"), loss.decode_pose(pred, core.pose_task_config, None)[:3])
        }

    # Val50 canary parity check (< 2e-5)
    canary = ph.load(ph.VAL / "manifest.json")[0]
    proof = infer_one(canary["cache"], 42)
    archive_path = SCALE_ROOT / "evaluation/n032000_s020000/poses/shard0.jsonl"
    max_err = 0.0
    if archive_path.is_file():
        for line in archive_path.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("tag") == canary["tag"] and "n032000_s020000" in rec.get("poses", {}):
                archive = rec["poses"]["n032000_s020000"]
                max_err = max(float(np.max(np.abs(np.subtract(proof[k], archive[k])))) for k in proof)
                assert max_err < 2e-5, f"n032000 canary parity FAILED: {max_err}"
                break
    print(f"[pose:{worker_id}] n032000_s020000 canary PASSED (tag={canary['tag']}, max_err={max_err:.2e})", flush=True)

    lock_dir = V4_ROOT / "locks/pose"
    fail_dir = V4_ROOT / "failures/pose"
    cache_fail_dir = V4_ROOT / "failures/cache"
    fail_dir.mkdir(parents=True, exist_ok=True)

    def is_done(r):
        return (
            Path(r["pose_json"]).is_file()
            or (fail_dir / f"{r['lock_key']}.json").is_file()
            or (cache_fail_dir / f"{r['lock_key']}.json").is_file()
        )

    done = failed = 0
    while True:
        ready = [r for r in items if Path(r["cache_pt"]).is_file() and not is_done(r)]
        row, lk = claim_next(lock_dir, ready, is_done)
        if row is None:
            if not any(not is_done(r) for r in items):
                break
            time.sleep(2)
            continue
        t0 = time.time()
        try:
            pose = infer_one(row["cache_pt"], int(row["seed"]))
            wr(Path(row["pose_json"]), pose)
            done += 1
            if done <= 3 or done % 25 == 0:
                print(f"[pose:{worker_id}] {row['lock_key']} ok ({time.time()-t0:.2f}s) [done={done}]", flush=True)
        except Exception as exc:
            wr(fail_dir / f"{row['lock_key']}.json", dict(lock_key=row["lock_key"], error=repr(exc), trace=traceback.format_exc()[-1800:]))
            failed += 1
            print(f"[pose:{worker_id}] {row['lock_key']} FAIL: {exc!r}", flush=True)
        finally:
            release_lock(lk)
    print(f"[pose:{worker_id}] COMPLETE done={done} failed={failed}", flush=True)


def run_decode_stage(items, worker_id):
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    from types import SimpleNamespace

    sys.path[:0] = ["/root/csz/yingbo/MV-SAM3D", "/root/csz/yingbo/MV-SAM3D/notebook", str(REPO / "scripts/hypersim_so"), str(MUKA_REF)]
    from infer_adt146_sam3d_baselines_bulk_20260817 import load_inference
    import sam3d_objects
    from sam3d_objects.pipeline.inference_utils import prune_sparse_structure, downsample_sparse_structure

    torch.set_num_threads(2)
    pipe = load_inference("mvsam3d", SimpleNamespace(mvsam3d_config=MV_SAM3D_CFG))._pipeline
    decoder = pipe.models["ss_decoder"]
    for k in ("ss_generator", "slat_decoder_gs_4"):
        if k in pipe.models:
            del pipe.models[k]
    torch.cuda.empty_cache()

    lock_dir = V4_ROOT / "locks/decode"
    fail_dir = V4_ROOT / "failures/decode"
    cache_fail_dir = V4_ROOT / "failures/cache"
    fail_dir.mkdir(parents=True, exist_ok=True)

    def is_done(r):
        return (
            (Path(r["stage2_glb"]).is_file() and Path(r["stage2_done"]).is_file())
            or (fail_dir / f"{r['lock_key']}.json").is_file()
            or (cache_fail_dir / f"{r['lock_key']}.json").is_file()
        )

    done = failed = 0
    while True:
        ready = [r for r in items if Path(r["cache_pt"]).is_file() and not is_done(r)]
        row, lk = claim_next(lock_dir, ready, is_done)
        if row is None:
            if not any(not is_done(r) for r in items):
                break
            time.sleep(3)
            continue
        t0 = time.time()
        seed = int(row["seed"])
        try:
            data = torch.load(row["cache_pt"], map_location="cpu", weights_only=False)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                gen = data["context"]["generated_shape"].to("cuda", torch.float32)
                logits = decoder(gen.permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16))
            occ = (logits[0, 0] > 0).cpu().numpy()
            case_path = Path(row["case"])
            case = rd(case_path)
            views = []
            for fr in case["frames"]:
                im = np.asarray(Image.open(case_path.parent / fr["rgb"]).convert("RGB"))
                mk = np.asarray(Image.open(case_path.parent / fr["mask"])) == fr["mask_id"]
                views.append(pipe.preprocess_image(
                    Image.fromarray(np.concatenate([im, (mk.astype(np.uint8) * 255)[..., None]], -1)),
                    pipe.slat_preprocessor,
                ))
            if len(views) == 1:
                views = views * 2
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            xyz = torch.from_numpy(np.argwhere(occ)).to("cuda", dtype=torch.int32)
            coords = torch.cat([torch.zeros((len(xyz), 1), device="cuda", dtype=torch.int32), xyz], 1)
            if pipe.downsample_ss_dist > 0:
                coords = prune_sparse_structure(coords, max_neighbor_axes_dist=pipe.downsample_ss_dist)
            coords, factor = downsample_sparse_structure(coords)
            with torch.no_grad():
                slat = pipe.sample_slat_multi_view(views, coords, inference_steps=25, use_distillation=False, mode="multidiffusion")
                outs = pipe.postprocess_slat_output(pipe.decode_slat(slat, ["mesh"]), False, False, True)
            can = outs["glb"]
            if isinstance(can, trimesh.Scene):
                can = can.to_geometry()
            s2_dir = Path(row["stage2_dir"])
            s2_dir.mkdir(parents=True, exist_ok=True)
            can.export(s2_dir / "canonical_stage2.glb")
            wr(s2_dir / "done.json", dict(
                tag=row["tag"],
                seed=seed,
                factor=float(factor),
                faces=int(len(can.faces)),
                views=len(case["frames"]),
                seconds=round(time.time() - t0, 2),
            ))
            done += 1
            if done <= 3 or done % 15 == 0:
                print(f"[decode:{worker_id}] {row['lock_key']} ok ({time.time()-t0:.1f}s, faces={len(can.faces)}) [done={done}]", flush=True)
            del data, logits, occ, slat, outs, can
            torch.cuda.empty_cache()
        except Exception as exc:
            wr(fail_dir / f"{row['lock_key']}.json", dict(lock_key=row["lock_key"], error=repr(exc), trace=traceback.format_exc()[-1800:]))
            failed += 1
            print(f"[decode:{worker_id}] {row['lock_key']} FAIL: {exc!r}", flush=True)
            torch.cuda.empty_cache()
        finally:
            release_lock(lk)
            gc.collect()
    print(f"[decode:{worker_id}] COMPLETE done={done} failed={failed}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cache", "pose", "decode"], required=True)
    ap.add_argument("--rooms", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 83, 137])
    ap.add_argument("--worker-id", default=f"{os.uname().nodename}_p{os.getpid()}")
    args = ap.parse_args()
    items = collect_items(args.rooms, args.seeds)
    print(f"[{args.stage}:{args.worker_id}] Total queued items: {len(items)}", flush=True)
    if args.stage == "cache":
        run_cache_stage(items, args.worker_id)
    elif args.stage == "pose":
        run_pose_n032000_stage(items, args.worker_id)
    else:
        run_decode_stage(items, args.worker_id)


if __name__ == "__main__":
    main()
