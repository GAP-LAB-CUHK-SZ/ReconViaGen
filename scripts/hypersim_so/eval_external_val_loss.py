#!/usr/bin/env python3
"""Deterministic flow-matching validation loss on ADT and MetaScenes.

The external datasets use the LASA-like two-frame layout. Their GT meshes are
already posed in the dataset world frame, so this script bbox-normalizes each
mesh into the same 64^3 surface-voxel representation used for training and
builds the corresponding NOCS-to-view0-camera transform.
"""

import argparse
import csv
import glob
import hashlib
import json
import random
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebook"))
sys.path.insert(0, str(ROOT / "scripts/hypersim_so"))
# This checkout intentionally omits the optional package-level initialization
# module; training uses the same lightweight import mode.
os.environ.setdefault("LIDRA_SKIP_INIT", "1")

DETAIL_KEYS = (
    "flow_matching_loss",
    "shape",
    "6drotation_normalized",
    "scale",
    "translation",
    "translation_scale",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="", help="Empty means the step-0 base model")
    parser.add_argument("--pose-convention", choices=("nocs05", "official"), default="official")
    parser.add_argument("--translation-norm", choices=("scene", "object"), default="scene")
    parser.add_argument("--scale-norm", choices=("scene", "visible"), default="scene")
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--full-finetune", action="store_true",
                        help="Load a full-finetune checkpoint without injecting LoRA.")
    parser.add_argument("--adt-manifest", type=Path, required=True,
                        help="JSON manifest or directory containing shard_*.json")
    parser.add_argument("--metascenes-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=0, help="Debug-only cap per dataset")
    parser.add_argument("--config", default="checkpoints/hf-download/checkpoints/pipeline.yaml")
    parser.add_argument("--view-weight-0", type=float, default=0.65,
                        help="Avg-fusion weight for view 0; 0 means equal 1/N fusion.")
    parser.add_argument("--mv-fuse", choices=("avg", "concat"), default="avg",
                        help="Multi-view fusion used by the training checkpoint.")
    parser.add_argument("--view-emb", choices=("per_view", "ref_src"), default="per_view",
                        help="View embedding mode for concat fusion.")
    parser.add_argument("--mc-samples", type=int, default=1,
                        help="Flow-matching noise/timestep samples averaged per case.")
    parser.add_argument("--seed-mode", choices=("index", "tag"), default="index",
                        help="Use legacy case-index seeds or subset-stable tag seeds.")
    # [2026-09-08] --pose-regression / --pose-regression-modalities / --pose-regression-read（须与训练 ckpt 一致）
    from pose_regression import add_pose_regression_args
    add_pose_regression_args(parser)
    return parser.parse_args()


def load_manifest(path: Path):
    if path.is_dir():
        rows = []
        for shard in sorted(path.glob("shard_*.json")):
            rows.extend(json.load(open(shard)))
    else:
        rows = json.load(open(path))
    return sorted(rows, key=lambda row: row["tag"])


def load_mesh(path: Path):
    mesh = trimesh.load(path, process=False, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise RuntimeError(f"empty mesh: {path}")
    return mesh


def safe_tag(tag: str):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)


def external_target(row, proj, cache_dir: Path):
    from scripts.hypersim_so.build_sam3d_aligned_voxels import voxelize_aligned

    cache_path = cache_dir / f"{safe_tag(row['tag'])}.npz"
    if cache_path.exists():
        cached = np.load(cache_path)
        coords = np.asarray(cached["coords"], dtype=np.int64)
        nocs_to_world = np.asarray(cached["nocs_to_world"], dtype=np.float64)
    else:
        mesh = load_mesh(Path(row["obj_dir"]) / "mesh.glb")
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        coords, _pitch, info = voxelize_aligned(vertices, faces, 64)
        extent = float(info["max_extent_asset"])
        center = np.asarray(info["canonical_center_asset"], dtype=np.float64)
        nocs_to_world = np.eye(4, dtype=np.float64)
        nocs_to_world[:3, :3] *= extent
        nocs_to_world[:3, 3] = center - 0.5 * extent
        np.savez_compressed(
            cache_path,
            coords=np.asarray(coords, dtype=np.int16),
            nocs_to_world=nocs_to_world,
        )

    occupancy = torch.zeros(1, 1, 64, 64, 64, dtype=torch.float32)
    index = torch.from_numpy(coords).long()
    occupancy[0, 0, index[:, 0], index[:, 1], index[:, 2]] = 1.0

    c2w0_cv = np.asarray(proj[0]["c2w"], dtype=np.float64)
    cv_to_p3d = np.diag([-1.0, -1.0, 1.0, 1.0])
    nocs_to_cam0_p3d = cv_to_p3d @ np.linalg.inv(c2w0_cv) @ nocs_to_world
    return occupancy, torch.from_numpy(nocs_to_cam0_p3d).float()[None]


def build_pipeline(args, device):
    from sam3d_objects.model.backbone.generator.flow_matching.model import uniform_t_sampler
    from training import load_model_part

    pipeline = load_model_part(args.config)
    pipeline._mv_fuse = args.mv_fuse
    pipeline._view_emb_mode = args.view_emb
    print(
        f"[external-val] mv-fuse={args.mv_fuse} view-emb={args.view_emb}",
        flush=True,
    )
    pipeline._pointmap_norm_recipe = "ssi_shared"
    pipeline._pose_convention = getattr(args, "pose_convention", "official")
    pipeline._translation_norm = getattr(args, "translation_norm", "scene")
    pipeline._scale_norm = getattr(args, "scale_norm", "scene")
    print(f"[external-val] pose={pipeline._pose_convention} "
          f"tnorm={pipeline._translation_norm} snorm={pipeline._scale_norm}", flush=True)
    pipeline.models["ss_generator"].training_time_sampler_fn = uniform_t_sampler
    for parameter in pipeline.parameters():
        parameter.requires_grad = False

    if args.full_finetune:
        print("[external-val] full-finetune mode: no LoRA wrapper", flush=True)
    else:
        from peft import LoraConfig, get_peft_model
        from train_mv_sam3d_ss_lora import build_lora_target_modules

        generator = pipeline.models["ss_generator"]
        pipeline.models["ss_generator"] = get_peft_model(
            generator,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_r,
                lora_dropout=0.05,
                target_modules=build_lora_target_modules(generator),
                bias="none",
            ),
        )
    # [2026-09-08] pose 单步回归（须与训练 ckpt 一致）；写到底层 generator/CFG 上。用 getattr 读 args：
    # 探针脚本用 SimpleNamespace 构造 args 没有该字段 → 视为关闭、不做任何事。
    from pose_regression import apply_from_args as _apply_pose_regression
    _apply_pose_regression(pipeline.models["ss_generator"], args)
    # [2026-09-27] confidence 头：必须在 load_state_dict 之前注册，否则 ckpt 里的
    # reverse_fn.backbone.confidence_head.* 会被 strict=False 当成 unexpected key 静默丢掉。
    from pose_task_loss import configure_pose_quality as _configure_pose_quality
    _configure_pose_quality(pipeline, args)
    pipeline.models["ss_condition_embedder"].module_list[2].input_size = 296
    if not 0.0 <= args.view_weight_0 < 1.0:
        raise ValueError(f"--view-weight-0 must be in [0, 1), got {args.view_weight_0}")
    if args.view_weight_0 > 0:
        for block in pipeline.models["ss_generator"].reverse_fn.backbone.blocks:
            block._view_weight_0 = args.view_weight_0
        print(f"[external-val] view-weight-0={args.view_weight_0}", flush=True)
    else:
        print("[external-val] view-weight-0=0 (equal 1/N fusion)", flush=True)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        state = checkpoint.get("state_dict", checkpoint)
        missing, unexpected = pipeline.load_state_dict(state, strict=False)
        print(f"[external-val] checkpoint={args.checkpoint}", flush=True)
        print(f"[external-val] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    else:
        print("[external-val] evaluating step-0 base model", flush=True)

    pipeline.eval()
    pipeline.to(device)
    return pipeline


def _case_seed(tag, index, seed_mode):
    if seed_mode == "index":
        return 42 + index
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return 42 + int.from_bytes(digest[:4], "little") % 1_000_000_000


def evaluate_dataset(
    pipeline,
    rows,
    cache_dir: Path,
    device,
    max_cases=0,
    mc_samples=1,
    seed_mode="index",
):
    from lasa_infer import build_lasa_batch
    from pose_regression import find_core_generator
    core = find_core_generator(pipeline.models["ss_generator"])
    regression = bool(core.regression_modalities)
    if regression:
        mc_samples = 1  # No sampled noise or time in terminal teacher validation.

    detail_keys = (tuple(sorted(core.regression_modalities)) +
                   ("pose_gtshape_t1_loss", "pose_active_fraction") if regression else DETAIL_KEYS)
    if mc_samples < 1:
        raise ValueError(f"mc_samples must be >= 1, got {mc_samples}")
    if max_cases:
        rows = rows[:max_cases]
    values = []
    failures = []
    for index, row in enumerate(rows):
        try:
            frames = [int(value) for value in row.get("frames", [0, 1])]
            batch, proj, _cloud = build_lasa_batch(row["obj_dir"], frames, res=518)
            occupancy, w2c = external_target(row, proj, cache_dir)
            batch["global_ss"] = occupancy
            batch["w2c"] = w2c
            batch = {key: value.to(device) if torch.is_tensor(value) else value
                     for key, value in batch.items()}

            base_seed = _case_seed(row["tag"], index, seed_mode)
            random.seed(base_seed)
            np.random.seed(base_seed)
            torch.manual_seed(base_seed)
            torch.cuda.manual_seed(base_seed)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                condition_args, condition_kwargs, target = pipeline.get_input(batch)
                samples = []
                for sample_index in range(mc_samples):
                    sample_seed = base_seed + sample_index * 1_000_003
                    torch.manual_seed(sample_seed)
                    torch.cuda.manual_seed(sample_seed)
                    if regression:
                        loss, details = core.regression_validation_loss(
                            target, *condition_args, **condition_kwargs)
                    else:
                        loss, details = pipeline.models["ss_generator"].loss(
                            target, *condition_args, record_pose_supervision=False, **condition_kwargs)
                    sample = {
                        "loss": float(loss.detach().float().cpu()),
                    }
                    for key in detail_keys:
                        value = details.get(key) if isinstance(details, dict) else None
                        sample[key] = (
                            float(value.detach().float().mean().cpu())
                            if torch.is_tensor(value) else np.nan
                        )
                    samples.append(sample)
            record = {
                "tag": row["tag"],
                "loss": float(np.mean([sample["loss"] for sample in samples])),
                "mc_samples": mc_samples,
                "seed_mode": seed_mode,
            }
            for key in detail_keys:
                record[key] = float(np.mean([sample[key] for sample in samples]))
            if not np.isfinite(record["loss"]):
                raise RuntimeError(f"non-finite loss: {record['loss']}")
            values.append(record)
            print(f"[external-val] {index + 1:03d}/{len(rows):03d} {row['tag']} "
                  f"loss={record['loss']:.6f}", flush=True)
            del batch, condition_args, condition_kwargs, target, loss, details, samples
        except Exception as error:  # noqa: BLE001
            failures.append({"tag": row.get("tag", ""), "error": f"{type(error).__name__}: {error}"})
            print(f"[external-val] FAIL {row.get('tag')}: {failures[-1]['error']}", flush=True)

    if not values:
        raise RuntimeError("all external validation cases failed")
    summary = {"n": len(values), "failed": len(failures)}
    for key in ("loss",) + detail_keys:
        data = np.asarray([row[key] for row in values], dtype=np.float64)
        summary[key] = float(np.nanmean(data))
        summary[f"{key}_median"] = float(np.nanmedian(data))
    return summary, failures, values


def update_csv(path: Path, result_rows):
    existing = []
    if path.exists():
        existing = list(csv.DictReader(open(path)))
    by_key = {(int(row["step"]), row["dataset"]): row for row in existing}
    for row in result_rows:
        by_key[(int(row["step"]), row["dataset"])] = row
    rows = [by_key[key] for key in sorted(by_key)]
    fields = list(result_rows[0].keys())
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_csv(csv_path: Path, output: Path):
    rows = list(csv.DictReader(open(csv_path)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for axis, dataset, color in zip(axes, ("adt", "metascenes"), ("#0072B2", "#D55E00")):
        selected = sorted((row for row in rows if row["dataset"] == dataset),
                          key=lambda row: int(row["step"]))
        steps = [int(row["step"]) / 1000 for row in selected]
        losses = [float(row["loss"]) for row in selected]
        axis.plot(steps, losses, "o-", color=color, linewidth=1.8, markersize=4)
        axis.set_title("ADT" if dataset == "adt" else "MetaScenes")
        axis.set_xlabel("Optimizer step (thousands)")
        axis.set_ylabel("External validation loss")
        axis.grid(True, color="#D7D7D7", linewidth=0.7)
        axis.set_ylim(bottom=0)
        if len(steps) == 1:
            axis.set_xlim(-0.1, 2.1)
            axis.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    fig.suptitle("In-the-wild Validation Loss")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    if args.pose_regression:
        args.mc_samples = 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Losses from different target definitions cannot share a training curve.
    context = {name: getattr(args, name) for name in (
        "pose_convention", "translation_norm", "scale_norm", "mv_fuse", "view_emb", "view_weight_0")}
    # [2026-09-08] 回归模式下 pose 项 loss 语义变为值 MSE，不能与 flow-matching 曲线共目录；
    # 只在开启时加键，旧目录的 evaluation_context.json 比较保持相等。
    from pose_regression import loss_identity_fields
    context.update(loss_identity_fields(args))
    context['pose_target_math'] = 'fp32_v2'
    context_path = args.output_dir / "evaluation_context.json"
    if context_path.exists():
        if json.loads(context_path.read_text()) != context:
            raise ValueError("Output directory contains losses for a different pose/conditioning configuration")
    elif (args.output_dir / "external_val_loss.csv").exists():
        raise ValueError("Historical loss CSV has no target configuration metadata; use a new output directory")
    context_path.write_text(json.dumps(context, indent=2))
    cache_dir = args.output_dir / "target_cache"
    cache_dir.mkdir(exist_ok=True)
    manifests = {
        "adt": load_manifest(args.adt_manifest),
        "metascenes": load_manifest(args.metascenes_manifest),
    }
    for name, rows in manifests.items():
        with open(args.output_dir / f"{name}_manifest.json", "w") as stream:
            json.dump(rows[:args.max_cases or None], stream, indent=2)

    device = torch.device("cuda")
    pipeline = build_pipeline(args, device)
    output_rows = []
    all_failures = {}
    all_per_case = {}
    for name, rows in manifests.items():
        if not rows:
            print(f"[external-val] dataset={name} cases=0; skipping", flush=True)
            continue
        dataset_cache = cache_dir / name
        dataset_cache.mkdir(parents=True, exist_ok=True)
        print(f"[external-val] dataset={name} cases={min(len(rows), args.max_cases or len(rows))}", flush=True)
        summary, failures, per_case = evaluate_dataset(
            pipeline,
            rows,
            dataset_cache,
            device,
            max_cases=args.max_cases,
            mc_samples=args.mc_samples,
            seed_mode=args.seed_mode,
        )
        output_rows.append({"step": args.step, "dataset": name, **summary})
        all_failures[name] = failures
        all_per_case[name] = per_case
        print(f"[external-val] {name} summary={summary}", flush=True)

    csv_path = args.output_dir / "external_val_loss.csv"
    if not output_rows:
        raise RuntimeError("no non-empty external validation datasets")
    if any(all_failures.values()):
        (args.output_dir / f"step_{args.step:06d}_failures.json").write_text(json.dumps(all_failures, indent=2))
        raise RuntimeError("Incomplete external validation; refusing to append partial means to the loss curve")
    update_csv(csv_path, output_rows)
    with open(args.output_dir / f"step_{args.step:06d}.json", "w") as stream:
        json.dump({"step": args.step, "checkpoint": args.checkpoint,
                   "view_weight_0": args.view_weight_0,
                   "pose_convention": args.pose_convention,
                   "translation_norm": args.translation_norm,
                   "scale_norm": args.scale_norm,
                   "mc_samples": args.mc_samples,
                   "seed_mode": args.seed_mode,
                   "results": output_rows, "failures": all_failures,
                   "per_case": all_per_case}, stream, indent=2)
    plot_csv(csv_path, args.output_dir / "external_val_loss.png")
    print(f"[external-val] wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
