#!/usr/bin/env python3
"""Run pristine single-view SAM3D or foundation MV-SAM3D on ADT146.

The SAM3D path intentionally follows cmp3way_official_pose_ext.py:
0/255 masks, GT metric pointmaps with invalid depth represented by NaN,
OpenCV->PyTorch3D conversion before pristine run(), no layout postprocess,
and independent inference for both frames.  The MV-SAM3D path follows
cmp3way_mvsam3d_pose_lasa.py and produces one two-view reconstruction.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import types
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from pytorch3d.transforms import Transform3d, quaternion_to_matrix


ROOT = Path(os.environ.get("RECONVIAGEN_REPO", Path(__file__).resolve().parents[2])).resolve()
OFFICIAL_ROOT = Path(os.environ.get("SAM3D_OFFICIAL_ROOT", ROOT))
MV_ROOT = Path(os.environ.get("MV_SAM3D_ROOT", ROOT / "third_party/mv_sam3d"))
Z_UP_TO_Y_UP = np.asarray(
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["sam3d", "mvsam3d"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--stage1-steps", type=int, default=50)
    parser.add_argument("--stage2-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--official-config",
        type=Path,
        default=Path(
            "/root/jiahao/code/sam-3d-objects/checkpoints/"
            "hf-download/checkpoints/pipeline.yaml"
        ),
    )
    parser.add_argument(
        "--mvsam3d-config",
        type=Path,
        default=MV_ROOT / "checkpoints/pipeline.yaml",
    )
    return parser.parse_args()


def as_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def mesh_from_output(value) -> trimesh.Trimesh:
    if isinstance(value, trimesh.Trimesh):
        return value.copy()
    if isinstance(value, trimesh.Scene):
        meshes = [
            geometry
            for geometry in value.geometry.values()
            if isinstance(geometry, trimesh.Trimesh)
        ]
        if not meshes:
            raise ValueError("model returned an empty trimesh.Scene")
        return trimesh.util.concatenate(meshes)
    raise TypeError(f"unsupported mesh output: {type(value)}")


def load_frame(obj_dir: Path, frame: int):
    image = np.asarray(Image.open(obj_dir / "images" / f"{frame}.png").convert("RGB"))
    mask_raw = np.asarray(Image.open(obj_dir / "masks" / f"{frame}.png"))
    mask = (mask_raw[..., 0] if mask_raw.ndim == 3 else mask_raw) > 0
    depth = (
        np.asarray(Image.open(obj_dir / "depth" / f"{frame}.png"), dtype=np.float32)
        / 1000.0
    )
    info = json.loads((obj_dir / "info.json").read_text())
    selection = json.loads((obj_dir / "frame_selection_metadata.json").read_text())
    timestamp_to_index = {entry["timestamp"]: index for index, entry in enumerate(info)}
    entry = info[timestamp_to_index[selection[frame]["timestamp"]]]
    intrinsics = np.asarray(entry["gt_depth_K"], dtype=np.float64)
    camera_to_world = np.asarray(entry["gt_RT"], dtype=np.float64)
    return image, mask, depth, intrinsics, camera_to_world


def backproject(depth: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    height, width = depth.shape
    uu, vv = np.meshgrid(np.arange(width), np.arange(height))
    z = depth.astype(np.float64)
    x = (uu - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (vv - intrinsics[1, 2]) * z / intrinsics[1, 1]
    pointmap = np.stack([x, y, z], axis=-1)
    invalid = (~np.isfinite(pointmap).all(axis=-1)) | (z <= 1e-6)
    pointmap[invalid] = np.nan
    return pointmap


def pose_world_mesh(
    canonical_mesh: trimesh.Trimesh,
    result: dict,
    camera_to_world: np.ndarray,
) -> tuple[trimesh.Trimesh, dict]:
    vertices = np.asarray(canonical_mesh.vertices, dtype=np.float64) @ Z_UP_TO_Y_UP.T
    quaternion = as_numpy(result["rotation"]).reshape(-1)[:4]
    scale = as_numpy(result["scale"]).reshape(-1)
    translation = as_numpy(result["translation"]).reshape(-1)[:3]
    scale_tensor = torch.as_tensor(scale, dtype=torch.float32)
    if scale_tensor.numel() == 1:
        scale_tensor = scale_tensor.repeat(3)
    transform = (
        Transform3d(dtype=torch.float32)
        .scale(scale_tensor[None])
        .rotate(
            quaternion_to_matrix(
                torch.as_tensor(quaternion, dtype=torch.float32)[None]
            )
        )
        .translate(torch.as_tensor(translation, dtype=torch.float32)[None])
    )
    vertices_p3d = transform.transform_points(
        torch.as_tensor(vertices, dtype=torch.float32)[None]
    )[0].cpu().numpy()
    vertices_cv = vertices_p3d * np.asarray([-1.0, -1.0, 1.0])
    homogeneous = np.concatenate(
        [vertices_cv, np.ones((len(vertices_cv), 1), dtype=np.float64)], axis=1
    )
    vertices_world = (camera_to_world @ homogeneous.T).T[:, :3]
    world_mesh = trimesh.Trimesh(
        vertices=vertices_world,
        faces=np.asarray(canonical_mesh.faces, dtype=np.int64),
        process=False,
    )
    pose = {
        "rotation_quaternion_wxyz": quaternion.tolist(),
        "scale": scale.tolist(),
        "translation_pytorch3d": translation.tolist(),
        "camera_to_world_opencv": camera_to_world.tolist(),
    }
    return world_mesh, pose


def load_inference(model: str, args: argparse.Namespace):
    if model == "sam3d":
        sys.path.insert(0, str(OFFICIAL_ROOT))
        sys.path.insert(0, str(OFFICIAL_ROOT / "notebook"))
        from inference import Inference  # type: ignore

        inference = Inference(str(args.official_config), compile=False)
    else:
        os.chdir(MV_ROOT)
        sys.path.insert(0, str(MV_ROOT))
        sys.path.insert(0, str(MV_ROOT / "notebook"))
        from inference import Inference  # type: ignore
        from sam3d_objects.model.backbone.tdfy_dit.utils import (  # type: ignore
            postprocessing_utils,
        )

        inference = Inference(str(args.mvsam3d_config), compile=False)

        # MV-SAM3D's stock postprocessor unconditionally indexes the Gaussian
        # output when building a GLB, even when texture baking is disabled.  For
        # geometry-only evaluation, use the repository's decode_batch.py path:
        # pass None for the Gaussian and convert the decoded mesh directly.
        def postprocess_mesh_only(
            pipeline, outputs, with_mesh_postprocess, with_texture_baking,
            use_vertex_color,
        ):
            if "mesh" not in outputs:
                outputs["glb"] = None
                return outputs
            outputs["glb"] = postprocessing_utils.to_glb(
                None,
                outputs["mesh"][0],
                with_mesh_postprocess=with_mesh_postprocess,
                with_texture_baking=False,
                use_vertex_color=use_vertex_color,
                verbose=False,
                rendering_engine=pipeline.rendering_engine,
            )
            return outputs

        inference._pipeline.postprocess_slat_output = types.MethodType(
            postprocess_mesh_only, inference._pipeline
        )
    if hasattr(inference._pipeline, "rendering_engine"):
        inference._pipeline.rendering_engine = "pytorch3d"
    return inference


def infer_sam3d(inference, row: dict, case_dir: Path, args: argparse.Namespace):
    obj_dir = Path(row["obj_dir"])
    frames = [int(value) for value in row.get("frames", [0, 1])[:2]]
    completed = []
    for frame in frames:
        target = case_dir / f"posed_world_f{frame}.glb"
        if target.exists():
            completed.append(frame)
            continue
        image, mask, depth, intrinsics, camera_to_world = load_frame(obj_dir, frame)
        pointmap_cv = backproject(depth, intrinsics)
        pointmap_p3d = pointmap_cv * np.asarray([-1.0, -1.0, 1.0])
        mask255 = mask.astype(np.uint8) * 255
        with torch.no_grad():
            result = inference._pipeline.run(
                image=image,
                mask=mask255,
                pointmap=torch.from_numpy(pointmap_p3d.astype(np.float32)),
                seed=args.seed,
                with_mesh_postprocess=False,
                with_texture_baking=False,
                with_layout_postprocess=False,
                use_vertex_color=True,
                stage1_inference_steps=args.stage1_steps,
                stage2_inference_steps=args.stage2_steps,
                decode_formats=["gaussian", "mesh"],
            )
        if result.get("glb") is None:
            raise RuntimeError(f"SAM3D returned no mesh for frame {frame}")
        canonical = mesh_from_output(result["glb"])
        canonical.export(case_dir / f"canonical_f{frame}.glb")
        world_mesh, pose = pose_world_mesh(canonical, result, camera_to_world)
        world_mesh.export(target)
        (case_dir / f"pose_f{frame}.json").write_text(json.dumps(pose, indent=2))
        completed.append(frame)
    return {"frames": completed, "aggregation": "independent_single_view"}


def infer_mvsam3d(inference, row: dict, case_dir: Path, args: argparse.Namespace):
    target = case_dir / "posed_world.glb"
    frames = [int(value) for value in row.get("frames", [0, 1])[:2]]
    if target.exists():
        return {"frames": frames, "aggregation": "two_view_joint"}
    obj_dir = Path(row["obj_dir"])
    images, masks, pointmaps, camera_to_world = [], [], [], []
    for frame in frames:
        image, mask, depth, intrinsics, c2w = load_frame(obj_dir, frame)
        pointmap_cv = backproject(depth, intrinsics)
        images.append(image)
        masks.append(mask)
        pointmaps.append(pointmap_cv.transpose(2, 0, 1).astype(np.float32))
        camera_to_world.append(c2w)
    with torch.no_grad():
        result = inference._pipeline.run_multi_view(
            view_images=images,
            view_masks=masks,
            view_pointmaps=pointmaps,
            stage1_inference_steps=args.stage1_steps,
            stage2_inference_steps=args.stage2_steps,
            # Geometry evaluation only needs the mesh.  Decoding the Gaussian
            # representation as well can request pathological allocations for
            # dense stage-2 occupancies, while leaving the mesh unchanged.
            decode_formats=["mesh"],
            seed=args.seed,
        )
    if result.get("glb") is None:
        raise RuntimeError("MV-SAM3D returned no mesh")
    canonical = mesh_from_output(result["glb"])
    canonical.export(case_dir / "canonical.glb")
    world_mesh, pose = pose_world_mesh(canonical, result, camera_to_world[0])
    world_mesh.export(target)
    (case_dir / "pose.json").write_text(json.dumps(pose, indent=2))
    return {"frames": frames, "aggregation": "two_view_joint"}


def main() -> None:
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    rows = json.loads(args.manifest.read_text())
    selected = [
        row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index
    ]
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    inference = load_inference(args.model, args)
    os.chdir(ROOT)
    successes, failures = [], []
    for index, row in enumerate(selected, 1):
        tag = row["tag"]
        case_dir = output / tag
        case_dir.mkdir(parents=True, exist_ok=True)
        try:
            if args.model == "sam3d":
                record = infer_sam3d(inference, row, case_dir, args)
            else:
                record = infer_mvsam3d(inference, row, case_dir, args)
            record.update({"tag": tag, "model": args.model})
            (case_dir / "result.json").write_text(json.dumps(record, indent=2))
            successes.append(tag)
            print(
                f"[{args.model}][shard {args.shard_index}] "
                f"{index:03d}/{len(selected):03d} OK {tag}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            payload = {
                "tag": tag,
                "model": args.model,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            (case_dir / "error.json").write_text(json.dumps(payload, indent=2))
            failures.append(payload)
            print(
                f"[{args.model}][shard {args.shard_index}] FAIL {tag}: "
                f"{payload['error']}",
                flush=True,
            )
        torch.cuda.empty_cache()
    status = {
        "model": args.model,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "assigned": len(selected),
        "succeeded": len(successes),
        "failed": len(failures),
        "success_tags": successes,
        "failures": failures,
        "protocol": {
            "seed": args.seed,
            "stage1_steps": args.stage1_steps,
            "stage2_steps": args.stage2_steps,
            "pointmap": "ADT GT metric depth; invalid=NaN",
            "sam3d_mask": "uint8 0/255",
            "sam3d_layout_postprocess": False,
            "sam3d_mesh_postprocess": False,
        },
    }
    (output / f"shard_{args.shard_index:02d}_status.json").write_text(
        json.dumps(status, indent=2)
    )
    print(json.dumps({k: status[k] for k in ("model", "assigned", "succeeded", "failed")}), flush=True)


if __name__ == "__main__":
    main()
