"""
Build SAM3D-candidate canonical voxels without overwriting legacy voxel.npz.

Input object layout:
  single_objects_processed/<scene>/<obj>/canonical.glb
  single_objects_processed/<scene>/<obj>/object_meta.json
  single_objects_processed/<scene>/<obj>/voxel.npz          (optional, for debug preview)

Outputs per object:
  voxel_sam3d_posY.npz
  voxel_sam3d_negY.npz
  object_meta_sam3d_posY.json
  object_meta_sam3d_negY.json
  object_meta_sam3d.json            (alias of posY for quick inspection)
  orientation_sam3d.json
  orientation_debug/*.ply/*.glb

The script expects the semantic front direction in the canonical HyperSim Z-up
frame. In production this should come from OA-V2 after rendering canonical.glb
views. The OA-V2 README currently points to repo Viglong/OriAnyV2_ckpt and
checkpoint demo_ckpts/rotmod_realrotaug_best.pt. Until that repo/checkpoint is
wired into a calibrated renderer adapter, pass either:
  --manual-front-axis +X|-X|+Y|-Y
or:
  --orientation-json path/to/prediction.json

Supported JSON keys for the latter are intentionally simple and explicit:
  {"front_axis": "+Y"}
  {"front_vector_hyp_zup": [0, 1, 0]}
  {"yaw_deg": 90.0}

Here yaw_deg means "front direction angle in degrees from +X toward +Y" in the
HyperSim Z-up horizontal plane.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


R_COORD = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
AXES = {
    "+X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "-X": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "+Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "-Y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
}
LINK_NAMES = [
    "images",
    "masks",
    "cameras",
    "canonical.glb",
    "mesh.glb",
    "mesh_watertight.glb",
    "world_pose.npy",
    "info.json",
    "object_meta.json",
    "voxel.npz",
]


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if copy:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    else:
        os.symlink(src, dst, target_is_directory=src.is_dir())


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0:
        raise RuntimeError(f"Could not load mesh vertices from {path}")
    return mesh


def yaw_matrix(deg: float) -> np.ndarray:
    rad = math.radians(float(deg))
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def angle_deg_from_vec_xy(vec: np.ndarray) -> float:
    v = np.asarray(vec, dtype=np.float64)
    if v.shape[0] < 2:
        raise ValueError(f"front vector must have at least 2 components, got {v}")
    n = np.linalg.norm(v[:2])
    if n < 1e-8:
        raise ValueError(f"front vector has near-zero horizontal length: {v}")
    return math.degrees(math.atan2(float(v[1]), float(v[0])))


def axis_from_json(raw: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    for key in ("front_axis", "canonical_front_axis", "axis"):
        axis = raw.get(key)
        if isinstance(axis, str):
            axis = axis.strip().upper()
            if axis in AXES:
                return AXES[axis], {"kind": key, "value": axis}

    for key in ("front_vector_hyp_zup", "front_vector", "front"):
        if key in raw:
            vec = np.asarray(raw[key], dtype=np.float64)
            if vec.shape[0] == 2:
                vec = np.array([vec[0], vec[1], 0.0], dtype=np.float64)
            if vec.shape[0] != 3:
                raise ValueError(f"{key} must have 2 or 3 values, got {raw[key]}")
            if raw.get("front_frame") == "glb_yup":
                vec = R_COORD @ vec
            return vec, {"kind": key, "value": vec.tolist(), "front_frame": raw.get("front_frame", "hyp_zup")}

    for key in ("yaw_deg", "front_yaw_deg"):
        if key in raw:
            deg = float(raw[key])
            return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0]), {
                "kind": key,
                "value": deg,
                "convention": "angle from +X toward +Y in HyperSim Z-up",
            }

    raise ValueError(
        "orientation JSON must contain front_axis, front_vector_hyp_zup, or yaw_deg"
    )


def resolve_front_vector(
    src_obj_dir: Path,
    orientation_json: Path | None,
    orientation_pred_root: Path | None,
    scene: str,
    obj: str,
    manual_front_axis: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    candidates = []
    if orientation_json is not None:
        candidates.append(orientation_json)
    if orientation_pred_root is not None:
        candidates.extend(
            [
                orientation_pred_root / scene / obj / "orientation_oa_v2.json",
                orientation_pred_root / scene / obj / "orientation.json",
                orientation_pred_root / f"{scene}__{obj}.json",
            ]
        )
    candidates.extend(
        [
            src_obj_dir / "orientation_oa_v2.json",
            src_obj_dir / "orientation.json",
        ]
    )

    for path in candidates:
        if path is not None and path.exists():
            raw = json.load(open(path))
            vec, parsed = axis_from_json(raw)
            parsed["path"] = str(path)
            parsed["raw"] = raw
            return vec, parsed

    return AXES[manual_front_axis], {
        "kind": "manual_front_axis",
        "value": manual_front_axis,
        "note": "Replace with OA-V2 front prediction when available.",
    }


def _voxelize_aligned_open3d(
    vertices_hyp: np.ndarray,
    faces: np.ndarray,
    resolution: int,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """TRELLIS-style voxelization: **bbox-center + scale to [-0.5,0.5]** then Open3D
    **surface** voxelization (no fill), mirroring ``dataset_toolkits/voxelize.py``.

    Two correctness fixes vs the trimesh path:
      1. *Centering* — the grid is centered on the object's **bounding-box center**
         (derived from geometry), not the arbitrary canonical.glb origin. This
         guarantees the whole object fits the grid; the old origin-centered grid
         clipped off-center meshes into flat slabs (chair_012: 85% of Z lost).
      2. *Surface* — active voxels are the cells the triangle surface passes through
         (no solid fill), which is the sparse-structure (SS) representation the
         pretrained SAM3D/TRELLIS ss_encoder expects. trimesh ``.fill()`` also fails
         on non-watertight meshes, producing holey shells.

    Returns the bbox center in asset units via ``info["canonical_center_asset"]`` so
    the pose can place the (bbox-centered) canonical frame back into the world:
        canonical_asset = ((coord+0.5)/res - 0.5) * max_extent + canonical_center
    pitch = max_extent / resolution (so grid_extent_asset = res * pitch = max_extent).
    """
    import open3d as o3d

    lo = vertices_hyp.min(axis=0)
    hi = vertices_hyp.max(axis=0)
    bbox_center = (lo + hi) * 0.5
    max_extent = float((hi - lo).max())
    if not np.isfinite(max_extent) or max_extent <= 0:
        raise RuntimeError(f"bad max_extent from bounds lo={lo} hi={hi}")
    pitch = max_extent / float(resolution)  # res voxels span the full max extent

    # TRELLIS normalize: bbox center -> origin, scale so max extent fits [-0.5, 0.5]
    verts_norm = np.clip((vertices_hyp - bbox_center) / max_extent, -0.5 + 1e-6, 0.5 - 1e-6)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.ascontiguousarray(verts_norm, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.ascontiguousarray(faces, dtype=np.int32)),
    )
    grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh, voxel_size=1.0 / resolution,
        min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5),
    )
    voxels = grid.get_voxels()
    raw = (np.array([v.grid_index for v in voxels], dtype=np.int64)
           if voxels else np.empty((0, 3), dtype=np.int64))
    if len(raw):
        in_bounds = np.all((raw >= 0) & (raw < resolution), axis=1)
        coords = np.unique(raw[in_bounds], axis=0).astype(np.int16)
        dropped = int(len(raw) - int(in_bounds.sum()))
    else:
        coords = raw.astype(np.int16)
        dropped = 0
    info = {
        "voxelizer": "open3d_surface_bbox_centered",
        "source_points": int(len(raw)),
        "dropped_out_of_bounds": dropped,
        "max_extent_asset": max_extent,
        "canonical_center_asset": bbox_center.astype(float).tolist(),
    }
    return coords, pitch, info


def voxelize_aligned(
    vertices_hyp: np.ndarray,
    faces: np.ndarray,
    resolution: int,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Voxelize a HyperSim Z-up, front-aligned mesh into a ``resolution^3`` grid.

    TRELLIS-style only: bbox-centered + scaled to [-0.5,0.5] + Open3D **surface**
    voxelization (see ``_voxelize_aligned_open3d``). The legacy trimesh solid-fill /
    origin-centered path was removed — it produced holey shells and clipped
    off-center meshes into flat slabs.

    Returns ``info["canonical_center_asset"]`` (bbox center in asset units). The
    dataset adds this offset when mapping voxel coords back to the canonical asset
    frame for pose supervision.
    """
    coords, pitch, vinfo = _voxelize_aligned_open3d(vertices_hyp, faces, resolution)
    if len(coords) == 0:
        raise RuntimeError("open3d voxelization produced 0 voxels")
    info = {
        **vinfo,
        "kept_points": int(len(coords)),
        "coords_min": coords.min(axis=0).astype(int).tolist(),
        "coords_max": coords.max(axis=0).astype(int).tolist(),
        "bounds_hyp_zup_asset": {
            "lo": vertices_hyp.min(axis=0).tolist(),
            "hi": vertices_hyp.max(axis=0).tolist(),
        },
    }
    return coords, pitch, info


def write_ply_points(path: Path, pts_rgb_list: list[tuple[np.ndarray, tuple[int, int, int]]]) -> bool:
    chunks = []
    colors = []
    for pts, color in pts_rgb_list:
        if pts is None or len(pts) == 0:
            continue
        p = np.asarray(pts, dtype=np.float32)
        chunks.append(p)
        colors.append(np.tile(np.asarray(color, dtype=np.uint8)[None], (len(p), 1)))
    if not chunks:
        return False
    p_all = np.concatenate(chunks, axis=0)
    c_all = np.concatenate(colors, axis=0)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(p_all)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(p_all, c_all):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
    return True


def coords_to_points(coords: np.ndarray, resolution: int) -> np.ndarray:
    return (np.asarray(coords, dtype=np.float32) + 0.5) / float(resolution)


def coords_to_glb(coords: np.ndarray, resolution: int) -> trimesh.Trimesh | None:
    try:
        from skimage import measure

        occ = np.zeros((resolution, resolution, resolution), dtype=bool)
        c = np.asarray(coords, dtype=np.int64)
        occ[c[:, 0], c[:, 1], c[:, 2]] = True
        if occ.sum() < 8:
            return None
        occ_pad = np.pad(occ.astype(np.float32), 1)
        verts, faces, _, _ = measure.marching_cubes(occ_pad, level=0.5)
        verts = (verts - 1.0) / float(resolution)
        return trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    except Exception:
        return None


def write_voxel_debug(debug_dir: Path, name: str, coords: np.ndarray, resolution: int, color: tuple[int, int, int]) -> None:
    pts = coords_to_points(coords, resolution)
    write_ply_points(debug_dir / f"{name}.ply", [(pts, color)])
    mesh = coords_to_glb(coords, resolution)
    if mesh is not None:
        mesh.export(debug_dir / f"{name}.glb")


def make_meta(
    base_meta: dict[str, Any],
    coords: np.ndarray,
    pitch: float,
    info: dict[str, Any],
    align_R: np.ndarray,
    target_axis: str,
    front_vec: np.ndarray,
    yaw_deg: float,
    source_parse: dict[str, Any],
) -> dict[str, Any]:
    om = dict(base_meta)
    om["voxel_pitch_asset_units"] = float(pitch)
    om["voxel_num_occupied"] = int(coords.shape[0])
    # bbox-center offset of the voxel grid in canonical asset units ([0,0,0] for the
    # legacy origin-centered trimesh path). The dataset adds this when mapping voxel
    # coords -> canonical asset frame so the pose lands the object correctly.
    om["voxel_canonical_center_asset"] = list(info.get("canonical_center_asset", [0.0, 0.0, 0.0]))
    om["voxel_source"] = (
        f"canonical.glb (R_COORD GLB Y-up->HyperSim Z-up, yaw-aligned semantic front "
        f"to {target_axis}, voxelizer={info.get('voxelizer', 'open3d_surface_bbox_centered')}, "
        f"canonical origin at grid center)"
    )
    om["voxel_frame"] = (
        f"SAM3D candidate canonical HyperSim Z-up frame, {target_axis} semantic front, "
        "origin-centered 64^3 grid"
    )
    om["canonical_bounds_hyp_zup_asset"] = info["bounds_hyp_zup_asset"]
    om["sam3d_alignment"] = {
        "target_front_axis": target_axis,
        "source_front_vector_hyp_zup": np.asarray(front_vec, dtype=float).tolist(),
        "yaw_align_deg": float(yaw_deg),
        "R_coord_glb_yup_to_hyp_zup": R_COORD.tolist(),
        "R_yaw_align_hyp_zup": align_R.tolist(),
        "orientation_source": source_parse,
        "voxel_debug": info,
    }

    if "T_obj_world_hyp_zup" in om:
        T_old = np.asarray(om["T_obj_world_hyp_zup"], dtype=np.float64)
        T_new = T_old.copy()
        T_new[:3, :3] = T_old[:3, :3] @ align_R.T
        om["T_obj_world_hyp_zup"] = T_new.tolist()
        om["sam3d_alignment"]["T_obj_world_update"] = (
            "T_new = T_old @ inv(R_yaw_align); translation preserved in asset units"
        )
    return om


def build_one(task: tuple[Any, ...]) -> tuple[str, str, str, Any]:
    (
        root,
        out_root,
        scene,
        obj,
        resolution,
        force,
        copy,
        manual_front_axis,
        orientation_json,
        orientation_pred_root,
        write_debug,
    ) = task
    root = Path(root)
    src = root / scene / obj
    dst = Path(out_root) / scene / obj if out_root is not None else src

    pos_path = dst / "voxel_sam3d_posY.npz"
    neg_path = dst / "voxel_sam3d_negY.npz"
    if (not force) and pos_path.exists() and neg_path.exists():
        return ("skip", scene, obj, None)

    try:
        if not src.exists():
            raise FileNotFoundError(src)
        dst.mkdir(parents=True, exist_ok=True)
        if dst != src:
            for name in LINK_NAMES:
                s = src / name
                if s.exists():
                    link_or_copy(s, dst / name, copy)

        base_meta = json.load(open(src / "object_meta.json"))
        mesh = load_mesh(src / "canonical.glb")
        faces = np.asarray(mesh.faces)
        verts_hyp = (R_COORD @ np.asarray(mesh.vertices, dtype=np.float64).T).T

        front_vec, source_parse = resolve_front_vector(
            src,
            Path(orientation_json) if orientation_json else None,
            Path(orientation_pred_root) if orientation_pred_root else None,
            scene,
            obj,
            manual_front_axis,
        )
        front_angle = angle_deg_from_vec_xy(front_vec)

        debug_dir = dst / "orientation_debug"
        if write_debug:
            debug_dir.mkdir(parents=True, exist_ok=True)
            raw_mesh = trimesh.Trimesh(vertices=verts_hyp, faces=faces, process=False)
            raw_mesh.export(debug_dir / "canonical_hyp_zup_raw.glb")
            if (src / "voxel.npz").exists():
                old = np.load(src / "voxel.npz")
                write_voxel_debug(debug_dir, "voxel_legacy", old["coords"], resolution, (40, 180, 40))

        orientation_out: dict[str, Any] = {
            "scene": scene,
            "object": obj,
            "resolution": int(resolution),
            "source_front_vector_hyp_zup": np.asarray(front_vec, dtype=float).tolist(),
            "source_front_angle_deg": float(front_angle),
            "orientation_source": source_parse,
            "variants": {},
        }

        alias_meta = None
        for target_axis, suffix, out_path, color in [
            ("+Y", "posY", pos_path, (40, 120, 230)),
            ("-Y", "negY", neg_path, (230, 120, 40)),
        ]:
            target_angle = angle_deg_from_vec_xy(AXES[target_axis])
            yaw_deg = target_angle - front_angle
            align_R = yaw_matrix(yaw_deg)
            verts_aligned = (align_R @ verts_hyp.T).T
            coords, pitch, info = voxelize_aligned(verts_aligned, faces, resolution)
            np.savez_compressed(
                out_path,
                coords=coords,
                resolution=np.array(resolution, dtype=np.int32),
            )
            meta = make_meta(
                base_meta,
                coords,
                pitch,
                info,
                align_R,
                target_axis,
                front_vec,
                yaw_deg,
                source_parse,
            )
            with open(dst / f"object_meta_sam3d_{suffix}.json", "w") as f:
                json.dump(meta, f, indent=2)
            if suffix == "posY":
                alias_meta = meta

            orientation_out["variants"][suffix] = {
                "target_front_axis": target_axis,
                "yaw_align_deg": float(yaw_deg),
                "voxel_file": out_path.name,
                "meta_file": f"object_meta_sam3d_{suffix}.json",
                "coords_min": info["coords_min"],
                "coords_max": info["coords_max"],
                "voxel_num_occupied": int(coords.shape[0]),
                "voxel_pitch_asset_units": float(pitch),
            }

            if write_debug:
                aligned_mesh = trimesh.Trimesh(vertices=verts_aligned, faces=faces, process=False)
                aligned_mesh.export(debug_dir / f"canonical_aligned_{suffix}.glb")
                write_voxel_debug(debug_dir, f"voxel_sam3d_{suffix}", coords, resolution, color)

        if alias_meta is not None:
            with open(dst / "object_meta_sam3d.json", "w") as f:
                json.dump(alias_meta, f, indent=2)
        with open(dst / "orientation_sam3d.json", "w") as f:
            json.dump(orientation_out, f, indent=2)

        return (
            "ok",
            scene,
            obj,
            {
                "posY": orientation_out["variants"]["posY"]["voxel_num_occupied"],
                "negY": orientation_out["variants"]["negY"]["voxel_num_occupied"],
                "dst": str(dst),
            },
        )
    except Exception as e:  # noqa: BLE001
        return ("fail", scene, obj, repr(e))


def enumerate_objects(root: Path, scene: str | None, obj: str | None, category: str | None) -> list[tuple[str, str]]:
    out = []
    for scene_dir in sorted(root.iterdir()):
        if not scene_dir.is_dir() or not scene_dir.name.startswith("ai_"):
            continue
        if scene is not None and scene_dir.name != scene:
            continue
        for obj_dir in sorted(scene_dir.iterdir()):
            if not obj_dir.is_dir():
                continue
            if obj is not None and obj_dir.name != obj:
                continue
            if category is not None and category.lower() not in obj_dir.name.lower():
                continue
            if (obj_dir / "canonical.glb").exists() and (obj_dir / "object_meta.json").exists():
                out.append((scene_dir.name, obj_dir.name))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=Path("/root/chongjie/code/scenegens/hypersim_process/data/single_objects_processed"))
    ap.add_argument("--out-root", type=Path, default=None,
                    help="Optional mirror root. If omitted, writes new files into --root object dirs.")
    ap.add_argument("--scene", type=str, default=None)
    ap.add_argument("--obj", type=str, default=None)
    ap.add_argument("--category", type=str, default=None)
    ap.add_argument("--resolution", type=int, default=64)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--copy", action="store_true",
                    help="With --out-root, copy source files instead of symlinking.")
    ap.add_argument("--no-debug", action="store_true",
                    help="Skip PLY/GLB diagnostic exports.")
    ap.add_argument("--manual-front-axis", choices=sorted(AXES), default="+Y",
                    help="Fallback semantic front in canonical HyperSim Z-up frame.")
    ap.add_argument("--orientation-json", type=Path, default=None,
                    help="Single-object OA/manual orientation prediction JSON.")
    ap.add_argument("--orientation-pred-root", type=Path, default=None,
                    help="Root containing per-object orientation_oa_v2.json predictions.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    objects = enumerate_objects(args.root, args.scene, args.obj, args.category)
    if args.limit > 0:
        objects = objects[: args.limit]
    print(f"[sam3d-vox] enumerated {len(objects)} objects under {args.root}", flush=True)
    if args.dry_run:
        for scene, obj in objects[:20]:
            print(f"  {scene}/{obj}")
        if len(objects) > 20:
            print(f"  ... ({len(objects)} total)")
        return

    if args.out_root is not None:
        args.out_root.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            str(args.root),
            str(args.out_root) if args.out_root is not None else None,
            scene,
            obj,
            args.resolution,
            args.force,
            args.copy,
            args.manual_front_axis,
            str(args.orientation_json) if args.orientation_json is not None else None,
            str(args.orientation_pred_root) if args.orientation_pred_root is not None else None,
            not args.no_debug,
        )
        for scene, obj in objects
    ]

    tally = Counter()
    failures = []
    if args.jobs <= 1:
        iterator = (build_one(t) for t in tasks)
    else:
        executor = ProcessPoolExecutor(max_workers=args.jobs)
        iterator = (f.result() for f in as_completed([executor.submit(build_one, t) for t in tasks]))

    try:
        for done, result in enumerate(iterator, start=1):
            status, scene, obj, payload = result
            tally[status] += 1
            if status == "fail":
                failures.append((scene, obj, payload))
            if done % 50 == 0 or done == len(tasks):
                print(
                    f"[sam3d-vox] {done}/{len(tasks)} ok={tally['ok']} "
                    f"skip={tally['skip']} fail={tally['fail']}",
                    flush=True,
                )
    finally:
        if args.jobs > 1:
            executor.shutdown(wait=True)

    print(
        f"[sam3d-vox] DONE total={len(tasks)} ok={tally['ok']} "
        f"skip={tally['skip']} fail={tally['fail']}",
        flush=True,
    )
    if failures:
        for scene, obj, err in failures[:20]:
            print(f"  FAIL {scene}/{obj}: {err}")
        if len(failures) > 20:
            print(f"  ... {len(failures) - 20} more failures")
        sys.exit(1)


if __name__ == "__main__":
    main()
