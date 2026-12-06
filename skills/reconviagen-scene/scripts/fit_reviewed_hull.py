"""Build a metric outer surface from complete, reviewed training silhouettes."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes


def projected_sdf(points, view, sdf):
    camera = np.asarray(view["c2w"])
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    pixels = local @ np.asarray(view["K"]).T
    valid = pixels[:, 2] > 0
    xy = pixels[valid, :2] / pixels[valid, 2:] - .5
    values = np.full(len(points), -30, dtype=np.float32)
    values[valid] = ndimage.map_coordinates(sdf, xy[:, ::-1].T, order=1,
                                           mode="constant", cval=-30)
    return values


def build(spec, directory):
    low, high = np.asarray(spec["bounds_xyz_m"], dtype=float)
    spacing = float(spec["spacing_m"])
    if spacing <= 0 or np.any(high <= low):
        raise ValueError("Provide increasing bounds and positive metric grid spacing")
    dims = np.ceil((high - low) / spacing).astype(int) + 1
    count = int(np.prod(dims, dtype=np.int64))
    if count > 64_000_000:
        raise ValueError("Tighten bounds or increase spacing to stay within 64M voxels")
    views = spec["views"]
    frames = {v["frame"] for v in views}
    if len(frames) != len(views) or frames.intersection(spec["witness_frames"]):
        raise ValueError("Duplicate training camera or training/witness overlap")
    if len(views) < 3 or not spec["witness_frames"]:
        raise ValueError("Provide three training silhouettes and reserve a witness")
    maps = []
    for view in views:
        if view["review"] != "pass" or not view["complete_outline"]:
            raise ValueError(f"Rejected or incomplete outline for {view['frame']}")
        mask = np.asarray(Image.open(directory / view["mask"]).convert("L")) > 0
        if not mask.any() or mask[[0, -1]].any() or mask[:, [0, -1]].any():
            raise ValueError(f"Empty or edge-clipped mask for {view['frame']}")
        maps.append((ndimage.distance_transform_edt(mask)
                     - ndimage.distance_transform_edt(~mask)).astype("f4"))
    field = np.empty(count, "f4")
    tolerance = float(spec.get("contour_uncertainty_px", 0.65))
    for start in range(0, count, 131072):
        ix = np.arange(start, min(count, start + 131072))
        points = np.transpose(np.unravel_index(ix, dims)) * spacing + low
        distances = np.stack([projected_sdf(points, v, m) for v, m in zip(views, maps)])
        closest = np.partition(distances, 1, axis=0)[:2]
        field[ix] = closest.mean(axis=0) + tolerance
    field = ndimage.gaussian_filter(field.reshape(dims), 0.8)
    if not (field > 0).any():
        raise ValueError("Silhouettes have no consistent occupied volume")
    if any(np.take(field, [0, -1], axis=axis).max() >= 0 for axis in range(3)):
        raise ValueError("Surface touches grid boundary; verify location and extend bounds")
    v, f, _, _ = marching_cubes(field, 0, spacing=(spacing,) * 3, allow_degenerate=False)
    mesh = trimesh.Trimesh(v + low, f, process=True)
    if spec.get("single_connected_body"):
        mesh = max(mesh.split(only_watertight=False), key=lambda part: part.area)
    mesh.fix_normals()
    return mesh


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output_npz", type=Path)
    args = parser.parse_args()
    mesh = build(json.loads(args.profile.read_text()), args.profile.parent)
    np.savez_compressed(args.output_npz, v=mesh.vertices.astype("f4"), f=mesh.faces.astype("i4"))
