"""Self-contained calibrated camera & raycast helper (replaces external outputs/.../common.py).

Supports multiple camera coordinate conventions via `CAMERA_CONVENTION` env var (or `convention` arg):
  - 'scannetpp' (default): ScanNet++ / Xperience2-formatted Nerfstudio JSON (`swap @ T @ diag(1,-1,-1,1)` -> OpenCV c2w in +Z up)
  - 'nerfstudio'         : Standard OpenGL/Nerfstudio c2w (`T @ diag(1,-1,-1,1)` -> OpenCV c2w, no XY axis swap)
  - 'opencv'             : Already OpenCV c2w (+X right, +Y down, +Z forward in +Z up world)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np

from _paths import get_scannet_raw

RAW = get_scannet_raw()


def rd(p):
    return json.loads(Path(p).read_bytes())


def wr(p, o):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(o, indent=1, ensure_ascii=False))


def _to_opencv_c2w(T: np.ndarray, convention: str) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    flip_yz = np.diag([1.0, -1.0, -1.0, 1.0])
    if convention == "opencv":
        return T
    if convention == "nerfstudio":
        return T @ flip_yz
    # default: 'scannetpp' axis-swapped Nerfstudio convention
    swap = np.eye(4, dtype=np.float64)[[1, 0, 2, 3]]
    swap[2, 2] = -1.0
    return swap @ T @ flip_yz


def cams(scene_id: str, raw_dir: Path | None = None, convention: str | None = None):
    root = Path(raw_dir) if raw_dir is not None else RAW
    conv = (convention or os.environ.get("CAMERA_CONVENTION", "scannetpp")).lower()
    p = root / scene_id / "dslr"
    j = rd(p / "nerfstudio/transforms_undistorted.json")
    K = np.array([[j["fl_x"], 0.0, j["cx"]], [0.0, j["fl_y"], j["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    out = {}
    for split in ("frames", "test_frames"):
        for item in j.get(split, []):
            stem = Path(item["file_path"]).stem
            mask_rel = item.get("mask_path")
            out[stem] = {
                "C": _to_opencv_c2w(item["transform_matrix"], conv),
                "file": p / "resized_undistorted_images" / item["file_path"],
                "privacy": (p / "resized_undistorted_masks" / mask_rel) if mask_rel else None,
                "split": split,
                "bad": bool(item.get("is_bad", False)),
            }
    return K, out


def raymesh(v, f):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(v.astype("f4")), o3d.core.Tensor(f.astype("u4")))
    return scene


def rays(scene, K, C, w, h):
    import open3d as o3d
    r = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        o3d.core.Tensor(K), o3d.core.Tensor(np.linalg.inv(C)), w, h
    )
    hits = scene.cast_rays(r, nthreads=4)
    return hits["primitive_ids"].numpy(), hits["t_hit"].numpy(), hits["primitive_uvs"].numpy()
