"""
On-demand depth loading from the original HyperSim raw renders.

Per-object `depths/<vidx>.npy` files are NO LONGER stored (they were a 3MB
full-frame float32 copy of the raw HyperSim depth and dominated disk at ~6.7TB
for the full dataset). Instead, every consumer recovers depth on demand from the
authoritative raw render:

    <raw_root>/<scene>/images/scene_<cam_name>_geometry_hdf5/frame.<frame_idx:04d>.depth_meters.hdf5

The per-view (cam_name, frame_idx) needed to build that path is persisted in each
object's `cameras/<vidx>.json` (and `info.json`) by process_single_objects.py.

The returned array is byte-identical (up to float16->float32 cast) to what the old
`np.load(depths/<vidx>.npy)` returned: HyperSim **euclidean ray distance** in meters,
shape (768, 1024). The ray-distance -> projected-z conversion stays at each call site
(it is unchanged), so this helper is a drop-in replacement for the old np.load.
"""

import os
import json
from pathlib import Path

import numpy as np

# data/renders -> /root/public-read/hypersim/extracted (the read-only public renders).
DEFAULT_RAW_ROOT = os.environ.get(
    "HYPERSIM_RAW_ROOT", "/root/public-read/hypersim/extracted"
)


def _read_hdf5(path):
    import h5py
    with h5py.File(path, "r") as f:
        key = "dataset" if "dataset" in f else list(f.keys())[0]
        return f[key][:]


def _read_depth_path(path):
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".npy":
        return np.load(path).astype(np.float32)
    if suf == ".npz":
        data = np.load(path)
        key = "depth" if "depth" in data else list(data.keys())[0]
        return data[key].astype(np.float32)
    if suf == ".png":
        from PIL import Image
        return (np.asarray(Image.open(path)).astype(np.float32) / 1000.0)
    return _read_hdf5(str(path)).astype(np.float32)


def cam_frame_for_view(obj_dir, vidx):
    """Recover (cam_name, frame_idx) for a local view index from per-object metadata.

    Primary source: cameras/<vidx>.json. Fallback: info.json (search by 'index').
    """
    obj_dir = Path(obj_dir)
    cam_json = obj_dir / "cameras" / f"{vidx}.json"
    if cam_json.exists():
        meta = json.loads(cam_json.read_text())
        if "depth_path" in meta:
            return meta["depth_path"], None
        return meta["cam_name"], int(meta["frame_idx"])

    info_path = obj_dir / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        for e in info:
            if int(e.get("index", -1)) == int(vidx):
                return e["cam_name"], int(e["frame_idx"])
    raise FileNotFoundError(
        f"cannot recover (cam_name, frame_idx) for view {vidx} under {obj_dir}: "
        f"neither cameras/{vidx}.json nor a matching info.json entry found."
    )


def raw_depth_path(obj_dir, vidx, raw_root=DEFAULT_RAW_ROOT):
    """Build the raw HyperSim depth_meters.hdf5 path for a local view index."""
    scene = Path(obj_dir).parent.name  # tree layout is <root>/<scene>/<obj>/
    cam_name, frame_idx = cam_frame_for_view(obj_dir, vidx)
    if frame_idx is None:
        return str(cam_name)
    return os.path.join(
        raw_root, scene, "images",
        f"scene_{cam_name}_geometry_hdf5", f"frame.{frame_idx:04d}.depth_meters.hdf5",
    )


def load_raw_depth(obj_dir, vidx, raw_root=DEFAULT_RAW_ROOT):
    """Drop-in replacement for `np.load(obj_dir/'depths'/f'{vidx}.npy')`.

    Returns float32 (H, W) euclidean ray-distance depth in meters.
    """
    path = raw_depth_path(obj_dir, vidx, raw_root=raw_root)
    return _read_depth_path(path).astype(np.float32)
