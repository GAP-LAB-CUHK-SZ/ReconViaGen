"""Shared helpers for scene-level MoGe depth calibration.

The calibration contract is projected-Z meters.  A frame is fitted against all
available static scene geometry, never against the current training object's
mask.  The saved cache keeps raw MoGe Z plus a small affine calibration so the
same frame produces the same pointmap for every object that references it.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


FLIP_GL2CV = np.diag([1.0, -1.0, -1.0, 1.0])


def camera_intrinsics(camera: dict) -> np.ndarray:
    if "K" in camera:
        return np.asarray(camera["K"], dtype=np.float64)
    intr = camera["intrinsics"]
    return np.asarray(
        [[intr["fx"], 0.0, intr["cx"]],
         [0.0, intr["fy"], intr["cy"]],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def opencv_c2w(camera: dict) -> np.ndarray:
    """Convert the dataset's OpenGL world-to-camera matrix to OpenCV c2w."""
    w2c_gl = np.asarray(camera["extrinsics"], dtype=np.float64)
    return np.linalg.inv(w2c_gl) @ FLIP_GL2CV


def ray_to_projected_z(ray_depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = ray_depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    norm = np.sqrt(1.0 + ((u - K[0, 2]) / K[0, 0]) ** 2
                   + ((v - K[1, 2]) / K[1, 1]) ** 2)
    return np.asarray(ray_depth, np.float32) / norm


def projected_z_to_ray(z_depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = z_depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    norm = np.sqrt(1.0 + ((u - K[0, 2]) / K[0, 0]) ** 2
                   + ((v - K[1, 2]) / K[1, 1]) ** 2)
    return np.asarray(z_depth, np.float32) * norm


def backproject_z(z_depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = z_depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = np.asarray(z_depth, np.float32)
    return np.stack([(u - K[0, 2]) * z / K[0, 0],
                     (v - K[1, 2]) * z / K[1, 1], z], axis=-1)


def _camera_points_to_world(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float64)
    return (np.asarray(c2w, np.float64)
            @ np.c_[points, np.ones(len(points), np.float64)].T).T[:, :3]


def _world_points_to_camera(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float64)
    return (np.linalg.inv(np.asarray(c2w, np.float64))
            @ np.c_[points, np.ones(len(points), np.float64)].T).T[:, :3]


def common_surface_pair_errors(pred_z_a: np.ndarray, gt_z_a: np.ndarray,
                               K_a: np.ndarray, c2w_a: np.ndarray,
                               pred_z_b: np.ndarray, gt_z_b: np.ndarray,
                               K_b: np.ndarray, c2w_b: np.ndarray,
                               region_a: Optional[np.ndarray] = None,
                               region_b: Optional[np.ndarray] = None,
                               abs_tolerance_m: float = 0.03,
                               relative_tolerance: float = 0.01,
                               max_points: int = 200000,
                               seed: int = 0) -> np.ndarray:
    """World-space prediction disagreement on GT-confirmed common surfaces.

    GT geometry establishes visibility and pixel correspondences. The returned
    distances compare predicted points only after a forward/backward GT
    reprojection consistency check, so different visible surfaces are not
    mistaken for calibration disagreement.
    """
    pred_z_a, gt_z_a = np.asarray(pred_z_a), np.asarray(gt_z_a)
    pred_z_b, gt_z_b = np.asarray(pred_z_b), np.asarray(gt_z_b)
    valid_a = np.isfinite(gt_z_a) & (gt_z_a > 0) & np.isfinite(pred_z_a) & (pred_z_a > 0)
    if region_a is not None:
        valid_a &= np.asarray(region_a, bool)
    ya, xa = np.where(valid_a)
    if len(xa) > max_points:
        keep = np.random.default_rng(seed).choice(len(xa), max_points, replace=False)
        xa, ya = xa[keep], ya[keep]
    if not len(xa):
        return np.empty((0,), np.float64)

    gt_cam_a = backproject_z(gt_z_a, K_a)[ya, xa]
    gt_world = _camera_points_to_world(gt_cam_a, c2w_a)
    gt_cam_b = _world_points_to_camera(gt_world, c2w_b)
    positive = gt_cam_b[:, 2] > 1e-4
    ub = K_b[0, 0] * gt_cam_b[:, 0] / np.maximum(gt_cam_b[:, 2], 1e-12) + K_b[0, 2]
    vb = K_b[1, 1] * gt_cam_b[:, 1] / np.maximum(gt_cam_b[:, 2], 1e-12) + K_b[1, 2]
    xb, yb = np.rint(ub).astype(np.int64), np.rint(vb).astype(np.int64)
    hb, wb = gt_z_b.shape
    inside = positive & (xb >= 0) & (xb < wb) & (yb >= 0) & (yb < hb)
    indices = np.where(inside)[0]
    if not len(indices):
        return np.empty((0,), np.float64)
    xa, ya, xb, yb = xa[indices], ya[indices], xb[indices], yb[indices]
    gt_cam_b = gt_cam_b[indices]
    gt_world = gt_world[indices]

    valid_b = np.isfinite(gt_z_b[yb, xb]) & (gt_z_b[yb, xb] > 0)
    valid_b &= np.isfinite(pred_z_b[yb, xb]) & (pred_z_b[yb, xb] > 0)
    if region_b is not None:
        valid_b &= np.asarray(region_b, bool)[yb, xb]
    tolerance_b = np.maximum(abs_tolerance_m, relative_tolerance * gt_cam_b[:, 2])
    valid_b &= np.abs(gt_z_b[yb, xb] - gt_cam_b[:, 2]) <= tolerance_b
    if not valid_b.any():
        return np.empty((0,), np.float64)
    xa, ya, xb, yb = xa[valid_b], ya[valid_b], xb[valid_b], yb[valid_b]
    gt_world = gt_world[valid_b]

    # Mutual GT consistency rejects nearest-pixel matches across depth edges.
    gt_b_cam = backproject_z(gt_z_b, K_b)[yb, xb]
    gt_b_world = _camera_points_to_world(gt_b_cam, c2w_b)
    mutual = np.linalg.norm(gt_b_world - gt_world, axis=1)
    mutual_keep = mutual <= np.maximum(abs_tolerance_m, relative_tolerance * gt_z_b[yb, xb])
    if not mutual_keep.any():
        return np.empty((0,), np.float64)
    xa, ya, xb, yb = xa[mutual_keep], ya[mutual_keep], xb[mutual_keep], yb[mutual_keep]

    pred_a_cam = backproject_z(pred_z_a, K_a)[ya, xa]
    pred_b_cam = backproject_z(pred_z_b, K_b)[yb, xb]
    pred_a_world = _camera_points_to_world(pred_a_cam, c2w_a)
    pred_b_world = _camera_points_to_world(pred_b_cam, c2w_b)
    return np.linalg.norm(pred_a_world - pred_b_world, axis=1)


def error_quantiles(values: np.ndarray) -> dict:
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0, "p50": None, "p90": None, "p99": None}
    return {"count": int(len(values)),
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
            "p99": float(np.percentile(values, 99))}


def frame_cache_key(camera: dict) -> str:
    """Stable frame identity shared by every object-local reference."""
    explicit = camera.get("scene_depth_cache_key")
    if explicit:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(explicit))
    if camera.get("src_oc_index") is not None:
        return f"oci_{int(camera['src_oc_index']):08d}"
    if camera.get("src_ts_ns") is not None:
        return f"ts_{int(camera['src_ts_ns'])}"
    # LASA view indices are object-local. Its GT depth path contains the actual
    # scene timestamp and is shared by every object that references that frame.
    depth_identity = camera.get("shared_depth_path") or camera.get("depth_path")
    if depth_identity:
        stem = Path(str(depth_identity)).stem
        return "depth_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)
    cam_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(camera.get("cam_name", "camera")))
    if camera.get("frame_idx") is not None:
        return f"{cam_name}_{int(camera['frame_idx']):08d}"
    raise KeyError("camera metadata has no stable scene-frame identifier")


def scene_cache_paths(data_root: Path, scene_id: str, camera: dict,
                      cache_name: str = "_moge_scene_aligned") -> tuple[Path, Path]:
    base = Path(data_root) / cache_name / scene_id / frame_cache_key(camera)
    # Frame identities may contain decimal timestamps (LASA). ``with_suffix``
    # would treat the decimal tail as an extension and collapse distinct frames
    # from the same second onto one cache path.
    return Path(str(base) + ".npz"), Path(str(base) + ".json")


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cdf = np.cumsum(weights)
    if cdf[-1] <= 0:
        return float(np.quantile(values, q))
    return float(np.interp(q * cdf[-1], cdf, values))


def _error_metrics(pred: np.ndarray, target: np.ndarray,
                   weights: Optional[np.ndarray] = None) -> dict:
    err = np.abs(np.asarray(pred, np.float64) - np.asarray(target, np.float64))
    target = np.asarray(target, np.float64)
    if weights is None:
        weights = np.ones_like(err)
    weights = np.asarray(weights, np.float64)
    return {
        "mae": float(np.average(err, weights=weights)),
        "medae": _weighted_quantile(err, weights, 0.5),
        "p90ae": _weighted_quantile(err, weights, 0.9),
        "p99ae": _weighted_quantile(err, weights, 0.99),
        "absrel": float(np.average(err / np.maximum(target, 1e-4), weights=weights)),
    }


def balanced_anchor_weights(y: np.ndarray, pixel_xy: np.ndarray, image_shape: tuple[int, int],
                            base_weights: Optional[np.ndarray] = None,
                            grid_size: int = 16, depth_bins: int = 8,
                            instance_ids: Optional[np.ndarray] = None,
                            foreground_instance_mass: float = 0.5) -> np.ndarray:
    """Balance anchors over image cells and target-depth quantiles."""
    y = np.asarray(y, np.float64)
    xy = np.asarray(pixel_xy, np.float64)
    h, w = image_shape
    gx = np.clip((xy[:, 0] * grid_size / max(w, 1)).astype(np.int64), 0, grid_size - 1)
    gy = np.clip((xy[:, 1] * grid_size / max(h, 1)).astype(np.int64), 0, grid_size - 1)
    edges = np.unique(np.quantile(y, np.linspace(0.0, 1.0, depth_bins + 1)))
    db = np.searchsorted(edges[1:-1], y, side="right") if len(edges) > 2 else np.zeros(len(y), np.int64)
    group = (gy * grid_size + gx) * max(depth_bins, 1) + db
    counts = np.bincount(group, minlength=int(group.max()) + 1)
    weights = 1.0 / np.maximum(counts[group], 1)
    if base_weights is not None:
        weights *= np.asarray(base_weights, np.float64)
    if instance_ids is not None:
        instance_ids = np.asarray(instance_ids)
        if len(instance_ids) != len(weights):
            raise ValueError("instance_ids must have one entry per anchor")
        ids, inverse = np.unique(instance_ids, return_inverse=True)
        current = np.bincount(inverse, weights=weights, minlength=len(ids))
        desired = np.full(len(ids), 1.0 / len(ids), np.float64)
        # Merged HyperSim/LASA masks use id=0 for non-object scene geometry.
        # Reserve a stable context mass and distribute the rest equally across
        # visible objects. Native Nymeria id buffers contain only positive ids
        # at valid mesh pixels, so they remain pure per-instance equalization.
        background = np.where(ids == 0)[0]
        foreground = np.where(ids != 0)[0]
        if len(background) and len(foreground):
            fg_mass = float(np.clip(foreground_instance_mass, 0.0, 1.0))
            desired[background] = (1.0 - fg_mass) / len(background)
            desired[foreground] = fg_mass / len(foreground)
        weights *= desired[inverse] / np.maximum(current[inverse], 1e-12)
    total = weights.sum()
    return weights / total if total > 0 else np.full(len(weights), 1.0 / max(len(weights), 1))


def deterministic_holdout(pixel_xy: np.ndarray, fraction: float = 0.2,
                          seed: int = 0) -> np.ndarray:
    xy = np.asarray(pixel_xy, np.int64)
    mod = max(2, int(round(1.0 / max(min(fraction, 0.49), 1e-3))))
    hashed = (xy[:, 0] * 73856093) ^ (xy[:, 1] * 19349663) ^ int(seed)
    return np.mod(hashed, mod) == 0


def spatial_block_partition(pixel_xy: np.ndarray, image_shape: tuple[int, int],
                            seed: int = 0, block_size: int = 32) -> np.ndarray:
    """Deterministic 60/20/20 train/validation/test split by image blocks.

    Pixels in the same block always belong to the same split, preventing the
    near-duplicate leakage caused by checkerboard pixel holdouts.
    """
    xy = np.asarray(pixel_xy, np.int64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("pixel_xy must have shape (N, 2)")
    bx = xy[:, 0] // max(int(block_size), 1)
    by = xy[:, 1] // max(int(block_size), 1)
    hashed = (bx * 73856093) ^ (by * 19349663) ^ int(seed)
    bucket = np.mod(hashed, 10)
    split = np.zeros(len(xy), np.uint8)
    split[(bucket >= 6) & (bucket < 8)] = 1
    split[bucket >= 8] = 2
    return split


def _irls(x: np.ndarray, y: np.ndarray, weights: np.ndarray, affine: bool,
          max_iters: int = 20) -> tuple[float, float, float]:
    x, y, weights = map(lambda z: np.asarray(z, np.float64), (x, y, weights))
    A = np.stack([x, np.ones_like(x)], axis=1) if affine else x[:, None]
    robust = np.ones_like(weights)
    beta = np.zeros(A.shape[1], np.float64)
    condition = math.inf
    for _ in range(max_iters):
        ww = np.maximum(weights * robust, 1e-12)
        normal = A.T @ (ww[:, None] * A)
        condition = float(np.linalg.cond(normal))
        beta_new = np.linalg.lstsq(A * np.sqrt(ww[:, None]), y * np.sqrt(ww), rcond=None)[0]
        residual = A @ beta_new - y
        center = np.median(residual)
        sigma = 1.4826 * np.median(np.abs(residual - center)) + 1e-6
        cutoff = 1.345 * sigma
        robust_new = np.minimum(1.0, cutoff / np.maximum(np.abs(residual), 1e-12))
        if np.max(np.abs(beta_new - beta)) < 1e-8:
            beta = beta_new
            break
        beta, robust = beta_new, robust_new
    return float(beta[0]), float(beta[1] if affine else 0.0), condition


@dataclass
class FitResult:
    scale: float
    bias: float
    mode: str
    reliable: bool
    metrics_train: dict
    metrics_holdout: dict
    diagnostics: dict

    def as_dict(self) -> dict:
        return {
            "scale": self.scale,
            "bias": self.bias,
            "mode": self.mode,
            "reliable": self.reliable,
            "metrics_train": self.metrics_train,
            "metrics_holdout": self.metrics_holdout,
            "diagnostics": self.diagnostics,
        }


def fit_scene_scale_bias(x: np.ndarray, y: np.ndarray, pixel_xy: np.ndarray,
                         weights: np.ndarray, image_shape: tuple[int, int],
                         seed: int = 0, min_train_anchors: int = 100,
                         fit_mode: str = "auto", block_size: int = 32,
                         max_anchors: int = 100000) -> FitResult:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    xy, weights = np.asarray(pixel_xy, np.int64), np.asarray(weights, np.float64)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (x > 1e-4) & (y > 1e-4) & (weights > 0)
    x, y, xy, weights = x[valid], y[valid], xy[valid], weights[valid]
    num_anchors_available = len(x)
    if max_anchors > 0 and len(x) > max_anchors:
        probability = weights / weights.sum()
        keep = np.random.default_rng(seed).choice(
            len(x), max_anchors, replace=False, p=probability)
        x, y, xy, weights = x[keep], y[keep], xy[keep], weights[keep]
        weights = weights / weights.sum()
    if len(x) < min_train_anchors + 20:
        raise RuntimeError(f"not enough scene anchors: {len(x)}")
    if fit_mode not in ("auto", "scale_only", "affine"):
        raise ValueError(f"unknown fit_mode: {fit_mode}")
    split = spatial_block_partition(xy, image_shape, seed=seed, block_size=block_size)
    train, validation, test = split == 0, split == 1, split == 2
    if train.sum() < min_train_anchors or validation.sum() < 20 or test.sum() < 20:
        # Small synthetic/unit-test images may not contain enough spatial
        # blocks. Keep a deterministic three-way fallback without overlap.
        order = np.argsort((xy[:, 0] * 73856093) ^ (xy[:, 1] * 19349663) ^ int(seed))
        split = np.zeros(len(x), np.uint8)
        split[order[3::5]] = 1
        split[order[4::5]] = 2
        train, validation, test = split == 0, split == 1, split == 2
    if train.sum() < min_train_anchors or validation.sum() < 20 or test.sum() < 20:
        raise RuntimeError(
            f"not enough anchors after spatial split: train={train.sum()} "
            f"validation={validation.sum()} test={test.sum()}")

    candidates = []
    for affine in (False, True):
        scale, bias, condition = _irls(x[train], y[train], weights[train], affine=affine)
        if not np.isfinite(scale) or not np.isfinite(bias) or scale <= 0:
            continue
        pred_train = scale * x[train] + bias
        pred_validation = scale * x[validation] + bias
        pred_test = scale * x[test] + bias
        mt = _error_metrics(pred_train, y[train], weights[train])
        mv = _error_metrics(pred_validation, y[validation], weights[validation])
        mtest = _error_metrics(pred_test, y[test], weights[test])
        candidates.append({"mode": "affine" if affine else "scale_only", "scale": scale,
                           "bias": bias, "condition": condition, "train": mt,
                           "validation": mv, "test": mtest})
    scale_only = next((c for c in candidates if c["mode"] == "scale_only"), None)
    affine = next((c for c in candidates if c["mode"] == "affine"), None)
    if scale_only is None:
        raise RuntimeError("scene calibration failed to find a positive scale")
    # Prefer the simpler model unless affine is numerically sound and improves
    # held-out absolute error.  This protects narrow-depth scenes from wild bias.
    chosen = scale_only
    if fit_mode == "affine":
        if affine is None or affine["condition"] >= 1e8:
            raise RuntimeError("requested affine fit is unavailable or ill-conditioned")
        chosen = affine
    elif fit_mode == "auto" and affine is not None and affine["condition"] < 1e8:
        score_a = 0.5 * affine["validation"]["mae"] + 0.5 * affine["validation"]["p90ae"]
        score_s = 0.5 * scale_only["validation"]["mae"] + 0.5 * scale_only["validation"]["p90ae"]
        if score_a < score_s:
            chosen = affine
    depth_span = float(np.percentile(y[train], 95) - np.percentile(y[train], 5))
    # Keep this flag limited to hard numerical validity. Dataset-specific error
    # tails are filtered later with anchor/depth-span bucketed median + 3*MAD;
    # fixed AbsRel or metric-span thresholds disproportionately reject small or
    # shallow objects.
    reliable = bool(
        len(x) >= min_train_anchors + 20
        and depth_span > 1e-4
        and np.isfinite(chosen["scale"])
        and np.isfinite(chosen["bias"])
        and 0.001 <= chosen["scale"] <= 1000.0
        and abs(chosen["bias"]) <= 1000.0
        and (chosen["mode"] != "affine" or chosen["condition"] < 1e8)
        and all(np.isfinite(chosen["test"].get(key, np.nan))
                for key in ("mae", "p90ae", "absrel"))
    )
    return FitResult(
        scale=chosen["scale"], bias=chosen["bias"], mode=chosen["mode"], reliable=reliable,
        metrics_train=chosen["train"], metrics_holdout=chosen["test"],
        diagnostics={"num_anchors": int(len(x)),
                     "num_anchors_available": int(num_anchors_available),
                     "num_train": int(train.sum()),
                     "num_validation": int(validation.sum()), "num_test": int(test.sum()),
                     "num_holdout": int(test.sum()),
                     "target_depth_p05_p95_span_m": depth_span,
                     "condition": chosen["condition"], "fit_mode_requested": fit_mode,
                     "metrics_validation": chosen["validation"],
                     "metrics_test": chosen["test"], "candidates": candidates},
    )


def project_semidense(points_world: np.ndarray, dist_std: np.ndarray, c2w: np.ndarray,
                      K: np.ndarray, image_shape: tuple[int, int],
                      mesh_z: Optional[np.ndarray] = None,
                      prefer_nearest_depth: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points and keep the nearest uncertainty-weighted point/pixel."""
    h, w = image_shape
    points = np.asarray(points_world, np.float64)
    std = np.asarray(dist_std, np.float64)
    w2c = np.linalg.inv(c2w)
    pc = (w2c @ np.c_[points, np.ones(len(points))].T).T[:, :3]
    z = pc[:, 2]
    u = K[0, 0] * pc[:, 0] / np.maximum(z, 1e-12) + K[0, 2]
    v = K[1, 1] * pc[:, 1] / np.maximum(z, 1e-12) + K[1, 2]
    valid = np.isfinite(pc).all(1) & np.isfinite(std) & (z > 0.05)
    valid &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z, std = u[valid], v[valid], z[valid], std[valid]
    xi = np.clip(np.rint(u).astype(np.int64), 0, w - 1)
    yi = np.clip(np.rint(v).astype(np.int64), 0, h - 1)
    if mesh_z is not None and len(z):
        mz = np.asarray(mesh_z)[yi, xi]
        # Where the trusted scene mesh exists, a global point must describe the
        # same visible surface.  Reject both behind-surface occlusion and dynamic
        # foreground points; mesh-empty pixels are retained as useful coverage.
        # Uncertainty must not make an arbitrarily distant point "visible".
        # Low-confidence points are filtered before this function; the cap is
        # a final guard against malformed SLAM uncertainty values.
        tolerance = np.minimum(np.maximum(0.10, 5.0 * std), 0.25)
        visible = (mz <= 0) | (np.abs(z - mz) <= tolerance)
        xi, yi, z, std = xi[visible], yi[visible], z[visible], std[visible]
    flat = yi * w + xi
    # A blindly projected global map contains old dynamic/low-quality points.
    # Prefer the most certain point at a pixel rather than a single near outlier.
    # A pure MPS candidate has no dense visibility source, so use a sparse
    # z-buffer. Combined calibration can prefer uncertainty after mesh-based
    # occlusion filtering has established the visible surface.
    order = (np.lexsort((std, z, flat)) if prefer_nearest_depth
             else np.lexsort((z, std, flat)))
    flat_sorted = flat[order]
    first = np.r_[True, flat_sorted[1:] != flat_sorted[:-1]]
    keep = order[first]
    xy = np.stack([xi[keep], yi[keep]], axis=1)
    z, std = z[keep], std[keep]
    positive = std[std > 0]
    floor = float(np.median(positive)) if len(positive) else 0.01
    uncertainty_weight = 1.0 / (std ** 2 + max(floor, 1e-4) ** 2)
    if len(uncertainty_weight):
        lo, hi = np.percentile(uncertainty_weight, [5, 95])
        uncertainty_weight = np.clip(uncertainty_weight, lo, hi)
    return xy, z.astype(np.float64), uncertainty_weight.astype(np.float64)


def robust_sparse_consistency_weights(moge_z: np.ndarray, sparse_xy: np.ndarray,
                                      sparse_z: np.ndarray, sparse_weights: np.ndarray,
                                      scale: float, bias: float) -> tuple[np.ndarray, np.ndarray]:
    """Downweight sparse points inconsistent with a trusted mesh-only prefit.

    No fixed dist_std cutoff is used.  Residuals receive Huber weights and only
    gross 10-sigma outliers are removed before the final scene fit.
    """
    xy = np.asarray(sparse_xy, np.int64)
    aligned = scale * moge_z[xy[:, 1], xy[:, 0]].astype(np.float64) + bias
    residual = aligned - np.asarray(sparse_z, np.float64)
    center = float(np.median(residual))
    sigma = float(1.4826 * np.median(np.abs(residual - center)) + 1e-4)
    cutoff = max(1.345 * sigma, 0.05)
    distance = np.abs(residual - center)
    keep = np.isfinite(distance) & (distance <= 10.0 * cutoff)
    huber = np.minimum(1.0, cutoff / np.maximum(distance, 1e-12))
    weights = np.asarray(sparse_weights, np.float64) * huber
    return keep, weights


def combine_anchor_sources(moge_z: np.ndarray, mesh_z: np.ndarray,
                           sparse_xy: Optional[np.ndarray] = None,
                           sparse_z: Optional[np.ndarray] = None,
                           sparse_weights: Optional[np.ndarray] = None,
                           mesh_instance_ids: Optional[np.ndarray] = None,
                           foreground_instance_mass: float = 0.5) -> tuple[np.ndarray, ...]:
    """Build equally weighted, spatial/depth-balanced mesh and sparse anchors."""
    h, w = moge_z.shape
    valid_mesh = np.isfinite(moge_z) & (moge_z > 0) & np.isfinite(mesh_z) & (mesh_z > 0)
    my, mx = np.where(valid_mesh)
    parts = []
    if len(mx):
        xy = np.stack([mx, my], axis=1)
        y = mesh_z[my, mx].astype(np.float64)
        x = moge_z[my, mx].astype(np.float64)
        instance_values = None
        if mesh_instance_ids is not None:
            instance_values = np.asarray(mesh_instance_ids)[my, mx]
        wt = balanced_anchor_weights(
            y, xy, (h, w), instance_ids=instance_values,
            foreground_instance_mass=foreground_instance_mass)
        parts.append((x, y, xy, wt, np.zeros(len(x), np.uint8)))
    if sparse_xy is not None and len(sparse_xy):
        xy = np.asarray(sparse_xy, np.int64)
        valid = np.isfinite(moge_z[xy[:, 1], xy[:, 0]]) & (moge_z[xy[:, 1], xy[:, 0]] > 0)
        xy = xy[valid]
        if len(xy):
            y = np.asarray(sparse_z, np.float64)[valid]
            base = np.asarray(sparse_weights, np.float64)[valid]
            x = moge_z[xy[:, 1], xy[:, 0]].astype(np.float64)
            wt = balanced_anchor_weights(y, xy, (h, w), base_weights=base)
            parts.append((x, y, xy, wt, np.ones(len(x), np.uint8)))
    if not parts:
        return tuple(np.empty((0,), np.float64) for _ in range(5))
    # Each available source contributes equal total weight.
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(5))


def load_scene_cache(data_root: Path, scene_id: str, camera: dict,
                     cache_name: str = "_moge_scene_aligned",
                     require_reliable: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    npz_path, meta_path = scene_cache_paths(data_root, scene_id, camera, cache_name)
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"scene MoGe cache missing: {npz_path} / {meta_path}")
    data = np.load(npz_path)
    raw_z = data["depth_z"].astype(np.float32)
    valid = data["valid"].astype(bool) if "valid" in data else np.isfinite(raw_z) & (raw_z > 0)
    meta = json.loads(meta_path.read_text())
    fit = meta["fit"]
    if require_reliable and fit.get("reliable") is False:
        reason = fit.get("diagnostics", {}).get("hard_failure", "quality_check_failed")
        raise RuntimeError(f"unreliable scene MoGe cache {scene_id}/{frame_cache_key(camera)}: {reason}")
    aligned = float(fit["scale"]) * raw_z + float(fit["bias"])
    valid &= np.isfinite(aligned) & (aligned > 0)
    aligned[~valid] = 0.0
    return aligned, valid, meta
