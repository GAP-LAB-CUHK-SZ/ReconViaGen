"""Bind a whole-instance review to the exact mask, camera, track and raster placement."""

import hashlib
import json
from pathlib import Path

import numpy as np


VERSION = "visible-instance-v1"


def receipt(mask, roi, frame, key, decision, reason, **evidence):
    mask = np.asarray(mask, dtype=bool)
    header = json.dumps(
        [VERSION, str(key), frame, list(map(int, roi)), list(mask.shape)]
    )
    digest = hashlib.sha256(header.encode() + np.packbits(mask).tobytes()).hexdigest()
    return dict(
        version=VERSION, sha256=digest, decision=decision, reason=reason, **evidence
    )


def approved(review, mask, roi, frame, key):
    if (
        not review
        or review.get("version") != VERSION
        or review.get("decision") != "pass"
    ):
        return False
    return review.get("sha256") == receipt(mask, roi, frame, key, "", "")["sha256"]


def compare_visible(mask, roi, frame, key, visible, *, parts=None, label=""):
    """visible is an independent, full-frame, occlusion-tested target, including outside ROI.

    parts, when supplied, are full-frame masks of anatomically meaningful visible regions.
    Missing chair evidence is routed to another view / RGB review.
    """
    mask = np.asarray(mask, dtype=bool)
    visible = np.asarray(visible, dtype=bool)
    left, t, r, b = roi
    h, w = visible.shape
    if not (0 <= left < r <= w and 0 <= t < b <= h and mask.shape == (b - t, r - left)):
        return receipt(mask, roi, frame, key, "reject", "wrong_raster_or_roi")
    full = np.zeros_like(visible)
    full[t:b, left:r] = mask
    hit = full & visible
    count = int(visible.sum())
    precision = float(hit.sum() / max(1, mask.sum()))
    coverage = float(hit.sum() / max(1, count))
    evidence = dict(visible_pixels=count, precision=precision, coverage=coverage)
    decision, reason = "pass", "visible_instance_covered"
    if count < 12:
        decision, reason = "review", "insufficient_independent_pixels"
    elif precision < 0.77:
        decision, reason = "reject", "wrong_location_or_neighbor"
    elif coverage < 0.80:
        decision, reason = "reject", "partial_visible_instance"
    if count:
        yy, xx = np.where(visible)
        zones = {}
        for j, ys in enumerate(np.array_split(np.arange(yy.min(), yy.max() + 1), 3)):
            for k, xs in enumerate(
                np.array_split(np.arange(xx.min(), xx.max() + 1), 3)
            ):
                if len(ys) and len(xs):
                    area = np.s_[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
                    n = int(visible[area].sum())
                    if n >= max(5, 0.025 * count):
                        zones[f"{j},{k}"] = float(hit[area].sum() / n)
        evidence["regional_coverage"] = zones
        if decision == "pass" and any(value < 0.55 for value in zones.values()):
            decision, reason = "reject", "missing_visible_region"
    if decision == "pass" and (
        visible[0].any()
        or visible[-1].any()
        or visible[:, 0].any()
        or visible[:, -1].any()
    ):
        decision, reason = "review", "clipped_at_image_boundary"
    chair = "chair" in label.lower()
    if parts or chair:
        ratios = {}
        for name, region in (parts or {}).items():
            ref = visible & region
            n = int(ref.sum())
            if n >= max(8, 0.025 * count):
                ratios[name] = float((full & ref).sum() / n)
        evidence["part_coverage"] = ratios
        if (
            decision == "pass"
            and chair
            and not {"seat", "back", "base"} <= ratios.keys()
        ):
            decision, reason = "review", "occluded_or_unverified_chair_parts"
        if decision == "pass" and any(v < 0.65 for v in ratios.values()):
            decision, reason = "reject", "missing_visible_part"
    return receipt(mask, roi, frame, key, decision, reason, **evidence)


class ChairHeights:
    """Chair support, seat and upper-back bands derived from observed training masks + depth (GT-3D-free).

    Prefer `ChairHeights.from_observations(obs_anchors_path)` or `ChairHeights(obs_anchors_path)`
    built from `prepare_equal_inputs.py` so no GT 3D mesh (`mesh_aligned_0.05.ply`) is read.
    """

    def __init__(self, obs_anchors_path=None):
        self.heights = {}
        if obs_anchors_path is None:
            return
        p = Path(obs_anchors_path)
        if p.is_dir() and (p / "obs_anchors.json").is_file():
            p = p / "obs_anchors.json"
        if p.is_file():
            data = json.loads(p.read_bytes())
            for a in data.get("anchors", []):
                if "chair" in str(a.get("label", "")).lower():
                    zb = a.get("z_band_005_995")
                    if zb and len(zb) == 2 and zb[1] > zb[0]:
                        self.heights[int(a["id"])] = np.asarray(zb, dtype=float)
                    elif "lo" in a and "hi" in a and a["hi"][2] > a["lo"][2]:
                        self.heights[int(a["id"])] = np.asarray([a["lo"][2], a["hi"][2]], dtype=float)

    @classmethod
    def from_observations(cls, obs_anchors_path):
        return cls(obs_anchors_path)

    def parts(self, key, visible, depth, camera, calibration):
        h, w = depth.shape
        y, x = np.nonzero(visible & (depth > 0))
        if not len(x):
            return {}
        z = depth[y, x]
        u = ((x + 0.5) * calibration["w"] / w - calibration["cx"]) / calibration["fl_x"]
        v = ((y + 0.5) * calibration["h"] / h - calibration["cy"]) / calibration["fl_y"]
        swap = np.eye(4)[[1, 0, 2, 3]]
        swap[2, 2] = -1
        c = (swap @ camera["transform_matrix"] @ np.diag([1, -1, -1, 1]))[2]
        world_z = (u * c[0] + v * c[1] + c[2]) * z + c[3]
        if key in self.heights:
            lo, hi = self.heights[key]
        else:
            # Fallback to current-view observed 2D-mask+depth Z span (still 100% GT-3D-free)
            lo, hi = np.quantile(world_z, [0.01, 0.99])
        if hi <= lo + 0.05:
            return {}
        level = (world_z - lo) / (hi - lo)
        parts = {}
        for name, keep in (
            ("base", level < 0.34),
            ("seat", (level >= 0.34) & (level < 0.56)),
            ("back", level >= 0.56),
        ):
            parts[name] = np.zeros_like(visible)
            parts[name][y[keep], x[keep]] = True
        return parts
