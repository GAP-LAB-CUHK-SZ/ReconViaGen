"""Numerical geometry accounting for fixed-shape checkpoint comparisons."""
import itertools
import math
import numpy as np


def iou(bounds, gt):
    lo, hi = np.asarray(bounds)
    gl, gh = np.asarray(gt)
    intersection = np.maximum(np.minimum(hi, gh) - np.maximum(lo, gl), 0).prod()
    return float(intersection / max((hi-lo).prod() + (gh-gl).prod() - intersection, 1e-12))


def world_vertices(vertices, world, pose):
    r, s, t = (np.asarray(pose[k], dtype=np.float64) for k in ('rotation', 'scale', 'translation'))
    return (((vertices * s) @ r.T + t) @ world[:3, :3].T + world[:3, 3])


def measure(vertices, world, gt_bounds, pose):
    v = world_vertices(vertices, world, pose)
    bounds = np.array([v.min(0), v.max(0)])
    size = bounds[1] - bounds[0]
    gs = gt_bounds[1] - gt_bounds[0]
    center_delta = bounds.mean(0) - gt_bounds.mean(0)
    centered_bounds = bounds - center_delta
    return dict(bbox_iou=iou(bounds, gt_bounds), bbox_bounds=bounds.tolist(),
                center_error_m=float(np.linalg.norm(center_delta)),
                extent_ratio=float(np.linalg.norm(size) / np.linalg.norm(gs)),
                volume_ratio=float(size.prod() / gs.prod()),
                center_oracle_iou=iou(centered_bounds, gt_bounds),
                log_scale=float(np.log(pose['scale']).mean()),
                scale_anisotropy=float(np.std(np.log(pose['scale']))))


def decompose(vertices, world, gt_bounds, before, after):
    # Three factors have 2^3 combinations. Average marginal changes over all
    # factor orders, assigning every interaction exactly once (Shapley values).
    factors = ('rotation', 'scale', 'translation')
    values = {}
    for bits in itertools.product((0, 1), repeat=3):
        pose = {k: (after if bit else before)[k] for k, bit in zip(factors, bits)}
        values[bits] = measure(vertices, world, gt_bounds, pose)['bbox_iou']
    contribution = {}
    for j, name in enumerate(factors):
        terms = []
        others = [k for k in range(3) if k != j]
        for bits in itertools.product((0, 1), repeat=2):
            current = [0, 0, 0]
            for k, b in zip(others, bits): current[k] = b
            n = sum(bits)
            weight = math.factorial(n)*math.factorial(2-n)/math.factorial(3)
            base = values[tuple(current)]
            current[j] = 1
            terms.append(weight*(values[tuple(current)]-base))
        contribution[name] = float(sum(terms))
    delta = values[(1,1,1)] - values[(0,0,0)]
    assert abs(sum(contribution.values()) - delta) < 1e-10
    rr = np.asarray(after['rotation']) @ np.asarray(before['rotation']).T
    return dict(iou_before=values[(0,0,0)], iou_after=values[(1,1,1)], iou_delta=delta,
                shapley=contribution,
                only_scale_changed=values[(0,1,0)],
                late_with_early_scale=values[(1,0,1)],
                late_with_early_translation=values[(1,1,0)],
                late_with_early_rotation=values[(0,1,1)],
                head_scale_change_pct=float(np.expm1(np.log(after['scale']).mean()-np.log(before['scale']).mean())*100),
                rotation_change_deg=float(np.degrees(np.arccos(np.clip((np.trace(rr)-1)/2,-1,1)))))


def summary(rows):
    result = {}
    for tier in ['all', 'small', 'medium', 'large']:
        selected = [r for r in rows if tier == 'all' or r['tier'] == tier]
        if not selected: continue
        result[tier] = dict(n=len(selected), bbox_iou=float(np.mean([r['bbox_iou'] for r in selected])),
            median_center_error_cm=float(np.median([r['center_error_m'] for r in selected])*100),
            median_extent_ratio=float(np.median([r['extent_ratio'] for r in selected])),
            center_oracle_iou=float(np.mean([r['center_oracle_iou'] for r in selected])))
    return result
