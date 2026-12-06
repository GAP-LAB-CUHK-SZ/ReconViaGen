"""Training views and paired rendered detail checks for the zonal Hybrid profile."""
import argparse
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")


def choose(areas, cameras, center, count, *, initial=(), min_angle=0):
    directions = {}
    for frame in set(areas).union(initial):
        vector = np.array(cameras[frame]['c2w'])[:3, 3] - center
        directions[frame] = vector / max(np.linalg.norm(vector), 1e-8)
    chosen = list(initial)
    remaining = set(areas).difference(chosen)
    while remaining and len(chosen) < count:
        if min_angle and chosen:
            cos_limit = np.cos(np.deg2rad(min_angle))
            remaining = {f for f in remaining if all(directions[f] @ directions[g] <= cos_limit for g in chosen)}
            if not remaining:
                break
        def score(frame):
            diversity = min((1 - directions[frame] @ directions[f] for f in chosen), default=1.)
            return np.sqrt(areas[frame]) * (.20 + min(1., diversity))
        frame = max(sorted(remaining), key=score)
        chosen.append(frame)
        remaining.remove(frame)
    return chosen


def prepare(inputs, zones, budget, out):
    if not np.isfinite(budget) or budget < 3:
        raise ValueError("Foreground detail planning requires the zonal profile (USD 3 or more)")
    cams = read(inputs / 'train_cameras.json')
    plan = read(zones)
    manifest = read(inputs / 'hybrid_manifest.json')
    if manifest['scene'] != plan['scene']:
        raise ValueError("Zone plan and input scene differ")
    reserved = {f for zone in plan['zones'] for f in zone['witness']}
    if not reserved <= cams.keys():
        raise ValueError("Witness frame outside the training split")
    areas = defaultdict(dict)
    # Count uncluttered interior pixels at the mask's native resolution.
    for frame, cam in sorted(cams.items()):
        with Image.open(inputs / cam['mask_path']) as image:
            labels = np.asarray(image, dtype=np.int32)
        mid = labels[1:-1, 1:-1]
        inner = ((mid == labels[2:, 1:-1]) & (mid == labels[:-2, 1:-1])
                 & (mid == labels[1:-1, 2:]) & (mid == labels[1:-1, :-2]) & (mid > 0))
        counts = np.bincount(mid[inner])
        for key in np.flatnonzero(counts >= 64):
            areas[int(key) - 1][frame] = int(counts[key])
    cap = 4 if budget <= 3 else 8 if budget <= 5 else 12 if budget <= 10 else 16
    objects = {}
    for obj in manifest['foreground_objects']:
        # Plan disjoint fit & witness views for ALL foreground_objects (including broken_hidden
        # objects that may be rescued & un-hidden at $0 API by rescue_prominent_sam3d.py).
        # Calibration only bakes meshes that are actually visible in the scene.
        ident = obj['id']
        pixels = areas[ident]
        if len(pixels) < 3:
            continue
        center = np.mean(obj['bounds'], axis=0)
        witness = choose({f: n for f, n in pixels.items() if f in reserved}, cams, center, 3, min_angle=10)
        # A small object can be invisible in the room witnesses. Reserve its own
        # closeups once across tiers, leaving at least two non-regional fit views.
        pool = {f: n for f, n in pixels.items() if f not in reserved}
        if len(witness) < 2:
            target = min(2, len(witness) + max(0, len(pool) - 2))
            witness = choose(pool, cams, center, target, initial=witness, min_angle=10)
        fit = choose({f: n for f, n in pool.items() if f not in witness}, cams, center, cap)
        objects[str(ident)] = dict(label=obj['label'], object_name=obj['object_name'], fit=fit, witness=witness)
    save(out, dict(scene=plan['scene'], budget=budget, fit_cap=cap, objects=objects))


def load_pixels(path, mode=None, size=None, resample=Image.Resampling.NEAREST):
    with Image.open(path) as image:
        if mode:
            image = image.convert(mode)
        if size:
            image = image.resize(size, resample)
        return np.asarray(image)


def detail_errors(reference, rendered, valid):
    # Mean absolute error of signed horizontal/vertical luminance differences.
    # Both ends of each one-pixel difference lie inside the same verified surface.
    weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    error = rendered - reference
    luma_error = error @ weights
    edges = [np.abs(np.diff(luma_error, axis=0))[valid[1:] & valid[:-1]],
             np.abs(np.diff(luma_error, axis=1))[valid[:, 1:] & valid[:, :-1]]]
    n = sum(map(len, edges))
    return float(np.mean(error[valid] ** 2)), float(sum(edge.sum() for edge in edges) / max(1, n))


def score(inputs, plan_path, before, after, ids, fit_path, layers, out):
    cams = read(inputs / 'train_cameras.json')
    plan = read(plan_path)
    if read(inputs / 'hybrid_manifest.json')['scene'] != plan['scene']:
        raise ValueError("Input scene differs from foreground plan")
    fit_log = read(fit_path)
    by_frame = defaultdict(list)
    rows = {}
    for ident in ids:
        item = plan['objects'][str(ident)]
        witnesses = set(item['witness'])
        fit = {f['frame'] for f in fit_log[str(ident)]}
        if not fit or not (witnesses | fit) <= cams.keys() or witnesses & fit:
            raise ValueError(f"Missing, non-training or overlapping fit evidence for {ident}")
        with (layers/f'{ident}.npz').open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        rows[ident] = dict(label=item['label'], fit=sorted(fit), witness=sorted(witnesses),
                           layer_sha256=digest, frames=[])
        for frame in witnesses:
            by_frame[frame].append(ident)

    with ExitStack() as stack:
        packs = []
        candidate_digests = read(after / '_blender_meta.json')['foreground_layer_digests']
        for ident in ids:
            with np.load(layers / f'{ident}.npz') as data:
                rgb = data['c'][:, :3]
                if rgb.dtype != np.uint8:
                    raise ValueError(f"Expected byte sRGB for layer {ident}")
                digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            if candidate_digests.get(plan['objects'][str(ident)]['object_name']) != digest:
                raise ValueError(f"Candidate render used a different foreground layer for {ident}")
        for directory in [before, after]:
            names = read(directory / '_blender_meta.json')['obj_list']
            packs.append((directory, {name: i for i, name in enumerate(names)},
                          stack.enter_context(np.load(directory / '_ray_depths.npz')),
                          stack.enter_context(np.load(directory / '_ray_objs.npz'))))
        for frame, targets in sorted(by_frame.items()):
            cam = cams[frame]
            renders = [load_pixels(p[0] / (frame + '.png'), 'RGB').astype(np.float32) for p in packs]
            if renders[0].shape != renders[1].shape:
                raise ValueError(f"Render resolutions differ for {frame}")
            size = renders[0].shape[1::-1]
            reference = load_pixels(inputs / cam['image_path'], 'RGB', size, Image.Resampling.LANCZOS).astype(np.float32)
            owner = load_pixels(inputs / cam['mask_path'], size=size).astype(int) - 1
            depth = load_pixels(inputs / cam['depth_path'], size=size).astype(np.float32) * .001
            ray_maps = []
            for _, lookup, depths, object_ids in packs:
                # Nearest neighbour preserves first-hit identities on the lower resolution ray grid.
                rz = np.asarray(Image.fromarray(depths[frame]).resize(size, Image.Resampling.NEAREST))
                hit = np.asarray(Image.fromarray(object_ids[frame].astype(np.int32)).resize(size, Image.Resampling.NEAREST))
                ray_maps.append((lookup, rz, hit))
            for ident in targets:
                item = plan['objects'][str(ident)]
                valid = (owner == ident) & (reference.max(axis=2) > 2) & (depth > .1)
                for lookup, rz, hit in ray_maps:
                    valid &= (hit == lookup.get(item['object_name'], -1)) & (abs(rz-depth) <= .05)
                valid = binary_erosion(valid)
                n = int(valid.sum())
                if n < 64:
                    continue
                (old, old_edge), (new, new_edge) = [detail_errors(reference, im, valid) for im in renders]
                rows[ident]['frames'].append(dict(frame=frame, pixels=n, native_mse=old, bake_mse=new,
                                                  native_edge_mae=old_edge, bake_edge_mae=new_edge))
    for ident, row in rows.items():
        frames = row['frames']
        if len(frames) < 2:
            row['decision'] = 'insufficient_witnesses'
            continue
        # Equal camera weight prevents one large frontal view drowning out the reverse side.
        for field in ('native_mse', 'bake_mse', 'native_edge_mae', 'bake_edge_mae'):
            row[field] = float(np.mean([f[field] for f in frames]))
        improves = row['bake_mse'] < row['native_mse'] and row['bake_edge_mae'] < row['native_edge_mae']
        # Preserve the existing material if the improvement reverses on a material portion of one view.
        regresses = any(f['bake_mse'] > 1.10 * f['native_mse'] or
                        f['bake_edge_mae'] > 1.10 * f['native_edge_mae'] for f in frames)
        row['decision'] = 'accept_detail' if improves and not regresses else 'keep_previous'
    save(out, dict(scene=plan['scene'], instances=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    prep = subs.add_parser('prepare')
    prep.add_argument('--zones', type=Path, required=True)
    prep.add_argument('--budget', type=float, required=True)
    compare = subs.add_parser('compare')
    compare.add_argument('--plan', type=Path, required=True)
    compare.add_argument('--before', type=Path, required=True)
    compare.add_argument('--after', type=Path, required=True)
    compare.add_argument('--ids', nargs='+', type=int, required=True)
    compare.add_argument('--fit-views', type=Path, required=True, help="Actual per-ID fit frame records")
    compare.add_argument('--layers', type=Path, required=True, help="Candidate's per-instance NPZ layers")
    for cmd in (prep, compare):
        cmd.add_argument('--inputs', type=Path, required=True)
        cmd.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.inputs, args.zones, args.budget, args.out)
    else:
        score(args.inputs, args.plan, args.before, args.after, args.ids, args.fit_views, args.layers, args.out)


if __name__ == '__main__':
    main()
