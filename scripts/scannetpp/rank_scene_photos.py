"""Rank a prepared object's meshes against calibrated DSLR photographs, and export the winner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys

import numpy as np
import open3d as o3d
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation

from select_seed_candidate import PILOT, TOOLS, VL_PY, vision_server, write

sys.path.insert(0, str(TOOLS))
from prepare_ranking import orbit, split_rows
from fit_shapes import apply, hits, ray_scene, read, render, rigid_fit, write_glb


def load(path):
    return json.loads(Path(path).read_text())


def content_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_views(views, limit):
    indices = np.linspace(0, len(views) - 1, min(limit, len(views)), dtype=int)
    return [views[i] for i in indices]


def refine_pose(vertices, faces, views, object_size):
    """Fit a bounded extra rotation, translation and one uniform scale on fit cameras only."""
    center = (vertices.min(0) + vertices.max(0)) / 2
    mesh = ray_scene(vertices - center, faces)
    batches = []
    for view in views:
        y, x = np.where(view.mask | view.owner)
        if not len(x):
            continue
        step = max(1, int(np.ceil(max(np.ptp(y), np.ptp(x)) / 42)))
        border = max(5, step * 6)
        crop = np.s_[max(0, y.min()-border):y.max()+border+1:step,
                     max(0, x.min()-border):x.max()+border+1:step]
        batches.append((view.rr[crop].reshape(-1, 6), view.mask[crop].ravel(),
                        view.owner[crop].ravel(), view.z[crop].ravel()))
    rays, mask, owner, depth = map(np.concatenate, zip(*batches))
    starts = np.cumsum([0] + [len(b[0]) for b in batches[:-1]])
    origins = rays[:, :3] - center

    def linear(p):
        return Rotation.from_euler('xyz', p[:3], degrees=True).as_matrix() * (1 + p[3])

    def fit_score(p):
        inverse = np.linalg.inv(linear(p)).T
        rr = np.column_stack(((origins - object_size * p[4:]) @ inverse, rays[:, 3:] @ inverse))
        z = mesh.cast_rays(o3d.core.Tensor(rr.astype('f4')), nthreads=2)['t_hit'].numpy()
        visible = np.isfinite(z) & (owner | (depth < .01) | (z < depth + .016))
        overlap = visible & mask
        valid = overlap & owner & (depth > .02) & np.isfinite(depth)
        iou = np.add.reduceat(overlap, starts, dtype=float) / np.maximum(1, np.add.reduceat(visible | mask, starts))
        residual = np.minimum(.25, np.abs(z - depth) / object_size)
        err = np.add.reduceat(np.where(valid, residual, 0.), starts) / np.maximum(1, np.add.reduceat(valid, starts))
        return np.mean(iou - .35 * err)

    params = np.zeros(7)
    best = fit_score(params)
    steps = np.array([6., 6., 10., .075, .03, .03, .03])
    for fraction in (1., 1., .5, .25):
        for axis in (4, 5, 6, 2, 0, 1, 3):
            start = params.copy()
            for sign in (-1, 1):
                trial = start.copy()
                trial[axis] += sign * fraction * steps[axis]
                if abs(trial[axis]) > 2.5 * steps[axis]:
                    continue
                score = fit_score(trial)
                if score > best:
                    params, best = trial, score
    return (vertices - center) @ linear(params).T + center + params[4:] * object_size


def crop_image(image, mask, box):
    tile = Image.fromarray(np.where(mask[:, :, None], image, 32).astype('uint8')).crop(box)
    return ImageOps.pad(tile, (224, 224), Image.Resampling.BICUBIC, color=(32, 32, 32))


def measure(entry, fit, tune, size, ref, out):
    raw_path = Path(entry['raw_npz'])
    digest = content_hash(raw_path)
    if digest != entry['raw_sha256']:
        raise ValueError(f'Changed candidate mesh: {raw_path}')
    with np.load(raw_path) as raw:
        mesh = (raw['v'], raw['f'], raw['c'])
    vertices, faces, native = rigid_fit(mesh, fit)
    vertices = refine_pose(vertices, faces, fit, size)
    candidate = out / entry['id']
    candidate.mkdir(exist_ok=True)
    np.savez_compressed(candidate / 'placed.npz', v=vertices, f=faces, c=native)
    orbit(apply(vertices, ref), faces, native, candidate / 'orbit.png')
    ray = ray_scene(vertices, faces)
    rows = []
    tiles = []
    for q in tune:
        _, depth, visible = hits(ray, q)
        overlap = visible & q.mask
        usable = overlap & q.owner & (q.z > .02) & np.isfinite(q.z)
        observed = q.owner & q.mask & (q.z > .02) & np.isfinite(q.z)
        depth_m = float(np.median(abs(depth[usable] - q.z[usable]))) if usable.any() else None
        # Penalize missing surface coverage wherever a measured target depth exists.
        depth_agreement = None
        if observed.any():
            agreement = np.clip(1 - abs(depth[usable] - q.z[usable]) / (.12 * size), 0, 1)
            depth_agreement = float(agreement.sum() / observed.sum())
        rgb, _ = render(ray, q.rr, faces, native)
        y, x = np.where(q.mask)
        margin = max(4, int(.15 * max(np.ptp(x), np.ptp(y))))
        box = (max(0, x.min()-margin), max(0, y.min()-margin),
               min(q.mask.shape[1], x.max()+margin+1), min(q.mask.shape[0], y.max()+margin+1))
        tiles.append((crop_image(q.rgb, q.mask, box), crop_image(rgb, visible, box)))
        rows.append(dict(frame=q.q['frame'], iou=float(overlap.sum() / (visible | q.mask).sum()),
                         depth_m=depth_m, depth_agreement=depth_agreement))
    sheet = Image.new('RGB', (224 * len(rows), 448))
    for i, (photo, prediction) in enumerate(tiles):
        sheet.paste(photo, (224*i, 0))
        sheet.paste(prediction, (224*i, 224))
    sheet.save(candidate / 'views.png')
    return dict(id=entry['id'], seed=entry['seed'], source_view=entry['frame'], mask=entry['condition'],
                mesh_sha256=digest, views=rows)


def describe(images, model, device):
    import torch
    import torch.nn.functional as F
    pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device).float() / 255
    mean = pixels.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = pixels.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    with torch.inference_mode():
        tokens = model(pixel_values=(pixels - mean) / std).last_hidden_state.float()
    grid = pixels.shape[-1] // model.config.patch_size
    foreground = (pixels - 32/255).abs().amax(1, keepdim=True) > 2/255
    weights = F.adaptive_avg_pool2d(foreground.float(), (grid, grid)).flatten(1)
    return F.normalize(tokens[:, 0], dim=-1), F.normalize(tokens[:, -grid**2:], dim=-1), weights


def rank(records, out, model_name):
    import torch
    from transformers import AutoModel
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device).eval()
    target = None
    for record in records:
        with Image.open(out / record['id'] / 'views.png') as file:
            panels = np.asarray(file)
        columns = np.split(panels, len(record['views']), axis=1)
        if target is None:
            target = describe([v[:224] for v in columns], model, device)
        guess = describe([v[224:] for v in columns], model, device)
        global_cos = (target[0] * guess[0]).sum(-1)
        # Patches must agree at the same image location; missing parts contribute zero.
        patch_cos = (target[1] * guess[1]).sum(-1).clamp_min(0)
        shared = torch.minimum(target[2], guess[2])
        union = torch.maximum(target[2], guess[2])
        local_cos = (patch_cos * shared).sum(-1) / union.sum(-1).clamp_min(1)
        for i, row in enumerate(record['views']):
            row['dino_global'] = float(global_cos[i])
            row['dino_local'] = float(local_cos[i])
            score = .35 * row['dino_global'] + .25 * row['dino_local'] + .30 * row['iou']
            row['score'] = ((score + .1 * row['depth_agreement']) if row['depth_agreement'] is not None
                            else score / .90)
        values = [r['score'] for r in record['views']]
        record['score'] = float(.75 * np.mean(values) + .25 * np.quantile(values, .25))
    return sorted(records, key=lambda r: (-r['score'], r['id']))


def judge_structure(records, fit, out, args):
    """Derive the target from real photos and judge anonymous orbits before color baking."""
    import torch
    torch.cuda.empty_cache()
    sys.path.insert(0, str(TOOLS / 'semantics'))
    from score_semantics import Judge

    ordered = sorted(fit, key=lambda q: -q.mask.sum())
    anchors = [ordered[0]]
    # Prefer well-resolved, distinct camera directions for the photo description.
    while len(anchors) < min(3, len(ordered)):
        remaining = [q for q in ordered if all(q is not v for v in anchors)]
        def diversity(q):
            angles = [np.linalg.norm(q.m[:3, 2] - v.m[:3, 2]) for v in anchors]
            return np.sqrt(q.mask.sum()) * (.05 + min(angles))
        anchors.append(max(remaining, key=diversity))
    photos = []
    for q in anchors:
        y, x = np.where(q.mask)
        pad = max(4, int(.13 * max(np.ptp(x), np.ptp(y))))
        box = (int(x.min()-pad), int(y.min()-pad), int(x.max()+pad+1), int(y.max()+pad+1))
        path = out / ('photo-' + q.q['frame'] + '.png')
        crop_image(q.rgb, q.mask, box).save(path)
        photos.append(path)
    prompt = ("The reference photographs show the same foreground object from different cameras. "
              "Describe its visible shape, major parts, relative placement and what supports it, in two "
              "concise sentences. If a feature is unclear, omit it. Return JSON with the string key evidence.")
    with vision_server(args, os.environ.copy(), out) as url:
        cache = out / 'judgments'
        reader = Judge('', photos, 'qwen3-vl-30b', url, cache)
        target = reader.evaluate([], prompt, mode='reference')['evidence']
        manifest = out / 'visual-input.json'
        result = out / 'visual-scores.json'
        write(manifest, dict(description=target, references=list(map(str, photos)),
                             candidates=[dict(id=r['id'], panel=str(out/r['id']/'orbit.png')) for r in records]))
        subprocess.run([sys.executable, TOOLS/'semantics/score_semantics.py', '--manifest', manifest,
                        '--output', result, '--base-url', url, '--pair-top', '0'], check=True)
    visual = load(result)['scores']
    for row in records:
        row['photo_score'] = row['score']
        row['structure_score'] = visual[row['id']]['semantic_score']
        row['score'] = .55 * row['photo_score'] + .45 * row['structure_score']
    return sorted(records, key=lambda r: (-r['score'], -r['photo_score'], r['id']))


def export(winner, plan, fit, tune, out):
    with np.load(out / winner['id'] / 'placed.npz') as asset:
        v, f, c = (asset[k] for k in ('v', 'f', 'c'))
    colors = c
    ref = np.array(load(PILOT / plan['scene'] / 'evidence/reference.json')['local_from_scan'])
    center = (v.min(0) + v.max(0)) / 2
    move = np.eye(4)
    move[:3, 3] = center
    np.savez_compressed(out / 'asset.npz', v=(v-center).astype('f4'), f=f.astype('i4'), c=colors, transform=ref@move)
    local = apply(v, ref)
    write_glb(out / (plan['tag'] + '.glb'), local-(local.min(0)+local.max(0))/2, f, colors)


def run(args):
    plan = load(args.manifest)
    entries = plan['candidates']
    if not entries or any(r['status'] != 'complete' for r in entries):
        raise ValueError('A completed generation manifest is required')
    fit_rows, tune_rows = split_rows(plan)
    fit = [v for v in map(read, fit_rows) if v.mask.any()]
    tune = [v for v in map(read, tune_rows) if v.mask.any()]
    if not fit or not tune:
        raise ValueError('Expected usable alignment and separate selection cameras')
    clouds = []
    for q in fit:
        mask = q.mask & q.owner & np.isfinite(q.z) & (q.z > .02)
        rays = q.rr[mask][::5]
        clouds.append(rays[:, :3] + rays[:, 3:] * q.z[mask][::5, None])
    points = np.concatenate(clouds)
    if not len(points):
        raise ValueError('No calibrated foreground depth for pose fitting')
    size = max(.01, np.ptp(np.quantile(points, [.02, .98], axis=0), axis=0).max())
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ref = np.array(load(PILOT / plan['scene'] / 'evidence/reference.json')['local_from_scan'])
    fit_sample = sample_views(fit, 8)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(measure, row, fit_sample, tune, size, ref, out) for row in entries]
        records = [job.result() for job in jobs]
    ordered = rank(records, out, args.model)
    ordered = judge_structure(ordered, fit, out, args)
    winner = ordered[0]
    export(winner, plan, fit, tune, out)
    gap = winner['score'] - ordered[1]['score'] if len(ordered) > 1 else None
    write(out / 'selection.json', dict(placement_model='full_seed_similarity', tag=plan['tag'], selected=winner['id'], score=winner['score'],
          margin=gap, model=args.model, manifest=str(args.manifest.resolve()), fit=[q.q['frame'] for q in fit],
          selection_views=[q.q['frame'] for q in tune], candidates=ordered))
    print(plan['tag'], winner['id'], winner['score'], 'margin', gap, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--model', default='facebook/dinov2-large')
    parser.add_argument('--vlm-url', help='Existing local Qwen3-VL endpoint')
    parser.set_defaults(model_dir=None, vl_python=VL_PY)
    run(parser.parse_args())
