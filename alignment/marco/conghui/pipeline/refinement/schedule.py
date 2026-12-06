"""Dataset-independent Original A / Better A execution and checkpoint scheduling.

No dataset paths, model loading, rendering, or object selection live here.
Callers must validate run configuration before resuming existing checkpoints.
"""

from conghui.pipeline.paths import resolve_path
import json
from pathlib import Path

import numpy as np

from conghui.pipeline.matching.mask_metadata import matching_mask_metadata, summarize_mask_metadata


def save(path, value):
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def bounded_fit(start, reference, groups, cfg):
    from conghui.pipeline.refinement.reprojection import fit
    block_cfg = dict(cfg, direct_depth_weight=0.0)
    result = fit(start, groups, block_cfg, depth_weight=0.0, reference=reference)
    result['status'] = 'complete'
    result['updates'] = block_cfg['steps']
    return result


def free_fit(start, reference, groups, cfg):
    from conghui.pipeline.refinement.free import fit_block, settings
    return fit_block(start, reference, groups, settings(cfg), steps=cfg['steps'])


def fit_config(data, initial, steps, runtime=None):
    """Retain historical defaults; explicit runtime is used by the configured driver."""
    from conghui.pipeline.refinement.reprojection import CONFIG
    cfg = dict(CONFIG if runtime is None else runtime['optimizer'])
    translation = (dict(extent_fraction=.5, min_m=.025, max_m=.30, prior_fraction=.5)
                   if runtime is None else runtime['translation'])
    scale = float(np.cbrt(np.linalg.det(np.asarray(initial)[:3, :3])))
    extent = float(np.linalg.norm(np.ptp(data.vertices, axis=0)) * scale)
    limit = min(translation['max_m'], max(translation['min_m'], translation['extent_fraction'] * extent))
    cfg.update(max_translation_m=limit, prior_translation_m=limit * translation['prior_fraction'], steps=steps)
    return cfg


def run_rematched(data, initial, frame_ids, destination, branch, *,
                  total_steps, block_steps, config, matcher, fit_block, free=False,
                  prepare_points=None, loss_mode='uv'):
    """Rematch at each block start; keep constraints anchored to branch Init.

    matcher(transform, output) returns saved-point-compatible correspondences.
    fit_block(start, reference, groups, config) returns one optimizer block.
    Dataset/model/renderer ownership stays with the caller.
    """
    from conghui.pipeline.refinement.reprojection import prepare
    prepare = prepare if prepare_points is None else prepare_points
    total, block = total_steps, block_steps
    if (type(total) is not int or type(block) is not int or
            total <= 0 or block <= 0 or total % block or config['steps'] != block):
        raise ValueError('Schedule requires positive divisible steps and matching block config')
    current = np.asarray(initial, dtype=np.float64)
    cfg = dict(config)
    match_rounds = range(0, total, block)
    rounds = []
    mask_records = []
    updates = 0
    for step in match_rounds:
        phase = destination / branch / f'round_{step:03d}'
        existing_fit = phase / 'fit.json'
        if existing_fit.exists():
            fitted = json.loads(existing_fit.read_text())
            if fitted.get('status') != 'complete' or int(fitted.get('updates', 0)) != block:
                fitted = None
            if fitted is None:
                import shutil
                shutil.rmtree(phase)
        if existing_fit.exists():
            fitted = json.loads(existing_fit.read_text())
            matched = json.loads((phase / 'correspondences.json').read_text())
            mask_records.append(matching_mask_metadata(matched))
            next_transform = np.asarray(fitted['T'], dtype=np.float64)
            rounds.append(dict(global_start_step=step, updates=fitted.get('updates', 0),
                               status=fitted.get('status'), output_transform=next_transform.tolist(),
                               points=fitted.get('points', 0), fit_file=str(existing_fit)))
            updates += int(fitted.get('updates', 0))
            current = next_transform
            if fitted.get('status') != 'complete':
                break
            continue
        phase.mkdir(parents=True, exist_ok=True)
        matched = matcher(current, phase / 'matching')
        mask_record = matching_mask_metadata(matched)
        mask_records.append(mask_record)
        save(phase / 'correspondences.json', matched)
        points = matched['points']
        nonempty = sorted({int(point['frame_id']) for point in points})
        groups = prepare(points, data.frames, nonempty) if nonempty else []
        if sum(len(group['xyz']) for group in groups) < 6:
            fitted = dict(T=current.tolist(), status='fallback', reason='insufficient_training_matches',
                          updates=0, trace=[], selected_step=0)
        else:
            fitted = fit_block(current, initial, groups, cfg)
        save(phase / 'fit.json', fitted)
        next_transform = np.asarray(fitted['T'], dtype=np.float64)
        save(phase / 'source.json', dict(global_start_step=step, start_transform=current.tolist(),
             reference_initial_transform=np.asarray(initial).tolist(), training_frame_ids=frame_ids,
             matching_training_frame_ids=nonempty, training_points=sum(len(group['xyz']) for group in groups),
             correspondence_source=str(phase / 'correspondences.json'), **mask_record,
             optimizer='better-A block optimizer', config=cfg))
        rounds.append(dict(global_start_step=step, updates=fitted.get('updates', 0),
                           status=fitted.get('status'), output_transform=next_transform.tolist(),
                           points=len(points), fit_file=str(phase / 'fit.json')))
        updates += int(fitted.get('updates', 0))
        current = next_transform
        print(f'{data.object_id} {branch} round={step} points={len(points)} status={fitted.get("status")}', flush=True)
        if fitted.get('status') != 'complete':
            break
    return dict(T=current.tolist(), status='complete' if updates == total else 'partial',
                planned_updates=total, optimizer_updates=updates, rematch_steps=[r['global_start_step'] for r in rounds],
                rounds=rounds, reference_initial_transform=np.asarray(initial).tolist(),
                training_frame_ids=frame_ids, **summarize_mask_metadata(mask_records),
                translation_scale_constraints='bounded' if not free else 'unbounded',
                no_direct_depth_loss=loss_mode == 'uv', loss_mode=loss_mode)


def run_static(data, initial, frame_ids, destination, *, config, matcher):
    """Original A: one set of correspondences, then one continuous fit."""
    from conghui.pipeline.refinement.reprojection import prepare, fit
    phase = destination / 'original_a' / 'static'
    phase.mkdir(parents=True, exist_ok=True)
    cfg = dict(config, direct_depth_weight=0.0)
    total = cfg['steps']
    correspondence_path = phase / 'correspondences.json'
    if correspondence_path.exists() and (phase / 'fit.json').exists():
        matched = json.loads(correspondence_path.read_text())
        fitted = json.loads((phase / 'fit.json').read_text())
    else:
        matched = matcher(initial, phase / 'matching')
        save(correspondence_path, matched)
        points = matched['points']
        nonempty = sorted({int(point['frame_id']) for point in points})
        groups = prepare(points, data.frames, nonempty) if nonempty else []
        if sum(len(group['xyz']) for group in groups) < 6:
            raise RuntimeError('Original A has insufficient all-view correspondences')
        fitted = fit(initial, groups, cfg, depth_weight=0.0)
        save(phase / 'fit.json', fitted)
    return dict(T=fitted['T'], status='complete', planned_updates=total,
                optimizer_updates=total, rematch_steps=[0], rounds=[dict(global_start_step=0,
                updates=total, status='complete', points=len(matched['points']),
                fit_file=str(phase / 'fit.json'))], reference_initial_transform=np.asarray(initial).tolist(),
                training_frame_ids=frame_ids, **matching_mask_metadata(matched),
                translation_scale_constraints='bounded', no_direct_depth_loss=True,
                static_correspondence=True, config=cfg)
