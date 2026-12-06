"""Describe the actual render/capture-mask intersection used by matching."""

from conghui.pipeline.paths import resolve_path
import json
from pathlib import Path


def matching_mask_metadata(matched):
    mode = matched.get('mask_policy', {}).get('mode')
    if mode not in ('none', 'strict', 'dilated'):
        raise ValueError(f'Missing or unsupported correspondence mask policy: {mode!r}')
    for view in matched.get('views', []):
        actual = view.get('preview', {}).get('mode')
        if actual is not None and actual != mode:
            raise ValueError(f'View mask mode {actual!r} disagrees with policy {mode!r}')
    return {'mode': mode, 'mask_used': mode != 'none'}


def summarize_mask_metadata(records):
    if not records:
        raise ValueError('Cannot infer mask usage without correspondence evidence')
    modes = sorted({record['mode'] for record in records})
    return {'mode': modes[0] if len(modes) == 1 else 'mixed',
            'mask_used': any(record['mask_used'] for record in records)}


def branch_mask_metadata(branch):
    """Re-read evidence even when a historical branch summary says none/false."""
    records = []
    for round_record in branch.get('rounds', []):
        path = resolve_path(round_record['fit_file']).parent / 'correspondences.json'
        records.append(matching_mask_metadata(json.loads(path.read_text())))
    return summarize_mask_metadata(records)
