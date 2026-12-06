"""Tie a Lightning weights-only raw delta to its audited run and frozen tensors."""
import json
from pathlib import Path
import torch

def verify_raw_delta(arm, raw, reference, names, sha256):
    plan_path=Path(arm['training_plan'])
    run=plan_path.parent/'runs/train'
    plan=json.loads(plan_path.read_text())
    initial=json.loads((run/'initial_rank0.json').read_text())
    file=Path(arm['path'])
    if file.parent.resolve()!=(run/'checkpoints').resolve() or file.is_symlink():
        raise ValueError(f'Unexpected raw checkpoint location: {file}')
    if plan['base_checkpoint']['sha256']!=sha256 or initial['source_sha256']!=sha256 or not initial['model_exact_rank0']:
        raise ValueError(f'Checkpoint origin differs from the exact initialization receipt: {file}')
    state=raw['state_dict']
    if not raw.get('trainable_only') or raw['global_step']!=arm['step'] or not names<=state.keys() or not state.keys()<=reference.keys():
        raise ValueError(f'Invalid raw pose checkpoint: {file}')
    for key in state.keys()-names:
        if not torch.equal(state[key],reference[key]):
            raise ValueError(f'Frozen checkpoint tensor changed: {key}')
