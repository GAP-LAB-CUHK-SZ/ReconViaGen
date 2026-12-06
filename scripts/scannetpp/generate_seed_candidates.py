"""Generate independently seeded, calibrated single-photo SAM 3D Objects candidates."""
import argparse
from contextlib import contextmanager
import fcntl
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'outputs/scannetpp_small_dense_pilots'
DEFAULT_PYTHON = Path('/root/miniconda3/envs/sam3d-objects/bin/python')
DEFAULT_CONFIG = Path('/root/jiahao/code/sam-3d-objects/checkpoints/hf-download/checkpoints/pipeline.yaml')
ARRAYS = {'v': 'scan-space vertex positions (m)', 'f': 'triangular vertex indices',
          'c': 'uint8 per-vertex sRGB', 'canonical': 'canonical mesh vertices',
          'camera': 'virtual projection camera-to-world transform'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2)
        f.write('\n')
    os.replace(f.name, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@contextmanager
def lock(path, block=True):
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
        yield


def candidate_stats(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        v, faces, c = (z[k] for k in ('v', 'f', 'c'))
        if (v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all()
                or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                or faces.dtype.kind not in 'iu' or faces.min() < 0 or faces.max() >= len(v)
                or c.shape != v.shape or c.dtype != np.uint8 or z['canonical'].shape != v.shape
                or z['camera'].shape != (4, 4)):
            raise ValueError(f'Invalid raw mesh: {path}')
        return dict(vertices=len(v), faces=len(faces), raw_sha256=sha(path))


def update_complete(row, origin):
    output = Path(row['raw_npz'])
    detail = {**row, 'status': 'complete', 'origin': origin, **candidate_stats(output)}
    detail['projected_rgb_sha256'] = sha(row['input_png'])
    detail['projected_mask_sha256'] = sha(row['mask_png'])
    write(output.with_name('candidate.json'), detail)
    return detail


def completed(row, verify=False):
    path = Path(row['raw_npz']).with_name('candidate.json')
    if not path.is_file():
        return None
    prev = read(path)
    if prev['fingerprint'] != row['fingerprint']:
        raise ValueError(f"Inputs/settings changed for {row['id']}; supply another output directory.")
    if not all(Path(prev[k]).is_file() for k in ('raw_npz', 'input_png', 'mask_png')):
        return None
    if verify and (sha(prev['raw_npz']) != prev['raw_sha256'] or
                   sha(prev['input_png']) != prev['projected_rgb_sha256'] or
                   sha(prev['mask_png']) != prev['projected_mask_sha256']):
        return None
    return prev


def publish(run, manifest, verify=False):
    result = {**manifest, 'candidates': [completed(row, verify) or row for row in manifest['candidates']]}
    write(run / 'manifest.json', result)
    return result


def build_manifest(args, run):
    root = args.pilot_root.resolve()
    scene, instance = args.tag.rsplit('_', 1)
    base = root / 'small_appearance' / args.tag
    views_file = getattr(args,'views_manifest',None) or base / 'views.json'
    primary = {r['frame']: r for r in read(views_file)['train']}
    inv_file = root / scene / 'inventory.json'
    inventory = next((r for r in read(inv_file) if r['tag'] == args.tag), {}) if inv_file.is_file() else {}
    for r in inventory.get('observations', []):
        primary.setdefault(r['frame'], r)
    fit_file = base / 'fit.json'
    fit = {r['frame']: r for r in read(fit_file)} if fit_file.is_file() else {}
    candidates = {}
    backend = args.generator.resolve()
    pipeline = {'implementation': str(backend), 'implementation_sha256': sha(backend),
                'config': str(args.config.resolve()), 'config_sha256': sha(args.config),
                'stage1_inference_steps': 50, 'stage2_inference_steps': 25,
                'decode_formats': ['gaussian', 'mesh'], 'use_vertex_color': True,
                'with_mesh_postprocess': False, 'with_texture_baking': False,
                'with_layout_postprocess': False, 'compile': False}
    file_sha = lru_cache(None)(sha)

    def add(label, frame, seed, rgb, mask, ref=None):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', label) or not re.fullmatch(r'[A-Za-z0-9_-]+', frame):
            raise ValueError('Condition and frame names must be filename-safe.')
        if not 0 <= seed < 2**32:
            raise ValueError('Seeds must be uint32.')
        q = primary[frame]
        paths = {k: str(Path(v).resolve()) for k, v in dict(rgb=rgb, mask=mask, depth=q['depth']).items()}
        hashes = {k: file_sha(v) for k, v in paths.items()}
        calib = {k: q[k] for k in ('K', 'c2w')}
        fp = digest({'tag': args.tag, 'condition': label, 'frame': frame, 'seed': seed,
                     'inputs': hashes, 'calibration': calib, 'pipeline': pipeline})
        cid = f"{label}-{frame.removeprefix('DSC')}-s{seed:06d}"
        dest = run / 'candidates' / cid
        row = {'id': cid, 'seed': seed, 'condition': label, 'frame': frame, 'tag': args.tag,
               'status': 'pending', 'inputs': paths, 'inputs_sha256': hashes,
               'calibration': calib, 'fingerprint': fp, 'raw_npz': str(dest / 'raw.npz'),
               'input_png': str(dest / 'input.png'), 'mask_png': str(dest / 'mask.png')}
        prev = candidates.get(cid)
        if prev and fp != prev['fingerprint']:
            raise ValueError(f'Conflicting conditions for {cid}.')
        if ref:
            row['reference'] = str(Path(ref).resolve())
        candidates[cid] = row

    q = primary[args.view]
    for label, mask in args.mask:
        if mask == 'mask':
            mask = q['mask']
        elif mask == 'photo_mask':
            mask = fit[args.view]['photo_mask']
        for seed in args.seeds:
            add(label, args.view, seed, args.rgb or q['rgb'], mask)
    for label, ref in args.reference:
        job = read(Path(ref) / 'job.json')
        frame = job['frame']
        if job['instance'] != int(instance) or Path(ref).resolve().parent.name != f'{int(instance):04d}':
            raise ValueError(f'Reference belongs to a different instance: {ref}')
        q = primary[frame]
        add(label, frame, job.get('seed', 42), job.get('rgb', q['rgb']), job.get('mask', q['mask']), ref)
    return {'schema_version': 1, 'tag': args.tag, 'scene': scene, 'array_keys': ARRAYS,
            'views_manifest': str(views_file), 'pipeline': pipeline, 'candidates': list(candidates.values())}


def worker(plan, gpu, candidates=None):
    import numpy as np
    import torch
    from PIL import Image

    manifest = read(plan)
    pipeline = manifest['pipeline']
    spec = importlib.util.spec_from_file_location('calibrated_shape_generation', pipeline['implementation'])
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    pipe = None
    backend.cv2.setNumThreads(1)
    for row in (manifest['candidates'] if candidates is None else candidates):
        dest = Path(row['raw_npz']).parent
        dest.mkdir(parents=True, exist_ok=True)
        try:
            with lock(dest / '.lock', block=False):
                if completed(row):
                    continue
                inputs = row['inputs']
                rgb, mask, pm, cam = backend.project({**inputs, **row['calibration']})
                origin = 'generated'
                with tempfile.TemporaryDirectory(dir=dest) as td:
                    tmp = Path(td)
                    if 'reference' in row:
                        ref = Path(row['reference'])
                        for name, projected in [('input.png', rgb), ('mask.png', mask)]:
                            if not np.array_equal(np.asarray(Image.open(ref / name)), projected):
                                raise ValueError(f'Reference projected input differs: {ref / name}')
                        with np.load(ref / 'raw.npz') as existing:
                            if not np.allclose(existing['camera'], cam, rtol=0, atol=1e-12):
                                raise ValueError(f'Reference camera differs: {ref}')
                        shutil.copyfile(ref / 'raw.npz', tmp / 'raw.npz')
                        origin = 'reused'
                    else:
                        if pipe is None:
                            pipe = backend.Inference(pipeline['config'], compile=False)._pipeline
                        seed = row['seed']
                        random.seed(seed)
                        np.random.seed(seed)
                        torch.manual_seed(seed)
                        print('GENERATING', row['id'], 'GPU', gpu, flush=True)
                        backend.generate_mesh(pipe, rgb, mask, pm, cam, seed, tmp / 'raw.npz')
                    candidate_stats(tmp / 'raw.npz')
                    Image.fromarray(rgb).save(tmp / 'input.png')
                    Image.fromarray(mask).save(tmp / 'mask.png')
                    for name in ('input.png', 'mask.png', 'raw.npz'):
                        os.replace(tmp / name, dest / name)
                update_complete(row, origin)
                print('COMPLETE', row['id'], flush=True)
                if pipe is not None:
                    torch.cuda.empty_cache()
        except BlockingIOError:
            continue


def launch(args):
    run = (args.output or args.pilot_root / 'instance_revision/seed_selection' / args.tag).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with lock(run / '.launcher.lock', block=False):
        manifest = build_manifest(args, run)
        # Reuse verified references first, so consumers can score them during generation.
        manifest['candidates'].sort(key=lambda r: 'reference' not in r)
        plan = run / 'generation-plan.json'
        if plan.exists():
            previous = read(plan)
            if previous['tag'] != manifest['tag'] or previous['pipeline'] != manifest['pipeline']:
                raise ValueError('Different tag or pipeline for an existing run; use another output.')
            known = {r['id']: r for r in previous['candidates']}
            for row in manifest['candidates']:
                if row['id'] in known and known[row['id']]['fingerprint'] != row['fingerprint']:
                    raise ValueError(f"Different inputs for existing {row['id']}; use another output.")
                known[row['id']] = row
            manifest['candidates'] = list(known.values())
        write(plan, manifest)
        checked = publish(run, manifest, verify=True)
        for row in checked['candidates']:
            receipt = Path(row['raw_npz']).with_name('candidate.json')
            if row['status'] == 'pending' and receipt.exists():
                receipt.unlink()  # Corrupt/incomplete receipt will be regenerated on resume.
        if all(r['status'] == 'complete' for r in checked['candidates']):
            return
        gpu_ids = args.gpus.split(',')
        if not all(x.isdigit() for x in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError('--gpus expects distinct physical CUDA indices.')
        env_dir = args.python.absolute().parents[1]
        env = {**os.environ, 'CONDA_PREFIX': str(env_dir), 'LD_LIBRARY_PATH': str(env_dir/'lib') + ':' + os.environ.get('LD_LIBRARY_PATH', ''),
               'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
               'HF_HUB_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1', 'LIDRA_SKIP_INIT': '1',
               'PYTHONUNBUFFERED': '1', 'PYTHONHASHSEED': '0'}
        logs = run / 'logs'
        logs.mkdir(exist_ok=True)
        procs = []
        try:
            for gpu in gpu_ids:
                with (logs / f'gpu-{gpu}.log').open('a') as log:
                    p = subprocess.Popen([str(args.python), '-W', 'ignore', __file__, '_worker', str(plan), gpu],
                                         env={**env, 'CUDA_VISIBLE_DEVICES': gpu}, stdout=log, stderr=subprocess.STDOUT)
                procs.append(p)
            while any(p.poll() is None for p in procs):
                publish(run, manifest)
                time.sleep(3)
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            for p in procs:
                p.wait()
            final = publish(run, manifest, verify=True)
        if any(p.returncode for p in procs) or any(r['status'] != 'complete' for r in final['candidates']):
            raise SystemExit(f'Generation incomplete; see {logs} and rerun to resume.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--pilot-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--tag', required=True, help='Scene and instance tag, e.g. e3e0617f98_0053')
    parser.add_argument('--view', required=True, help='Calibrated training frame')
    parser.add_argument('--rgb', type=Path, help='RGB override, defaults to native training crop')
    parser.add_argument('--mask', nargs=2, action='append', required=True, metavar=('LABEL', 'SOURCE'),
                        help='Repeat for independent conditions; SOURCE is photo_mask, mask, or a path')
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    parser.add_argument('--reference', nargs=2, action='append', default=[], metavar=('LABEL', 'DIR'),
                        help='Import an existing shape/generate.py job directory after checking projected inputs and camera')
    parser.add_argument('--gpus', default='0', help='Comma-separated physical CUDA device indices')
    parser.add_argument('--python', type=Path, default=DEFAULT_PYTHON, help='SAM 3D Objects environment Python')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--generator', type=Path, default=DEFAULT_ROOT / 'instance_revision/shape/generate.py',
                        help='Existing calibrated projection and SAM 3D mesh backend')
    parser.add_argument('--output', type=Path, help='Directory for this tag, its manifest, and candidates')
    launch(parser.parse_args())


if __name__ == '__main__':
    if sys.argv[1:2] == ['_worker']:
        worker(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
