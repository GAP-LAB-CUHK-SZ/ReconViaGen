"""Generate, select and install one mesh per prepared ScanNet++ instance into a new Blender scene."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from select_seed_candidate import FIT, PILOT, SCRIPTS, TOOLS, read, write


def select_view(tag):
    home = PILOT / 'small_appearance' / tag
    views = read(home / 'views.json')
    fit = home / 'fit.json'
    rows = read(fit) if fit.exists() else views['train']
    training_ids = {q['frame'] for q in views['train']}
    reserved = {q['frame'] for split in ('official', 'witness') for q in views.get(split, [])}
    rows = [r for r in rows if r['frame'] in training_ids - reserved and r['pixels'] > 0]
    if not rows:
        raise ValueError(f'{tag}: no usable training photographs')
    # Favor resolved foreground with agreement between the photo mask and scan mask.
    return max(rows, key=lambda q: (q.get('photo_pixels', q['pixels']) *
               math.sqrt(q.get('photo_scan_iou', 1)), q['frame']))


def run(args, out):
    supplied = {}
    for path in args.manifest:
        manifest = read(path)
        tag = manifest['tag']
        if manifest['scene'] != args.scene or tag in supplied:
            raise ValueError(f'Unexpected scene or duplicate manifest: {path}')
        supplied[tag] = path.resolve()
    if args.objects:
        tags = [f'{args.scene}_{i:04d}' for i in sorted(set(args.objects))]
        if supplied.keys() - set(tags):
            raise ValueError('An input manifest is outside the requested objects')
    else:
        tags = sorted(set(supplied) | {p.parent.name for p in
                      (PILOT / 'small_appearance').glob(args.scene + '_*/views.json')})
    if not tags:
        raise ValueError('No prepared instances; supply manifests or prepare calibrated views first')
    base = (args.base or PILOT / args.scene / 'furniture/scene.blend').resolve()
    if not base.is_file() or base == (out / 'scene.blend').resolve():
        raise ValueError('Expected an existing input .blend separate from the output')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus.split(',')[0], HF_HUB_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    config, summary = {}, {}
    builds = out / 'builds'
    builds.mkdir(exist_ok=True)
    # Each immutable build keeps its asset paths usable if another build fails or is retried.
    build = Path(tempfile.mkdtemp(prefix='scene-', dir=builds))
    manifests = {}
    for tag in tags:
        manifest = supplied.get(tag)
        cached = TOOLS / tag / 'manifest.json'
        if manifest is None and args.seeds is None and cached.is_file():
            plan = read(cached)
            if (plan['tag'] == tag and plan['scene'] == args.scene and plan['candidates'] and
                    all(r['status'] == 'complete' for r in plan['candidates'])):
                manifest = cached
        if manifest is None:
            directory = out / 'runs' / tag
            view = select_view(tag)
            cmd = [sys.executable, SCRIPTS / 'generate_seed_candidates.py', '--tag', tag,
                   '--view', view['frame'], '--gpus', args.gpus, '--output', directory,
                   '--mask', 'raw', 'mask', '--seeds', *(args.seeds or [7, 17, 42, 73])]
            if view.get('photo_mask'):
                cmd.extend(['--mask', 'clean', 'photo_mask'])
            subprocess.run(list(map(str, cmd)), check=True)
            manifest = directory / 'manifest.json'
        manifests[tag] = manifest

    def rank_on_gpu(gpu, assigned):
        for tag in assigned:
            obj = build / tag
            subprocess.run([FIT, SCRIPTS / 'rank_scene_photos.py', '--manifest', manifests[tag],
                            '--output', obj, '--workers', str(args.workers)], check=True,
                           env={**env, 'CUDA_VISIBLE_DEVICES': gpu})

    devices = args.gpus.split(',')
    if any(not gpu.isdigit() for gpu in devices) or len(set(devices)) != len(devices):
        raise ValueError('--gpus expects distinct CUDA device indices')
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = [pool.submit(rank_on_gpu, gpu, tags[i::len(devices)]) for i, gpu in enumerate(devices)]
        for job in jobs:
            job.result()
    for tag in tags:
        obj = build / tag
        result = read(obj / 'selection.json')
        config[tag] = dict(path=str(obj / 'asset.npz'), source='Offline photo selection: ' + result['selected'])
        summary[tag] = dict(selected=result['selected'], score=result['score'], margin=result['margin'],
                            count=len(result['candidates']), details=str(obj / 'selection.json'),
                            glb=str(obj / (tag + '.glb')))
    write(build / 'assets.json', config)
    blender = args.blender or SCRIPTS.parents[1] / 'work/aha-3d-main/.runtime/blender/blender-5.2.1-linux-x64/blender'
    subprocess.run([blender, '-b', '-t', '4', '--disable-autoexec', base, '--python-exit-code', '1',
                    '--python', PILOT / 'small_appearance/install.py', '--', build / 'assets.json',
                    build / 'scene.blend'], check=True)
    write(build / 'selection.json', dict(scene=args.scene, base=str(base), objects=summary))
    # One atomic pointer makes the scene and its matching report visible together.
    pending = out / '.next-current'
    pending.unlink(missing_ok=True)
    pending.symlink_to(build.relative_to(out), target_is_directory=True)
    pending.replace(out / 'current')
    print(out / 'current/scene.blend', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--objects', type=int, nargs='+', help='Default: all prepared objects in the scene')
    parser.add_argument('--manifest', type=Path, action='append', default=[],
                        help='Use existing generated candidates for this object; repeatable')
    parser.add_argument('--seeds', type=int, nargs='+', help='Add seeds to a generated pool. Default: reuse existing candidates or generate 7, 17, 42, 73.')
    parser.add_argument('--gpus', default='0', help='Comma-separated physical CUDA indices')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--base', type=Path, help='Source .blend with pipeline source_id metadata')
    parser.add_argument('--blender', type=Path)
    parser.add_argument('--output', type=Path, help='Directory for immutable builds and current result')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    out = (args.output or PILOT / 'instance_revision/offline_scene' / args.scene).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args, out)
