"""Run one immutable seed-42 Val50 shard on an already allocated GPU."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import socket
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
REPO = OUT.parents[1]
VAL = OUT.parent / 'scannetpp_val50_mesh_20261119'
JOINT = OUT.parent / 'pretrain5_joint_official_hs40_40k_20261123'
POSE_NAME = 'n016000_s013000'
SCALE = OUT.parent / 'lasa1m_scaling_h232882_40k_20261124'
POSE = SCALE / 'evaluation' / POSE_NAME
SEED = 42


def read(path):
    return Path(path).read_text()


def load(path):
    return json.loads(read(path))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rows_for(shard):
    protocol = load(VAL / 'protocol.json')
    assert sha(VAL / 'manifest.json') == protocol['manifest_sha256']
    official = {r['tag']: r for r in load(VAL / 'manifest.json')}
    rows = load(shard)
    assert len(official) == 1857 and len({r['scene'] for r in official.values()}) == 50
    assert rows and len({r['tag'] for r in rows}) == len(rows)
    for row in rows:
        if row != official[row['tag']]:
            raise ValueError(f"Val50 manifest mismatch for {row['tag']}")
    return rows


def checkpoints(label):
    pose = load(POSE / 'plan.json')
    old = load(VAL / 'cache_preflight_0.json')
    joint = load(JOINT / 'evaluation/raw_026000/weights.json')
    assert joint['sha256'] == 'e760e53ab66a365390502bbbaffe5ab657da3764b4bfe5c583889ed3f3a4867d'
    result = dict(label=label, pose=pose['checkpoint'], pose_base=pose['base_reference'],
                  original=old['loader']['checkpoint'], joint=joint, seed=SEED)
    if label != 'joint26k':
        winner = load(OUT / 'winner.json')
        final = load(OUT / 'training' / label / 'final.json')
        if (final['parent_label'] != winner['label'] or final['parent_sha256'] != winner['sha256']
                or Path(final['parent_checkpoint']).resolve() != Path(winner['checkpoint']).resolve()):
            raise ValueError('Fine-tune parent disagrees with winner.json')
        result.update(winner=winner, final=final)
    return result


def archive_poses():
    with (POSE / 'poses/shard0.jsonl').open() as stream:
        records = [json.loads(line) for line in stream]
    poses = {record['tag']: record['poses'][POSE_NAME] for record in records}
    assert len(records) == len(poses) == 1857
    return poses


def environment():
    env = os.environ.copy()
    env.update(CONDA_PREFIX=str(Path(sys.executable).parent.parent), CUDA_HOME='/usr/local/cuda',
               ATTN_BACKEND='flash_attn', SPARSE_ATTN_BACKEND='flash_attn', LIDRA_SKIP_INIT='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    shared = REPO / 'outputs/hyperscene_bbox_remaining_20261114/shared_runtime'
    libs = [shared / part for part in ('native/usr/lib/x86_64-linux-gnu', 'viz/usr/lib/x86_64-linux-gnu', 'extra')]
    env['LD_LIBRARY_PATH'] = ':'.join(map(str, [*libs, '/usr/local/cuda/lib64', Path(env['CONDA_PREFIX']) / 'lib', env.get('LD_LIBRARY_PATH', '')]))
    return env


def run(label, shard, work):
    rows = rows_for(shard)
    work.mkdir(parents=True, exist_ok=True)
    with (work / 'worker.lock').open('a') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        spec = checkpoints(label)
        spec['tags'] = [r['tag'] for r in rows]
        if (work/'inputs.json').exists() and load(work/'inputs.json') != spec:
            raise ValueError('Work directory belongs to different weights or tags')
        dump(work/'inputs.json', spec)
        dump(work/'source.json', rows)
        if (work/'scores.json').exists():
            assert set(load(work/'scores.json')) == set(spec['tags'])
            return
        env = environment()
        # Physical GPU leases inherited from the coordinator must survive the phase subprocess.
        inherited = [int(p.name) for p in Path('/proc/self/fd').iterdir()
                     if p.name.isdigit() and int(p.name) > 2 and p.exists() and os.get_inheritable(int(p.name))]
        inherited.append(fd.fileno())
        canary = HERE/'verified'/f'baseline-{socket.gethostname()}.json'
        canary.parent.mkdir(exist_ok=True)
        with canary.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not canary.exists():
                subprocess.run([sys.executable, '-u', str(HERE/'baseline_canary.py'), str(canary)],
                               check=True, cwd=REPO, env=env, pass_fds=tuple(inherited))
        for phase in ('shape', 'native', 'decode', 'score'):
            if (work/(phase + '.complete.json')).exists():
                continue
            print(f'{label} {phase} {len(rows)} objects', flush=True)
            subprocess.run([sys.executable, '-u', str(HERE / 'phases.py'), phase, str(work)],
                           check=True, cwd=REPO, env=env, pass_fds=tuple(inherited))
            dump(work/(phase + '.complete.json'), dict(count=len(rows)))
        assert set(load(work/'scores.json')) == set(spec['tags'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', choices=('joint26k', 'n004000', 'n032000'))
    parser.add_argument('shard', type=Path)
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    run(args.label, args.shard.resolve(), args.work.resolve())
