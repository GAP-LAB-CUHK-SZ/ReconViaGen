"""Our Stage-2 on ScanNet++: SLAT decoding of each frozen Stage-1 cache, then placement by a checkpoint's native pose.

decode SHARD NSHARDS [STRIDE] : same recipe as genux_eval_stage2_20261025/decode_stage2.py (= scripts/muka/muka_cb3_stage2.py):
    occupancy re-decoded from the cached generated_shape (bf16 autocast) and checked against the cached Stage-1 vertices,
    MV-SAM3D two-view multidiffusion SLAT, 25 steps, seed 42 (single view duplicated), mesh decode, no postprocess.
    -> stage2_ours/<tag>/{canonical_stage2.glb, done.json(factor)}
place LABEL [STRIDE]          : world = world_vertices(glb @ (INV_DISPLAY * factor).T, W, pose) with the poses in
    evaluation/<LABEL>_per_case.json; scored like evaluate.py -> evaluation/<LABEL>_stage2_per_case.json,
    world meshes stage2_ours/<LABEL>/<tag>.npz (for shape_aligned.py, method ours2:<LABEL>)
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('RECONVIAGEN_REPO', HERE)).resolve()
CFG = Path(os.environ.get('MV_SAM3D_CFG', ROOT / 'third_party/mv_sam3d/checkpoints/pipeline.yaml'))
INV_DISPLAY = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def decode(shard, nshards, stride):
    sys.path[:0] = [str(ROOT / 'scripts/hypersim_so')]
    os.environ.setdefault('LIDRA_SKIP_INIT', '1')
    os.environ.setdefault('CONDA_PREFIX',str(Path(sys.executable).parent.parent))
    from types import SimpleNamespace
    import torch, trimesh
    from PIL import Image
    from skimage.measure import marching_cubes
    from infer_adt146_sam3d_baselines_bulk_20260817 import load_inference
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('EVAL_CUDA_FRACTION', '.30')))
    rows = json.loads(Path(os.environ.get('SNPP_STAGE2_MANIFEST',HERE/'manifest.json')).read_text())
    pipe = load_inference('mvsam3d', SimpleNamespace(mvsam3d_config=CFG))._pipeline
    import sam3d_objects
    from sam3d_objects.pipeline.inference_utils import prune_sparse_structure, downsample_sparse_structure
    assert hasattr(pipe, 'sample_slat_multi_view'), sam3d_objects.__file__
    decoder = pipe.models['ss_decoder']
    for k in ['ss_generator', 'slat_decoder_gs_4']:
        if k in pipe.models:
            del pipe.models[k]
    torch.cuda.empty_cache()
    from queue_support import status,pending,release,all_done
    done=failed=0
    while True:
      progress=False
      for row,lock in pending('decode',rows):
        i=done+failed+1;progress=True
        d = HERE / 'stage2_ours' / row['tag']; d.mkdir(parents=True, exist_ok=True)
        if (d / 'done.json').exists() and not json.loads((d / 'done.json').read_text()).get('error'):
            continue
        if (HERE/'cache_failures'/(row['tag']+'.json')).exists():
            (d/'done.json').write_text(json.dumps(dict(tag=row['tag'],error='Frozen cache failed')));release(lock);failed+=1;continue
        status('decode',shard,'decoding',tag=row['tag'],done=done,failed=failed,total=len(rows))
        t0 = time.time()
        try:
            data = torch.load(row['cache'], map_location='cpu', weights_only=False)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                gen = data['context']['generated_shape'].to('cuda', torch.float32)
                logits = decoder(gen.permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16))
            occ = (logits[0, 0] > 0).cpu().numpy()
            v, f, _, _ = marching_cubes(occ.astype(float), .5); v = v.astype(float) / 64 - .5
            if v.shape != np.asarray(data['vertices']).shape or not np.allclose(v, data['vertices'], atol=1e-6):
                raise ValueError('Stage-1 occupancy does not reproduce the cached vertices')
            case_path = Path(row['case']); case = json.loads(case_path.read_text()); views = []
            for fr in case['frames']:
                im = np.asarray(Image.open(case_path.parent / fr['rgb']).convert('RGB'))
                mk = np.asarray(Image.open(case_path.parent / fr['mask'])) == fr['mask_id']
                views.append(pipe.preprocess_image(Image.fromarray(np.concatenate([im, (mk.astype(np.uint8) * 255)[..., None]], -1)), pipe.slat_preprocessor))
            if len(views) == 1:
                views = views * 2
            random.seed(17); np.random.seed(17); torch.manual_seed(17); torch.cuda.manual_seed_all(17)
            xyz = torch.from_numpy(np.argwhere(occ)).to('cuda', dtype=torch.int32)
            coords = torch.cat([torch.zeros((len(xyz), 1), device='cuda', dtype=torch.int32), xyz], 1)
            if pipe.downsample_ss_dist > 0:
                coords = prune_sparse_structure(coords, max_neighbor_axes_dist=pipe.downsample_ss_dist)
            coords, factor = downsample_sparse_structure(coords)
            with torch.no_grad():
                slat = pipe.sample_slat_multi_view(views, coords, inference_steps=25, use_distillation=False, mode='multidiffusion')
                outs = pipe.postprocess_slat_output(pipe.decode_slat(slat, ['mesh']), False, False, True)
            can = outs['glb']
            if isinstance(can, trimesh.Scene):
                can = can.to_geometry()
            can.export(d / 'canonical_stage2.glb')
            rec = dict(tag=row['tag'], factor=float(factor), faces=len(can.faces), views=len(case['frames']), seconds=round(time.time() - t0, 1))
            print(f'[{shard}:{i}/{len(rows)}] {row["tag"]} {rec["seconds"]}s faces={rec["faces"]}', flush=True)
        except Exception as e:
            import traceback
            rec = dict(tag=row['tag'], error=repr(e), trace=traceback.format_exc()[-3000:]); print(f'[{shard}:{i}] {row["tag"]} FAIL {e!r}', flush=True)
        tmp=d/f'done.json.tmp-{os.getpid()}'
        tmp.write_text(json.dumps(rec,indent=1));tmp.replace(d/'done.json');torch.cuda.empty_cache();release(lock)
        if rec.get('error'):failed+=1
        else:done+=1

      if all_done('decode',rows):break
      if not progress:status('decode',shard,'waiting_cache',done=done,failed=failed,total=len(rows));time.sleep(3)
    status('decode',shard,'complete',done=done,failed=failed,total=len(rows))


def place(label, stride):
    import torch, trimesh
    sys.path[:0] = [str(HERE), str(ROOT / 'outputs/muka_abc_eval_20261022')]
    from run_recgen import score, failure
    from geometry_diagnostics import world_vertices
    poses = {r['tag']: r for r in json.loads((HERE / 'evaluation' / f'{label}_per_case.json').read_text())}
    rows = json.loads((HERE / 'manifest.json').read_text())[::stride]
    dest = HERE / 'stage2_ours' / label; dest.mkdir(parents=True, exist_ok=True)
    result_path=HERE/'evaluation'/f'{label}_stage2_per_case.json'
    cached={r['tag']:r for r in json.loads(result_path.read_text())} if result_path.exists() else {}
    pose_mtime=(HERE/'evaluation'/f'{label}_per_case.json').stat().st_mtime
    records = []
    for row in rows:
        t = row['tag']; done_path=HERE/'stage2_ours'/t/'done.json'
        if not done_path.exists() and os.environ.get('SNPP_STAGE2_READY_ONLY')=='1':
            continue
        done = json.loads(done_path.read_text())
        output=dest/f'{t}.npz'
        canonical=HERE/'stage2_ours'/t/'canonical_stage2.glb'
        prior=cached.get(t)
        if prior and prior.get('status')=='ok' and prior.get('pose')==poses[t]['pose'] and output.exists() and canonical.exists():
            if output.stat().st_mtime>=max(canonical.stat().st_mtime,done_path.stat().st_mtime,Path(row['cache']).stat().st_mtime,pose_mtime):
                records.append(prior);continue
        case = json.loads(Path(row['case']).read_text())
        base = dict(tag=t, scene=row['scene'], label=row['label'], tier=row['tier'], single_view=row['single_view'], pose=poses[t]['pose'])
        if done.get('error'):
            records.append(dict(base, **failure(done['error']))); continue
        data = torch.load(row['cache'], map_location='cpu', mmap=True, weights_only=False); W = np.asarray(data['world'])
        can = trimesh.load(HERE / 'stage2_ours' / t / 'canonical_stage2.glb', force='mesh', process=False)
        v2 = world_vertices(np.asarray(can.vertices) @ (INV_DISPLAY * done['factor']).T, W, poses[t]['pose']); f2 = np.asarray(can.faces)
        np.savez_compressed(dest / f'{t}.npz', vertices=v2.astype(np.float32), faces=f2.astype(np.int32))
        records.append(dict(base, **score(v2, f2, row, case)))
    tmp=result_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(records,indent=1));tmp.replace(result_path)
    ok = [r for r in records if r['status'] == 'ok']
    print(label, 'stage2 placed', len(records), 'failed', len(records) - len(ok),
          'F2 %.3f P2 %.3f R2 %.3f bbox %.3f' % tuple(np.mean([r[k] for r in records]) for k in ['f2', 'p2', 'r2', 'bbox_iou']))


if __name__ == '__main__':
    if sys.argv[1] == 'decode':
        decode(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    else:
        place(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
