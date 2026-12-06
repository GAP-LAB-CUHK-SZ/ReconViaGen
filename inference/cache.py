"""Frozen base shape + conditioning cache per ScanNet++ case (same recipe as genux_eval_20261025/cache_worker.py).

Usage: cache_worker.py SHARD NSHARDS. Before caching, reproduces a pinned Muka latent bit-for-bit, with and without the
merged-LoRA + unconditional-attention acceleration, so every case uses the exact frozen shape of the other benchmarks.
"""
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BENCH = Path(os.environ.get('SNPP_BENCH', HERE))  # alternative pair sets share store/ and gt_points/
ROOT = Path(os.environ.get('RECONVIAGEN_REPO', HERE.parent)).resolve()
os.environ.setdefault('LIDRA_SKIP_INIT', '1')
os.environ['ATTN_BACKEND'] = os.environ['SPARSE_ATTN_BACKEND'] = 'flash_attn'
os.environ.setdefault('CONDA_PREFIX', str(Path(sys.executable).resolve().parents[1]))
sys.path[:0] = [str(ROOT), str(ROOT / 'inference'), str(ROOT / 'notebook'), str(ROOT / 'scripts/hypersim_so')]


def io_module():
    handoff = Path(os.environ.get('CB3_IO_DIR', ROOT / 'inference'))
    for name in ['legacy_crop', 'cb3_io']:
        spec = importlib.util.spec_from_file_location(name, handoff / f'{name}.py')
        module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def main():
    shard, nshards = int(sys.argv[1]), int(sys.argv[2])
    import numpy as np
    import torch
    from skimage.measure import marching_cubes
    from scripts.hyperscene.lr4_cache_runtime import load_pipeline
    from scripts.hyperscene.accelerate_lr4_cache import unconditional_attention_cache
    from scripts.hyperscene.run_scale_gradient_probe import seed_all, to_device
    from pose_regression import find_core_generator
    from pointmap_normalization import compute_norm_T_from_pointmap
    torch.set_num_threads(3); torch.cuda.set_per_process_memory_fraction(float(os.environ.get('EVAL_CUDA_FRACTION', '.30')))
    io = io_module()
    rows = json.loads((BENCH / 'manifest.json').read_text())
    (BENCH / 'cache').mkdir(exist_ok=True)
    pipe, audit = load_pipeline(); core = find_core_generator(pipe.models['ss_generator'])
    old = json.loads((ROOT / 'outputs/muka_abc_eval_20261022/muka_manifest.json').read_text())[0]
    ref = torch.load(old['cache'], map_location='cpu', mmap=True, weights_only=False)
    case = io.load_case(Path(old['case'])); batch = to_device(io.build_batch(case), 'cuda'); seed_all(42)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        cond, kw, target = pipe.get_input(batch)
        before = pipe.models['ss_generator']({k: tuple(v.shape) for k, v in target.items()}, torch.device('cuda'), *cond, **kw)['shape'].cpu()
    if not torch.equal(before, ref['context']['generated_shape']):
        raise ValueError('Pinned Muka complete latent reproduction failed')
    pipe.models['ss_generator'] = pipe.models['ss_generator'].merge_and_unload()
    core = find_core_generator(pipe.models['ss_generator']); seed_all(42)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        with unconditional_attention_cache(core, verify=True):
            after = pipe.models['ss_generator']({k: tuple(v.shape) for k, v in target.items()}, torch.device('cuda'), *cond, **kw)['shape'].cpu()
    if not torch.equal(before, after):
        raise ValueError('Accelerated complete latent differs')
    (BENCH / f'cache_preflight_{shard}.json').write_text(json.dumps(dict(reference=old['tag'], full_latent_bitwise_equal=True,
                                                                         acceleration_equal=True, loader=audit), indent=1, default=str))
    del ref, case, batch, cond, kw, target, before, after; gc.collect(); torch.cuda.empty_cache()

    from queue_support import OUT,dump,status,pending,release,all_done
    import traceback
    done=failed=0
    while True:
        progress=False
        for row,lock in pending('cache',rows):
            progress=True;start=time.time();path=Path(row['cache']);path.parent.mkdir(parents=True,exist_ok=True)
            status('cache',shard,'inferring',tag=row['tag'],done=done,failed=failed,total=len(rows))
            try:
                case=io.load_case(Path(row['case']));batch=to_device(io.build_batch(case),'cuda');seed_all(17)
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    cond,kw,target=pipe.get_input(batch)
                    with unconditional_attention_cache(core,verify=False):
                        generated=pipe.models['ss_generator']({k:tuple(v.shape) for k,v in target.items()},torch.device('cuda'),*cond,**kw)
                    logits=pipe.models['ss_decoder'](generated['shape'].float().permute(0,2,1).contiguous().view(1,8,16,16,16))
                occ=(logits[0,0]>0).cpu().numpy()
                if not occ.any() or occ.all():raise ValueError('Degenerate frozen occupancy')
                vertices,faces,_,_=marching_cubes(occ.astype(float),.5);vertices=vertices.astype(float)/64-.5
                norm=compute_norm_T_from_pointmap(batch['point_map'],batch['mask'],rgb_pointmaps=batch['rgb_pointmap'],rgb_masks=batch['rgb_image_mask'],recipe='ssi_shared')[0]
                world=np.asarray(case['frames'][0]['c2w'])@np.diag([-1.,-1.,1.,1.])@np.linalg.inv(norm)
                data=to_device(dict(cond=cond,kw=kw,target=target,context={'generated_shape':generated['shape']},vertices=vertices,faces=faces,world=world,gt_bounds=np.asarray(row['gt_bounds'])),'cpu')
                tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)
                dump(path.with_suffix('.json'),dict(tag=row['tag'],seconds=round(time.time()-start,3),n_vertices=len(vertices),n_faces=len(faces),normalization=np.asarray(norm).tolist(),world=world.tolist(),seed=17,frozen_base_shape=True))
                done+=1
                del case,batch,cond,kw,target,generated,logits,data
            except Exception as exc:
                dump(OUT/'cache_failures'/(row['tag']+'.json'),dict(tag=row['tag'],error=repr(exc),traceback=traceback.format_exc()));failed+=1
                torch.cuda.empty_cache()
            release(lock);gc.collect()
            print('CACHE',shard,row['tag'],'done',done,'failed',failed,round(time.time()-start,2),flush=True)
        if all_done('cache',rows):break
        if not progress:time.sleep(3)
    status('cache',shard,'complete',done=done,failed=failed,total=len(rows))

if __name__=='__main__':main()
