"""Larger inference batches over the unchanged, resumable eight-object cache units."""
import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import weakref

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));os.environ.setdefault('LIDRA_SKIP_INIT','1')
import torch
from scripts.hyperscene import build_lr4_cache as base
from scripts.hyperscene.cache_queue import claim_units,release_units


@contextmanager
def unconditional_attention_cache(core, verify=False):
    """Reuse exact zero-context cross-attention outputs within one ODE sample.

    CFG's zero context gives identical K/V at every token, so its attention
    result is independent of the query. Cache the original kernel's full output
    (including projection and rounding); keep conditional attention unchanged.
    Verification executes every original call and fails on any bit difference.
    All outputs, hooks and overrides are scoped to this one batch.
    """
    from sam3d_objects.model.backbone.tdfy_dit.modules.attention.modules import MultiHeadAttention
    backbone = core.reverse_fn.backbone
    if (not getattr(backbone, "force_zeros_cond", False) or
            core.reverse_fn.unconditional_handling != "add_flag"):
        raise ValueError("Attention reuse requires explicit zero-context CFG")
    if backbone.training or torch.is_grad_enabled() or any(p.requires_grad for p in backbone.parameters()):
        raise ValueError("Attention reuse requires frozen inference")
    state = {"unconditional": False}
    audit = dict(hits=0, verified_hits=0, entries=0, contexts_checked=0)
    memo, originals, checked_contexts = {}, [], {}
    absent = object()

    def begin(_module, _args, kwargs):
        state["unconditional"] = bool(kwargs.get("cfg", False))

    hook = backbone.register_forward_pre_hook(begin, with_kwargs=True)
    try:
        for name, module in backbone.named_modules():
            if ".cross_attn." not in name or getattr(module, "_type", None) != "cross":
                continue
            if type(module) is not MultiHeadAttention or "forward" in module.__dict__:
                raise ValueError(f"{name}: unsupported cross-attention implementation")
            original = module.forward
            originals.append((module, module.__dict__.get("forward", absent)))

            def forward(x, context=None, indices=None, _name=name, _original=original):
                if not state["unconditional"]:
                    return _original(x, context, indices)
                # Every new context is checked, including on output-cache hits:
                # cond * 0 preserves NaNs. Weak references prevent retaining the
                # large per-step conditioning tensors or confusing recycled ids.
                version = None if context.is_inference() else context._version
                checked = checked_contexts.get(id(context))
                if checked is None or checked[0]() is not context or checked[1] != version:
                    if torch.count_nonzero(context).item() != 0:
                        raise ValueError("Unconditional attention context is not zero")
                    checked_contexts[id(context)] = (weakref.ref(context), version)
                    audit["contexts_checked"] += 1
                key = (_name, tuple(x.shape), tuple(context.shape), x.dtype, context.dtype, x.device)
                if key not in memo:
                    memo[key] = _original(x, context, indices)
                    audit["entries"] = len(memo)
                    return memo[key]
                audit["hits"] += 1
                if verify:
                    actual = _original(x, context, indices)
                    if not torch.equal(actual, memo[key]):
                        raise ValueError(f"{_name}: zero-context attention reuse changed output")
                    audit["verified_hits"] += 1
                    return actual
                return memo[key]

            module.forward = forward
        if not originals:
            raise ValueError("No cross-attention modules found for verified reuse")
        yield audit
    finally:
        hook.remove()
        for module, original in originals:
            if original is absent:
                del module.forward
            else:
                module.forward = original
        memo.clear()
        checked_contexts.clear()


def make_batch(ds,relkeys,device):
    from dataset import mv_custom_collate
    ds.data=[tuple(k.split('/')) for k in relkeys]
    batch=mv_custom_collate([ds[i] for i in range(len(ds))])
    expected=[str((base.PREP/'objects'/k).absolute()) for k in relkeys]
    assert batch['pose_object_key']==expected
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}


def encode(pipe,batch,device):
    cond,kw,gt=pipe.get_input(batch)
    shapes={k:tuple(v.shape) for k,v in gt.items()}
    rows=[]
    for key in batch['pose_object_key']:
        seed=(42+int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'little'))%(2**63)
        rng=torch.Generator(device=device).manual_seed(seed)
        rows.append({k:torch.randn((1,)+s[1:],device=device,generator=rng) for k,s in shapes.items()})
    fixed={k:torch.cat([r[k] for r in rows]) for k in shapes}
    return cond,kw,shapes,fixed


def sample(pipe,encoded,device):
    from pose_regression import find_core_generator
    cond,kw,shapes,fixed=encoded
    gen=pipe.models['ss_generator'];core=find_core_generator(gen);calls=[0]
    def noise(shape,dev):
        assert shape==shapes;calls[0]+=1
        return {k:v.clone() for k,v in fixed.items()}
    core._generate_noise=noise
    try:latent=gen(shapes,device,*cond,**kw)['shape'].half().cpu()
    finally:del core._generate_noise
    assert calls[0]==1
    return latent


def decode(pipe,latent,keys):
    latents,points={},{}
    # Fixed decoder microbatch matches the original cache recipe and limits FP32 peak memory.
    for start in range(0,len(keys),8):
        l=latent[start:start+8]
        with torch.inference_mode():
            z=l.float().cuda().permute(0,2,1).contiguous().view(len(l),8,16,16,16)
            logits=pipe.models['ss_decoder'](z);assert torch.isfinite(logits).all()
            occ=(logits[:,0]>0).cpu()
        for j,key in enumerate(keys[start:start+8]):
            idx=torch.nonzero(occ[j]);assert 0<len(idx)<64**3,(key,'empty/full occupancy')
            selected=torch.linspace(0,len(idx)-1,512).long()
            latents[key]=l[j].clone();points[key]=(idx[selected].float()+.5)/64-.5
    base.validate_rows(latents,points,keys)
    return latents,points


def check_consumer(out,worker,batch,latents,points):
    from pose_task_loss import load_generated_points,configure_pose_generated_latent,build_pose_context,PoseTaskConfig
    lp=out/f'smoke_latent_{worker}.pt';pp=out/f'smoke_points_{worker}.pt'
    base.torch_save(lp,latents);base.torch_save(pp,points)
    holder=SimpleNamespace()
    configure_pose_generated_latent(holder,SimpleNamespace(pose_shape_condition='generated',pose_generated_latent=str(lp)))
    ctx=build_pose_context(batch['global_ss'],PoseTaskConfig(geometry_source='generated',points=512),
        batch['pose_object_key'],generated=load_generated_points(pp,512),generated_latent=holder._pose_generated_latent)
    assert ctx['generated_shape'].shape==(len(latents),4096,8)
    assert ctx['generated_points'].shape==(len(latents),512,3)
    base.json_save(out/f'consumer_check_{worker}.json',dict(status='passed',objects=len(latents),accelerated=True))


def main(a):
    from dataset import HypersimMVSingleObjectDataset,_select_view_pair
    from scripts.hyperscene.lr4_cache_runtime import load_pipeline
    from pose_regression import find_core_generator
    torch.set_num_threads(4)
    free,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(.92,(free-10*1024**3)/total))
    meta=base.manifest(a.out,8)
    ds=HypersimMVSingleObjectDataset(str(base.PREP/'objects'),num_views=2,voxel_source='legacy',
        pointmap_source='gt',provide_full=True,skip_index_scan=True,rand_crop=False,view_sampling='consecutive')
    ds._strict_data_errors=True;ds._view_pair_mode=True;ds._pair_random=False;ds._pair_min_deg=15.
    pipe,audit=load_pipeline();device=torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    # Real forward equivalence gate for deleting the zero adapters.
    batch=make_batch(ds,meta['keys'][:1],device)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        encoded=encode(pipe,batch,device);cond,kw,shapes,fixed=encoded
        core=find_core_generator(pipe.models['ss_generator'])
        before=core._generate_dynamics(fixed,.5,0.,*cond,**kw)['shape']
        pipe.models['ss_generator']=pipe.models['ss_generator'].merge_and_unload()
        core=find_core_generator(pipe.models['ss_generator'])
        after=core._generate_dynamics(fixed,.5,0.,*cond,**kw)['shape']
        assert torch.equal(before,after),'Zero-LoRA removal changed the shape forward'
    audit.update(zero_lora_forward_equal=True,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 memory_budget_gb=min(.92*total,free-10*1024**3)/1024**3,max_inference_batch=a.max_batch)
    base.json_save(a.out/f'accelerated_load_{a.worker}.json',audit)
    del batch,encoded,before,after,cond,kw,shapes,fixed
    gc.collect();torch.cuda.empty_cache()
    if a.benchmark:
        reports=[]
        for n in (8,16):
            if n>a.max_batch:continue
            start=time.time();torch.cuda.reset_peak_memory_stats()
            try:
                batch=make_batch(ds,meta['keys'][:n],device)
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    encoded=encode(pipe,batch,device);latent=sample(pipe,encoded,device)
                latents,points=decode(pipe,latent,batch['pose_object_key'])
                row=dict(batch=n,seconds=time.time()-start,objects_per_s=n/(time.time()-start),
                         peak_gb=torch.cuda.max_memory_allocated()/1024**3,status='ok')
                references=[torch.load(a.out/'batches'/f'{i:06d}.pt',map_location='cpu',weights_only=False)
                            for i in range(n//8)]
                reference={k:v for ref in references for k,v in ref['latents'].items()}
                reference_points={k:v for ref in references for k,v in ref['points'].items()}
                assert set(reference)==set(latents)==set(reference_points)==set(points)
                diffs=[(latents[k].float()-reference[k].float()).abs() for k in reference]
                row.update(reference_max_abs=max(float(d.max()) for d in diffs),
                           reference_mean_abs=sum(float(d.mean()) for d in diffs)/len(diffs),
                           points_equal=all(torch.equal(points[k],reference_points[k]) for k in points),
                           driver_sha256=audit['driver_sha256'],fingerprint=meta['fingerprint'])
                assert row['reference_max_abs']==0 and row['points_equal'],row
                del batch,encoded,latent,latents,points
            except torch.cuda.OutOfMemoryError:
                row=dict(batch=n,status='oom')
            reports.append(row);base.json_save(a.out/f'benchmark_{a.worker}.json',reports);print(json.dumps(row),flush=True)
            gc.collect();torch.cuda.empty_cache()
            if row['status']=='oom':break
        return
    verified=json.loads((a.out/'benchmark_9.json').read_text())
    for size in (8,a.max_batch):
        assert any(row['batch']==size and row['status']=='ok' and row['reference_max_abs']==0
                   and row.get('points_equal') and row.get('driver_sha256')==audit['driver_sha256']
                   and row.get('fingerprint')==meta['fingerprint'] for row in verified),'Unverified inference batch'
    units=list(range(len(meta['keys'])//8))
    tail=len(units) if len(meta['keys'])%8 else None
    # Offset avoids making all workers inspect the same completed prefix each time.
    offset=(a.worker*len(units))//a.workers;order=units[offset:]+units[:offset]
    group=max(1,a.max_batch//8);done=0;start=time.time();consumer_done=False
    while True:
        claims=claim_units(a.out,order,group)
        # The last partial unit must keep its original decoder and inference batch boundary.
        if not claims and tail is not None:claims=claim_units(a.out,[tail],1)
        if not claims:break
        ids=[i for i,_ in claims]
        relkeys=[k for i in ids for k in meta['keys'][i*8:i*8+8]]
        tick=time.time()
        try:
            batch=make_batch(ds,relkeys,device)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                encoded=encode(pipe,batch,device);latent=sample(pipe,encoded,device)
            latents,points=decode(pipe,latent,batch['pose_object_key'])
            if not consumer_done:
                check_consumer(a.out,a.worker,batch,latents,points);consumer_done=True
            for unit in ids:
                keys=[str((base.PREP/'objects'/k).absolute()) for k in meta['keys'][unit*8:unit*8+8]]
                info={}
                for k in keys:
                    m=json.loads((Path(k)/'object_meta.json').read_text())
                    pair=_select_view_pair(m['frame_apparent_size'],m['frame_view_dir'],m['num_views'],15.,False)
                    info[k]=dict(pair=list(map(int,pair)))
                base.torch_save(a.out/'batches'/f'{unit:06d}.pt',dict(fingerprint=meta['fingerprint'],
                    latents={k:latents[k] for k in keys},points={k:points[k] for k in keys},objects=info,
                    execution=dict(driver_sha256=audit['driver_sha256'],inference_batch=len(relkeys),decoder_batch=8)))
            done+=len(relkeys)
            del batch,encoded,latent,latents,points
            status=dict(status='running',worker=a.worker,objects_new=done,elapsed_s=time.time()-start,
                        objects_per_s=done/(time.time()-start),inference_batch=group*8,
                        last_units=ids,last_batch_s=time.time()-tick,peak_gb=torch.cuda.max_memory_allocated()/1024**3)
            base.json_save(a.out/f'fast_status_{a.worker}.json',status);print(json.dumps(status),flush=True)
        except torch.cuda.OutOfMemoryError:
            if group==1:raise
            group-=1
            batch=encoded=latent=latents=points=None
            gc.collect();torch.cuda.empty_cache()
            print(f'OOM: retry units {ids} at batch {group*8}',flush=True)
        finally:release_units(claims)
    base.json_save(a.out/f'fast_finished_{a.worker}.json',dict(status='complete',objects_new=done,elapsed_s=time.time()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=base.DEFAULT_OUT)
    p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--max-batch',type=int,choices=[8,16],default=16);p.add_argument('--benchmark',action='store_true')
    main(p.parse_args())
