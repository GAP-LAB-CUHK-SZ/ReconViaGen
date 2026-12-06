"""Fixed native training examples: real preprocessing, shape cache and pose loss.

All writes are confined to --out. CUDA memory is capped; no foreign jobs are
stopped. Native examples are selected by the previously frozen shape audit.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'notebook'), str(ROOT/'scripts/hypersim_so')]
os.environ.setdefault('LIDRA_SKIP_INIT', '1')
os.environ.setdefault('CONDA_PREFIX', '/root/miniconda3/envs/sam3d-objects')
from scripts.hyperscene.scale_gradient_attribution import loss_pieces, measure_scale
from pose_task_loss import PoseTaskConfig, combine_pose_task_loss, decode_pose

PARENT = ROOT/'checkpoints/pose_lr4_hyperscene5_frombase_bs8_accum3_4gpu_20261018'
QUALITY = ROOT/'outputs/scale_target_validation_20261021/results.json'


def write(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_device(x, device):
    if torch.is_tensor(x): return x.detach().to(device)
    if isinstance(x, dict): return {k:to_device(v,device) for k,v in x.items()}
    if isinstance(x, list): return [to_device(v,device) for v in x]
    if isinstance(x, tuple): return tuple(to_device(v,device) for v in x)
    return x


def reliable(row):
    fits = row['fits']
    return min(x['fscore'] for x in fits) >= .8 and max(x['scale'] for x in fits)/min(x['scale'] for x in fits) <= 1.05


def model_setup():
    from eval_external_val_loss import build_pipeline
    from pose_regression import find_core_generator, freeze_shape_for_pose, head_train_modalities, POSE_MODALITIES
    settings = SimpleNamespace(config=str(ROOT/'checkpoints/hf-download/checkpoints/pipeline.yaml'),
        checkpoint='', mv_fuse='avg', view_emb='per_view', pose_convention='official',
        translation_norm='object', scale_norm='scene', full_finetune=False, lora_r=128,
        view_weight_0=0., pose_regression=True, pose_regression_objective='mean_noise',
        pose_regression_read='final_pass', pose_regression_min_t=.3,
        pose_regression_terminal_prob=1., pose_regression_conditional_only=True,
        pose_regression_include_pose_d=True)
    pipeline = build_pipeline(settings, torch.device('cuda'))
    core = find_core_generator(pipeline.models['ss_generator'])
    core.pose_loss_modalities = POSE_MODALITIES
    core.no_shortcut = True
    core.reverse_fn.strength = pipeline.ss_cfg_strength
    core.reverse_fn.strength_pm = pipeline.ss_cfg_strength_pm
    for name in head_train_modalities(POSE_MODALITIES):
        head = core.reverse_fn.backbone.latent_mapping[name]
        head.input_layer.bias.requires_grad_(True)
        if isinstance(head.pos_emb, torch.nn.Parameter): head.pos_emb.requires_grad_(True)
        for p in head.out_layer.parameters(): p.requires_grad_(True)
    # Match the parent trainer, including pose LayerNorm/RMSNorm affine terms.
    for name,p in pipeline.models['ss_generator'].named_parameters():
        if '.norm' in name or 'gamma' in name:
            p.requires_grad_(True)
    audit=freeze_shape_for_pose(pipeline)
    if audit['pose_trainable'] != 72468492:
        raise ValueError(f'Parent trainable parameter count differs: {audit}')
    print('FREEZE', audit, flush=True)
    return pipeline, core


def load_checkpoint(pipeline, core, step):
    path = next(PARENT.glob(f'epoch=*-step={step}.ckpt'))
    ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    missing, unexpected = pipeline.load_state_dict(ck['state_dict'], strict=False)
    if missing or unexpected: raise ValueError((missing, unexpected))
    # Weights-only ModelCheckpoint files omit callback metadata. The pinned
    # 17k full-state receipt belongs to this same unmodified parent run.
    saved_config = ck.get('pose_task_training')
    if saved_config is None:
        saved_config = json.loads((ROOT/'outputs/hyperscene_center_stop_scale_20261019/branch_input_metadata.json').read_text())['pose_task_training']
    config = PoseTaskConfig(**saved_config)
    if config.geometry_center_stop_scale: raise ValueError('Expected unmodified parent')
    pipeline._pose_task_config = core.pose_task_config = config
    pipeline.eval()
    metadata = dict(step=ck['global_step'], path=str(path), bytes=path.stat().st_size,
        config_origin='checkpoint' if 'pose_task_training' in ck else 'same-parent pinned 17k full-state receipt',
        pose_config=asdict(config), loss_weights=core.loss_weights,
        trainable_numel=sum(p.numel() for p in pipeline.parameters() if p.requires_grad))
    del ck; gc.collect()
    return metadata


def native_cache(pipeline, core, out):
    from train_mv_sam3d_ss_lora import _build_exact_hypersim_dataset, _apply_two_frame_pair, mv_custom_collate, apply_frame_allowlist
    selected = [r for r in json.loads(QUALITY.read_text()) if r['kind']=='train' and reliable(r)]
    command = json.loads((PARENT/'run_config.json').read_text())['command']
    def arg(name, default=None):
        flag='--'+name
        return command[command.index(flag)+1] if flag in command else default
    raw_points = torch.load(arg('pose-generated-points'), map_location='cpu', mmap=True, weights_only=False)
    raw_latents = torch.load(arg('pose-generated-latent'), map_location='cpu', mmap=True, weights_only=False)
    keys = [str(Path(r['metadata']).parent) for r in selected]
    pipeline._pose_generated_points = dict(index={k:i for i,k in enumerate(keys)},
        points=torch.stack([raw_points[k] for k in keys]))
    pipeline._pose_generated_latent = dict(index={k:i for i,k in enumerate(keys)},
        latents=torch.stack([raw_latents[k] for k in keys]))
    del raw_points, raw_latents; gc.collect()
    groups=defaultdict(list)
    for r in selected: groups[r['source']].append(r)
    manifest=[]
    for source, rows in groups.items():
        list_path = out/f'{source}_selected.txt'
        list_path.write_text(''.join('/'.join(r['tag'].split('/')[1:])+'\n' for r in rows))
        ds = _build_exact_hypersim_dataset(arg(source+'-data-root'), arg(source+'-voxel-source'),
            str(list_path), source+' gradient diagnostic', num_views=2, view_sampling='spread',
            rand_mask=False, rand_crop=True, rand_crop_box_factor=1.)
        allow=arg(source+'-frame-allowlist')
        if allow: apply_frame_allowlist(ds, allow, label=source, strict=True)
        ds._strict_data_errors=True
        _apply_two_frame_pair(ds, False, 15)
        by_pair={tuple(r['tag'].split('/')[1:]): r for r in rows}
        for i in range(len(ds)):
            row=by_pair[tuple(ds.data[i])]
            seed=int.from_bytes(hashlib.sha256(row['tag'].encode()).digest()[:4], 'little')
            cache=out/'cache'/f'{source}_{i:03d}.pt'
            if not cache.exists():
                seed_all(seed)
                batch=to_device(mv_custom_collate([ds[i]]), 'cuda')
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    cond,kw,gt,ctx=pipeline.get_input(batch, return_pose_context=True)
                key=batch['pose_object_key'][0]
                if key != str(Path(row['metadata']).parent): raise ValueError((key,row['tag']))
                torch.save(to_device(dict(cond=cond, kw=kw, target=gt, context=ctx), 'cpu'),cache)
                del batch,cond,kw,gt,ctx
            meta=json.loads(Path(row['metadata']).read_text())['world_bbox_meters']
            size = meta.get('max_extent')
            if size is None: size=float(np.max(np.array(meta['hi'])-np.array(meta['lo'])))
            manifest.append(dict(tag=row['tag'], source=source, cache=str(cache), seed=seed,
                native_extent_m=size, cohort='native', reliability={
                'min_fscore':min(z['fscore'] for z in row['fits']),
                'scale_spread':max(z['scale'] for z in row['fits'])/min(z['scale'] for z in row['fits'])}))
            write(out/'native_manifest.json',manifest)
            print('CACHED',len(manifest),row['tag'],flush=True)
    return manifest


def predict(core, data):
    query={k:torch.zeros_like(v) if k in core.regression_modalities else v
           for k,v in data['target'].items()}
    query['shape']=data['context']['generated_shape']
    return core._regression_final_prediction(query, 1., *data['cond'], **data['kw'])


def check_accounting(core, pred, data, pieces):
    weights=core._regression_loss_weights(data['target'], core._active_regression(data['target']))
    details={k:weights[k]*(pred[k].float()-v.float()).square().mean() for k,v in data['target'].items()}
    actual,_=combine_pose_task_loss(core,sum(details.values()),details,pred,data['target'],data['context'])
    torch.testing.assert_close(actual, sum(pieces.values()), rtol=2e-5, atol=3e-6)
    return abs((actual-sum(pieces.values())).detach().item())


def native_measure(pipeline, core, manifest, out, steps):
    records=[]
    metadata=[]
    for step in steps:
        metadata.append(load_checkpoint(pipeline,core,step))
        for row in manifest:
            data=to_device(torch.load(row['cache'], map_location='cpu', weights_only=False), 'cuda')
            seed_all(row['seed'])
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): pred=predict(core,data)
            pred={k:v.float() for k,v in pred.items()}
            weights=core._regression_loss_weights(data['target'], core._active_regression(data['target']))
            result=measure_scale(pred,data['target'],data['context'],core.pose_task_config,weights)
            pieces=loss_pieces(pred,data['target'],data['context'],core.pose_task_config,weights)
            result['reconstruction_error']=check_accounting(core,pred,data,pieces)
            r,s,t,_=decode_pose(pred,core.pose_task_config,None)
            result['prediction']={k:v.detach().cpu().tolist() for k,v in pred.items() if k!='shape'}
            records.append(dict(tag=row['tag'], source=row['source'], step=step,
                extent_m=row['native_extent_m'], scale_geomean=s.log().mean().exp().item(), **result))
            write(out/'native_results.json',records)
            print('MEASURED',step,row['tag'],'dL/du',result['full']['total']['isotropic'],flush=True)
            del data,pred,pieces; torch.cuda.empty_cache()
    write(out/'checkpoint_metadata.json',metadata)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--memory-fraction',type=float,default=.38)
    ap.add_argument('--steps',type=int,nargs='+',default=[6000,16000])
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True); (args.out/'cache').mkdir(exist_ok=True)
    import fcntl
    lock=(args.out/'gpu_probe.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    write(args.out/'status.json',dict(state='loading',pid=os.getpid(),started_unix=time.time()))
    try:
        pipeline,core=model_setup()
        load_checkpoint(pipeline,core,args.steps[0])
        manifest=native_cache(pipeline,core,args.out)
        native_measure(pipeline,core,manifest,args.out,args.steps)
        write(args.out/'status.json',dict(state='native_complete',n=len(manifest),updated_unix=time.time()))
    except Exception as exc:
        write(args.out/'status.json',dict(state='failed',error=repr(exc),updated_unix=time.time()))
        raise


if __name__=='__main__': main()
