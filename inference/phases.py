"""Isolate the Stage-1, native pose and MV-SAM3D Python module namespaces."""
import csv
import fcntl
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from worker import HERE, JOINT, OUT, POSE, REPO, SCALE, VAL, archive_poses, dump, load, sha

RUNTIME = Path(load(JOINT/'launch_plan.json')['runtime']).resolve()
HELPERS = REPO/'scripts/hypersim_so'
RAWTOOLS = OUT.parent/'val50_lasa1m_raw14k20k_20261123/tools'
GROUPS = JOINT/'runs/train/trainable_names.json'


def torch_data(path):
    import torch
    return torch.load(path, map_location='cpu', mmap=True, weights_only=False)


def verify(path, expected):
    path = Path(path).resolve()
    info = path.stat()
    identity = dict(path=str(path), size=info.st_size, mtime_ns=info.st_mtime_ns,
                    ctime_ns=info.st_ctime_ns, sha256=expected)
    receipt = HERE/'verified'/f'{expected}.json'
    receipt.parent.mkdir(exist_ok=True)
    with receipt.with_suffix('.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if not receipt.exists() or load(receipt) != identity:
            if sha(path) != expected:
                raise ValueError(f'Wrong checkpoint digest: {path}')
            dump(receipt, identity)
    return path


def cuda_init():
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('EVAL_CUDA_FRACTION', '.65')))


def runtime_setup():
    sys.path[:0] = [str(RUNTIME), str(RUNTIME/'notebook'), str(HELPERS), str(REPO), str(RAWTOOLS)]
    from sam3d_objects.model.backbone.tdfy_dit.modules.transformer import modulated
    import pose_regression
    import pose_task_loss
    from eval_external_val_loss import build_pipeline
    helper_spec = importlib.util.spec_from_file_location('val50_native_helper', REPO/'scripts/hyperscene/run_scale_gradient_probe.py')
    helper = importlib.util.module_from_spec(helper_spec)
    sys.modules[helper_spec.name] = helper
    helper_spec.loader.exec_module(helper)
    assert helper.ROOT == REPO
    sys.path[:0] = [str(RUNTIME), str(RUNTIME/'notebook')]
    assert Path(modulated.__file__).resolve() == (RUNTIME/'sam3d_objects/model/backbone/tdfy_dit/modules/transformer/modulated.py').resolve()
    return helper, build_pipeline, pose_regression, pose_task_loss


def candidate(spec):
    import torch
    helper, build, pose_regression, _ = runtime_setup()
    plan = load(JOINT/'launch_plan.json')
    helper.seed_all(42)
    if spec.get('winner', {}).get('label') == 'baseline':
        # Follow the exact Val50 joint ODE including its pose sampling configuration.
        # The archived training runtime has a scripts snapshot with no checkpoints directory.
        # Bind the live Val50 loader by filename, also used as the Hydra class target.
        name = 'scripts.hyperscene.lr4_cache_runtime'
        loader_spec = importlib.util.spec_from_file_location(name, REPO/'scripts/hyperscene/lr4_cache_runtime.py')
        loader = importlib.util.module_from_spec(loader_spec)
        sys.modules[name] = loader
        loader_spec.loader.exec_module(loader)
        import scripts.hyperscene
        setattr(scripts.hyperscene, 'lr4_cache_runtime', loader)
        load_pipeline = loader.load_pipeline
        verify(spec['original'], spec['winner']['sha256'])
        pipe, audit = load_pipeline()
        assert audit['checkpoint'] == spec['original']
    else:
        args = SimpleNamespace(config=str(REPO/'checkpoints/hf-download/checkpoints/pipeline.yaml'),
            checkpoint='', mv_fuse='avg', view_emb='per_view', pose_convention='official',
            translation_norm='object', scale_norm='scene', full_finetune=False, lora_r=128,
            view_weight_0=0., pose_regression=True, pose_regression_objective='mean_noise',
            pose_regression_read='final_pass', pose_regression_min_t=.3, pose_regression_terminal_prob=1.,
            pose_regression_conditional_only=True, pose_regression_include_pose_d=True)
        pipe = build(args, torch.device('cuda'))
        sys.path.insert(0,str(OUT.parent/'hyperscene_129294_soft_dice_8gpu_20261120/tools'))
        from official_audit import audit_official_weights
        from train_mv_sam3d_ss_lora import TrainableOnlyModelCheckpoint
        base = torch_data(verify(plan['base_checkpoint']['path'], plan['base_checkpoint']['sha256']))
        proof = audit_official_weights(pipe.state_dict(), base.get('state_dict', base))
        if proof != spec['joint']['official_base']:
            raise ValueError(f'Incomplete official initialisation: {proof}')
        del base
        ck = torch_data(verify(spec['joint']['checkpoint'], spec['joint']['sha256']))
        groups = load(GROUPS)
        names = set(groups['shape']) | set(groups['pose'])
        expected = names | {k for k in pipe.state_dict() if TrainableOnlyModelCheckpoint.EXTRA_KEEP.search(k)}
        assert ck['global_step'] == 26000 and ck['trainable_only'] and set(ck['state_dict']) == expected
        loaded = pipe.load_state_dict(ck['state_dict'], strict=False)
        assert not loaded.unexpected_keys
    if 'final' in spec:
        ck = torch_data(verify(spec['final']['checkpoint'], spec['final']['sha256']))
        names = set(load(GROUPS)['shape'])
        state = ck['state_dict']
        assert set(state) == names and ck['global_step'] == 5000
        assert not pipe.load_state_dict(state, strict=False).unexpected_keys
    core = pose_regression.find_core_generator(pipe.models['ss_generator'])
    core.inference_steps = 25
    core.no_shortcut = True
    core.reverse_fn.strength = pipe.ss_cfg_strength
    core.reverse_fn.strength_pm = pipe.ss_cfg_strength_pm
    pipe.eval()
    return pipe, core, helper


def generate(pipe, core, helper, data):
    import torch
    sizes = {k: tuple(v.shape) for k,v in data['target'].items()}
    cond = helper.to_device(data['cond'], 'cuda')
    kw = helper.to_device(data['kw'], 'cuda')
    helper.seed_all(42)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        latent = core(sizes, torch.device('cuda'), *cond, **kw)['shape']
        logits = pipe.models['ss_decoder'](latent.float().transpose(1,2).contiguous().reshape(1,8,16,16,16))
        assert torch.isfinite(logits).all()
        occupied = (logits[0,0] > 0).cpu().numpy()
    return latent.detach().contiguous().cpu(), occupied


def shape(work, rows, spec):
    import torch
    from skimage.measure import marching_cubes
    cuda_init()
    pipe, core, helper = candidate(spec)
    if spec['label'] == 'joint26k':
        ref = load(JOINT/'evaluation/default.json')[0]
        expected = load(JOINT/'evaluation/raw_026000/default'/f"{ref['tag']}.json")['occupied']
        _, occ = generate(pipe, core, helper, torch_data(ref['cache']))
        actual = int(occ.sum())
        if actual != expected:
            raise ValueError(f"Prior raw26k occupancy mismatch on {ref['tag']}: {actual} vs {expected}")
        dump(work/'joint_preflight.json', dict(tag=ref['tag'], expected=expected, occupied=actual))
    for row in rows:
        tag = row['tag']
        cache = work/'cache'/f'{tag}.pt'
        receipt = cache.with_suffix('.json')
        if receipt.exists() and cache.exists():
            continue
        latent, occ = generate(pipe, core, helper, torch_data(row['cache']))
        occupied = int(occ.sum())
        degenerate = occupied in (0, occ.size)
        vertices = None
        if not degenerate:
            v, *_ = marching_cubes(occ.astype(float), .5)
            vertices = v.astype(float)/64 - .5
        cache.parent.mkdir(exist_ok=True)
        stage = cache.with_suffix('.tmp')
        torch.save(dict(context=dict(generated_shape=latent), vertices=vertices), stage)
        stage.replace(cache)
        dump(receipt, dict(tag=tag, occupied=occupied, degenerate=degenerate, seed=42))
        print('shape', tag, occupied, flush=True)


def native(work, rows, spec):
    import numpy as np
    import torch
    cuda_init()
    helper, _, _, loss = runtime_setup()
    from config_compat import inference_config
    sys.path.insert(0, str(SCALE/'tools'))
    from check_delta import verify_raw_delta
    pipeline, core = helper.model_setup()
    plan = load(POSE/'plan.json')
    base = torch_data(verify(spec['pose_base']['path'], spec['pose_base']['sha256']))
    pipeline.load_state_dict(base['state_dict'], strict=True)
    names = {k for k,p in pipeline.named_parameters() if p.requires_grad}
    assert len(names) == 444
    ck = torch_data(verify(spec['pose']['path'], spec['pose']['sha256']))
    verify_raw_delta(spec['pose'], ck, base['state_dict'], names, spec['pose_base']['sha256'])
    assert not pipeline.load_state_dict({n: ck['state_dict'][n] for n in names}, strict=False).unexpected_keys
    del base, ck
    core.pose_task_config,_ = inference_config(loss.PoseTaskConfig, plan['current_pose_config'])
    pipeline.eval()
    archived = archive_poses()

    def predict(data):
        helper.seed_all(42)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            pred = helper.predict(core, data)
        return {k:v[0].float().cpu().numpy().tolist() for k,v in
                zip(('rotation','scale','translation'), loss.decode_pose(pred,core.pose_task_config,None)[:3])}

    for i,row in enumerate(rows):
        tag = row['tag']
        dest = work/'native'/f'{tag}.json'
        if i > 0 and dest.exists():
            continue
        source = torch_data(row['cache'])
        data = helper.to_device({k:source[k] for k in ('target','context','cond','kw')}, 'cuda')
        if i == 0:
            old = predict(data)
            diff = max(float(np.max(np.abs(np.subtract(old[k], archived[tag][k])))) for k in old)
            if diff > 2e-5:
                raise ValueError(f'13k native pose archive mismatch for {tag}: {diff}')
            dump(work/'pose_preflight.json', dict(tag=tag, max_abs_diff=diff))
        data['context']['generated_shape'] = torch_data(work/'cache'/f'{tag}.pt')['context']['generated_shape'].to('cuda')
        dump(dest, predict(data))
        print('native', tag, flush=True)


def decode(work, rows, spec):
    import importlib.util
    src = VAL/'tools/decode.py'
    protocol = load(VAL/'protocol.json')
    for name in ('decode.py','queue_support.py'):
        assert sha(VAL/'tools'/name) == protocol['worker_sources'][name]
    sys.path.insert(0, str(VAL/'tools'))
    import queue_support
    queue_support.OUT = work
    module_spec = importlib.util.spec_from_file_location('val50_decode', src)
    decoder = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(decoder)
    decoder.HERE = work
    selected = []
    for row in rows:
        tag = row['tag']
        cache = work/'cache'/f'{tag}.pt'
        if load(cache.with_suffix('.json'))['degenerate']:
            continue
        done = work/'stage2_ours'/tag/'done.json'
        if done.exists() and load(done).get('error'):
            done.unlink()
        selected.append(dict(row, cache=str(cache)))
    if not selected:
        return
    manifest = work/'decode_manifest.json'
    dump(manifest, selected)
    os.environ['SNPP_STAGE2_MANIFEST'] = str(manifest)
    decoder.decode(0,1,1)
    errors = {r['tag']:load(work/'stage2_ours'/r['tag']/'done.json').get('error') for r in selected}
    if any(errors.values()):
        raise RuntimeError({k:v for k,v in errors.items() if v})


def mesh_scores(row, folder, poses):
    import numpy as np
    import trimesh
    sys.path.insert(0,str(VAL))
    from geometry_extra import AXES, sample_normals, surface_metrics, world_vertices
    from geometry_diagnostics import iou
    done = load(folder/'done.json')
    assert done['tag'] == row['tag'] and done['factor'] > 0
    mesh = trimesh.load(folder/'canonical_stage2.glb', force='mesh', process=False)
    faces = np.asarray(mesh.faces, np.int64)
    assert len(faces) == done['faces']
    v = np.asarray(mesh.vertices,float) @ (AXES*done['factor']).T
    with np.load(row['gt_mesh']) as data:
        gv, gf = data['vertices'].astype(float), data['faces'].astype(np.int64)
    gt = sample_normals(gv,gf,20000,1)
    world = np.asarray(load(Path(row['cache']).with_suffix('.json'))['world'], float)
    result = {}
    for label, pose in poses.items():
        placed = world_vertices(v, world, pose)
        vals = surface_metrics(placed, faces, gv, gf, gt_sample=gt)
        gb,pb = [np.stack((x.min(0), x.max(0))) for x in (gv,placed)]
        vals.update(bbox_iou=float(iou(pb,gb)), center_error_m=float(np.linalg.norm(pb.mean(0)-gb.mean(0))))
        result[label] = vals
    return result


def parity(row, pose):
    result = mesh_scores(row, VAL/'stage2_ours'/row['tag'], {'fixed':pose})['fixed']
    with (POSE/'per_object.csv').open() as stream:
        old = next(r for r in csv.DictReader(stream) if r['tag'] == row['tag'])
    diff = max(abs(value-float(old[k])) for k,value in result.items())
    if diff > 1e-9:
        raise ValueError(f"Archived Stage-2 surface metric parity failed: {diff}")
    return dict(tag=row['tag'],max_abs_diff=diff, compared=len(result))


def score(work, rows, spec):
    archived = archive_poses()
    dump(work/'score_preflight.json', parity(rows[0],archived[rows[0]['tag']]))
    result = {}
    for row in rows:
        tag = row['tag']
        dest = work/'metrics'/f'{tag}.json'
        if not dest.exists():
            poses = dict(fixed=archived[tag], native=load(work/'native'/f'{tag}.json'))
            if load(work/'cache'/f'{tag}.json')['degenerate']:
                zero = dict(f1=0., f2=0., f5=0., normal_consistency_abs=0., p2=0., r2=0.,
                            bbox_iou=0., chamfer_mean_m=None, center_error_m=None)
                metrics = {k:zero for k in poses}
                metrics['failure'] = 'degenerate_stage1_occupancy'
            else:
                metrics = mesh_scores(row, work/'stage2_ours'/tag, poses)
            dump(dest, metrics)
        result[tag] = load(dest)
    dump(work/'scores.json',result)


if __name__ == '__main__':
    phase, work_arg = sys.argv[1:]
    work = Path(work_arg).resolve()
    dict(shape=shape,native=native,decode=decode,score=score)[phase](work,load(work/'source.json'),load(work/'inputs.json'))
