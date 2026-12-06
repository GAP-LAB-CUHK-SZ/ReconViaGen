"""Stage-1-only loader using the repository's current training preprocessing."""
import os
from pathlib import Path

import torch
from sam3d_objects.pipeline.training_pipeline_pointmap import TrainingMVSSPipeline

ROOT = Path(os.environ.get('RECONVIAGEN_REPO', Path(__file__).resolve().parents[2])).resolve()
_ASSETS = os.environ.get('RECONVIAGEN_ASSETS')
BASE = Path(os.environ.get(
    'STAGE1_SHAPE_CKPT',
    (Path(_ASSETS) / 'checkpoints/stage1_shape_winner_epoch0_step0.ckpt')
    if _ASSETS else (ROOT / 'checkpoints/stage1_shape_winner_epoch0_step0.ckpt'),
))


class Stage1CachePipeline(TrainingMVSSPipeline):
    def init_slat_generator(self, *args, **kwargs):
        return torch.nn.Identity()

    def init_slat_decoder_gs(self, *args, **kwargs):
        return torch.nn.Identity()

    def init_slat_decoder_mesh(self, *args, **kwargs):
        return torch.nn.Identity()

    def init_slat_condition_embedder(self, *args, **kwargs):
        return torch.nn.Identity()

    def override_slat_generator_cfg_config(self, *args, **kwargs):
        pass


def load_pipeline():
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from peft import LoraConfig, get_peft_model
    from pose_regression import find_core_generator
    cfg_path = Path(os.environ.get('SAM3D_PIPELINE_YAML', ROOT / 'configs/pipeline.yaml'))
    cfg = OmegaConf.load(cfg_path)
    cfg._target_ = 'scripts.hyperscene.lr4_cache_runtime.Stage1CachePipeline'
    cfg.workspace_dir = os.environ.get('SAM3D_CKPT_DIR', str(ROOT / 'checkpoints/sam-3d-objects'))
    cfg.device = 'cuda'; cfg.compile_model = False; cfg.rendering_engine = 'pytorch3d'
    cfg.depth_model = {'_target_': 'builtins.dict'}
    pipe = instantiate(cfg)
    gen = pipe.models['ss_generator']
    targets = []
    for name in gen.reverse_fn.backbone.latent_names:
        targets.extend([f'to_qkv.{name}', f'to_out.{name}', f'{name}.to_q',
                        f'{name}.to_kv', f'{name}.to_out', f'{name}.mlp.0', f'{name}.mlp.2'])
    targets.append('adaLN_modulation.1')
    pipe.models['ss_generator'] = get_peft_model(gen, LoraConfig(
        r=128, lora_alpha=128, lora_dropout=.05, target_modules=targets, bias='none'))
    pipe._mv_fuse = 'avg'; pipe._view_emb_mode = 'per_view'
    pipe._pointmap_norm_recipe = 'ssi_shared'; pipe._pose_convention = 'official'
    pipe._translation_norm = 'object'; pipe._scale_norm = 'scene'
    pipe.models['ss_condition_embedder'].module_list[2].input_size = 296
    ck = torch.load(BASE, map_location='cpu', mmap=True, weights_only=False)
    state = ck.get('state_dict', ck)
    assert ck['variant']['alpha'] == 0.0
    assert all(not v.any() for k, v in state.items() if 'lora_B' in k)
    initialized = pipe.state_dict()
    unused = ('mv_view_emb', 'ref_src_emb')
    checked = [k for k in state if 'lora_' not in k and not k.endswith(unused)]
    assert all(torch.equal(initialized[k].detach().cpu(), state[k]) for k in checked), \
        'Alpha=0 non-LoRA delta differs from freshly loaded official base'
    missing, unexpected = pipe.load_state_dict(state, strict=False)
    # Alpha=0 is a known adapter/norm-only delta. All ordinary frozen weights were
    # loaded by the pipeline from official checkpoints; every adapter must be present.
    critical = [k for k in missing if 'lora_' in k]
    assert not critical and not unexpected, (critical[:10], unexpected[:10])
    core = find_core_generator(pipe.models['ss_generator'])
    core.inference_steps = 25; core.no_shortcut = True
    core.reverse_fn.strength = pipe.ss_cfg_strength
    core.reverse_fn.strength_pm = pipe.ss_cfg_strength_pm
    pipe.eval(); pipe.to(torch.device('cuda')); pipe.requires_grad_(False)
    return pipe, dict(checkpoint=str(BASE), checkpoint_bytes=BASE.stat().st_size,
                     missing=missing, unexpected=unexpected, steps=25, mv_fuse='avg',
                     base_equal_nonlora_keys=len(checked), zero_lora_B=True,
                     norm_recipe='ssi_shared', pointmap_input_size=296,
                     shape_frozen=True, pose_regression=False,
                     note='Joint ODE; shape cannot attend pose. Frozen base shape equals LR4.')
