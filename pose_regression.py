"""pose branch 单步回归开关（2026-09-08）。

noise_flow (2026-09-09): retains random pose noise and the original flow target
(clean - noise), routes pose time to the code's noise endpoint t=0 independently
of shape time, and decodes the final forward with noise + predicted velocity.
The legacy clean objective below remains available for old checkpoints/caches.

mean_noise (2026-09-10): the recipe from "Fine-Tuning Image-Conditional Diffusion
Models is Easier than You Think" (Garcia et al., WACV 2025, arXiv:2409.11355) --
feed the MEAN noise (zeros) as the latent and put the time label at the NOISE end.
Their "t=1000" is SD/DDPM's noisy end, which is t=0 in this flow-matching codebase.
Setting x0 to its expectation makes v = x1 - 0 = x1, so one Euler step returns the
answer directly: honest time label, no -x0 to cancel, and deterministic (no sampled
noise). clean = zeros input but time follows shape; noise_flow = sampled noise input
at the noise end; mean_noise = zeros input AT the noise end.

shortcut d (2026-09-10): the regression forward (training AND terminal read) now
carries d=0 like the pretrained ShortCut, instead of omitting d. Omitting d is not
d=0 -- d_embedder(0) is a nonzero learned embedding -- and on base weights it cost
the one-step read 21.5 deg -> 102 deg of rotation error against the 25-step ODE.
--pose-regression-omit-d restores the old behaviour for reproducing old runs.
Audit 2026-09-11: the routed mean_noise/noise_flow pose embedding omitted d even
when the outer forward received it. --pose-regression-include-pose-d fixes the
routed embedding for an explicitly separate experiment; default preserves the
existing checkpoints. The earlier 21.5 -> 102 observation concerns the clean
read protocol, not a measured effect on the routed mean_noise checkpoints.

把 pose 4 模态（6drotation_normalized / translation / scale / translation_scale）从 flow-matching
去噪 token 改成**回归头**，网络结构与参数完全不变：
- 训练：回归模态输入置零（to_input(0) = input_layer.bias + pos_emb，即可学习 query），目标 = 干净
  latent x1（代码约定 x0=噪声、x1=干净），MSE；shape 照旧 flow matching，t 仍与 shape 共享。
- 采样：回归叶子不进 ODE；shape 采完后按 regression_read 取值：
    final_pass（默认）= 用终态 shape 在 t=1 再跑一次前向取 pose（+1/steps 前向，读取点固定）；
    last_step        = 取最后一个 ODE 步 dynamics 调用的回归输出。
- CFG：回归模态 strength 强制 0（直接取 y_cond）。

所有开关都写在**底层** FlowMatching/ShortCut 实例与其 CFG 包装（reverse_fn）上：PEFT 的 PeftModel
只转发读、不转发写，`gen.xxx = ...` 写在包装上是空操作（与 gen.no_shortcut 的老坑同源）。
本模块在 get_peft_model 前后调用都有效。
"""
from __future__ import annotations

POSE_MODALITIES = ('6drotation_normalized', 'translation', 'scale', 'translation_scale')
# 回归模式下解冻的 head：translation_scale 的 loss 权重为 0，解冻只剩 weight decay 白衰减，不解冻。
HEAD_TRAIN_MODALITIES = ('6drotation_normalized', 'translation', 'scale')
READ_MODES = ('final_pass', 'last_step')


def find_core_generator(gen):
    """从（可能被 PeftModel 包装的）ss_generator 找到底层 FlowMatching/ShortCut 实例。
    用 isinstance 而不是 hasattr：PeftModel.__getattr__ 会把任何属性名转发出去，hasattr 会误判。"""
    from sam3d_objects.model.backbone.generator.flow_matching.model import FlowMatching
    for m in [gen, *gen.modules()]:
        if isinstance(m, FlowMatching):
            return m
    raise TypeError(f'no FlowMatching core found under {type(gen).__name__}')


def parse_modalities(spec):
    """'a,b,c' / list / tuple → tuple；空 → 全部 4 个 pose 模态。"""
    if spec is None:
        return POSE_MODALITIES
    if isinstance(spec, str):
        items = tuple(s.strip() for s in spec.split(',') if s.strip())
    else:
        items = tuple(spec)
    return items or POSE_MODALITIES


def apply_pose_regression(gen, enabled, modalities=POSE_MODALITIES, read='final_pass',
                          loss_weight_mult=1.0, verbose=True, loss_min_t=None,
                          shortcut_d=0.0):
    """把回归开关写到底层 generator 与 CFG 包装上。enabled=False 时清空集合（=原版行为）。返回底层 core。"""
    core = find_core_generator(gen)
    cfg = core.reverse_fn
    if read not in READ_MODES:
        raise ValueError(f'regression read must be one of {READ_MODES}, got {read!r}')
    modalities = parse_modalities(modalities)
    known = list(cfg.backbone.latent_mapping.keys())
    unknown = [m for m in modalities if m not in known]
    if unknown:
        raise ValueError(f'unknown regression modalities {unknown}; latent_mapping has {known}')
    if 'shape' in modalities:
        raise ValueError('shape must stay a flow-matching latent; only pose modalities can be regressed')
    if loss_min_t is not None and not 0.0 <= loss_min_t < 1.0:
        raise ValueError('pose regression min t must satisfy 0 <= t < 1')
    mods = frozenset(modalities) if enabled else frozenset()
    core.regression_modalities = mods
    cfg.regression_modalities = mods
    core.regression_objective = 'clean'
    cfg.backbone.pose_noise_time_modalities = frozenset()
    cfg.backbone.pose_time_scaled = None
    cfg.backbone.pose_include_d = False
    core.regression_read = read
    core.regression_shortcut_d = None if shortcut_d is None else float(shortcut_d)
    core.regression_loss_weight_mult = float(loss_weight_mult)
    core.pose_loss_min_t = loss_min_t if enabled else None
    # Also gate any pose modalities left on the flow path in a subset experiment.
    core.pose_loss_modalities = frozenset(POSE_MODALITIES) if enabled else frozenset()
    core._pose_window_has_supervision = False
    if verbose:
        print(f'[pose-regression] enabled={bool(enabled)} modalities={sorted(mods)} read={read} '
              f'loss_mult={float(loss_weight_mult):g} min_t={core.pose_loss_min_t} '
              f'shortcut_d={core.regression_shortcut_d} (core={type(core).__name__}, '
              f'cfg={type(cfg).__name__})', flush=True)
    return core


def add_pose_regression_args(ap):
    """训练/推理脚本共用的 argparse 选项。推理侧必须与训练 ckpt 一致。"""
    ap.add_argument('--pose-regression', action='store_true',
                    help='pose branch 改为单步回归头：训练输入置零直接回归 GT latent，采样不走 ODE、CFG 关闭。'
                         '推理必须与训练 ckpt 一致。')
    ap.add_argument('--pose-regression-objective', choices=('clean', 'noise_flow', 'mean_noise'),
                    default='clean',
                    help='clean=零输入直接回归、pose 时间跟随 shape；'
                         'noise_flow=纯噪声 pose、原 flow 速度目标、一步 noise+velocity；'
                         'mean_noise=arXiv:2409.11355 配方，零输入(=噪声均值)且 pose 时间路由到噪声端，'
                         '一步输出直接是答案（无需抵消 -x0，且确定性）。')
    ap.add_argument('--pose-regression-modalities', default=','.join(POSE_MODALITIES),
                    help='回归模态（逗号分隔），默认全部 4 个 pose 模态；如只回归平移/尺度：translation,scale')
    ap.add_argument('--pose-regression-read', choices=READ_MODES, default='final_pass',
                    help='采样时取回归值的位置：final_pass=shape 采完后 t=1 终态再跑一次前向（默认）；'
                         'last_step=取最后一个 ODE 步的输出')
    ap.add_argument('--pose-regression-min-t', type=float, default=0.3,
                    help='仅 t 严格大于此阈值的样本贡献 pose loss，按有效样本数归一化（默认 0.3）。'
                         '仅训练 loss 使用；终态全集验证不筛选 t，不改变采样结果。')
    ap.add_argument('--pose-regression-conditional-only', action='store_true',
                    help='训练回归时始终保留条件，绕过 CFG 的随机条件丢弃。')
    ap.add_argument('--pose-regression-terminal-prob', type=float, default=0.0,
                    help='训练样本固定到 t=1 的概率；1 表示全部使用 GT 终态 shape，0 保留旧随机 t。')
    ap.add_argument('--pose-regression-shape-time-uniform-min', type=float, default=None,
                    help='非终态 shape 时间直接均匀采样于 (此下界,1)，而非先采样再过滤；默认不覆盖原采样器。')
    ap.add_argument('--pose-regression-pose-time', type=float, default=0.0,
                    help='noise_flow 下 pose 分支时间标签取的 t（0~1，默认 0=噪声端）。'
                         '训练与终态读取共用这一个值，天然一致。输入始终是噪声，所以这个标签是'
                         '所有样本相同的常量偏置：取 1 表示"喂噪声但告诉网络 t=1"。'
                         'clean 目标不路由 pose 时间，与本项互斥。')
    ap.add_argument('--pose-regression-shortcut-d', type=float, default=0.0,
                    help='Shortcut step size d fed to the regression forward (train and terminal read '
                         'share it). 0 = infinitesimal-step velocity (default, all runs so far); '
                         '1 = the full one-jump step size the pretrained ShortCut model was distilled on.')
    ap.add_argument('--pose-regression-omit-d', action='store_true',
                    help='回归前向省略 shortcut d（2026-09-10 之前的行为）。省略 d ≠ d=0：'
                         'd_embedder(0) 非零，省略会让前向偏离预训练（base 上一步读出旋转误差 '
                         '21.5°→102°）。仅用于复现旧 ckpt，正常训练/推理都不要加。')
    ap.add_argument('--pose-regression-include-pose-d', action='store_true',
                    help='在 mean_noise/noise_flow 的独立 Pose 时间 embedding 中也加入 shortcut d。'
                         '旧 routed checkpoint 遗漏此项；开启表示新协议，训练/推理必须一致。')
    return ap


def apply_from_args(gen, args, loss_weight_mult=None, verbose=True):
    """按 argparse 结果应用；未开启时**不做任何事**（不打印、不改属性），保证旧脚本输出不变。返回 core 或 None。
    用 getattr 读字段：有些探针脚本用 SimpleNamespace 构造 args，没有这些字段。"""
    if not getattr(args, 'pose_regression', False):
        return None
    mult = (loss_weight_mult if loss_weight_mult is not None
            else getattr(args, 'pose_regression_loss_mult', 1.0))
    probability = getattr(args, 'pose_regression_terminal_prob', 0.0)
    if not 0.0 <= probability <= 1.0:
        raise ValueError('pose regression terminal probability must be in [0, 1]')
    shape_time_min = getattr(args, 'pose_regression_shape_time_uniform_min', None)
    if shape_time_min is not None:
        if not 0.0 <= shape_time_min < 1.0:
            raise ValueError('shape time uniform minimum must be in [0, 1)')
        if shape_time_min < getattr(args, 'pose_regression_min_t', 0.3):
            raise ValueError('shape time uniform minimum must be >= pose loss minimum')
    include_pose_d = bool(getattr(args, 'pose_regression_include_pose_d', False))
    if include_pose_d and (getattr(args, 'pose_regression_omit_d', False) or
                           getattr(args, 'pose_regression_objective', 'clean') == 'clean'):
        raise ValueError('include-pose-d requires a routed objective and must not omit d')
    if (getattr(args, 'pose_regression_omit_d', False)
            and float(getattr(args, 'pose_regression_shortcut_d', 0.0)) != 0.0):
        raise ValueError('--pose-regression-omit-d and a nonzero --pose-regression-shortcut-d are exclusive')
    core = apply_pose_regression(
        gen, True,
        modalities=parse_modalities(getattr(args, 'pose_regression_modalities', None)),
        read=getattr(args, 'pose_regression_read', 'final_pass'),
        loss_weight_mult=mult, verbose=verbose,
        loss_min_t=getattr(args, 'pose_regression_min_t', 0.3),
        shortcut_d=(None if getattr(args, 'pose_regression_omit_d', False)
                    else float(getattr(args, 'pose_regression_shortcut_d', 0.0))),
    )
    core.regression_terminal_probability = float(probability)
    core.regression_shape_time_uniform_min = shape_time_min
    core.regression_conditional_only = bool(getattr(args, 'pose_regression_conditional_only', False))
    objective = getattr(args, 'pose_regression_objective', 'clean')
    if objective not in ('clean', 'noise_flow', 'mean_noise'):
        raise ValueError(f'unknown pose objective: {objective}')
    if objective == 'noise_flow' and core.sigma_min != 0:
        raise ValueError('noise_flow requires sigma_min=0')
    routed = objective in ('noise_flow', 'mean_noise')
    if routed and core.regression_read != 'final_pass':
        raise ValueError(f'{objective} requires final_pass')
    if routed and set(core.regression_modalities) != set(POSE_MODALITIES):
        raise ValueError(f'{objective} requires all pose modalities (they share a transformer branch)')
    core.regression_objective = objective
    # Attribute lives on the real backbone, not a PEFT wrapper. No new parameters.
    # mean_noise routes the pose branch to the noise end too; only its input differs
    # from noise_flow (zeros = the noise mean, instead of a sampled noise vector).
    core.reverse_fn.backbone.pose_noise_time_modalities = (
        core.regression_modalities if routed else frozenset())
    core.reverse_fn.backbone.pose_include_d = include_pose_d
    pose_time = float(getattr(args, 'pose_regression_pose_time', 0.0))
    if not 0.0 <= pose_time <= 1.0:
        raise ValueError('pose regression pose time must be in [0, 1]')
    if pose_time != 0.0 and objective == 'clean':
        raise ValueError('--pose-regression-pose-time does not apply to the clean objective; '
                         'clean shares shape time and does not route the pose branch')
    # None keeps the pretrained noise-end path bit-identical to the previous default.
    core.reverse_fn.backbone.pose_time_scaled = (
        None if pose_time == 0.0 else pose_time * core.time_scale)
    if verbose:
        print(f'[pose-regression] terminal_prob={probability:g} '
              f'shape_time_uniform_min={shape_time_min} '
              f'conditional_only={core.regression_conditional_only} objective={objective} '
              f'pose_time={pose_time:g} (scaled={core.reverse_fn.backbone.pose_time_scaled}) '
              f'include_pose_d={include_pose_d}', flush=True)
    return core


def identity_fields(args):
    """给 prediction_cache.inference_identity / evaluation_context 用：开启时才加键，
    保证旧目录（无这些键）的签名/上下文比较仍相等。"""
    if not getattr(args, 'pose_regression', False):
        return {}
    omit_d = bool(getattr(args, 'pose_regression_omit_d', False))
    fields = {
        'pose_regression': True,
        'pose_regression_modalities': list(parse_modalities(getattr(args, 'pose_regression_modalities', None))),
        'pose_regression_read': getattr(args, 'pose_regression_read', 'final_pass'),
        'pose_regression_final_protocol':
            'conditional_no_d_v2' if omit_d else 'conditional_d0_v3',
    }
    # Only signed when moved off the historical default, so old caches stay valid.
    shortcut_d = float(getattr(args, 'pose_regression_shortcut_d', 0.0))
    if not omit_d and shortcut_d != 0.0:
        fields['pose_regression_shortcut_d'] = shortcut_d
    objective = getattr(args, 'pose_regression_objective', 'clean')
    if objective in ('noise_flow', 'mean_noise'):
        pose_time = float(getattr(args, 'pose_regression_pose_time', 0.0))
        suffix = '_no_d' if omit_d else '_d0'
        fields.update(
            pose_regression_objective=objective,
            pose_regression_final_protocol=(
                f'{objective}_pose_t{pose_time:g}_shape_t1{suffix}_v1'),
        )
        if objective == 'noise_flow' and pose_time == 0.0:
            # Keep the exact strings the completed 2026-09-10 noise_flow runs were signed with.
            fields['pose_regression_final_protocol'] = (
                'noise_flow_pose_t0_shape_t1_no_d_v1' if omit_d
                else 'noise_flow_pose_t0_shape_t1_d0_v2')
        if pose_time != 0.0:
            # Only added when non-default, so existing prediction directories keep their signature.
            fields['pose_regression_pose_time'] = pose_time
    if getattr(args, 'pose_regression_include_pose_d', False):
        fields['pose_regression_include_pose_d'] = True
        fields['pose_regression_final_protocol'] += '_pose_d_v2'
    return fields


def freeze_pose_output_heads(backbone, modalities):
    """Freeze only output mappings; leave the input query policy unchanged."""
    count = 0
    for name in head_train_modalities(modalities):
        for parameter in backbone.latent_mapping[name].out_layer.parameters():
            parameter.requires_grad = False
            count += parameter.numel()
    return count


def head_train_modalities(modalities):
    """回归模式下应解冻 head 的模态 = HEAD_TRAIN_MODALITIES ∩ 回归集合（保持固定顺序）。"""
    mods = set(parse_modalities(modalities))
    return tuple(m for m in HEAD_TRAIN_MODALITIES if m in mods)


def loss_identity_fields(args):
    """Loss gating changes validation numbers, but not prediction-cache identity."""
    fields = identity_fields(args)
    if fields:
        fields['pose_regression_min_t'] = getattr(args, 'pose_regression_min_t', 0.3)
        suffix = '' if getattr(args, 'pose_regression_omit_d', False) else '_d0'
        fields['pose_validation_protocol'] = f'conditional_gtshape_t1_all_v2{suffix}'
        fields['pose_target_math'] = 'fp32_v2'
        objective = getattr(args, 'pose_regression_objective', 'clean')
        if objective == 'noise_flow':
            fields['pose_validation_protocol'] = f'gtshape_t1_fixed_pose_noise42_flow_v1{suffix}'
        elif objective == 'mean_noise':
            # Zero pose input like clean, but the pose branch sits at the noise end.
            fields['pose_validation_protocol'] = f'gtshape_t1_zeropose_noiseend_v1{suffix}'
    return fields


def _eval_frozen_roots(module, _inputs):
    for child in module._pose_frozen_roots:
        child.eval()


def _eval_condition(module, _inputs):
    module.eval()


def _branch_roots(backbone, block_names, mapping_names):
    roots = []
    for name, module in backbone.named_modules():
        parts = name.split('.')
        if (len(parts) == 2 and parts[0] == 'latent_mapping' and parts[1] in mapping_names
                or len(parts) > 2 and parts[0] == 'blocks' and parts[-1] in block_names):
            roots.append(module)
    return roots


def freeze_shape_for_pose(pipeline, train_shape=False):
    """Keep only already-trainable pose-exclusive parameters; freeze shared paths.

    Use actual modality submodules, including merged pose transformer branches,
    rather than treating the legacy --pose-head-only flag as a shape freeze.
    Preserve pose dropout, but keep frozen shape/conditioning modules in eval
    even after Lightning recursively calls train(). Returns an audit summary.

    train_shape=True [2026-09-29] additionally keeps the already-trainable
    shape-exclusive parameters (blocks.*.shape, latent_mapping.shape). Shared
    modules (adaLN, t/d embedders, condition embedder) stay frozen either way.
    Shape is a protected modality that only attends to itself, and the pose
    branch reads its K/V detached, so the pose loss cannot reach shape
    parameters: they learn only from the dedicated shape pass, whose weight is
    returned in core.regression_shape_pass_weight.
    """
    core = find_core_generator(pipeline.models['ss_generator'])
    backbone = core.reverse_fn.backbone
    pose_names = set(backbone.latent_names) - {'shape'}
    pose_roots = _branch_roots(backbone, pose_names, POSE_MODALITIES)
    shape_roots = _branch_roots(backbone, {'shape'}, {'shape'}) if train_shape else []
    allowed = {id(p) for module in pose_roots + shape_roots for p in module.parameters()}
    for p in pipeline.parameters():
        if id(p) not in allowed:
            p.requires_grad_(False)
            p.grad = None
    trainable = [p for p in pipeline.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError('freeze_shape_for_pose found no trainable pose parameters')
    shape_trainable = [p for module in shape_roots for p in module.parameters() if p.requires_grad]
    if train_shape and not shape_trainable:
        raise ValueError('train_shape requested but the shape branch has no trainable parameters')
    backbone._shape_trainable_ids = frozenset(id(p) for p in shape_trainable)

    # Stop traversal at pose roots; parameter-free dropout inside them must
    # remain trainable-mode dropout, unlike frozen shape/shared LoRA dropout.
    root_ids = {id(module) for module in pose_roots + shape_roots}
    frozen_roots = []
    def visit(module):
        if id(module) in root_ids:
            return
        if not any(id(child) in root_ids for child in module.modules()):
            frozen_roots.append(module)
            return
        for child in module.children():
            visit(child)
    visit(backbone)
    backbone._pose_frozen_roots = tuple(frozen_roots)
    if not getattr(backbone, '_pose_freeze_hook_installed', False):
        backbone.register_forward_pre_hook(_eval_frozen_roots)
        condition = pipeline.models['ss_condition_embedder']
        condition.register_forward_pre_hook(_eval_condition)
        backbone._pose_freeze_hook_installed = True
    _eval_frozen_roots(backbone, ())
    pipeline.models['ss_condition_embedder'].eval()
    # Frozen shape has no optimization objective. Its noise-dependent velocity
    # MSE must not dominate the reported pose-only training loss.
    # The pose forward feeds shape the cached generated latent at t=1, so its
    # shape output is meaningless as a flow target even when shape trains: the
    # weight is zeroed there and handed to the separate shape pass instead.
    if not hasattr(core, '_pretrained_shape_loss_weight'):
        weights = core.loss_weights
        core._pretrained_shape_loss_weight = float(
            weights.get('shape', 1.0) if isinstance(weights, dict) else weights)
    if train_shape and not isinstance(core.loss_weights, dict):
        # A scalar weight would leave that meaningless t=1 shape term live in the
        # pose forward, and with shape trainable it would actually be optimized.
        core.loss_weights = {name: float(core.loss_weights) for name in backbone.latent_mapping}
    if isinstance(core.loss_weights, dict):
        core.loss_weights = {**core.loss_weights, 'shape': 0.0}
    core.regression_shape_pass_weight = core._pretrained_shape_loss_weight if train_shape else 0.0
    return {'pose_trainable': sum(p.numel() for p in trainable) - sum(p.numel() for p in shape_trainable),
            'shape_trainable': sum(p.numel() for p in shape_trainable),
            'shape_pass_weight': core.regression_shape_pass_weight,
            'shape_and_shared_trainable': sum(p.numel() for p in shape_trainable)}


def finish_pose_optimizer_window(core, optimizer):
    """Skip AdamW momentum/decay if the whole DDP accumulation window was gated out."""
    has_supervision = core._pose_window_has_supervision
    if not has_supervision:
        for group in optimizer.param_groups:
            for parameter in group['params']:
                parameter.grad = None
    core._pose_window_has_supervision = False
    return has_supervision
