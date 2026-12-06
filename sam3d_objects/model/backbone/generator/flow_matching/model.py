# Copyright (c) Meta Platforms, Inc. and affiliates.
from typing import Callable, Sequence, Union
import torch
import numpy as np
from functools import partial
import optree
import math

from sam3d_objects.model.backbone.generator.base import Base
from sam3d_objects.data.utils import right_broadcasting
from sam3d_objects.data.utils import tree_tensor_map, tree_reduce_unique
from sam3d_objects.model.backbone.generator.flow_matching.solver import (
    ODESolver,
    Euler,
    Midpoint,
    RungeKutta4,
    gradient,
    SDE,
)

# default sampler in flow matching
uniform_sampler = torch.rand


def uniform_t_sampler(**kwargs):
    """均匀 t ~ U[0,1]，对齐 ReconViaGen/TRELLIS 训 sparse-structure 的 `torch.rand(1)`。
    接口与 lognorm_sampler 一致（吃 size=/generator=，吞掉 mean/std）。
    [2026-06-10] 官方 lognorm(mean=-1) 是为 pose(shape:0) 调的，重心压在高噪声端(t→0)；
    shape 是 4096×8 高维 target，高噪声端最难学且偏离 TRELLIS 预训练 t 分布 → shape
    velocity-MSE 卡 ~0.1。均匀 t 让低噪声端(t→1，x_t≈x1)也充分训练，shape 可学得更低。"""
    kwargs.pop('mean', None)
    kwargs.pop('std', None)
    return torch.rand(**kwargs)


# https://arxiv.org/pdf/2403.03206
def lognorm_sampler(mean=0.0, std=1.0, **kwargs):
    logit = torch.randn(**kwargs) * std + mean
    return torch.nn.functional.sigmoid(logit)


# for backwards compatibility; please do not use this
def rev_lognorm_sampler(mean=0.0, std=1.0, **kwargs):
    logit = torch.randn(**kwargs) * std + mean
    return 1 - torch.nn.functional.sigmoid(logit)


# https://arxiv.org/pdf/2210.02747
class FlowMatching(Base):
    SOLVER_METHODS = {
        "euler": Euler,
        "midpoint": Midpoint,
        "rk4": RungeKutta4,
        "sde": SDE,
    }

    def __init__(
        self,
        reverse_fn: Callable,
        sigma_min: float = 0.0,  # 0. = rectifier flow
        inference_steps: int = 100,
        time_scale: float = 1000.0,  # scale [0,1]-time before passing to `reverse_fn`
        training_time_sampler_fn: Callable = partial(
            lognorm_sampler,
            mean=0,
            std=1,
        ),
        reversed_timestamp=False,
        rescale_t=1.0,
        loss_fn=partial(torch.nn.functional.mse_loss, reduction="mean"),
        loss_weights=1.0,
        solver_method: Union[str, ODESolver] = "euler",
        solver_kwargs: dict = {},
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.reverse_fn = reverse_fn
        self.sigma_min = sigma_min
        self.inference_steps = inference_steps
        self.time_scale = time_scale
        self.training_time_sampler_fn = training_time_sampler_fn
        self.reversed_timestamp = reversed_timestamp
        self.rescale_t = rescale_t
        self.loss_fn = loss_fn
        self.loss_weights = loss_weights
        # [2026-09-08 pose-regression] 回归模态集合：这些 latent 不加噪、不走 ODE；输入置零
        # （to_input(0) = input_layer.bias + pos_emb，即可学习 query），网络输出直接当作干净 latent(x1)
        # 用 MSE 回归；采样时由 _wrap_dynamics 记录，末尾按 regression_read 取值。空集合 = 完全关闭，
        # 行为与原版逐位一致。运行时经 pose_regression.apply_pose_regression 设到**本实例**上
        # （PEFT 包装只转发读不转发写，写在包装上是空操作）。
        self.regression_modalities = frozenset()
        self.regression_loss_weight_mult = 1.0
        self.regression_read = 'final_pass'   # 'final_pass' | 'last_step'
        self.pose_loss_min_t = None
        self.pose_loss_modalities = frozenset()
        self.regression_terminal_probability = 0.0
        self.regression_shape_time_uniform_min = None
        self.regression_conditional_only = False
        self.regression_objective = 'clean'
        # [2026-09-10] 回归前向的 shortcut d。预训练 ShortCut 的每次前向都带 d，
        # d_embedder(0) 是非零的学过 embedding → 省略 d ≠ d=0。实测在 base 权重上省略 d
        # 使一步 pose 读出相对 25 步 ODE 的旋转误差 21.5°→102°、6D 范数 0.95→0.38。
        # 训练与终态读取共用这个值，两侧一致且都贴住预训练。None = 省略（旧行为，仅复现用）。
        self.regression_shortcut_d = 0.0
        self._pose_window_has_supervision = False
        self._solver_method, self._solver = self._get_solver(
            solver_method, solver_kwargs
        )

    def _get_solver(self, solver_method, solver_kwargs):
        if solver_method in FlowMatching.SOLVER_METHODS:
            solver = FlowMatching.SOLVER_METHODS[solver_method](**solver_kwargs)
        elif isinstance(solver_method, ODESolver):
            solver_method = f"custom[{solver_method.__class__.__name__}]"
            solver = solver_method
        else:
            raise ValueError(
                f"Invalid solver `{solver_method}`, should be in {set(self.SOLVER_METHODS.keys())} or an ODESolver instance"
            )
        return solver_method, solver

    def _generate_noise_tensor(self, x_shape, x_device):
        return torch.randn(
            x_shape,
            # generator=self.random_generator,
            device=x_device,
        )

    def _generate_noise(self, x_shape, x_device):
        def is_shape(maybe_shape):
            return isinstance(maybe_shape, Sequence) and all(
                (isinstance(s, int) and s >= 0) for s in maybe_shape
            )

        return optree.tree_map(
            partial(self._generate_noise_tensor, x_device=x_device),
            x_shape,
            is_leaf=is_shape,
            none_is_leaf=False,
        )

    def _generate_x0_tensor(self, x1: torch.Tensor):
        x0 = self._generate_noise_tensor(x1.shape, x1.device)
        return x0

    def _generate_xt_tensor(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        # equation (22)
        tb = right_broadcasting(t.to(x1.device), x1)
        x_t = (1 - (1 - self.sigma_min) * tb) * x0 + tb * x1

        return x_t

    def _generate_target_tensor(self, x0: torch.Tensor, x1: torch.Tensor):
        # equation (23)
        target = x1 - (1 - self.sigma_min) * x0

        return target

    def _generate_x0(self, x1):
        return tree_tensor_map(self._generate_x0_tensor, x1)

    def _generate_xt(self, x0, x1, t):
        return tree_tensor_map(
            partial(self._generate_xt_tensor, t=t),
            x0,
            x1,
        )

    def _generate_target(self, x0, x1):
        return tree_tensor_map(
            self._generate_target_tensor,
            x0,
            x1,
        )

    def _generate_t(self, x1):
        first_tensor = optree.tree_flatten(x1)[0][0]
        batch_size = first_tensor.shape[0]
        device = first_tensor.device

        t = self.training_time_sampler_fn(
            size=(batch_size,),
            generator=self.random_generator,
        ).to(device)

        return t

    # ------------------------------------------------------------------
    # [2026-09-08 pose-regression] 回归模态支持（见 pose_regression.py）
    # ------------------------------------------------------------------
    def _active_regression(self, tree):
        """返回 tree(dict) 中属于回归集合的键（按 tree 键序）；非 dict 或集合为空 → ()。"""
        reg = getattr(self, 'regression_modalities', None)
        if not reg or not isinstance(tree, dict):
            return ()
        return tuple(k for k in tree if k in reg)

    def _split_regression_state(self, x_0):
        """把回归叶子从 ODE 状态里剥出去。返回 (x_ode, queries, last)；无回归叶子时 (x_0, None, None)。
        queries = 全零输入（可学习 query），last 记录每次 dynamics 调用的回归输出。
        注意 x_0 仍对全部叶子抽了噪声（不用），保证 shape 的噪声 RNG 流与 baseline 同种子同值。"""
        reg = self._active_regression(x_0)
        if not reg:
            return x_0, None, None
        x_ode = {k: v for k, v in x_0.items() if k not in reg}
        queries = {k: (x_0[k] if self.regression_objective == 'noise_flow'
                       else torch.zeros_like(x_0[k])) for k in reg}
        return x_ode, queries, {}

    def _wrap_dynamics(self, dyn, queries, last):
        """dynamics 包装：补上零输入的回归叶子再调 reverse_fn，记录回归输出，只把 ODE 叶子的速度返回给
        solver（solver 的 tree_tensor_map 要求 velocity 与 x_t 键集完全一致）。"""
        def wrapped(x_t, t, *a, **kw):
            out = dyn({**x_t, **queries}, t, *a, **kw)
            last.update({k: out[k] for k in queries})
            return {k: out[k] for k in x_t}
        return wrapped

    def _with_regression_d(self, kwargs, time):
        """Add the regression forward's shortcut d, shaped like the scaled time."""
        if self.regression_shortcut_d is None:
            return kwargs
        d = torch.full_like(time, float(self.regression_shortcut_d) * self.time_scale)
        return {**kwargs, 'd': d}

    def _regression_final_prediction(self, x, t, *args, **kwargs):
        """Match regression training: scaled time, conditional input, same shortcut d.

        d=0 is not equivalent to omitting d: its learned embedding is nonzero, and
        the pretrained ShortCut saw d on every forward. This method owns d, so the
        caller must not pass one. Do not dispatch through ShortCut._generate_dynamics.
        """
        if 'd' in kwargs:
            raise ValueError('caller must not pass shortcut d; this method sets it')
        first = optree.tree_flatten(x)[0][0]
        time = torch.full((first.shape[0],), float(t) * self.time_scale,
                          device=first.device, dtype=torch.float32)
        kwargs = self._with_regression_d(kwargs, time)
        forward = getattr(self.reverse_fn, 'conditional_forward', self.reverse_fn)
        prediction = forward(x, time, *args, **kwargs)
        if self.regression_objective == 'noise_flow':
            # Unit Euler update at the noise endpoint; sigma_min=0 is enforced.
            reg = self._active_regression(x)
            prediction = {k: x[k].float() + v.float() if k in reg else v
                          for k, v in prediction.items()}
        return prediction

    @torch.no_grad()
    def regression_validation_loss(self, x1, *args, pose_geometry_context=None, **kwargs):
        """All objects, GT shape at t=1, conditional pose MSE (not geometry IoU).

        No sampled time, training gate, CFG dropout, or optimizer flags.
        noise_flow uses fixed local noise42 and scores the equivalent one-step
        pose error; clean uses zero queries. Neither consumes the global RNG.
        Fail on nonfinite targets/predictions instead of hiding failed objects.
        """
        reg = self._active_regression(x1)
        if not reg:
            raise ValueError('regression validation requires regression modalities')
        x = {k: torch.zeros_like(v) if k in reg else v for k, v in x1.items()}
        # [2026-09-19] B 方案：val 也必须用生成 latent 做条件，否则是在 B 正要离开的那个
        # regime（GT 条件）里度量它。副作用：val_loss 与不开此开关的 run 不可比 ——
        # 判读以离线 ADT146/242 为准（那条路径本来就是条件=生成 latent，正是 B 的训练 regime）。
        if pose_geometry_context is not None:
            generated_shape = pose_geometry_context.get('generated_shape')
            if generated_shape is not None:
                x['shape'] = generated_shape.to(device=x['shape'].device, dtype=x['shape'].dtype)
        if self.regression_objective == 'noise_flow':
            # One fixed noise vector per modality, identical across batch sizes,
            # ranks and validation calls. Does not consume the global RNG.
            rng = torch.Generator(device='cpu').manual_seed(42)
            for k in sorted(reg):
                v = x1[k]
                x[k] = torch.randn((1, *v.shape[1:]), generator=rng,
                                   dtype=torch.float32).to(v.device).expand_as(v)
        modes = [(m, m.training) for m in self.reverse_fn.modules()]
        self.reverse_fn.eval()
        try:
            prediction = self._regression_final_prediction(x, 1.0, *args, **kwargs)
        finally:
            for module, training in modes:
                module.training = training
        weights = self._regression_loss_weights(x1, reg)
        losses = {}
        for name in reg:
            pred, target = prediction[name].float(), x1[name].float()
            if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
                raise ValueError(f'nonfinite regression validation: {name}')
            weight = weights[name] if isinstance(weights, dict) else weights
            fn = self.loss_fn[name] if isinstance(self.loss_fn, dict) else self.loss_fn
            losses[name] = weight * fn(pred, target)
        total = sum(losses.values())
        losses['pose_gtshape_t1_loss'] = total
        losses['pose_active_fraction'] = total.new_tensor(1.)
        if getattr(self, 'pose_task_config', None) is not None:
            from pose_task_loss import combine_pose_task_loss
            total, losses = combine_pose_task_loss(
                self, total, losses, prediction, x1, pose_geometry_context)
        return total, losses

    def _regression_loss_weights(self, x1, reg):
        """按回归倍率构造本次 loss 用的权重树。不改 self.loss_weights（训练脚本会在原 dict 上乘
        translation 倍率，两边互相覆盖会出事故）；倍率为 1 或无回归模态时原样返回。"""
        weights = self.loss_weights
        mult = float(getattr(self, 'regression_loss_weight_mult', 1.0))
        if not reg or mult == 1.0:
            return weights
        if not isinstance(weights, dict):
            weights = {k: float(weights) for k in x1}
        return {k: (float(w) * mult if k in reg else w) for k, w in weights.items()}

    def loss(self, x1: torch.Tensor, *args_conditionals,
             record_pose_supervision=None, pose_geometry_context=None, **kwargs_conditionals):
        t = self._generate_t(x1)
        reg = self._active_regression(x1)
        terminal_probability = self.regression_terminal_probability if reg else 0.0
        shape_time_min = self.regression_shape_time_uniform_min if reg else None
        if shape_time_min is not None and terminal_probability < 1.0:
            # Draw directly in the active interval: preserve all supervised samples.
            lower = t.new_tensor(shape_time_min)
            upper = torch.ones_like(lower)
            uniform = torch.rand(t.shape, generator=self.random_generator).to(t.device)
            t = (lower + (upper - lower) * uniform).clamp(
                min=torch.nextafter(lower, upper), max=torch.nextafter(upper, lower))
        if terminal_probability == 1.0:
            t = torch.ones_like(t)
        elif terminal_probability > 0:
            terminal = torch.rand(t.shape, generator=self.random_generator).to(t.device) < terminal_probability
            t = torch.where(terminal, torch.ones_like(t), t)
        x0 = self._generate_x0(x1)
        x_t = self._generate_xt(x0, x1, t)
        target = self._generate_target(x0, x1)

        # [pose-regression] 回归模态：输入置零（可学习 query）、目标 = 干净 latent x1（速度目标 x1-x0 弃用）。
        # x0/t 仍照常抽样，shape 的噪声与 t 与 baseline 同种子同值。_generate_xt/_generate_target 返回新 dict，原地改安全。
        reg = self._active_regression(x1)
        for m in reg:
            if self.regression_objective == 'noise_flow':
                x_t[m] = x0[m]
                # Keep the original target: clean data minus the input noise.
                # Backbone routes t_pose=0 independently of shape's time.
            else:
                x_t[m] = torch.zeros_like(x1[m])
                target[m] = x1[m]

        shape_cond_delta = None
        # [2026-09-19] B 方案：把 pose 分支看到的 shape 条件换成**冻结分支真正生成的那个 latent**。
        # terminal_prob=1.0 时上面 t 被强制为 1 → x_t['shape'] 就是干净的 GT latent，
        # 而推理时 pose 读的是生成的 latent，这是训练/推理分布错配（实测差 18%）。
        # 只换**输入**，target['shape'] 保持不动；shape 侧全部参数已被 freeze_shape_for_pose
        # 冻结（含共享主干），所以这里不会有梯度流回 shape，只改变 pose 分支的条件。
        # 副作用：logged 的 shape flow loss 数值会变（它是死权重，不参与反向），
        # 因此 train_loss 与不开此开关的 run 不可逐位比较；判读看 pose_* 诊断与离线评估。
        if reg and pose_geometry_context is not None:
            generated_shape = pose_geometry_context.get('generated_shape')
            if generated_shape is not None:
                if generated_shape.shape != x_t['shape'].shape:
                    raise ValueError(
                        f"生成 shape latent 形状 {tuple(generated_shape.shape)} 与 "
                        f"x_t['shape'] {tuple(x_t['shape'].shape)} 不一致")
                x_t = dict(x_t)
                substituted = generated_shape.to(device=x_t['shape'].device,
                                                 dtype=x_t['shape'].dtype)
                # 永久诊断：这个键一旦因接线断掉而静默缺席，B 会安静地退化成 C，
                # 跑满两天再得出"B 无效"。delta 贴 0 或该键不存在 = 替换没生效。
                shape_cond_delta = (substituted.float()
                                    - x_t['shape'].float()).abs().mean().detach()
                x_t['shape'] = substituted

        # The shape pass below needs the caller's conditionals, before the
        # regression d and the confidence flag are added for the pose forward.
        shape_pass_kwargs = kwargs_conditionals
        if reg and self.regression_conditional_only:
            forward = getattr(self.reverse_fn, 'conditional_forward', self.reverse_fn)
        else:
            self.reverse_fn.training = True
            forward = self.reverse_fn
        scaled_time = t * self.time_scale
        if reg:
            # Same shortcut d as the terminal read, so training and inference agree
            # and both stay on the pretrained ShortCut's forward.
            kwargs_conditionals = self._with_regression_d(kwargs_conditionals, scaled_time)
        # [2026-09-27] confidence logits（mAP 用）。头在 backbone 里（commit 6b55e07a60），
        # 这里只是把它的输出取出来交给 pose task loss 监督。未启用时 kwargs 不变、
        # 行为逐位相同。
        want_confidence = (getattr(self, 'pose_quality_enabled', False)
                           and getattr(self, 'pose_task_config', None) is not None)
        if want_confidence:
            kwargs_conditionals = {**kwargs_conditionals, 'return_confidence_logits': True}
        prediction = forward(
            x_t,
            scaled_time,
            *args_conditionals,
            **kwargs_conditionals,
        )
        # 必须在 tree_broadcast_map 之前摘掉：它不是一个 flow 模态，target 里没有对应键，
        # 留着会让 prediction 与 target 的树结构不匹配。
        confidence_logits = (prediction.pop('confidence_logits', None)
                             if isinstance(prediction, dict) else None)
        if want_confidence and confidence_logits is None:
            raise ValueError('要求了 confidence logits 但 backbone 没有返回 —— 接线断了')

        # Gate by sample, before reduction. With DDP, normalize by the global
        # eligible count (DDP averages gradients), including ranks with no hits.
        gated = self.pose_loss_min_t is not None and isinstance(x1, dict)
        if gated:
            # Gate by shape time, independently of pose's fixed noise-end time.
            active = t > self.pose_loss_min_t
            local_count = active.sum().to(dtype=torch.float32)
            global_count = local_count.clone()
            world_size = 1
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                world_size = torch.distributed.get_world_size()
                torch.distributed.all_reduce(global_count)
            normalizer = global_count.clamp_min(1) / world_size
            # Pretrained generators can remain eval-mode inside a training
            # pipeline. The caller's train/validation phase is authoritative;
            # module mode alone must not suppress real optimizer updates.
            track_supervision = self.training if record_pose_supervision is None else record_pose_supervision
            if track_supervision:
                self._pose_window_has_supervision |= bool(global_count.item() > 0)

        def _safe_loss(fn, weight, pred, targ, gate=False):
            factor = 1.0
            if gate:
                pred, targ = pred[active], targ[active]
                if pred.shape[0] == 0:
                    # Connected zero: backward/DDP still runs on an empty rank.
                    return pred.sum() * 0.0
                factor = local_count / normalizer
            if gate and self.regression_conditional_only and weight != 0:
                # Do not hide a broken regression update behind nan_to_num or
                # a constant loss clamp. Gradient clipping belongs to the optimizer.
                if not torch.isfinite(pred).all() or not torch.isfinite(targ).all():
                    raise FloatingPointError('Non-finite conditional pose prediction or target')
                value = weight * fn(pred.float(), targ.float()) * factor
                if not torch.isfinite(value).all():
                    raise FloatingPointError('Non-finite conditional pose loss')
                return value
            # Replace NaN/Inf in inputs before computing loss
            if torch.isnan(targ).any():
                return 0
            else:
                pred = torch.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=-1.0)
                targ = torch.nan_to_num(targ, nan=0.0, posinf=1.0, neginf=-1.0)
                loss_val = weight * fn(pred, targ) * factor
                # Clamp to avoid exploding loss; skip NaN steps
                # [fix 2026-06-09] 5.0→100.0: SSI 帧 translation 量级大(~10), clamp=5 会卡死它(梯度归零);
                # grad_clip=0.5 已保稳定, clamp 仅兜底极端爆炸.
                loss_val = torch.nan_to_num(loss_val, nan=0.0, posinf=0.0, neginf=0.0)
                loss_val = torch.clamp(loss_val, max=100.0)
                return loss_val

        # broadcast & and compute loss
        gate_tree = ({k: k in self.pose_loss_modalities for k in x1} if gated else False)
        loss = optree.tree_broadcast_map(
            _safe_loss,
            self.loss_fn,
            self._regression_loss_weights(x1, reg),
            prediction,
            target,
            gate_tree,
        )

        total_loss = sum(optree.tree_flatten(loss)[0])

        # Create detailed loss breakdown
        detail_losses = {
            "flow_matching_loss": total_loss,
        }
        if isinstance(loss, dict):
            detail_losses.update(loss)
            if reg:
                # 回归模态 loss 之和（已含 loss_weights 与回归倍率），单独记一条便于 TB 判读
                detail_losses["pose_regression_loss"] = sum(loss[m] for m in reg)
                detail_losses['pose_terminal_fraction'] = (t == 1).float().mean()
                if shape_time_min is not None:
                    detail_losses['pose_shape_time_min'] = t.min()
                    detail_losses['pose_shape_time_mean'] = t.mean()
                if self.regression_objective == 'noise_flow':
                    detail_losses['pose_input_t'] = t.new_tensor(0.)
                    detail_losses['shape_terminal_fraction'] = (t == 1).float().mean()
            if gated:
                detail_losses['pose_active_fraction'] = global_count / (t.numel() * world_size)
        if shape_cond_delta is not None:
            detail_losses['pose_shape_cond_delta'] = shape_cond_delta
        if getattr(self, 'pose_task_config', None) is not None:
            from pose_task_loss import combine_pose_task_loss
            # noise_flow predicts a velocity; task loss consumes the one-step pose.
            decoded_prediction = prediction
            if self.regression_objective == 'noise_flow':
                decoded_prediction = {k: v.float() + x0[k].float() if k in reg else v
                                      for k, v in prediction.items()}
            elif not reg and self.pose_loss_modalities:
                # [2026-09-20] 多步（非回归）路径：pose 是普通 flow 模态，网络输出的是**速度**，
                # 不是 pose。几何 task loss 要的是解码得出的位姿，所以先反解 x1_hat。
                #   x_t = (1 - s·t)·x0 + t·x1 ,  v = x1 - s·x0 ,  s = 1 - sigma_min
                #   => x1_hat = s·(x_t - t·v) + v        （sigma_min=0 时即 x_t + (1-t)·v）
                # 这样速度场照常被 flow loss 训练（多步能力保住），几何项是净加的。
                s_min = 1.0 - self.sigma_min
                decoded_prediction = {
                    k: (s_min * (x_t[k].float()
                                 - right_broadcasting(t.to(v.device), v) * v.float()) + v.float())
                       if k in self.pose_loss_modalities else v
                    for k, v in prediction.items()}
            total_loss, detail_losses = combine_pose_task_loss(
                self, total_loss, detail_losses, decoded_prediction, x1,
                pose_geometry_context, active if gated else None,
                normalizer if gated else None, confidence_logits)
        shape_pass_weight = float(getattr(self, 'regression_shape_pass_weight', 0.) or 0.)
        if reg and shape_pass_weight > 0 and torch.is_grad_enabled():
            mask = (pose_geometry_context or {}).get('shape_pass_mask')
            shape_loss = self._regression_shape_pass(
                x1, reg, shape_pass_weight, _safe_loss, args_conditionals, shape_pass_kwargs, mask)
            total_loss = total_loss + shape_loss
            detail_losses['shape_pass_loss'] = torch.as_tensor(shape_loss).detach()
            if mask is not None:
                detail_losses['shape_pass_fraction'] = mask.float().mean()
        return total_loss, detail_losses

    def _regression_shape_pass(self, x1, reg, weight, safe_loss, args_conditionals, kwargs_conditionals,
                               mask=None):
        """[2026-09-29] Shape flow-matching objective for an unfrozen shape branch.

        The pose forward above sees the cached generated shape at t=1, which is
        no flow target. This separate forward reproduces the inference ODE step
        instead: noisy GT shape at a training-sampler t, the regression leaves
        at their zero (or noise_flow) queries, d=0 as under sampler fm, and the
        CFG wrapper's batch-level condition dropout as in pretraining. Shape is
        protected (attends only to itself), so this loss reaches shape
        parameters only and leaves the pose prediction untouched.
        """
        t = self._generate_t(x1)
        x0 = self._generate_x0(x1)
        x_t = self._generate_xt(x0, x1, t)
        target = self._generate_target(x0, x1)
        for m in reg:
            x_t[m] = x0[m] if self.regression_objective == 'noise_flow' else torch.zeros_like(x1[m])
        scaled_time = t * self.time_scale
        kwargs = {**kwargs_conditionals, 'd': torch.zeros_like(scaled_time)}
        was_training = self.reverse_fn.training
        self.reverse_fn.training = True
        try:
            prediction = self.reverse_fn(x_t, scaled_time, *args_conditionals, **kwargs)
        finally:
            self.reverse_fn.training = was_training
        fn = self.loss_fn['shape'] if isinstance(self.loss_fn, dict) else self.loss_fn
        pred, targ = prediction['shape'], target['shape']
        if mask is not None:
            # Excluded samples still run (conditionals are not split), but get no loss.
            mask = mask.to(pred.device).bool()
            if not mask.any():
                return pred.sum() * 0.0  # connected zero keeps DDP in sync
            pred, targ = pred[mask], targ[mask]
        return safe_loss(fn, weight, pred, targ)

    def _prepare_t(self, steps=None):
        steps = self.inference_steps if steps is None else steps
        t_seq = torch.linspace(0, 1, steps + 1)

        if self.rescale_t:
            t_seq = t_seq / (1 + (self.rescale_t - 1) * (1 - t_seq))

        if self.reversed_timestamp:
            t_seq = 1 - t_seq

        return t_seq

    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        return_confidence_logits = kwargs_conditionals.pop('return_confidence_logits', False)
        if return_confidence_logits and (
            not self._active_regression(x_shape)
            or getattr(self, 'regression_read', 'final_pass') != 'final_pass'
        ):
            raise ValueError('confidence logits require Pose regression with final_pass')
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq = self._prepare_t().to(x_device)

        # [pose-regression] 回归叶子不进 ODE 状态；每步 dynamics 的回归输出记在 last 里
        x_ode, queries, last = self._split_regression_state(x_0)
        dyn = (self._generate_dynamics if queries is None
               else self._wrap_dynamics(self._generate_dynamics, queries, last))
        x_t = x_ode
        for x_t, t in self._solver.solve_iter(
            dyn,
            x_ode,
            t_seq,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            yield t, (x_t if queries is None else {**x_t, **last}), ()
        if queries is not None and getattr(self, 'regression_read', 'final_pass') == 'final_pass':
            # 终态 shape + t = t_seq[-1](=1) 再跑一次前向取回归值：读取点不随 inference_steps/rescale_t 漂移
            final_kwargs = ({**kwargs_conditionals, 'return_confidence_logits': True}
                            if return_confidence_logits else kwargs_conditionals)
            out = self._regression_final_prediction(
                {**x_t, **queries}, t_seq[-1], *args_conditionals, **final_kwargs
            )
            result = {**x_t, **{k: out[k] for k in queries}}
            if return_confidence_logits:
                result['confidence_logits'] = out['confidence_logits']
            yield t_seq[-1], result, ()

    def _generate_dynamics(
        self,
        x_t,
        t,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        return self.reverse_fn(x_t, t * self.time_scale, *args_conditionals, **kwargs_conditionals)

    def _log_p0(self, x0):
        x0 = self._tree_flatten(x0)
        inside_exp = -(x0**2).sum(dim=1) / 2
        return inside_exp - math.log(2 * math.pi) / 2 * x0.shape[1]

    def log_likelihood(
        self,
        x1,
        solver=None,
        steps=None,
        z_samples=1,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        device = tree_reduce_unique(lambda tensor: tensor.device, x1)
        # device = "cuda"
        t_seq = self._prepare_t(steps).to(device)
        t_seq = 1 - t_seq  # from x1 to x0
        solver = self._solver if solver is None else self._get_solver(solver)[1]

        x_0 = solver.solve(
            partial(self._log_likelihood_dynamics, device=device, z_samples=z_samples),
            {"x": x1, "log_p": 0.0},
            t_seq,
            *args_conditionals,
            **kwargs_conditionals,
        )

        log_p1 = x_0["log_p"] + self._log_p0(x_0["x"])

        return log_p1

    def _log_likelihood_dynamics(
        self,
        state,
        t,
        device,
        z_samples,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        t = torch.tensor([t * self.time_scale], device=device, dtype=torch.float32)
        x_t = state["x"]

        with torch.set_grad_enabled(True):
            tree_tensor_map(lambda x,: x.requires_grad_(True), x_t)
            velocity = self.reverse_fn(
                x_t,
                t,
                *args_conditionals,
                **kwargs_conditionals,
            )

            # compute the divergence estimate
            div = self._compute_hutchinson_divergence(velocity, x_t, z_samples)

        tree_tensor_map(lambda x,: x.requires_grad_(False), x_t)
        velocity = tree_tensor_map(lambda x: x.detach(), velocity)

        return {"x": velocity, "log_p": div.detach()}

    def _tree_flatten(self, tree):
        flat_x = tree_tensor_map(lambda x: x.flatten(start_dim=1), tree)
        flat_x, _ = optree.tree_flatten(
            flat_x,
            is_leaf=lambda x: isinstance(x, torch.Tensor),
        )
        flat_x = torch.cat(flat_x, dim=1)
        return flat_x

    def _compute_hutchinson_divergence(self, velocity, x_t, z_samples):
        flat_velocity = self._tree_flatten(velocity)
        flat_velocity = flat_velocity.unsqueeze(-1)

        z = torch.randn(
            flat_velocity.shape[:-1] + (z_samples,),
            dtype=flat_velocity.dtype,
            device=flat_velocity.device,
        )
        z = z < 0
        z = z * 2.0 - 1.0
        z = z / math.sqrt(z_samples)

        # compute Hutchinson divergence estimator E[z^T D_x(vt) z] = E[D_x(z^T vt) z)]
        vt_dot_z = torch.einsum("ijk,ijk->ik", flat_velocity, z)
        grad_vt_dot_z = [
            gradient(vt_dot_z[..., i], x_t, create_graph=(z_samples > 1))
            for i in range(z_samples)
        ]
        grad_vt_dot_z = [self._tree_flatten(g) for g in grad_vt_dot_z]
        grad_vt_dot_z = torch.stack(grad_vt_dot_z, dim=-1)
        div = torch.einsum("ijk,ijk->i", grad_vt_dot_z, z)
        return div


def _get_device(x):
    device = tree_reduce_unique(lambda tensor: tensor.device, x)
    return device


class ConditionalFlowMatching(FlowMatching):
    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq = self._prepare_t().to(x_device)

        noise_override = None
        if "noise_override" in kwargs_conditionals:
            noise_override = kwargs_conditionals["noise_override"]
            del kwargs_conditionals["noise_override"]
            if noise_override is not None:
                if type(x_0) == dict:
                    x_0.update(noise_override)
                else:
                    x_0 = noise_override

        for x_t, t in self._solver.solve_iter(
            self._generate_dynamics,
            x_0,
            t_seq,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            if noise_override is not None:
                if type(noise_override) == dict:
                    x_t.update(noise_override)
                else:
                    x_t = noise_override
            yield t, x_t, ()
