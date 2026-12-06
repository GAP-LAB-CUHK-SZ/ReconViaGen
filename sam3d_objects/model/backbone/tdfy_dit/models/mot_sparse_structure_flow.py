# Copyright (c) Meta Platforms, Inc. and affiliates.
from functools import partial
from typing import *
from torch.utils import _pytree
import torch
import torch.nn as nn
from ..modules.utils import convert_module_to_f16, convert_module_to_f32
from collections import namedtuple
from ..modules.utils import FP16_TYPE
from ..modules.transformer import (
    MOTModulatedTransformerCrossBlock,
    ModulatedTransformerCrossBlock,
    ModulatedTransformerCrossBlock_woT
)
from sam3d_objects.data.utils import (
    tree_reduce_unique,
)
from .timestep_embedder import TimestepEmbedder
from omegaconf import OmegaConf

class SparseStructureFlowModel(nn.Module):
    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        cond_channels: int,
        out_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        share_mod: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        freeze_shared_parameters: bool = False,
        is_shortcut_model: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_channels = cond_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.dtype = FP16_TYPE if use_fp16 else torch.float32
        self.is_shortcut_model = is_shortcut_model
        if is_shortcut_model:
            self.d_embedder = TimestepEmbedder(model_channels) # for shortcut model

        self.t_embedder = TimestepEmbedder(model_channels, freeze=freeze_shared_parameters)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(), nn.Linear(model_channels, 6 * model_channels, bias=True)
            )

        self.blocks = nn.ModuleList(
            [
                MOTModulatedTransformerCrossBlock(
                    model_channels,
                    cond_channels,
                    num_heads=self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode="full",
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    share_mod=share_mod,
                    qk_rms_norm=self.qk_rms_norm,
                    qk_rms_norm_cross=self.qk_rms_norm_cross,
                    latent_names=self.latent_names,
                    freeze_shared_parameters=freeze_shared_parameters
                )
                for _ in range(num_blocks)
            ]
        )

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.blocks.apply(convert_module_to_f32)

    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # zero init like controlnet, for MLP should only zero 
        # the weight of the last layer only
        if self.is_shortcut_model:
            nn.init.constant_(self.d_embedder.mlp[2].weight, 0)

        # Zero-out adaLN modulation layers in DiT blocks:
        if self.share_mod:
            nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
        else:
            for block in self.blocks:
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

    def _cast_type(self, x, dtype):
        return x.type(dtype)

    def forward(
        self,
        h: Dict,
        t: torch.Tensor,
        cond: torch.Tensor,
        d: torch.Tensor = None,
    ) -> torch.Tensor:
        t_emb = self.t_embedder(t)
        if d is not None:
            d_emb = self.d_embedder(d)
            t_emb = t_emb + d_emb
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)

        input_dtype = tree_reduce_unique(lambda tensor: tensor.dtype, h)
        t_emb = t_emb.type(self.dtype)
        pose_modalities = getattr(self, 'pose_noise_time_modalities', ())
        if pose_modalities:
            # The merged pose branch uses the pretrained noise-end embedding.
            # Keep shape's original t/d path unchanged.
            # pose_time_scaled (already multiplied by time_scale) lets the pose branch
            # run its own ODE while shape stays at its terminal time; None = noise end.
            override = getattr(self, 'pose_time_scaled', None)
            pose_t = (torch.zeros_like(t) if override is None
                      else torch.as_tensor(override, device=t.device, dtype=t.dtype).expand_as(t))
            pose_emb = self.t_embedder(pose_t)
            # Legacy routed checkpoints omitted d here even when the shape path
            # received d=0. Opt in for a new, explicitly identified protocol.
            if d is not None and getattr(self, 'pose_include_d', False):
                pose_emb = pose_emb + d_emb
            if self.share_mod:
                pose_emb = self.adaLN_modulation(pose_emb)
            pose_emb = pose_emb.type(self.dtype)
            t_emb = {name: t_emb if name == 'shape' else pose_emb for name in h}
        h = _pytree.tree_map(
            partial(self._cast_type, dtype=self.dtype),
            h,
        )
        if isinstance(cond, list):
            cond = [c.type(self.dtype) for c in cond]
        else:
            cond = cond.type(self.dtype)

        for block in self.blocks:
            h = block(h, t_emb, cond)

        h = _pytree.tree_map(
            partial(self._cast_type, dtype=input_dtype),
            h,
        )

        return h


class SparseStructureFlowTdfyWrapper(SparseStructureFlowModel):
    def __init__(
        self,
        latent_mapping: dict,
        latent_share_transformer: dict = {},
        *args,
        predict_confidence: bool = False,
        **kwargs,
    ):
        condition_embedder = kwargs.pop("condition_embedder", None)
        # if enabled, model will record the condition_shape in one run and uses zeros for all that afterwards
        force_zeros_cond = kwargs.pop("force_zeros_cond", False)
        # backward compatible to models trained before PR #87
        kwargs.pop("shape_attend_pose", None)
        merge_latent_names = [i for _, v in latent_share_transformer.items() for i in v]
        self.latent_names = [
            latent_name
            for latent_name in list(latent_mapping.keys())
            if latent_name not in merge_latent_names
        ] + list(latent_share_transformer.keys())
        super().__init__(*args, **kwargs)
        if condition_embedder is not None:
            self.condition_embedder = condition_embedder
        else:
            self.condition_embedder = lambda x: x
        self.force_zeros_cond = force_zeros_cond
        self.latent_mapping = nn.ModuleDict(latent_mapping)
        if not isinstance(latent_share_transformer, dict):
            self.latent_share_transformer = OmegaConf.to_container(latent_share_transformer)
        else:
            self.latent_share_transformer = latent_share_transformer
        self.input_latent_mappings = list(self.latent_mapping.keys())
        self.confidence_pose_names = tuple(
            name for name in self.input_latent_mappings
            if name in {"6drotation_normalized", "translation", "scale", "translation_scale"}
        )
        if predict_confidence and not self.confidence_pose_names:
            raise ValueError("confidence head requires Pose output tokens")
        # Auxiliary output, deliberately not a new flow/latent modality.
        self.confidence_head = nn.Linear(self.model_channels, 1) if predict_confidence else None

    def forward(
        self,
        latents_dict: dict,
        t: torch.Tensor,
        *condition_args,
        return_confidence_logits: bool = False,
        **condition_kwargs,
    ) -> dict:
        if return_confidence_logits and self.confidence_head is None:
            raise ValueError("initialize the backbone with predict_confidence=True")
        d = condition_kwargs.pop("d", None)
            
        cfg_activate = condition_kwargs.pop("cfg", False)
        if self.force_zeros_cond and cfg_activate:
            cond = self.condition_embedder(*condition_args, **condition_kwargs)
            if isinstance(cond, list):
                cond = [c * 0 for c in cond]
            else:
                cond = cond * 0
        else:
            cond = self.condition_embedder(*condition_args, **condition_kwargs)

        # concatenate input
        latent_dict = self.project_input(latents_dict)
        output = super().forward(latent_dict, t, cond, d)

        # split input to multiple output modalities
        output_latents = self.project_output(output, return_confidence_logits=return_confidence_logits)

        return output_latents

    def project_input(
        self,
        latents_dict: Dict,
    ) -> Dict:
        # concatenate input from multiple modalities
        latent_dict = {}
        for latent_name in self.input_latent_mappings:
            assert (
                latent_name in latents_dict
            ), f"'{latent_name}' not found in latents_dict"
            latent_input = latents_dict[latent_name]
            x = self.latent_mapping[latent_name].to_input(latent_input)
            latent_dict[latent_name] = x

        latent_dict = self.merge_latent_share_transformer(latent_dict)
        return latent_dict

    def project_output(self, output: Dict, return_confidence_logits: bool = False) -> Dict:
        output = self.split_latent_share_transformer(output)
        output_latents = {}
        for latent_name in self.input_latent_mappings:
            latent = self.latent_mapping[latent_name].to_output(output[latent_name])
            output_latents[latent_name] = latent

        if return_confidence_logits:
            if self.confidence_head is None:
                raise ValueError("initialize the backbone with predict_confidence=True")
            # The existing Pose branch has several tokens for one object.
            # Mean pooling adds no parameters; the only new layer is Linear(C, 1).
            pose_tokens = torch.cat([output[name] for name in self.confidence_pose_names], dim=1)
            # Same parameter-free normalization as Latent.to_output's Pose heads.
            normed = torch.nn.functional.layer_norm(pose_tokens, pose_tokens.shape[-1:])
            # [2026-09-27] confidence_pool。默认 'mean' = 本文件提交时的行为（及其测试）。
            # 'concat' 的理由：每个 pose 模态只有 1 个 token，四个 token 语义完全不同
            # （rotation / scale / translation / translation_scale）。mean 之后再线性
            # 等价于强制四个 token 共用同一个权重向量 w：
            #     w·(h1+h2+h3+h4)/4
            # 而 concat 是 w1·h1 + w2·h2 + w3·h3 + w4·h4，mean 只是它 w1=w2=w3=w4 的特例。
            # pose 的输出本身就是逐模态不同权重的线性读出（out_layer 各自 6/3/3/1 × 1024），
            # 所以 concat 头能复现"从 13 维 pose 输出预测质量"，**mean 头连复现都做不到**。
            # 代价只有 3072 个参数。
            if getattr(self, "confidence_pool", "mean") == "concat":
                pose_features = normed.flatten(1)
            else:
                pose_features = normed.mean(dim=1)
            # [2026-09-27] confidence_detach：把头做成**纯读出**，梯度不回流到 pose 分支。
            # 默认 False = 保持本文件提交时的行为（及 tests/test_pose_confidence_head.py）。
            # 训练 run 打开它，理由：这个分数是拿去算 mAP 的，不该顺带改动位姿；
            # 开着才能与不带头的对照保持单变量。要不要让 BCE 也训位姿是另一个实验。
            if getattr(self, "confidence_detach", False):
                pose_features = pose_features.detach()
            output_latents["confidence_logits"] = self.confidence_head(pose_features)

        return output_latents

    def merge_latent_share_transformer(self, latent_dict):
        visited_latent_names = set()
        return_dict = {}
        for merged_name, latent_names in self.latent_share_transformer.items():
            tensors = []
            for latent_name in latent_names:
                visited_latent_names.add(latent_name)
                tensors.append(latent_dict[latent_name])
            tensors = torch.cat(tensors, dim=1)
            return_dict[merged_name] = tensors

        for latent_name in latent_dict:
            if latent_name not in visited_latent_names:
                return_dict[latent_name] = latent_dict[latent_name]

        return return_dict

    def split_latent_share_transformer(self, output_latents):
        return_dict = {}
        visited_latent_names = set()
        for merged_name, latent_names in self.latent_share_transformer.items():
            start = 0
            visited_latent_names.add(merged_name)
            tensors = output_latents[merged_name]
            for latent_name in latent_names:
                token_len = self.latent_mapping[latent_name].pos_emb.shape[0]
                latent = tensors[:, start : start + token_len]
                return_dict[latent_name] = latent
                start += token_len

        for latent_name in output_latents:
            if latent_name not in visited_latent_names:
                return_dict[latent_name] = output_latents[latent_name]

        return return_dict

class ModulatedMultiViewCond(nn.Module):
    """
    Transformer cross-attention block (MSA + MCA + FFN) with adaptive layer norm conditioning.
    """
    def __init__(
        self,
        channels: int,
        ctx_channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_mode: Literal["full", "windowed"] = "full",
        window_size: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        qkv_bias: bool = True,
        share_mod: bool = False,
        num_init_tokens: int = 4096,
        dtype: Optional[torch.dtype] = torch.float32,
        use_fp16: bool = False,
    ):
        super().__init__()
        self.cond_blocks = nn.ModuleList([
            ModulatedTransformerCrossBlock_woT(
                channels,
                ctx_channels,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                attn_mode=attn_mode,
                use_checkpoint=use_checkpoint,
                use_rope=use_rope,
                share_mod=share_mod,
                qk_rms_norm=qk_rms_norm,
                qk_rms_norm_cross=qk_rms_norm_cross,
            )
            for _ in range(4)
        ])
        self.use_fp16 = use_fp16
        if use_fp16:
            self.dtype = torch.float16
        else:
            self.dtype = dtype
        self.multiview_cond_tokens = nn.Parameter(torch.randn(1, num_init_tokens, channels).to(dtype))
        nn.init.normal_(self.multiview_cond_tokens, std=1e-6)
        if use_fp16:
            self.convert_to_fp16()


    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.use_fp16 = True
        self.dtype = torch.float16
        self.cond_blocks.apply(convert_module_to_f16)
        self.multiview_cond_tokens = nn.Parameter(self.multiview_cond_tokens.data.to(self.dtype))
    def forward(self, condition: torch.Tensor):
        b = condition.shape[0]
        cond = self.multiview_cond_tokens.repeat(b, 1, 1)
        x = condition.view(b, -1, 3072)
        for block in self.cond_blocks:
            cond = block(cond, x)
        return cond
