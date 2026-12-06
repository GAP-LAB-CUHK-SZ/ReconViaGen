# Copyright (c) Meta Platforms, Inc. and affiliates.
from typing import Union, Optional
from copy import deepcopy
import numpy as np
import torch
from tqdm import tqdm
import torchvision
from loguru import logger
from PIL import Image

from pytorch3d.renderer import look_at_view_transform
from pytorch3d.transforms import Transform3d

from sam3d_objects.model.backbone.dit.embedder.pointmap import PointPatchEmbed
from sam3d_objects.pipeline.training_pipeline import TrainingPipeline
from sam3d_objects.data.dataset.tdfy.img_and_mask_transforms import (
    get_mask,
)
from sam3d_objects.model.backbone.tdfy_dit.models.mot_sparse_structure_flow import (
    ModulatedMultiViewCond
)
from sam3d_objects.model.backbone.tdfy_dit.models.sparse_structure_vae_xyz import (
    SparseStructureEncoderXYZ,
    SparseStructureDecoderXYZ,
)
from sam3d_objects.data.dataset.tdfy.transforms_3d import (
    DecomposedTransform,
)
from sam3d_objects.pipeline.utils.pointmap import infer_intrinsics_from_pointmap
from sam3d_objects.pipeline.inference_utils import o3d_plane_estimation, estimate_plane_area
from pointmap_normalization import compute_object_centric_ssi_stats, compute_visible_extent
from sam3d_objects.model.layers.llama3.ff import FeedForward
import math
import random

def camera_to_pytorch3d_camera(device="cpu") -> DecomposedTransform:
    """
    R3 camera space --> PyTorch3D camera space
    Also needed for pointmaps
    """
    r3_to_p3d_R, r3_to_p3d_T = look_at_view_transform(
        eye=np.array([[0, 0, -1]]),
        at=np.array([[0, 0, 0]]),
        up=np.array([[0, -1, 0]]),
        device=device,
    )
    return DecomposedTransform(
        rotation=r3_to_p3d_R,
        translation=r3_to_p3d_T,
        scale=torch.tensor(1.0, dtype=r3_to_p3d_R.dtype, device=device),
    )


def recursive_fn_factory(fn):
    def recursive_fn(b):
        if isinstance(b, dict):
            return {k: recursive_fn(b[k]) for k in b}
        if isinstance(b, list):
            return [recursive_fn(t) for t in b]
        if isinstance(b, tuple):
            return tuple(recursive_fn(t) for t in b)
        if isinstance(b, torch.Tensor):
            return fn(b)
        # Yes, writing out an explicit white list of
        # trivial types is tedious, but so are bugs that
        # come from not applying fn, when expected to have
        # applied it.
        if b is None:
            return b
        trivial_types = [bool, int, float]
        for t in trivial_types:
            if isinstance(b, t):
                return b
        raise TypeError(f"Unexpected type {type(b)}")

    return recursive_fn


recursive_contiguous = recursive_fn_factory(lambda x: x.contiguous())
recursive_clone = recursive_fn_factory(torch.clone)


def compile_wrapper(
    fn, *, mode="max-autotune", fullgraph=True, dynamic=False, name=None
):
    compiled_fn = torch.compile(fn, mode=mode, fullgraph=fullgraph, dynamic=dynamic)

    def compiled_fn_wrapper(*args, **kwargs):
        with torch.autograd.profiler.record_function(
            f"compiled {fn}" if name is None else name
        ):
            cont_args = recursive_contiguous(args)
            cont_kwargs = recursive_contiguous(kwargs)
            result = compiled_fn(*cont_args, **cont_kwargs)
            cloned_result = recursive_clone(result)
            return cloned_result

    return compiled_fn_wrapper

class TrainingSSPipeline(TrainingPipeline):

    def __init__(
        self, *args, depth_model, layout_post_optimization_method=None, clip_pointmap_beyond_scale=None, **kwargs
    ):
        self.depth_model = depth_model
        self.layout_post_optimization_method = layout_post_optimization_method
        self.clip_pointmap_beyond_scale = clip_pointmap_beyond_scale
        super().__init__(*args, **kwargs)
        for key in ['slat_generator', 'slat_decoder_gs', 'slat_decoder_gs_4', 
                    'slat_decoder_mesh']:
            if key in self.models:
                del self.models[key]
        for key in ["slat_condition_embedder"]:
            if key in self.condition_embedders:
                del self.condition_embedders[key]

    def to(self, device: torch.device = None, dtype: torch.dtype = None) -> None:
        for model in self.models.values():
            if dtype is not None and device is not None:
                model.to(device, dtype)
            elif device is not None:
                model.to(device)
            elif dtype is not None:
                model.type(dtype)

        for model in self.condition_embedders.values():
            if dtype is not None and device is not None:
                model.to(device, dtype)
            elif device is not None:
                model.to(device)
            elif dtype is not None:
                model.type(dtype)
        
        if dtype is not None and device is not None:
            self.depth_model.model.to(device, dtype)
        elif device is not None:
            self.depth_model.model.to(device)
        elif dtype is not None:
            self.depth_model.model.type(dtype)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _clip_pointmap(self, pointmap: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.clip_pointmap_beyond_scale is None:
            return pointmap

        pointmap_size = (pointmap.shape[1], pointmap.shape[2])
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        mask_resized = torchvision.transforms.functional.resize(
            mask, pointmap_size,
            interpolation=torchvision.transforms.InterpolationMode.NEAREST
        )

        # bs, h, w, _ = pointmap.shape
        pointmap_flat = pointmap
        # Get valid points from the mask
        mask_bool = mask_resized[:,0] > 0.5
        mask_points = pointmap_flat[mask_bool]
        mask_distance = mask_points.nanmedian(dim=-1).values[-1]
        logger.info(f"mask_distance: {mask_distance}")
        pointmap_clipped_flat = torch.where(
            pointmap_flat[2, ...].abs() > self.clip_pointmap_beyond_scale * mask_distance,
            torch.full_like(pointmap_flat, float('nan')),
            pointmap_flat
        )
        pointmap_clipped = pointmap_clipped_flat.reshape(pointmap.shape)
        return pointmap_clipped

    def compute_pointmap(self, image, pointmap=None):
        loaded_image = image
        loaded_mask = loaded_image[:, 3]
        loaded_image = loaded_image.contiguous()[:, :3]

        if pointmap is None:
            with torch.no_grad():
                with torch.autocast(device_type=str(loaded_image.device), dtype=self.dtype):
                    output = self.depth_model(loaded_image)
            pointmaps = output["pointmaps"]
            camera_convention_transform = (
                Transform3d()
                .rotate(camera_to_pytorch3d_camera(device=self.device).rotation)
                .to(self.device)
            )
            bs, h, w, _ = pointmaps.shape
            points_tensor = camera_convention_transform.transform_points(pointmaps.reshape(bs, -1, 3)).reshape(bs, h, w, 3)
            intrinsics = output.get("intrinsics", None)
        else:
            output = {}
            points_tensor = pointmap.to(self.device)
            if loaded_image.shape != points_tensor.shape:
                # Interpolate points_tensor to match loaded_image size
                # loaded_image has shape [3, H, W], we need H and W
                points_tensor = torch.nn.functional.interpolate(
                    points_tensor.permute(2, 0, 1).unsqueeze(0),
                    size=(loaded_image.shape[1], loaded_image.shape[2]),
                    mode="nearest",
                ).squeeze(0).permute(1, 2, 0)
            intrinsics = None

        # points_tensor = points_tensor.permute(0, 3, 1, 2)
        points_tensor = self._clip_pointmap(points_tensor, loaded_mask).permute(0,3,1,2)
        
        # Prepare the point map tensor
        point_map_tensor = {
            "pointmap": points_tensor,
            "pts_color": loaded_image,
        }

        # If depth model doesn't provide intrinsics, infer them
        if intrinsics is None:
            intrinsics_result = infer_intrinsics_from_pointmap(
                points_tensor.permute(1, 2, 0), device=self.device
            )
            point_map_tensor["intrinsics"] = intrinsics_result["intrinsics"]

        return point_map_tensor

    def preprocess_image(
        self,
        image: Union[Image.Image, np.ndarray],
        preprocessor,
        pointmap=None,
    ) -> torch.Tensor:
        # canonical type is numpy

        assert image.ndim == 4  # no batch dimension as of now
        assert image.shape[1] == 4  # rgba format
        # assert image.dtype == np.uint8  # [0,255] range

        rgba_image = image
        rgba_image = rgba_image.contiguous()
        rgb_image = rgba_image[:, :3]
        rgb_image_mask = get_mask(rgba_image, None, "ALPHA_CHANNEL")

        rgb_image, rgb_image_mask, pointmap = list(rgb_image.unbind(dim=0)), list(rgb_image_mask.unbind(dim=0)), list(pointmap.unbind(dim=0))
        masks = []
        images = []
        rgb_images = []
        rgb_image_masks = []
        if pointmap is not None and preprocessor.pointmap_transform != (None,):
            pointmaps = []
            rgb_pointmaps = []
            pointmap_scales = []
            pointmap_shifts = []
            rgb_pointmap_scales = []
            rgb_pointmap_shifts = []
        
        for i in range(len(rgb_image)):
            preprocessor_return_dict = preprocessor._process_image_mask_pointmap_mess(
                rgb_image[i], rgb_image_mask[i], pointmap[i]
            )
            masks.append(preprocessor_return_dict["mask"])
            images.append(preprocessor_return_dict["image"])
            rgb_images.append(preprocessor_return_dict["rgb_image"])
            rgb_image_masks.append(preprocessor_return_dict["rgb_image_mask"])
            if pointmap is not None and preprocessor.pointmap_transform != (None,):
                pointmaps.append(preprocessor_return_dict["pointmap"])
                rgb_pointmaps.append(preprocessor_return_dict["rgb_pointmap"])
                pointmap_scales.append(preprocessor_return_dict["pointmap_scale"])
                pointmap_shifts.append(preprocessor_return_dict["pointmap_shift"])
                rgb_pointmap_scales.append(preprocessor_return_dict["rgb_pointmap_scale"])
                rgb_pointmap_shifts.append(preprocessor_return_dict["rgb_pointmap_shift"])
        # Put in a for loop?
        item = {
            "mask": torch.stack(masks, dim=0).to(self.device),
            "image": torch.stack(images, dim=0).to(self.device),
            "rgb_image": torch.stack(rgb_images, dim=0).to(self.device),
            "rgb_image_mask": torch.stack(rgb_image_masks, dim=0).to(self.device),
        }

        if pointmap is not None and preprocessor.pointmap_transform != (None,):
            item["pointmap"] = torch.stack(pointmaps, dim=0).to(self.device)
            item["rgb_pointmap"] = torch.stack(rgb_pointmaps, dim=0).to(self.device)
            item["pointmap_scale"] = torch.stack(pointmap_scales, dim=0).to(self.device)
            item["pointmap_shift"] = torch.stack(pointmap_shifts, dim=0).to(self.device)
            item["rgb_pointmap_scale"] = torch.stack(rgb_pointmap_scales, dim=0).to(self.device)
            item["rgb_pointmap_shift"] = torch.stack(rgb_pointmap_shifts, dim=0).to(self.device)

        return item

    def get_input(self, batch):
        pointmap_dict = self.compute_pointmap(batch['image'], None)
        pointmap = pointmap_dict["pointmap"] # B, 3, H, W
        # pts = type(self)._down_sample_img(pointmap)
        # pts_colors = type(self)._down_sample_img(pointmap_dict["pts_color"])

        ss_input_dict = self.preprocess_image(
            batch['image'], self.ss_preprocessor, pointmap=pointmap
        )
        
        # ss_generator = self.models["ss_generator"]
        # ss_decoder = self.models["ss_decoder"]
        # image = ss_input_dict["image"]
        # bs = image.shape[0]
        # latent_shape_dict = {
        #     k: (bs,) + (v.pos_emb.shape[0], v.input_layer.in_features)
        #     for k, v in ss_generator.reverse_fn.backbone.latent_mapping.items()
        # }
        condition_args, condition_kwargs = self.get_condition_input(
            self.condition_embedders["ss_condition_embedder"],
            ss_input_dict,
            self.ss_condition_input_mapping,
        )
        return condition_args, condition_kwargs
        

    def training_step(self, batch, batch_idx):
        condition_args, condition_kwargs = self.get_input(batch)
        x1 = batch['gt_latent']
        total_loss, detail_losses = self.models['ss_generator'].loss(x1, *condition_args, **condition_kwargs)
        self.log('train_loss', total_loss, prog_bar=True)
        return total_loss
    
    def validation_step(self, batch, batch_idx):
        condition_args, condition_kwargs = self.get_input(batch)
        x1 = batch['gt_latent']
        total_loss, detail_losses = self.models['ss_generator'].loss(x1, *condition_args, **condition_kwargs)
        self.log('train_loss', total_loss, prog_bar=True)
        return total_loss
    
    def configure_optimizers(self):
        params = [p for p in self.models['ss_generator'].parameters() if p.requires_grad]
        # params = list(self.models['ss_generator'].parameters())
        opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.0)
        return opt
    
class TrainingPartSSPipeline(TrainingPipeline):

    def __init__(
        self, *args, depth_model, layout_post_optimization_method=None, clip_pointmap_beyond_scale=None, **kwargs
    ):
        self.depth_model = depth_model
        self.layout_post_optimization_method = layout_post_optimization_method
        self.clip_pointmap_beyond_scale = clip_pointmap_beyond_scale
        super().__init__(*args, **kwargs)
        for key in ['slat_generator', 'slat_decoder_gs', 'slat_decoder_gs_4', 
                    'slat_decoder_mesh']:
            if key in self.models:
                del self.models[key]
        for key in ["slat_condition_embedder"]:
            if key in self.condition_embedders:
                del self.condition_embedders[key]
        del self.depth_model
        self.models['ss_condition_embedder'] = deepcopy(self.condition_embedders['ss_condition_embedder'])
        del self.condition_embedders['ss_condition_embedder']
        self.models["global_ss_condition_embedder"] = torch.nn.Sequential(
            torch.nn.Linear(8, 1024),
            torch.nn.LayerNorm(1024),
            FeedForward(1024, 4096, 1024)
            ).to(self.device)
        self.models['ss_encoder_xyz'] = SparseStructureEncoderXYZ(
            in_channels=3,
            latent_channels=8,
            num_res_blocks=2,
            num_res_blocks_middle=2,
            channels=[32, 128, 512],
            # use_fp16=True
        ).to(self.device)
        # self.models['ss_decoder_xyz'] = SparseStructureDecoderXYZ(
        #     out_channels=3,
        #     latent_channels=8,
        #     num_res_blocks=2,
        #     num_res_blocks_middle=2,
        #     channels=[512, 128, 32],
        # ).to(self.device)
        # self.models['3d_pos_embedding'] = torch.nn.Parameter(
        #     torch.randn(16, 16, 16, 1024)
        # )
        # del self.condition_embedders["ss_condition_embedder"].projection_nets[2]
        # del self.condition_embedders["ss_condition_embedder"].module_list[2]

    def to(self, device: torch.device = None, dtype: torch.dtype = None) -> None:
        for model in self.models.values():
            if dtype is not None and device is not None:
                model.to(device, dtype)
            elif device is not None:
                model.to(device)
            elif dtype is not None:
                model.type(dtype)

        for model in self.condition_embedders.values():
            if dtype is not None and device is not None:
                model.to(device, dtype)
            elif device is not None:
                model.to(device)
            elif dtype is not None:
                model.type(dtype)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _clip_pointmap(self, pointmap: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.clip_pointmap_beyond_scale is None:
            return pointmap

        pointmap_size = (pointmap.shape[1], pointmap.shape[2])
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        mask_resized = torchvision.transforms.functional.resize(
            mask, pointmap_size,
            interpolation=torchvision.transforms.InterpolationMode.NEAREST
        )

        # bs, h, w, _ = pointmap.shape
        pointmap_flat = pointmap
        # Get valid points from the mask
        mask_bool = mask_resized[:,0] > 0.5
        mask_points = pointmap_flat[mask_bool]
        mask_distance = mask_points.nanmedian(dim=-1).values[-1]
        logger.info(f"mask_distance: {mask_distance}")
        pointmap_clipped_flat = torch.where(
            pointmap_flat[2, ...].abs() > self.clip_pointmap_beyond_scale * mask_distance,
            torch.full_like(pointmap_flat, float('nan')),
            pointmap_flat
        )
        pointmap_clipped = pointmap_clipped_flat.reshape(pointmap.shape)
        return pointmap_clipped

    def preprocess_image(
        self,
        image: Union[Image.Image, np.ndarray],
        preprocessor,
        pointmap=None,
        normalize_pointmap=False,
    ) -> torch.Tensor:
        # canonical type is numpy

        assert image.ndim == 4  # no batch dimension as of now
        assert image.shape[1] == 4  # rgba format
        # assert image.dtype == np.uint8  # [0,255] range

        rgba_image = image
        rgba_image = rgba_image.contiguous()
        rgb_image = rgba_image[:, :3]
        rgb_image_mask = get_mask(rgba_image, None, "ALPHA_CHANNEL")

        rgb_image, rgb_image_mask, pointmap = list(rgb_image.unbind(dim=0)), list(rgb_image_mask.unbind(dim=0)), list(pointmap.unbind(dim=0))
        masks = []
        images = []
        rgb_images = []
        rgb_image_masks = []
        if pointmap is not None and preprocessor.pointmap_transform != (None,):
            pointmaps = []
            rgb_pointmaps = []
            pointmap_scales = []
            pointmap_shifts = []
            rgb_pointmap_scales = []
            rgb_pointmap_shifts = []
        
        for i in range(len(rgb_image)):
            preprocessor_return_dict = preprocessor._process_image_mask_pointmap_mess(
                rgb_image[i], rgb_image_mask[i], pointmap[i], normalize_pointmap=normalize_pointmap
            )
            masks.append(preprocessor_return_dict["mask"])
            images.append(preprocessor_return_dict["image"])
            rgb_images.append(preprocessor_return_dict["rgb_image"])
            rgb_image_masks.append(preprocessor_return_dict["rgb_image_mask"])
            if pointmap is not None and preprocessor.pointmap_transform != (None,):
                pointmaps.append(preprocessor_return_dict["pointmap"])
                rgb_pointmaps.append(preprocessor_return_dict["rgb_pointmap"])
                pointmap_scales.append(preprocessor_return_dict["pointmap_scale"])
                pointmap_shifts.append(preprocessor_return_dict["pointmap_shift"])
                rgb_pointmap_scales.append(preprocessor_return_dict["rgb_pointmap_scale"])
                rgb_pointmap_shifts.append(preprocessor_return_dict["rgb_pointmap_shift"])
        # Put in a for loop?
        item = {
            "mask": torch.stack(masks, dim=0).to(self.device),
            "image": torch.stack(images, dim=0).to(self.device),
            "rgb_image": torch.stack(rgb_images, dim=0).to(self.device),
            "rgb_image_mask": torch.stack(rgb_image_masks, dim=0).to(self.device),
        }

        if pointmap is not None and preprocessor.pointmap_transform != (None,):
            item["pointmap"] = torch.stack(pointmaps, dim=0).to(self.device)
            item["rgb_pointmap"] = torch.stack(rgb_pointmaps, dim=0).to(self.device)
            item["pointmap_scale"] = torch.stack(pointmap_scales, dim=0).to(self.device)
            item["pointmap_shift"] = torch.stack(pointmap_shifts, dim=0).to(self.device)
            item["rgb_pointmap_scale"] = torch.stack(rgb_pointmap_scales, dim=0).to(self.device)
            item["rgb_pointmap_shift"] = torch.stack(rgb_pointmap_shifts, dim=0).to(self.device)

        return item

    def get_input(self, batch):
        pointmap = batch["point_map"]
        # pts = type(self)._down_sample_img(pointmap)
        # pts_colors = type(self)._down_sample_img(pointmap_dict["pts_color"])

        ss_input_dict = self.preprocess_image(
            batch['image'], self.ss_preprocessor, pointmap=pointmap
        )
        
        # ss_generator = self.models["ss_generator"]
        # ss_decoder = self.models["ss_decoder"]
        # image = ss_input_dict["image"]
        # bs = image.shape[0]
        # latent_shape_dict = {
        #     k: (bs,) + (v.pos_emb.shape[0], v.input_layer.in_features)
        #     for k, v in ss_generator.reverse_fn.backbone.latent_mapping.items()
        # }
        condition_args, condition_kwargs = self.get_condition_input(
            # self.condition_embedders["ss_condition_embedder"],
            self.models['ss_condition_embedder'],
            ss_input_dict,
            self.ss_condition_input_mapping,
        )
        condition_args = self._post_process_condition_args(condition_args)
        with torch.no_grad():
            gt_part_ss_occ = self.models['ss_encoder'](batch['part_ss'])['z'].reshape(batch['part_ss'].shape[0], 8, 4096).permute(0, 2, 1)
        xyz_list = []
        resolution = 64
        for i in range(gt_part_ss_occ.shape[0]):

            coords = torch.nonzero(batch['part_ss'][i, 0], as_tuple=False)
            xyz = coords / (resolution - 1) - 0.5
            xyz = xyz / batch['part_scale'][i] + batch['part_translation'][i][None]
            xyz_ss = torch.zeros(3, resolution, resolution, resolution, dtype=torch.float32).to(gt_part_ss_occ.device)
            xyz_ss[:,coords[:, 0], coords[:, 1], coords[:, 2]] = xyz.t()
            xyz_list.append(xyz_ss.unsqueeze(0))
        xyz_list = torch.cat(xyz_list, dim=0)
        with torch.no_grad():
            gt_part_ss_xyz = self.models['ss_encoder_xyz'](xyz_list).reshape(batch['part_ss'].shape[0], 8, 4096).permute(0, 2, 1)

        gt_part_ss_latent = torch.cat([gt_part_ss_occ, gt_part_ss_xyz], dim=-1)
        cond_global_ss = self._encode_global_ss(batch)
        condition_args = (torch.cat([condition_args[0], cond_global_ss], dim=1),)
        gt_part_scale = torch.log(batch['part_scale'])[:,None]
        gt_part_translation = batch['part_translation'][:,None]
        gt_latent = {
            '6drotation_normalized': torch.zeros(cond_global_ss.shape[0], 1, 6, device=cond_global_ss.device),
            'scale': gt_part_scale.repeat(1, 1, 3),
            'translation': gt_part_translation,
            'translation_scale': gt_part_scale,
            'shape': gt_part_ss_latent.contiguous(),
        }
        return condition_args, condition_kwargs, gt_latent

    def _post_process_condition_args(self, condition_args):
        return condition_args

    def _encode_global_ss(self, batch):
        with torch.no_grad():
            gt_global_ss_latent = self.models['ss_encoder'](batch['global_ss'])['z'].reshape(batch['part_ss'].shape[0], 8, 4096).permute(0, 2, 1)
        cond_global_ss = self.models['global_ss_condition_embedder'](gt_global_ss_latent)
        cond_global_ss = cond_global_ss + self.models['ss_condition_embedder'].idx_emb[1:2, None]
        return cond_global_ss

    def training_step(self, batch, batch_idx):
        condition_args, condition_kwargs, x1 = self.get_input(batch)
        # x1 = batch['gt_latent']
        total_loss, detail_losses = self.models['ss_generator'].loss(x1, *condition_args, **condition_kwargs)
        self.log('train_loss', total_loss, prog_bar=True)
        return total_loss

    def validation_step(self, batch, batch_idx):
        condition_args, condition_kwargs = self.get_input(batch)
        x1 = batch['gt_latent']
        total_loss, detail_losses = self.models['ss_generator'].loss(x1, *condition_args, **condition_kwargs)
        self.log('train_loss', total_loss, prog_bar=True)
        return total_loss

    def configure_optimizers(self):
        lora_params = [p for p in self.models['ss_generator'].parameters() if p.requires_grad]
        other_params = list(self.models["global_ss_condition_embedder"].parameters())  + \
                       list(self.models['ss_condition_embedder'].module_list[2].parameters()) + \
                       list(self.models['ss_condition_embedder'].projection_nets[2].parameters()) # \
                    #    + list(self.models['ss_generator'].parameters())
        params = lora_params + other_params
        # params = other_params
        opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.0)
        # opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
        return opt

class TrainingPartSSPipeline_ultrashape(TrainingPartSSPipeline):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 替换 global_ss_condition_embedder: 输入维度从 8 改为 64
        self.models["global_ss_condition_embedder"] = torch.nn.Sequential(
            torch.nn.Linear(64, 1024),
            torch.nn.LayerNorm(1024),
            FeedForward(1024, 4096, 1024)
        ).to(self.device)
        # 添加 ultrashape_vae
        from omegaconf import OmegaConf
        from sam3d_objects.utils.misc import instantiate_from_config
        config = OmegaConf.load("/root/jiahao/code/sam-3d-objects/weights/ultrashape/infer_dit_refine.yaml")
        self.models['ultrashape_vae'] = instantiate_from_config(config.model.params.vae_config)
        self.z_scale_factor = 1.0039506158752403

    def _encode_global_ss(self, batch):
        with torch.no_grad():
            gt_global_ss_latent = self.models['ultrashape_vae'].encode(batch["global_ss"], sample_posterior=True)
            gt_global_ss_latent = self.z_scale_factor * gt_global_ss_latent
        cond_global_ss = self.models['global_ss_condition_embedder'](gt_global_ss_latent)
        cond_global_ss = cond_global_ss + self.models['ss_condition_embedder'].idx_emb[1:2, None]
        return cond_global_ss

class TrainingPartSSPipeline_compress(TrainingPartSSPipeline):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 用 nn.Module 包裹 Parameter，因为 self.models 是 ModuleDict
        emb_module = torch.nn.Module()
        emb_module.weight = torch.nn.Parameter(torch.empty(1, 1024))
        torch.nn.init.normal_(emb_module.weight, mean=0.0, std=1.0 / math.sqrt(1024))
        self.models['global_ss_condition_type_emb'] = emb_module
    
    def fuse_cond(self, cond_tokens):
        cond_crop = torch.cat([
            (cond_tokens[:,0:1369] + cond_tokens[:,2740:4109] + cond_tokens[:,5480:6849]) / 3,
            (cond_tokens[:,1369:1370] + cond_tokens[:,4109:4110]) / 2
        ], dim=1)
        cond_whole = torch.cat([
            (cond_tokens[:,1370:2739] + cond_tokens[:,4110:5479] + cond_tokens[:,6849:8218]) / 3,
            (cond_tokens[:,2739:2740] + cond_tokens[:,5479:5480]) / 2
        ], dim=1)
        return torch.cat([cond_crop, cond_whole], dim=1)

    def _encode_global_ss(self, batch):
        with torch.no_grad():
            gt_global_ss_latent = self.models['ss_encoder'](batch['global_ss'])['z'].reshape(batch['part_ss'].shape[0], 8, 4096).permute(0, 2, 1)
        cond_global_ss = self.models['global_ss_condition_embedder'](gt_global_ss_latent)
        cond_global_ss = cond_global_ss + self.models['global_ss_condition_type_emb'].weight[0:1, None]
        return cond_global_ss

    def _post_process_condition_args(self, condition_args):
        return (self.fuse_cond(condition_args[0]),)

    def configure_optimizers(self):
        lora_params = [p for p in self.models['ss_generator'].parameters() if p.requires_grad]
        other_params = list(self.models["global_ss_condition_embedder"].parameters())  + \
                       list(self.models['ss_condition_embedder'].module_list[2].parameters()) + \
                       list(self.models['ss_condition_embedder'].projection_nets.parameters()) + \
                       list(self.models['global_ss_condition_type_emb'].parameters()) + \
                       list(self.models['ss_condition_embedder'].idx_emb)
                    #    + list(self.models['ss_generator'].parameters())
        # [2026-06-18 BUG-FIX] 视角嵌入(mv_view_emb / ref_src_emb)之前未进优化器 →
        # 一直是冻结随机初始值(ckpt 实测 std≈0.02 没动)。加进 other_params 才会被训练。
        # 只收 requires_grad=True 的(per_view/ref_src 模式各只用一个, 另一个无梯度会被AdamW跳过)。
        for _emb_name in ('mv_view_emb', 'ref_src_emb'):
            if hasattr(self.models['ss_condition_embedder'], _emb_name):
                _e = getattr(self.models['ss_condition_embedder'], _emb_name)
                if _e.requires_grad:
                    other_params.append(_e)
        params = lora_params + other_params
        # params = other_params
        opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.0)
        # opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
        return opt


from pose_task_loss import ROTATION_6D_MEAN, ROTATION_6D_STD



class TrainingMVSSPipeline(TrainingPipeline):

    def __init__(
        self, *args, depth_model, layout_post_optimization_method=None, clip_pointmap_beyond_scale=None, **kwargs
    ):
        self.depth_model = depth_model
        self.layout_post_optimization_method = layout_post_optimization_method
        self.clip_pointmap_beyond_scale = clip_pointmap_beyond_scale
        super().__init__(*args, **kwargs)
        for key in ['slat_generator', 'slat_decoder_gs', 'slat_decoder_gs_4', 
                    'slat_decoder_mesh']:
            if key in self.models:
                del self.models[key]
        for key in ["slat_condition_embedder"]:
            if key in self.condition_embedders:
                del self.condition_embedders[key]
        del self.depth_model
        self.models['ss_condition_embedder'] = deepcopy(self.condition_embedders['ss_condition_embedder'])
        del self.condition_embedders['ss_condition_embedder']
        # Multi-view conditioning. Two modes (see get_input / _mv_fuse):
        #   'avg'    : per-view list → DiT cross-attn 内 Σ_v cross_attn(h,ctx_v)/N 等权平均
        #              （fork 旧默认；P0-1 实测 shape 几乎不用条件、val_iou 贴地 0.05）。
        #   'concat' : 各视角 token 沿 token 维 concat 成单 context（= 官方 SAM3D 单 context
        #              cross_attn），一次 attention 内跨视角联合推理。配一组 per-view embedding
        #              区分 token 来自哪个视角（view-0 是参考帧）。这是 P2、shape 的真正杠杆。
        # 默认 concat；设 self._mv_fuse='avg' 可复现旧行为（评估旧 ckpt）。
        self._mv_fuse = 'concat'
        # per-view embedding: (max_views, 1024)，broadcast 加到该视角全部 token 上。
        # 注册在 ss_condition_embedder 上 → 自动随它进 other_params 优化 + state_dict 存取。
        _emb_dim = 1024
        _max_views = 8
        view_emb = torch.zeros(_max_views, _emb_dim)
        torch.nn.init.normal_(view_emb, std=0.02)
        self.models['ss_condition_embedder'].register_parameter(
            'mv_view_emb', torch.nn.Parameter(view_emb))
        # [2026-06-18] ref_src 视角嵌入备选: 2 个(ref=view0 参考帧 / src=其余源帧共享)。
        # 随机视角下 per-view "第几个"无稳定语义, ref/src 角色才稳定(view0是pose坐标系基准),
        # 更贴近官方 idx_emb(按角色 cropped/full 而非序号)。--view-emb ref_src 启用。
        ref_src_emb = torch.zeros(2, _emb_dim)
        torch.nn.init.normal_(ref_src_emb, std=0.02)
        self.models['ss_condition_embedder'].register_parameter(
            'ref_src_emb', torch.nn.Parameter(ref_src_emb))

        # self.models['ss_decoder_xyz'] = SparseStructureDecoderXYZ(
        #     out_channels=3,
        #     latent_channels=8,
        #     num_res_blocks=2,
        #     num_res_blocks_middle=2,
        #     channels=[512, 128, 32],
        # ).to(self.device)

    def to(self, device: torch.device = None, dtype: torch.dtype = None) -> None:
        for model in self.models.values():
            if dtype is not None and device is not None:
                model.to(device, dtype)
            elif device is not None:
                model.to(device)
            elif dtype is not None:
                model.type(dtype)

        for model in self.condition_embedders.values():
            if dtype is not None and device is not None:
                model.to(device, dtype)
            elif device is not None:
                model.to(device)
            elif dtype is not None:
                model.type(dtype)

    def _post_process_condition_args(self, condition_args):
        # Match the official SAM3D EmbedderFuser: modalities are concatenated
        # along the token dimension, while every token remains 1024 channels.
        return condition_args

    @staticmethod
    def pose_local_to_nocs_matrix() -> torch.Tensor:
        """T_ln (4x4, 列向量约定)：官方 pose local 帧 → voxel 网格 NOCS_05。
        nocs = local + 0.5（纯居中，旋转为单位阵）。
        实证（check_pose_convention_baseloss.py，官方 base 权重，LASA/HyperSim val 各 24 物体）：
          - 只做居中：translation loss 3.25/2.08 → 0.29/0.25（~10x），rotation 0.117/0.124 不变；
          - 若再加 Z_UP_TO_Y_UP^T 旋转：rotation loss 升到 0.46/0.36 → 官方 local 帧就是居中的 voxel
            网格帧本身；cmp3way_official_pose*.py 里的 `cverts @ Z_UP_TO_Y_UP.T` 只是抵消官方 GLB 导出的
            y-up 转换，不属于 pose 约定。
        官方约定目标 final_T_official = norm_T @ w2c_0_nocs @ T_ln；
        反解 voxel 网格→cam 时用 T_nocs = T_official @ inv(T_ln)。"""
        T = torch.eye(4)
        T[:3, 3] = 0.5
        return T

    def get_input(self, batch, return_pose_context=False):

        images = batch['image']
        masks = batch['mask']
        pointmaps = batch["point_map"]
        w2c = batch["w2c"]
        # [2026-08-25] pose 目标的 canonical 帧约定：
        #   'nocs05'  （历史默认）：w2c 把 voxel 网格 NOCS_05 ∈ [0,1]^3（角点原点、z-up）映到 cam。
        #   'official'：官方 pose head 的 local 帧 = NOCS_05 - 0.5（居中 [-0.5,0.5]^3 的 voxel 网格帧，
        #              旋转不变）。两者差固定平移 T_ln：nocs = local + 0.5。用 nocs05 目标 finetune 官方
        #              权重会迫使 pose head 重学一个平移了 0.5·s·R·(1,1,1) 的新约定（step-2000 门检实证：
        #              官方解码下 world IoU≈0；base 权重 translation loss 3.2 vs 0.29）。
        #              official 约定下目标与预训练 head 一致，且官方 pose_decoder 可直接解码。
        with torch.autocast(device_type=w2c.device.type, enabled=False):
            w2c = w2c.float()
            if getattr(self, '_pose_convention', 'nocs05') == 'official':
                w2c = torch.matmul(w2c, self.pose_local_to_nocs_matrix().to(w2c.device, torch.float32))
        b,n,c,h,w = images.shape
        # 官方 SAM3D 整帧(full)三路（dataset provide_full=True 时存在）。与裁剪三路
        # 共享同一 ss_condition_embedder，靠 idx_emb[full] 区分，提供整帧全局上下文。
        use_full = ('rgb_image' in batch)
        if use_full:
            rgb_images    = batch['rgb_image']        # (B,N,3,H,W) 整帧, 保留背景
            rgb_masks     = batch['rgb_image_mask']   # (B,N,1,H,W) 整帧物体 mask
            rgb_pointmaps = batch['rgb_pointmap']     # (B,N,3,H,W) 整帧 cam meters, NaN=invalid
        # [v12 frame-fix-v2 2026-05-28] REMOVED random subset of views.
        # Original code: `n = random.randint(1, n)` — picked random 1~n views for norm_T computation,
        # which is Python stdlib random (NOT controlled by torch.manual_seed). Caused:
        #   1. norm_T differs across calls (target moves) → pose can't fully overfit.
        #   2. Inference's compute_norm_T_from_pointmap uses all 4 views → frame mismatch with
        #      training target (3/4 inference calls have wrong norm_T).
        # Fix: always use all n views (deterministic). For overfit on fixed views, no need for
        # view-count augmentation.
        #
        # [2026-06-01] OPT-IN random-view-count augmentation (full-data LoRA training).
        # 训练脚本设 `pipeline._train_view_sample = (min_views, max_views)` 后启用：每个 forward
        # 随机用 K∈[min,max] 个视角。关键：**在算 norm_T 之前**就 subsample，所以 norm_T / pose
        # target / shape XYZ target 全部从模型真正看到的那 K 个视角推出来，与推理自洽（推理也是从
        # 给定视角算 norm_T）。这避开了当年那个 bug（只对 norm_T 做 subset 而 conditioning 用全部
        # 视角导致 target 漂移）。view-0 永远保留（它是参考帧：w2c 是 view-0 的、pointmap 都在
        # view-0 cam 系）。只在 training 时生效（self.training），val/inference 不动。
        sel_idx = None
        _vs = getattr(self, '_train_view_sample', None)   # (min_views, max_views) 或 None
        if self.training and _vs is not None and n > 1:
            lo_v, hi_v = _vs
            hi_v = min(int(hi_v), n)
            lo_v = max(1, min(int(lo_v), hi_v))
            k = int(torch.randint(lo_v, hi_v + 1, (1,)).item())
            if k < n:
                rest = torch.randperm(n - 1)[:k - 1] + 1          # 从 [1, n) 抽 k-1 个，永远不含 0
                sel_idx = torch.cat([torch.zeros(1, dtype=torch.long), rest.sort().values]).to(images.device)
                images    = images[:, sel_idx]
                masks     = masks[:, sel_idx]
                pointmaps = pointmaps[:, sel_idx]
                if use_full:
                    rgb_images    = rgb_images[:, sel_idx]
                    rgb_masks     = rgb_masks[:, sel_idx]
                    rgb_pointmaps = rgb_pointmaps[:, sel_idx]
                n = k
        images = images[:,:n]
        masks = masks[:,:n]
        pointmaps = pointmaps[:,:n]
        if use_full:
            rgb_images    = rgb_images[:,:n]
            rgb_masks     = rgb_masks[:,:n]
            rgb_pointmaps = rgb_pointmaps[:,:n]

        # --- 多视角点云合并归一化 (沿 B 维度并行) ---
        # pointmaps: (B, N, 3, H, W)，无效像素值为 0，masks: (B, N, 1, H, W)
        # [fix#3 2026-06-10] quantile-box → 官方 ObjectCentricSSI(use_scene_scale=True)，
        # 且 pointmap 条件与位姿 norm_T **共用同一组 scale/shift**。对齐官方设计：官方
        # preprocessor 只算一次 ObjectCentricSSI，cropped/full pointmap 归一化与 pose 解码的
        # scene_scale/scene_shift 三处共用（preprocessor.py:81-109 +
        # inference_pipeline_pointmap.py:441-447）——模型能直接从归一化 pointmap 里读出
        # SSI 帧下的物体位置，translation 才可学。
        #   shift = crop 前 full-frame mask 内物体点的**三轴**中位数
        #           (ObjectCentricSSI._compute_scale_and_shift)
        #   scale = 全图(含背景)点相对 shift 的 max-abs 坐标(Chebyshev)的中位数 —— 场景级
        # 实测 200 物体的 translation 目标: per-axis std [0.94,0.77,1.00]、init 必 clamp 率
        # 2.5%；对比旧 fork-SSI(前景 z-median + 前景 mean-abs) [2.36,1.97,1.53]/19.5%（量级
        # 爆 → loss 恒被 clamp(5.0) 截梯度 → translation 学不动）、quantile-box
        # [0.88,1.63,1.66]/3.0%。无效像素一律 NaN：官方 PointPatchEmbed 只认非有限值为
        # invalid（pointmap.py:163 isfinite → invalid_xyz_token），旧版置 -1.0 会被当成真实
        # 3D 点（背景变成一片 (-1,-1,-1) 假点墙，且 [0,1] 盒分布偏离预训练输入分布）。
        # 推理端 infer_and_visualize.compute_norm_T_from_pointmap 必须同公式。
        # 兼容开关：评估/推理 2026-06-10 之前的旧 ckpt 时设
        # `pipeline._pointmap_norm_recipe = 'qbox_legacy'`，复现旧配方
        # （quantile-box 条件 + 无效=-1 + quantile-box 位姿 norm_T），否则条件分布与
        # 旧模型训练时不一致、评测无效。新训练一律走默认 'ssi_shared'。
        _recipe = getattr(self, '_pointmap_norm_recipe', 'ssi_shared')
        _B, _N, _, _H, _W = pointmaps.shape
        pts   = pointmaps.permute(0, 1, 3, 4, 2).reshape(_B, _N * _H * _W, 3)   # (B, M, 3)
        # [2026-10-08] mask 内 **且** 有限：dataset 把 mask 内无效深度像素置 NaN（旧版是物体盒外的假点）。
        from pointmap_normalization import cropped_pointmap_valid
        valid = cropped_pointmap_valid(pointmaps, masks)                          # (B, M)
        pts_nan = pts.float().clone()
        pts_nan[~valid] = float('nan')                                            # (B, M, 3)

        if _recipe == 'qbox_legacy':
            lo = torch.nanquantile(pts_nan, 0.02, dim=1)                          # (B, 3)
            hi = torch.nanquantile(pts_nan, 0.98, dim=1)
            range_ = (hi - lo).max(dim=-1, keepdim=True)[0].clamp(min=1e-6)       # (B, 1)
            pts_norm = (pts.float() - lo.unsqueeze(1)) / range_.unsqueeze(1)
            # [2026-06-15] 无效像素改 NaN（替代旧版 -1.0）：官方 PointPatchEmbed 用 isfinite
            # 判 invalid（pointmap.py:163 → invalid_xyz_token）；-1.0 是有限值会被当成真实 3D 点
            # （背景变成一片 (-1,-1,-1) 假点墙）。NaN 与官方推理 / ssi_shared 的无效约定一致。
            pts_norm[~valid] = float('nan')
            pointmaps = pts_norm.reshape(_B, _N, _H, _W, 3).permute(0, 1, 4, 2, 3)
            pointmaps = pointmaps.to(batch["point_map"].dtype)
            if use_full:
                # 整帧 rgb_pointmap 无效像素本就是 NaN（dataset step 9b），归一化后保持 NaN
                _Hf, _Wf = rgb_pointmaps.shape[-2:]
                rgb_pts = rgb_pointmaps.permute(0, 1, 3, 4, 2).reshape(_B, _N * _Hf * _Wf, 3)
                rgb_pts_norm = (rgb_pts.float() - lo.unsqueeze(1)) / range_.unsqueeze(1)
                rgb_pointmaps = rgb_pts_norm.reshape(_B, _N, _Hf, _Wf, 3).permute(0, 1, 4, 2, 3)
                rgb_pointmaps = rgb_pointmaps.to(batch["point_map"].dtype)
            ssi_shift = lo                                                        # 位姿帧 = 同一 qbox
            ssi_scale = range_.squeeze(-1)
        else:
            # ssi_shared : pool 当前输入的 full-frame masked foreground 算 shift，
            #              full-frame finite scene points 算 scale（默认）。统计发生在 crop 前，
            #              因此 random crop 只改变构图，不改变 SSI frame / pose target。
            # ssi_first  : 只用第一帧 view-0 的 full-frame pointmap/mask 算 shift/scale。
            #              固定，不随训练时随机子采的视角集变化（view-0 永远在 index 0，行 787-788）。
            #              shift/scale 算完后，归一化与 norm_T 仍应用到所有视角（下方共用块）。
            ssi_shift, ssi_scale = compute_object_centric_ssi_stats(
                pointmaps,
                masks,
                full_pointmaps=rgb_pointmaps if use_full else None,
                full_masks=rgb_masks if use_full else None,
                first_view_only=(_recipe == 'ssi_first'),
            )

            # 条件归一化（与 norm_T 同一变换）：p' = (p - shift)/scale，无效 → NaN
            pts_norm = (pts.float() - ssi_shift.unsqueeze(1)) / ssi_scale.view(_B, 1, 1)
            pts_norm[~valid] = float('nan')
            pointmaps = pts_norm.reshape(_B, _N, _H, _W, 3).permute(0, 1, 4, 2, 3)  # (B, N, 3, H, W)
            pointmaps = pointmaps.to(batch["point_map"].dtype)

            # 整帧 pointmap 用**同一 shift/scale**（保留背景几何；NaN 保持 NaN → invalid token）
            if use_full:
                _Hf, _Wf = rgb_pointmaps.shape[-2:]
                rgb_pts = rgb_pointmaps.permute(0, 1, 3, 4, 2).reshape(_B, _N * _Hf * _Wf, 3)
                rgb_pts_norm = (rgb_pts.float() - ssi_shift.unsqueeze(1)) / ssi_scale.view(_B, 1, 1)
                rgb_pointmaps = rgb_pts_norm.reshape(_B, _N, _Hf, _Wf, 3).permute(0, 1, 4, 2, 3)
                rgb_pointmaps = rgb_pointmaps.to(batch["point_map"].dtype)

        # 位姿帧归一化矩阵 norm_T：x' = (x - shift)/scale（uniform scale，与条件同帧）
        r_inv = (1.0 / ssi_scale).unsqueeze(-1)                                       # (B, 1)
        norm_T = torch.zeros(_B, 4, 4, device=pointmaps.device, dtype=torch.float32)
        norm_T[:, 0, 0] = r_inv[:, 0]
        norm_T[:, 1, 1] = r_inv[:, 0]
        norm_T[:, 2, 2] = r_inv[:, 0]
        norm_T[:, 3, 3] = 1.0
        norm_T[:, :3, 3] = -ssi_shift * r_inv                                        # (B, 3)
        # Labels must retain FP32 precision even under bf16-mixed training.
        with torch.autocast(device_type=w2c.device.type, enabled=False):
            final_transformation = torch.matmul(norm_T, w2c)
            from pytorch3d.transforms import Transform3d, quaternion_to_matrix, matrix_to_quaternion
            from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform, decompose_transform
            pc_transform = Transform3d(matrix=final_transformation.permute(0,2,1))
            scale, rotation, translation = decompose_transform(pc_transform)
            # [2026-10-15] 旋转老师（--pose-rotation-teacher）：与重标同一套 canonical delta 复合，
            # 输入是同一份原始物理位姿，只取旋转、只进 pose context，不改任何训练目标。
            teacher_6d = teacher_valid = None
            _teacher = getattr(self, '_pose_rotation_teacher', None)
            if _teacher and return_pose_context:
                from pose_task_loss import rotation_teacher_6d
                if batch.get('pose_object_key') is None:
                    raise ValueError('--pose-rotation-teacher 需要 batch["pose_object_key"]')
                teacher_6d, teacher_valid = rotation_teacher_6d(
                    _teacher, batch['pose_object_key'], rotation, scale, translation)
            # [2026-09-21] 重标（--pose-relabel）在这里施加，而不是在 gt_latent 上替换：
            # 这三个量还是**当前样本 view-0 帧**下的原始物理位姿，与缓存里 canonical 帧的
            # delta 复合后才是该帧正确的绝对位姿。放在 translation-norm / scale-norm 之前，
            # 两种归一化会照常作用在重标后的值上，语义不变。
            scale, rotation, translation = self._apply_pose_relabel(
                scale, rotation, translation, batch)
            gt_rot_6d = torch.cat([
                rotation[..., :, 0],   # b1 → a1 的归一化结果，作为 rot_6d 前3维
                rotation[..., :, 1],   # b2 → a2 正交化后的结果，作为 rot_6d 后3维
            ], dim=-1)                 # (..., 6)
            gt_scale = scale
            gt_translation = translation
        
        # pts = type(self)._down_sample_img(pointmap)
        # pts_colors = type(self)._down_sample_img(pointmap_dict["pts_color"])

        # ====================================================================
        # 官方 SAM3D condition：ss_condition_embedder(EmbedderFuser) 一次吃 6 路。
        # 裁剪三路 (image/mask/pointmap) + 整帧三路 (rgb_image/rgb_image_mask/
        # rgb_pointmap)，共享同一组 embedder，靠 idx_emb[cropped/full] 区分，沿 token
        # 维拼接。整帧三路缺失（provide_full=False）时 fuser 会 continue 跳过 → 退化为 3 路。
        # ====================================================================
        ss_input_dict = {
            'image':    images.reshape(b*n, c, h, w),
            'mask':     masks.reshape(b*n, -1, h, w),
            'pointmap': pointmaps.reshape(b*n, -1, h, w),
        }
        if use_full:
            ss_input_dict.update({
                'rgb_image':      rgb_images.reshape(b*n, c, h, w),
                'rgb_image_mask': rgb_masks.reshape(b*n, -1, h, w),
                'rgb_pointmap':   rgb_pointmaps.reshape(b*n, -1, h, w),
            })
        condition_args, condition_kwargs = self.get_condition_input(
            self.models['ss_condition_embedder'],
            ss_input_dict,
            self.ss_condition_input_mapping,
        )
        condition_args = self._post_process_condition_args(condition_args)
        # condition_args[0]: (B*n, 6*~1370, 1024) （6 路）或 (B*n, 3*~1370, 1024)（无 full）
        condition_tokens_flat = condition_args[0]

        cond_ch = condition_tokens_flat.shape[-1]
        assert cond_ch == 1024, f"unsupported condition channel: {cond_ch}"
        condition_tokens = condition_tokens_flat.reshape(b, n, -1, cond_ch)   # (b, n, T, 1024)
        _fuse = getattr(self, '_mv_fuse', 'concat')
        if _fuse == 'concat':
            # P2: 各视角 token 加 per-view embedding 后沿 token 维 concat 成单 context
            # → DiT cross-attn 走官方 cross_attn(h, context) 单 context 路径（非 list 平均），
            # 一次 attention 内可跨视角联合推理。view_emb[v] broadcast 到第 v 个视角的全部 token。
            _ve_mode = getattr(self, '_view_emb_mode', 'per_view')
            if _ve_mode == 'ref_src':
                # ref/src 角色嵌入: view0=ref, 其余=src(共享)。比 per-view 序号更有语义。
                rs = self.models['ss_condition_embedder'].ref_src_emb            # (2, 1024)
                view_emb = torch.cat([rs[0:1], rs[1:2].expand(max(n - 1, 0), -1)], dim=0)  # (n,1024)
            else:
                view_emb = self.models['ss_condition_embedder'].mv_view_emb[:n]  # (n, 1024)
            condition_tokens = condition_tokens + view_emb[None, :, None, :].to(condition_tokens.dtype)
            condition_args = (condition_tokens.reshape(b, n * condition_tokens.shape[2], cond_ch),)
        else:
            # 'avg'（旧）：per-view list → cross-attn 内等权平均。复现旧 ckpt 行为。
            condition_args = ([c.squeeze(1) for c in condition_tokens.split(1, dim=1)],)
        with torch.no_grad():
            gt_ss_occ = self.models['ss_encoder'](batch['global_ss'])['z'].reshape(batch['global_ss'].shape[0], 8, 4096).permute(0, 2, 1)

        # [2026-08-31] translation target 的归一化基准（--translation-norm）
        # ------------------------------------------------------------------
        # 'scene'（默认，兼容既有 ckpt）：t = (物体体心 − 可见表面中心) / ssi_scale
        #   缺陷：分子是「厚度补偿」∝**物体尺寸**，分母 ssi_scale ∝**场景尺寸**，两者不相干。
        #   训练集物体大(2.1m)+场景 scale 小(0.94) → target 稳定在 z≈+0.244，模型直接学成常数；
        #   ADT 物体小 7×、scale 大 2× → 正确值仅 +0.034，过冲 7× 再 ×scale ⇒ 世界系约 0.44m 系统性偏移。
        # 'object'：再除以 mean(gt_scale)（此处 gt_scale 仍是**线性**的，log 在下面才做），
        #   而 gt_scale = decompose(norm_T @ w2c_0_nocs).scale = 物体尺寸/ssi_scale，
        #   故 t_new = (物体体心 − 可见表面中心) / 物体尺寸 = 厚度补偿占物体尺寸的比例 → 跨域一致。
        #   量级体检(各80采样)：|t|>5 的 clamp 风险 0.0%（scene 下 LASA 有 1.2%）、std 由 ~1.0 收紧到 ~0.5；
        #   跨域一致性 HyperSim vs LASA 由 1.74× 降到 1.02×。
        # 推理侧必须对称还原：translation *= mean(exp(scale_pred))，见 infer_adt_pred_voxel_mesh_bulk.py。
        # ⚠️ 改的**只是 pose target**；pointmap 输入仍用 scene scale 归一化（域间 1.65× 已足够一致）。
        #    上一轮把两者绑在一起改成物体级导致域间 7.13× 更糟，务必解耦。
        # 详见 docs/pose_translation_target_design_flaw_20260830.md
        if getattr(self, '_translation_norm', 'scene') == 'object':
            _obj_sz = gt_scale.mean(-1, keepdim=True).clamp(min=1e-6)   # (B,1) 线性
            gt_translation = gt_translation / _obj_sz

        # [2026-09-05] scale target 的归一化基准（--scale-norm），与 translation-norm 对称
        # ------------------------------------------------------------------
        # 'scene'（默认，兼容既有 ckpt）：scale = 物体尺寸 / ssi_scale。
        #   缺陷与 translation 同构：分子是物体属性、分母是**场景**统计。finetune 学到的是
        #   训练域的场景统计，换域即错 —— 实测未见域上 posed 外接/GT：F→marco171 1.35×、
        #   I s12000→marco171 1.92×、PC(MARCO 单源)→ADT 2.30×，而 base 两边都只有 1.13×。
        # 'visible'：再除以可见前景点云外接（**同一归一化帧**，故与 ssi_scale 约掉）
        #   ⇒ scale_new = 物体尺寸 / 可见外接 = "物体比看得见的部分大多少"，跨域一致：
        #   HyperSim 1.02 / LASA 0.95 / MARCO 0.96 / ADT146 1.09 / marco171 1.14。
        #   信息从"学到的回归"搬到"输入里可直接量的几何量"，与 tnorm 同一手法。
        # ⚠️ 必须放在 translation-norm **之后**：tnorm 除的是原始 gt_scale(物体尺寸/ssi_scale)，
        #    顺序反了会连带改掉 tnorm 语义，就不是单变量了。
        # 推理侧必须对称乘回（见 infer_adt_pred_voxel_mesh_bulk.py --scale-norm）。
        if getattr(self, '_scale_norm', 'scene') == 'visible':
            _vis = compute_visible_extent(
                rgb_pointmaps if use_full else pointmaps,
                rgb_masks if use_full else masks,
            ).to(gt_scale.dtype).clamp(min=1e-6)                        # (B,)
            gt_scale = gt_scale / _vis[:, None]

        gt_scale = torch.log(gt_scale)[:,None]
        gt_translation = gt_translation[:,None]
        gt_rot_6d = gt_rot_6d[:,None]
        gt_latent = {
            '6drotation_normalized': (gt_rot_6d - ROTATION_6D_MEAN.to(gt_rot_6d.device)[None, None]) / ROTATION_6D_STD.to(gt_rot_6d.device)[None, None],
            'scale': gt_scale,
            'translation': gt_translation,
            'translation_scale': gt_scale.mean(-1,keepdim=True),
            'shape': gt_ss_occ.contiguous(),
        }

        if return_pose_context:
            from pose_task_loss import build_pose_context
            context = build_pose_context(
                batch['global_ss'], self._pose_task_config,
                batch.get('pose_object_key'), getattr(self, '_pose_symmetries', {}),
                _vis if getattr(self, '_scale_norm', 'scene') == 'visible' else None,
                getattr(self, '_pose_generated_points', None),
                getattr(self, '_pose_generated_latent', None),
                generated_bounds=getattr(self, '_pose_generated_bounds', None),
                world_rotation=batch.get('w2c_world_rot'))
            if self._pose_task_config.geometry_objective == 'soft_dice':
                from pose_task_loss import prepare_pose_dice_voxel
                with torch.no_grad(), torch.autocast(device_type=gt_ss_occ.device.type, enabled=False):
                    context['generated_voxel'] = prepare_pose_dice_voxel(
                        context, self._pose_task_config, self.models['ss_decoder'])
            if teacher_6d is not None:
                # 与 gt_latent['6drotation_normalized'] 完全同构的归一化 6D，(B, 1, 6)。
                context['rotation_teacher'] = ((teacher_6d[:, None] - ROTATION_6D_MEAN.to(teacher_6d.device)[None, None])
                                               / ROTATION_6D_STD.to(teacher_6d.device)[None, None]).float()
                context['rotation_teacher_valid'] = teacher_valid
                self._pose_rotation_teacher_hits = getattr(self, '_pose_rotation_teacher_hits', 0) + int(teacher_valid.sum())
                self._pose_rotation_teacher_total = getattr(self, '_pose_rotation_teacher_total', 0) + len(teacher_valid)
            roots = getattr(self, '_shape_loss_exclude_roots', ())
            if roots:
                # [2026-09-29] shape pass 只监督这些根目录之外的物体（如伪标签 shape 的数据源）。
                keys = batch.get('pose_object_key')
                if keys is None:
                    raise ValueError('--shape-loss-exclude-roots 需要 batch["pose_object_key"]')
                context['shape_pass_mask'] = torch.tensor(
                    [not str(k).startswith(roots) for k in keys], device=gt_ss_occ.device)
            return condition_args, condition_kwargs, gt_latent, context
        return condition_args, condition_kwargs, gt_latent

    def _apply_pose_relabel(self, scale, rotation, translation, batch):
        """把位姿目标换成重标结果：与当前样本自己的 GT 位姿复合 canonical 帧内的修正。

        [2026-09-18] 动机：原标签的旋转定义在**数据集 canonical 约定**上
        （revoxelize_o3d.py 从 4 个 90° yaw 候选里挑正面），而推理时位姿作用在**冻结的
        shape 分支**生成的 mesh 上，后者在 SAM3D 自己的 canonical 系里。500 例实测两系
        中位差 93.8°，只有 12.4% 的标签旋转大致正确。重标 = 离线把生成几何 ICP 拟到 GT 上，
        oracle world IoU 0.2578 → 0.5211（×2.02，89.8% 物体改善）。

        [2026-09-21] 这里只接受 **delta**（canonical 帧内、与 view-0 是哪一帧无关）。早先
        存绝对 (R,S,T) latent 并在 gt_latent 上原样替换的做法有参考系 bug：标签绑在建缓存
        那次确定性配对的 view-0 相机系，而训练用随机配对，实测只有 ~13% 的样本帧一致。
        `rotation` 按行向量约定（decompose_transform 的输出），复合在列向量约定下做。
        ⚠️ 只换位姿；shape 目标不动；未命中的物体保留原标签。
        """
        table = getattr(self, '_pose_relabel', None)
        if not table:
            return scale, rotation, translation
        from pose_task_loss import apply_relabel_delta
        keys = batch.get('pose_object_key')
        if keys is None:
            raise ValueError('--pose-relabel 需要 batch["pose_object_key"]，当前数据集未提供')
        index = table['index']
        rows = [index.get(k, -1) for k in keys]
        self._pose_relabel_hits = getattr(self, '_pose_relabel_hits', 0) + sum(r >= 0 for r in rows)
        self._pose_relabel_total = getattr(self, '_pose_relabel_total', 0) + len(rows)
        if all(r < 0 for r in rows):
            return scale, rotation, translation
        device = scale.device
        hit = torch.tensor([r >= 0 for r in rows], device=device)
        safe = torch.tensor([max(r, 0) for r in rows], dtype=torch.long)
        delta = {k: v[safe].to(device=device, dtype=scale.dtype) for k, v in table['delta'].items()}
        # decompose_transform 给的 rotation 是行向量约定（= 列向量旋转的转置）。
        column_rotation = rotation.transpose(-1, -2)
        new_rotation, new_scale, new_translation = apply_relabel_delta(
            column_rotation, scale, translation, delta['R'], delta['S'], delta['T'])
        keep = hit.view(-1, 1)
        return (torch.where(keep, new_scale, scale),
                torch.where(keep[..., None], new_rotation.transpose(-1, -2), rotation),
                torch.where(keep, new_translation, translation))

    def _pose_anchor_penalty(self):
        """pose 分支对 base 权重的 L2 锚定惩罚（仅 LoRA 模式可用）。

        动机（docs/ssi_scale_pose_bias_analysis_20260830.md §6）：跨域 pose 退化的病因是
        finetune 学到一个与图像证据无关的**常量位置偏移** —— 实测 pose 分支的 LoRA 更新
        近乎 rank-1（r90=1）、幅度仅占 base 权重 1.4%，却把 ADT146 从 0.1823 打到 0.085。
        因为更新已经是 rank-1，**降 rank 对它不 binding**，必须直接惩罚更新的幅度。

        惩罚项 = Σ_{pose LoRA 层} ‖B@A‖_F² / ‖W_base‖_F²
        （按 base 范数归一化 → λ 的取值与层的规模无关，跨层可比）。
        由 train_mv_sam3d_ss_lora.py 通过 _pose_anchor_l2 / _pose_anchor_layers 注入。
        """
        layers = getattr(self, '_pose_anchor_layers', None)
        if not layers:
            return None
        penalty = None
        for lora_a, lora_b, inv_base_sq in layers:
            ba = lora_b.weight @ lora_a.weight
            term = (ba.float().pow(2).sum()) * inv_base_sq
            penalty = term if penalty is None else penalty + term
        return penalty

    def training_step(self, batch, batch_idx):
        pose_context = None
        if getattr(self, '_pose_task_config', None) is not None:
            condition_args, condition_kwargs, x1, pose_context = self.get_input(batch, return_pose_context=True)
        else:
            condition_args, condition_kwargs, x1 = self.get_input(batch)
        # x1 = batch['gt_latent']
        total_loss, detail_losses = self.models['ss_generator'].loss(
            x1, *condition_args, record_pose_supervision=True,
            pose_geometry_context=pose_context, **condition_kwargs
        )
        self.log('train_loss', total_loss, prog_bar=True)
        _lam = getattr(self, '_pose_anchor_l2', 0.0)
        if _lam > 0:
            _pen = self._pose_anchor_penalty()
            if _pen is not None:
                # 单独 log 未加权的惩罚值，便于事后判断 λ 是否合适（目标：加权后占 total_loss 的
                # 5%~30%；太小压不住 bias，太大 pose 学不动）。
                self.log('train_pose_anchor_raw', _pen.detach(), prog_bar=False)
                self.log('train_pose_anchor_weighted', (_lam * _pen).detach(), prog_bar=False)
                # An inactive microbatch must not bypass the pose time gate via
                # the optional anchor regularizer (including accumulation).
                active_fraction = detail_losses.get('pose_active_fraction')
                anchor_gate = 1.0 if active_fraction is None else (active_fraction > 0).to(_pen.dtype)
                total_loss = total_loss + _lam * _pen * anchor_gate
                self.log('train_loss_with_anchor', total_loss, prog_bar=False)
        if isinstance(detail_losses, dict):
            for k, v in detail_losses.items():
                if torch.is_tensor(v):
                    self.log(f'train_{k}', v, prog_bar=False)
                    # Legacy per-modality losses clamp at 100; strict conditional
                    # pose training instead checks finiteness and clips gradients.
                    if k in x1:
                        from pose_regression import find_core_generator
                        core = find_core_generator(self.models['ss_generator'])
                        unclamped = core.regression_conditional_only and k in core.regression_modalities
                        self.log(f'train_clamp_{k}', torch.zeros_like(v) if unclamped else (v >= 100).float(),
                                 prog_bar=False)
        return total_loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        # FIX: 原版有两处 bug - get_input 返回 3 个值而不是 2 个；
        # 且 batch['gt_latent'] 不存在（gt_latent 是 get_input 算出来的）。
        # 同时把 log key 改成 'val_loss'，并按模态拆分日志，方便看 overfit 收敛趋势。
        from pose_regression import find_core_generator
        core = find_core_generator(self.models['ss_generator'])
        regression = bool(core.regression_modalities)
        # Include input encoding in the deterministic scope; restore all modes
        # and RNGs so validation cannot perturb the following training update.
        prev_python, prev_numpy = random.getstate(), np.random.get_state()
        modes = [(m, m.training) for m in self.modules()]
        devices = [self.device] if self.device.type == 'cuda' else []
        try:
            with torch.random.fork_rng(devices=devices):
                seed = 42 + batch_idx + 100000 * dataloader_idx
                torch.random.default_generator.manual_seed(seed)
                if devices:
                    with torch.cuda.device(self.device):
                        torch.cuda.manual_seed(seed)
                random.seed(seed)
                np.random.seed(seed)
                self.eval()
                pose_context = None
                if getattr(self, '_pose_task_config', None) is not None:
                    condition_args, condition_kwargs, x1, pose_context = self.get_input(batch, return_pose_context=True)
                else:
                    condition_args, condition_kwargs, x1 = self.get_input(batch)
                if regression:
                    total_loss, detail_losses = core.regression_validation_loss(
                        x1, *condition_args, pose_geometry_context=pose_context, **condition_kwargs)
                else:
                    # pose_geometry_context 必须传：多步 + --pose-task-loss 走的正是这条
                    # 非回归分支，漏传会让 combine_pose_task_loss 抛
                    # 'requires canonical geometry context'。未开 task loss 时它是 None，无副作用。
                    total_loss, detail_losses = self.models['ss_generator'].loss(
                        x1, *condition_args, record_pose_supervision=False,
                        pose_geometry_context=pose_context, **condition_kwargs)
        finally:
            random.setstate(prev_python)
            np.random.set_state(prev_numpy)
            for module, training in modes:
                module.training = training
        batch_size = next(iter(x1.values())).shape[0]

        val_names = getattr(self, '_validation_dataset_names', [])
        val_name = val_names[dataloader_idx] if dataloader_idx < len(val_names) else None
        metric_prefix = ('val' if dataloader_idx == 0 and val_name in (None, 'train_domain')
                         else f"val_inwild_{val_name or f'dataloader_{dataloader_idx}'}")
        if getattr(self, '_pose_task_config', None) is not None:
            from pose_task_loss import write_pose_diagnostics
            write_pose_diagnostics(self, batch, detail_losses, metric_prefix)
        self.log(f'{metric_prefix}_loss', total_loss,
                 prog_bar=(metric_prefix == 'val'), sync_dist=True,
                 add_dataloader_idx=False, batch_size=batch_size)
        if isinstance(detail_losses, dict):
            for k, v in detail_losses.items():
                if torch.is_tensor(v):
                    self.log(f'{metric_prefix}_{k}', v, sync_dist=True,
                             add_dataloader_idx=False, batch_size=batch_size)
        return total_loss

    def configure_optimizers(self):
        lora_params = [p for p in self.models['ss_generator'].parameters() if p.requires_grad]
        other_params = list(self.models['ss_condition_embedder'].module_list[2].parameters()) + \
                       list(self.models['ss_condition_embedder'].projection_nets.parameters()) + \
                       [self.models['ss_condition_embedder'].idx_emb]
        # P2: 视角嵌入只在 concat 融合的前向里被用到；avg 不读它 → avg 下不进 optimizer
        # （否则是无梯度死参数）。与训练脚本里"只在 concat 解冻视角嵌入"保持一致。
        # [2026-08-18 BUG-FIX] 之前只收 mv_view_emb → --view-emb ref_src 时 ref_src_emb 被
        # 解冻却不在 optimizer 里（冻结在随机 init，实验无效）。改为按 _view_emb_mode 收
        # 前向真正读的那一个（get_input concat 分支：ref_src 读 ref_src_emb，否则 mv_view_emb）。
        if getattr(self, '_mv_fuse', 'concat') == 'concat':
            _emb_name = ('ref_src_emb'
                         if getattr(self, '_view_emb_mode', 'per_view') == 'ref_src'
                         else 'mv_view_emb')
            if hasattr(self.models['ss_condition_embedder'], _emb_name):
                other_params.append(getattr(self.models['ss_condition_embedder'], _emb_name))
        params = lora_params + [p for p in other_params if p.requires_grad]
        # [BUG-FIX 2026-05-31] AdamW 常数 LR + LoRA 在收敛后梯度 → 0 时 Adam 的 v 也 → 0,
        # 偶发大梯度 ÷ √v → 更新爆炸 (skill 文档 Bug B)。SFT 不易发散（参数多），LoRA 易，
        # gradient_clip_val 按 norm 裁剪挡不住。修复：加 warmup + cosine decay + weight_decay=0.01。
        # warmup_steps 默认 500，total_steps 默认 40000（与训练脚本 --max-steps 对应）。
        opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.01)
        warmup_steps = int(getattr(self, '_warmup_steps', 500))
        total_steps  = int(getattr(self, '_total_steps', 40000))
        step_offset = int(getattr(self, '_schedule_step_offset', 0))
        def _lr_lambda(step):
            absolute_step = step + step_offset
            if absolute_step < warmup_steps:
                return float(absolute_step) / float(max(1, warmup_steps))
            progress = float(absolute_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(1.0, max(0.0, progress))
            import math as _math
            return 0.5 * (1.0 + _math.cos(_math.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        return {
            'optimizer': opt,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'step',
                'frequency': 1,
            },
        }
