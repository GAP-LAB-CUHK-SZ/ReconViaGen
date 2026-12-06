import sys
import numpy as np
import os
from torch.utils.data import Dataset
import random
import pdb
import PIL.Image as Image
import torchvision.transforms as T
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import math
from torch.utils.data import DataLoader
from loguru import logger
import torch
from typing import *
from mask_generator import create_default_mask_generator
import json

# scripts/hypersim_so/raw_depth.py — load HyperSim depth on demand from the raw
# renders (per-object depths/*.npy are no longer stored; see raw_depth.py docstring).
_HS_SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "hypersim_so")
if _HS_SCRIPTS not in sys.path:
    sys.path.insert(0, _HS_SCRIPTS)
from raw_depth import load_raw_depth
from moge_scene_alignment import (
    frame_cache_key,
    load_scene_cache,
    projected_z_to_ray,
    scene_cache_paths,
)


def pad_to_square_centered(image, value=0):
    """把 (..., H, W) 居中 pad 成正方形（与 sam3d_objects.img_processing 同名函数等价）。
    内联实现，避免 import sam3d_objects 触发其 package __init__（依赖 import 顺序，脆弱）。"""
    h, w = image.shape[-2], image.shape[-1]
    if h == w:
        return image
    diff = abs(h - w)
    pad1 = diff // 2
    pad2 = diff - pad1
    padding = (pad1, pad2, 0, 0) if h > w else (0, 0, pad1, pad2)  # (left,right,top,bottom)
    return F.pad(image, padding, mode="constant", value=value)
if not hasattr(np, '_core'):
    sys.modules['numpy._core'] = np.core
    sys.modules['numpy._core.multiarray'] = np.core.multiarray
    sys.modules['numpy._core.numeric'] = np.core.numeric
    sys.modules['numpy._core._multiarray_umath'] = np.core.multiarray

class BoundingBoxError(Exception):
    pass

class SAM3DDataset(Dataset):
    def __init__(self, data_files="/root/csz/data_partcrafter/LASA1M_SAM_LATENTS", 
                    task='rgba', random_sample=-1, num_views=1):
        
        self.latent_files = os.path.join(data_files, '42447226')
        self.image_files = os.path.join(data_files, 'raw/42447226')
        self.scene_list = os.listdir(self.latent_files)
        self.data = []
        for scene_idx in self.scene_list:
            if scene_idx.split('.')[-1] != 'json':
                scene_path = os.path.join(self.latent_files, scene_idx)
                object_list = os.listdir(scene_path)
                for object_idx in object_list:
                    self.data.append(os.path.join(scene_path, object_idx))

        self.data = self.data[:-2]
        self.to_Tensor = T.ToTensor()
        self.task = task
        self.random_sample = random_sample
        self.num_views = num_views
        self.default_image_size = 518

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        while True:
            try:
                return self._load_item(idx)
            except Exception as e:
                print("Error loading item", e)
                idx = random.randint(0, len(self.data) - 1)
    def load_image(self, path):
        image = Image.open(path)
        image = np.array(image)
        image = image.astype(np.uint8)
        return image
    
    def load_mask(self, path):
        mask = self.load_image(path)
        mask = mask > 0
        if mask.ndim == 3:
            mask = mask[..., -1]
        return mask

    def merge_image_and_mask(
        self,
        image: Union[np.ndarray, Image.Image],
        mask: Union[None, np.ndarray, Image.Image],
    ):
        if mask is not None:
            image = torch.tensor(image) / 255
            mask = torch.tensor(mask)
            if mask.ndim == 2:
                mask = mask[..., None]
            mask = F.interpolate(mask.permute(2, 0, 1)[None].float(), size=image.shape[:2], mode='nearest').permute(0, 2, 3, 1)[0]
            assert mask.shape[:2] == image.shape[:2]
            image = torch.cat([image[..., :3], mask], dim=-1)

        image = image.float()
        return image

    def _load_item(self, idx):
        item = self.data[idx]
        scene_idx = item.split('/')[-2]
        object_idx = item.split('/')[-1].split('_')[-1]
        image_file = os.path.join(self.image_files, object_idx, 'raw_jpg', scene_idx + '.jpg')
        mask_file = os.path.join(self.image_files, object_idx, 'mask', scene_idx + '.png')
        latent_file = os.path.join(item, 'latents')
        image = self.load_image(image_file)
        mask = self.load_mask(mask_file)
        image = self.merge_image_and_mask(image, mask).permute(2, 0, 1)  # C, H, W
        pose_latent_path = os.path.join(latent_file, 'stage1_pose_latent.pt')
        ss_latent_path = os.path.join(latent_file, 'stage1_shape_latent.pt')
        pose_latent = torch.load(pose_latent_path)  
        ss_latent = torch.load(ss_latent_path) 
        gt_latent = {}
        gt_latent['6drotation_normalized'] = pose_latent['6drotation_normalized']
        gt_latent['scale'] = pose_latent['scale']
        gt_latent['translation'] = pose_latent['translation']
        gt_latent['translation_scale'] = pose_latent['translation_scale']
        gt_latent['shape'] = ss_latent

        # Return with random condition
        data_dict = dict(image=image, gt_latent=gt_latent)
        return data_dict

def _prefer_hypersim_tonemap(path):
    """Use HyperSim's tone-mapped render when the prepared path points at gamma JPG.

    HyperSim exports both ``frame.NNNN.gamma.jpg`` and
    ``frame.NNNN.tonemap.jpg``.  The prepared single-object tree historically
    linked ``images/*.jpg`` to the gamma render, which clips bright windows and
    interiors.  Keep the existing path as a fallback and only switch when the
    sibling tone-mapped file is present, so LaSA/other datasets are unchanged.
    """
    path = os.fspath(path)
    # Prepared HyperSim ``images/<view>.jpg`` entries are symlinks, so inspect
    # the resolved gamma filename as well as the user-facing alias.
    resolved = os.path.realpath(path)
    suffix = ".gamma.jpg"
    if resolved.endswith(suffix):
        candidate = resolved[:-len(suffix)] + ".tonemap.jpg"
        if os.path.isfile(candidate):
            return candidate
    return path


def load_image(path):
    image = Image.open(_prefer_hypersim_tonemap(path))
    image = np.array(image)
    image = image.astype(np.uint8)
    return image

def load_mask(path):
    mask = load_image(path)
    mask = mask > 0
    if mask.ndim == 3:
        mask = mask[..., -1]
    return mask

def merge_image_and_mask(
    image: Union[np.ndarray, Image.Image],
    mask: Union[None, np.ndarray, Image.Image],
):
    if mask is not None:
        image = torch.tensor(image) / 255
        mask = torch.tensor(mask)
        if mask.ndim == 2:
            mask = mask[..., None]
        mask = F.interpolate(mask.permute(2, 0, 1)[None].float(), size=image.shape[:2], mode='nearest').permute(0, 2, 3, 1)[0]
        assert mask.shape[:2] == image.shape[:2]
        image = torch.cat([image[..., :3], mask], dim=-1)

    image = image.float()
    return image

def blender_depth_2_nocs(depth_map: np.ndarray, K: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """
    批量将深度图转换为点云。
    
    参数：
    - depth_map: 深度图，形状为 (b, h, w)，每个样本的深度图。
    - K: 相机内参矩阵，形状为 (b, 3, 3)，每个样本的相机内参。
    - pose: 相机外参矩阵，形状为 (b, 4, 4)，每个样本的相机外参。
    
    返回：
    - points: 每个样本对应的点云，形状为 (b, N, 3), N为每个深度图的点数。
    """
    b, h, w = depth_map.shape
    # depth_map[depth_map == 65504.] = 0. 

    # 生成像素坐标网格
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    # u = u.astype(float)
    # v = v.astype(float)

    # 将深度图转换为相机坐标系下的三维坐标
    Z = depth_map.reshape(b, h * w)  # (b, h * w,)
    X = (u.flatten()[None] - K[:, 0, 2][:,None]) * Z / K[:, 0, 0][:,None]
    Y = (v.flatten()[None] - K[:, 1, 2][:,None]) * Z / K[:, 1, 1][:,None]

    # 组合相机坐标系下的三维坐标
    camera_points = np.stack((X, Y, Z, np.ones_like(Z)), axis=2).reshape(b, h * w, 4, 1)  # (b, h * w, 4, 1)

    # 将相机坐标系下的点转换到世界坐标系
    # c2w[:, :3, 1:3] *= -1
    # pose_inv = np.linalg.inv(c2w)[:, None]  # (b, 1, 4, 4)
    pose_inv = c2w[:, None]  # (b, 1, 4, 4)
    world_points = np.matmul(pose_inv, camera_points)  # (b, h * w, 4, 1)
    world_points = world_points[:, :, :3, 0]  # (b, h * w, 3)

    # 将点云添加到列表
    point_clouds = world_points.reshape(b, h, w, 3)

    # return (point_clouds + 0.5).clip(0,1)
    return point_clouds

def custom_collate(batch):
    """
    Custom collate function that handles sparse tensors along with other batch elements.
    
    Args:
        batch: List of dictionaries containing 'target_feats', 'target_coords', 'condition_feats', 'condition_coords', 'source' and 'ref'
        
    Returns:
        Dictionary with batched data
    """
    # Initialize lists to hold the batched data
    batched_image = []
    batched_6drotation_normalized_latent = []
    batched_scale_latent = []
    batched_translation_latent = []
    batched_translation_scale_latent = []
    batched_shape_latent = []
    for sample in batch:
        # Handle target sparse tensor components
        batched_image.append(sample['image'])
        batched_6drotation_normalized_latent.append(sample['gt_latent']['6drotation_normalized'])
        batched_scale_latent.append(sample['gt_latent']['scale'])
        batched_translation_latent.append(sample['gt_latent']['translation'])
        batched_translation_scale_latent.append(sample['gt_latent']['translation_scale'])
        batched_shape_latent.append(sample['gt_latent']['shape'])
    
    # Stack source tensors
    batched_image = torch.stack(batched_image, dim=0)
    batch_data_dict = {'image': batched_image}
    batched_6drotation_normalized_latent = torch.cat(batched_6drotation_normalized_latent, dim=0)
    batched_scale_latent = torch.cat(batched_scale_latent, dim=0)
    batched_translation_latent = torch.cat(batched_translation_latent, dim=0)
    batched_translation_scale_latent = torch.cat(batched_translation_scale_latent, dim=0)
    batched_shape_latent = torch.cat(batched_shape_latent, dim=0)
    batch_data_dict['gt_latent'] = {
        '6drotation_normalized': batched_6drotation_normalized_latent,
        'scale': batched_scale_latent,
        'translation': batched_translation_latent,
        'translation_scale': batched_translation_scale_latent,
        'shape': batched_shape_latent
    }
    return batch_data_dict

def blender_world_normal_2_camera(normals_world: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """
    Transform normal from world space to camera space.
    :param normal: The normal in world space.
    :param c2w: The camera to world matrix.
    :return: The normal in camera space.
    """
    assert len(normals_world.shape) == 3, "Normal must be a 3D vector."
    H, W, C = normals_world.shape

    normals_camera = np.zeros((H, W, C), dtype=np.float32)

    if C == 4:
        normals_world = normals_world[..., :3]

    # R_c2w = c2w[:3, :3]
    # R_convert = np.array([
    #     [1, 0, 0],
    #     [0, 0, 1],
    #     [0, -1, 0]
    # ], dtype=np.float32)

    # R_opencv = R_c2w @ R_convert
    # R_opencv = R_opencv.T

    # w2c[:3, 1:3] *= -1
    R_opencv = c2w[:3, :3].T

    transformed_normals = normals_world.reshape(-1, 3).T  
    transformed_normals = R_opencv @ transformed_normals
    transformed_normals = transformed_normals.T
    transformed_normals = transformed_normals.reshape(H, W, 3)

    # normals_camera[..., :1] = transformed_normals[..., :1] * 0.5 + 0.5
    # normals_camera[..., 2:3] = transformed_normals[..., 1:2] * -0.5 + 0.5
    # normals_camera[..., 1:2] = transformed_normals[..., 2:3] * 0.5 + 0.5
    normals_camera = (- transformed_normals + 1.0) / 2.0

    return normals_camera

class SAM3DPartDataset(Dataset):
    def __init__(self, data_files="/root/jiahao/code/sam-3d-objects/partgen_data", 
                    task='rgb', part_cache=False, random_sample=-1, num_views=1, test_mode=False):
        
        self.data_files = os.path.join(data_files, 'part_renders')
        self.data_list = os.listdir(self.data_files)
        self.data = []
        for data_idx in self.data_list:
            data_path = os.path.join(self.data_files, data_idx)
            self.data.append(data_path)

        if test_mode:
            self.data = self.data[-1000:]
        else:
            self.data = self.data[:-1000]
        self.to_Tensor = T.ToTensor()
        self.task = task
        self.random_sample = random_sample
        self.num_views = num_views
        self.default_image_size = 518
        self.part_cache = part_cache

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        while True:
            try:
                return self._load_item(idx)
            except Exception as e:
                # print("Error loading item", e)
                idx = random.randint(0, len(self.data) - 1)

    def _load_item(self, idx):
        item = self.data[idx]
        data_idx = item.split('/')[-1]
        image_idx = random.randint(5, 25)
        # npz_file_path = os.path.join(item, 'render_results_2.npz')
        npz_file_path = os.path.join(item, 'render_results.npz')
        npz_data = np.load(npz_file_path, allow_pickle=True)
        mask_ids_list = np.unique(npz_data['semantics'][image_idx])
        mask_id = random.choice(list(mask_ids_list[:-1]))
        mask = (npz_data['semantics'][image_idx] == mask_id).astype(np.uint8)
        bbox_indices = torch.nonzero(torch.tensor(mask))
        y_indices = bbox_indices[:, 0]
        x_indices = bbox_indices[:, 1]
        min_x = torch.min(x_indices).item()
        min_y = torch.min(y_indices).item()
        max_x = torch.max(x_indices).item()
        max_y = torch.max(y_indices).item()
        bbox = (min_x, min_y, max_x, max_y)
        bbox_w, bbox_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if bbox_w < 30 or bbox_h < 30 or bbox_indices.shape[0] < 500:
            raise BoundingBoxError("Bounding box dimensions must be at least 30x30.")
        extrinsics = npz_data['extrinsics'].reshape(30,4,4)[image_idx]  # 4, 4
        intrinsics = npz_data['intrinsics'].reshape(30,3,3)[image_idx]  # 3, 3
        if self.task == 'rgb':
            image_file = os.path.join(item, 'renders_cond', str(image_idx).zfill(3) + '.png')
            image = load_image(image_file)
        elif self.task == 'normal':
            image = npz_data['normal'][image_idx]
            image[image == 255] = 0
            # image = blender_world_normal_2_camera(image*2-1, np.linalg.inv(extrinsics.astype(np.float32)))
            image = image.clip(0, 1) * 255 
        depth_map = npz_data['depths'][image_idx]  # H, W
        intrinsics[:2, :] *= depth_map.shape[0]
        point_map = blender_depth_2_nocs(depth_map[None], intrinsics[None].astype(np.float32), np.linalg.inv(extrinsics.astype(np.float32))[None])[0]  # H, W, 3
        point_map[depth_map!=255] = (point_map[depth_map!=255] + 0.5).clip(0,1)
        point_map[depth_map==255] = -1
        point_map = torch.tensor(point_map).permute(2,0,1).float()  # 3, H, W
        image = merge_image_and_mask(image, mask).permute(2, 0, 1)  # C, H, W
        part_translation = torch.tensor(npz_data['part_center'][mask_id]).float() # 3
        part_scale = torch.tensor(npz_data['part_scale'][mask_id][None]).float()  # 1
        part_coord = torch.from_numpy(np.asarray(npz_data['part_coords'][mask_id], dtype=np.int32))  # N, 3
        part_ss = torch.zeros(64, 64, 64, dtype=torch.long)
        part_ss = part_ss.index_put_((part_coord[:,0], part_coord[:,1], part_coord[:,2]), torch.tensor(1, dtype=part_ss.dtype, device=part_ss.device))
        part_ss = part_ss[None].float()
        global_coord = torch.tensor(npz_data['coords']).to(torch.int32)  # N, 3
        global_ss = torch.zeros(64, 64, 64, dtype=torch.long)
        global_ss = global_ss.index_put_((global_coord[:,0], global_coord[:,1], global_coord[:,2]), torch.tensor(1, dtype=global_ss.dtype, device=global_ss.device))
        global_ss = global_ss[None].float()
        if self.part_cache:
            # Build part_cache: randomly pick other parts, transform to world space, and voxelize
            other_ids = [pid for pid in range(npz_data['part_coords'].shape[0]) if pid != mask_id]
            if len(other_ids) > 0:
                if random.random() <= 0.3:
                    part_cache = torch.zeros(1, 64, 64, 64, dtype=torch.float)
                else:
                    num_other = random.randint(1, min(len(other_ids), 10))
                    selected_ids = random.sample(other_ids, num_other)
                    # Vectorized: concat all coords, build matching scale/translation, transform in one op
                    all_coords = np.concatenate([np.asarray(npz_data['part_coords'][pid], dtype=np.float32) for pid in selected_ids], axis=0)  # M, 3
                    counts = [len(npz_data['part_coords'][pid]) for pid in selected_ids]
                    scales = np.concatenate([np.full((c, 1), npz_data['part_scale'][pid], dtype=np.float32) for pid, c in zip(selected_ids, counts)], axis=0)  # M, 1
                    translations = np.concatenate([np.broadcast_to(npz_data['part_center'][pid].astype(np.float32), (c, 3)) for pid, c in zip(selected_ids, counts)], axis=0)  # M, 3
                    world_points = torch.from_numpy(((all_coords+0.5) / 64 - 0.5)/ scales + translations) + 0.5  # M, 3
                    voxel_coords = (world_points * 63).round().long().clamp(0, 63)  # M, 3
                    part_cache = torch.zeros(64, 64, 64, dtype=torch.long)
                    part_cache = part_cache.index_put_((voxel_coords[:, 0], voxel_coords[:, 1], voxel_coords[:, 2]), torch.tensor(1, dtype=part_cache.dtype))
                    part_cache = part_cache[None].float()
            
            # import open3d as o3d
            # pcd = o3d.geometry.PointCloud()
            # pcd.points = o3d.utility.Vector3dVector(torch.argwhere(part_cache[0] > 0).cpu().numpy())
            # o3d.io.write_point_cloud("part_cache.ply", pcd)
            # pcd.points = o3d.utility.Vector3dVector(torch.argwhere(global_ss[0] > 0).cpu().numpy())
            # o3d.io.write_point_cloud("global.ply", pcd)
            
            else:
                part_cache = torch.zeros(1, 64, 64, 64, dtype=torch.float)
            # Return with random condition
            data_dict = dict(image=image, point_map=point_map, global_ss=global_ss, part_ss=part_ss, part_translation=part_translation, part_scale=part_scale, part_cache=part_cache)
        else:
            data_dict = dict(image=image, point_map=point_map, global_ss=global_ss, part_ss=part_ss, part_translation=part_translation, part_scale=part_scale)
        return data_dict

def part_custom_collate(batch):
    """
    Custom collate function that handles sparse tensors along with other batch elements.
    
    Args:
        batch: List of dictionaries containing 'target_feats', 'target_coords', 'condition_feats', 'condition_coords', 'source' and 'ref'
        
    Returns:
        Dictionary with batched data
    """
    # Initialize lists to hold the batched data
    batched_image = []
    batched_point_map = []
    batched_global_ss = []
    batched_part_ss = []
    batched_part_translation = []
    batched_part_scale = []
    if 'part_cache' in batch[0]:
        batched_part_cache = []
    for sample in batch:
        # Handle target sparse tensor components
        batched_image.append(sample['image'])
        batched_point_map.append(sample['point_map'])
        batched_global_ss.append(sample['global_ss'])
        batched_part_ss.append(sample['part_ss'])
        batched_part_translation.append(sample['part_translation'])
        batched_part_scale.append(sample['part_scale'])
        if 'part_cache' in sample:
            batched_part_cache.append(sample['part_cache'])

    batched_image = torch.stack(batched_image, dim=0)
    batched_point_map = torch.stack(batched_point_map, dim=0)
    batched_global_ss = torch.stack(batched_global_ss, dim=0)
    batched_part_ss = torch.stack(batched_part_ss, dim=0)
    batched_part_translation = torch.stack(batched_part_translation, dim=0)
    batched_part_scale = torch.stack(batched_part_scale, dim=0)
    batch_data_dict = {'image': batched_image,
                    'point_map': batched_point_map,
                    'global_ss': batched_global_ss,
                    'part_ss': batched_part_ss,
                    'part_translation': batched_part_translation,
                    'part_scale': batched_part_scale}
    if 'part_cache' in batch[0]:
        batched_part_cache = torch.stack(batched_part_cache, dim=0)
        batch_data_dict['part_cache'] = batched_part_cache

    return batch_data_dict

class SAM3DPartDataset_ultrashape(Dataset):
    def __init__(self, data_files="/root/jiahao/code/sam-3d-objects/partgen_data", 
                    task='rgb', random_sample=-1, num_views=1, test_mode=False):
        
        self.data_files = os.path.join(data_files, 'part_renders')
        self.data_list = os.listdir(self.data_files)
        self.data = []
        for data_idx in self.data_list:
            data_path = os.path.join(self.data_files, data_idx)
            self.data.append(data_path)

        if test_mode:
            self.data = self.data[-1000:]
        else:
            self.data = self.data[:-1000]
        self.to_Tensor = T.ToTensor()
        self.task = task
        self.random_sample = random_sample
        self.num_views = num_views
        self.default_image_size = 518
        self.pc_size = 163840
        self.pc_sharpedge_size = 0
        self.sharpedge_label = True
        self.return_normal = True

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        while True:
            try:
                return self._load_item(idx)
            except Exception as e:
                # print("Error loading item", e)
                idx = random.randint(0, len(self.data) - 1)
    

    def load_surface_points(self, sample_file_path):
        data = np.load(sample_file_path)
        surface_og = (np.asarray(data['clean_surface_points'])-0.5) * 2 
        normal = np.asarray(data['clean_surface_normals']) 
        surface_og_n = np.concatenate([surface_og, normal], axis=1) 
        rng = np.random.default_rng()

        # hard code: first 300k are uniform, last 300k are sharp
        assert surface_og_n.shape[0] == 600000, f"assume that suface points = 30w uniform + 30w curvature, but {len(surface_og_n)=}"
        coarse_surface = surface_og_n[:300000]
        sharp_surface = surface_og_n[300000:]

        surface_normal = []
        rng = np.random.default_rng()
        if self.pc_size > 0:
            ind = rng.choice(coarse_surface.shape[0], self.pc_size // 2, replace=False)
            coarse_surface = coarse_surface[ind]
            if self.sharpedge_label:
                sharpedge_label = np.zeros((self.pc_size // 2, 1))
                coarse_surface = np.concatenate((coarse_surface, sharpedge_label), axis=1)
            surface_normal.append(coarse_surface)

            ind_sharpedge = rng.choice(sharp_surface.shape[0], self.pc_size // 2, replace=False)
            sharp_surface = sharp_surface[ind_sharpedge]
            if self.sharpedge_label:
                sharpedge_label = np.ones((self.pc_size // 2, 1))
                sharp_surface = np.concatenate((sharp_surface, sharpedge_label), axis=1)
            surface_normal.append(sharp_surface)
        
        surface_normal = np.concatenate(surface_normal, axis=0)
        surface_normal = torch.FloatTensor(surface_normal)
        surface = surface_normal[:, 0:3]
        normal = surface_normal[:, 3:6]
        assert surface.shape[0] == self.pc_size + self.pc_sharpedge_size

        normal = torch.nn.functional.normalize(normal, p=2, dim=1)
        if self.return_normal:
            surface = torch.cat([surface, normal], dim=-1)
        if self.sharpedge_label:
            surface = torch.cat([surface, surface_normal[:, -1:]], dim=-1)

        return surface

    def _load_item(self, idx):
        item = self.data[idx]
        data_idx = item.split('/')[-1]
        image_idx = random.randint(5, 25)
        npz_file_path = os.path.join(item, 'render_results_2.npz')
        # npz_file_path = os.path.join(item, 'render_results.npz')
        npz_data = np.load(npz_file_path, allow_pickle=True)
        mask_ids_list = np.unique(npz_data['semantics'][image_idx])
        mask_id = random.choice(list(mask_ids_list[:-1]))
        mask = (npz_data['semantics'][image_idx] == mask_id).astype(np.uint8)
        bbox_indices = torch.nonzero(torch.tensor(mask))
        y_indices = bbox_indices[:, 0]
        x_indices = bbox_indices[:, 1]
        min_x = torch.min(x_indices).item()
        min_y = torch.min(y_indices).item()
        max_x = torch.max(x_indices).item()
        max_y = torch.max(y_indices).item()
        bbox = (min_x, min_y, max_x, max_y)
        bbox_w, bbox_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if bbox_w < 30 or bbox_h < 30 or bbox_indices.shape[0] < 500:
            raise BoundingBoxError("Bounding box dimensions must be at least 30x30.")
        sample_file_path = os.path.join(self.data_files.split('part_renders')[0], 'ultrashape_sample', data_idx + '.npz')
        surface_pcd = self.load_surface_points(sample_file_path)
        if self.task == 'rgb':
            image_file = os.path.join(item, 'renders_cond', str(image_idx).zfill(3) + '.png')
            image = load_image(image_file)
        elif self.task == 'normal':
            image = npz_data['normal'][image_idx] * 255
            image[image == 255*255] = 0
            image = image.clip(0, 255)
            # import torchvision
            # torchvision.utils.save_image(torch.tensor(image).permute(2,0,1)/255, 'normal.png')
        depth_map = npz_data['depths'][image_idx]  # H, W
        extrinsics = npz_data['extrinsics'].reshape(30,4,4)[image_idx]  # 4, 4
        intrinsics = npz_data['intrinsics'].reshape(30,3,3)[image_idx]  # 3, 3
        intrinsics[:2, :] *= depth_map.shape[0]
        point_map = blender_depth_2_nocs(depth_map[None], intrinsics[None].astype(np.float32), np.linalg.inv(extrinsics.astype(np.float32))[None])[0]  # H, W, 3
        point_map[depth_map!=255] = (point_map[depth_map!=255] + 0.5).clip(0,1)
        point_map[depth_map==255] = -1
        point_map = torch.tensor(point_map).permute(2,0,1).float()  # 3, H, W
        image = merge_image_and_mask(image, mask).permute(2, 0, 1)  # C, H, W
        part_translation = torch.tensor(npz_data['part_center'][mask_id]).float() # 3
        part_scale = torch.tensor(npz_data['part_scale'][mask_id][None]).float()  # 1
        # part_coord = torch.tensor(npz_data['part_coords'][mask_id]).to(torch.int32)  # N, 3
        part_coord = torch.from_numpy(np.asarray(npz_data['part_coords'][mask_id], dtype=np.int32))
        part_ss = torch.zeros(64, 64, 64, dtype=torch.long)
        part_ss = part_ss.index_put_((part_coord[:,0], part_coord[:,1], part_coord[:,2]), torch.tensor(1, dtype=part_ss.dtype, device=part_ss.device))
        part_ss = part_ss[None].float()
        # Return with random condition
        data_dict = dict(image=image, point_map=point_map, global_ss=surface_pcd, part_ss=part_ss, part_translation=part_translation, part_scale=part_scale)
        return data_dict

def part_ultrashape_custom_collate(batch):
    """
    Custom collate function that handles sparse tensors along with other batch elements.
    
    Args:
        batch: List of dictionaries containing 'target_feats', 'target_coords', 'condition_feats', 'condition_coords', 'source' and 'ref'
        
    Returns:
        Dictionary with batched data
    """
    # Initialize lists to hold the batched data
    batched_image = []
    batched_point_map = []
    batched_global_ss = []
    batched_part_ss = []
    batched_part_translation = []
    batched_part_scale = []
    for sample in batch:
        # Handle target sparse tensor components
        batched_image.append(sample['image'])
        batched_point_map.append(sample['point_map'])
        batched_global_ss.append(sample['global_ss'])
        batched_part_ss.append(sample['part_ss'])
        batched_part_translation.append(sample['part_translation'])
        batched_part_scale.append(sample['part_scale'])
    
    batched_image = torch.stack(batched_image, dim=0)
    batched_point_map = torch.stack(batched_point_map, dim=0)
    batched_global_ss = torch.stack(batched_global_ss, dim=0)
    batched_part_ss = torch.stack(batched_part_ss, dim=0)
    batched_part_translation = torch.stack(batched_part_translation, dim=0)
    batched_part_scale = torch.stack(batched_part_scale, dim=0)

    batch_data_dict = {'image': batched_image,
                       'point_map': batched_point_map,
                       'global_ss': batched_global_ss,
                       'part_ss': batched_part_ss,
                       'part_translation': batched_part_translation,
                       'part_scale': batched_part_scale}
    
    return batch_data_dict

class MVDataset(Dataset):
    def __init__(self, data_files="/root/public-read/partgen_xl_data", 
                    task='rgb', rand_mask=False, random_sample=-1, num_views=4, test_mode=False):
        
        self.data_files = os.path.join(data_files, 'part_renders')
        self.data_list = os.listdir(self.data_files)
        self.data = []
        for data_idx in self.data_list:
            data_path = os.path.join(self.data_files, data_idx)
            self.data.append(data_path)

        if test_mode:
            self.data = self.data[-1000:]
        else:
            self.data = self.data[:-1000]
        self.to_Tensor = T.ToTensor()
        self.task = task
        self.random_sample = random_sample
        self.num_views = num_views
        self.default_image_size = 518
        self.rand_mask = rand_mask
        if self.rand_mask:
            self.mask_generator = create_default_mask_generator()

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        while True:
            try:
                return self._load_item(idx)
            except Exception as e:
                # print("Error loading item", e)
                idx = random.randint(0, len(self.data) - 1)

    def _prepare_batch(
        self,
        imgs: torch.Tensor,        # (B,3,H,W), float32 [0,1]
        masks: torch.Tensor,       # (B,1,H,W), float32 [0,1]
        pointmaps: torch.Tensor,   # (B,3,H,W), float32
        depth_maps: torch.Tensor,  # (B,1,H,W), float32
        resolution: int = 518,
        no_background: bool = True,
        rand_crop: bool = False,
        rand_crop_box_factor: float = 1.0,
        return_grid: bool = False,
    ):
        """
        Crop and resize images, masks, pointmaps, and depth maps using foreground bbox.
        Returns imgs_out, masks_out, pointmaps_out, depth_maps_out — all (B,*,res,res).

        rand_crop follows the released SAM 3D
        crop_around_mask_with_random_box_size_factor transform: each view uses a
        centered square crop with factor 1 + U(0, 1) * rand_crop_box_factor.
        There is no center jitter. All modalities share the same sampling grid.
        """
        B, C, H, W = imgs.shape

        if no_background:
            imgs = imgs * masks

        inf = torch.tensor(1e5, device=imgs.device, dtype=torch.long)
        mask_bool = (masks[:, 0] > 0.5)

        ys = torch.arange(H, device=imgs.device).view(1, H, 1).expand(B, H, W)
        xs = torch.arange(W, device=imgs.device).view(1, 1, W).expand(B, H, W)

        y0 = torch.where(mask_bool, ys, inf).flatten(1).min(dim=1)[0].clamp(max=H-1).float()
        x0 = torch.where(mask_bool, xs, inf).flatten(1).min(dim=1)[0].clamp(max=W-1).float()
        y1 = torch.where(mask_bool, ys, torch.zeros_like(ys) - inf).flatten(1).max(dim=1)[0].clamp(min=0).float()
        x1 = torch.where(mask_bool, xs, torch.zeros_like(xs) - inf).flatten(1).max(dim=1)[0].clamp(min=0).float()

        no_fg = (mask_bool.sum(dim=[1, 2]) == 0)
        y0 = torch.where(no_fg, torch.zeros_like(y0), y0)
        x0 = torch.where(no_fg, torch.zeros_like(x0), x0)
        y1 = torch.where(no_fg, torch.full_like(y1, H-1), y1)
        x1 = torch.where(no_fg, torch.full_like(x1, W-1), x1)

        cy = (y0 + y1) * 0.5
        cx = (x0 + x1) * 0.5
        base_ext = torch.max(y1 - y0, x1 - x0)

        if rand_crop:
            if rand_crop_box_factor < 0:
                raise ValueError("rand_crop_box_factor must be non-negative")

            # Match the released compute_mask_bbox implementation, including its
            # integer bbox coordinates. torchvision.crop treats x1/y1 as exclusive.
            fac = torch.tensor(
                [1.0 + random.uniform(0, 1) * rand_crop_box_factor for _ in range(B)],
                device=imgs.device,
                dtype=imgs.dtype,
            )
            side = torch.floor(torch.clamp(base_ext, min=2) * fac)
            half_side = torch.floor(side / 2)
            y0n = torch.trunc(cy - half_side)
            y1n = torch.trunc(cy + half_side)
            x0n = torch.trunc(cx - half_side)
            x1n = torch.trunc(cx + half_side)

            # Use the same integer crop-then-resize sequence as the released
            # transform. In particular, nearest interpolation here has different
            # tie-breaking from a single affine grid_sample at some pixels.
            images_cropped = []
            masks_cropped = []
            pointmaps_cropped = []
            depths_cropped = []
            for i in range(B):
                top = int(y0n[i].item())
                left = int(x0n[i].item())
                height = int((y1n[i] - y0n[i]).item())
                width = int((x1n[i] - x0n[i]).item())
                images_cropped.append(F.interpolate(
                    TF.crop(imgs[i], top, left, height, width)[None],
                    size=(resolution, resolution), mode='bilinear', align_corners=False,
                )[0])
                masks_cropped.append(F.interpolate(
                    TF.crop(masks[i], top, left, height, width)[None],
                    size=(resolution, resolution), mode='nearest',
                )[0])
                pointmaps_cropped.append(F.interpolate(
                    TF.crop(pointmaps[i], top, left, height, width)[None],
                    size=(resolution, resolution), mode='nearest',
                )[0])
                depths_cropped.append(F.interpolate(
                    TF.crop(depth_maps[i], top, left, height, width)[None],
                    size=(resolution, resolution), mode='nearest',
                )[0])
            outputs = (
                torch.stack(images_cropped),
                torch.stack(masks_cropped),
                torch.stack(pointmaps_cropped),
                torch.stack(depths_cropped),
            )
            if return_grid:
                raise ValueError("return_grid is only supported for the deterministic crop")
            return outputs
        else:
            side = base_ext * 1.2
            y0n = (cy - side / 2).clamp(0, H-1)
            y1n = (cy + side / 2).clamp(0, H-1)
            x0n = (cx - side / 2).clamp(0, W-1)
            x1n = (cx + side / 2).clamp(0, W-1)

        # Preserve the existing deterministic 1.2x validation crop exactly.
        scale_y = (y1n - y0n) / (H - 1)
        scale_x = (x1n - x0n) / (W - 1)
        trans_y = (y0n + y1n - (H - 1)) / (H - 1)
        trans_x = (x0n + x1n - (W - 1)) / (W - 1)

        A = torch.zeros(B, 2, 3, device=imgs.device, dtype=imgs.dtype)
        A[:, 0, 0] = scale_x
        A[:, 1, 1] = scale_y
        A[:, 0, 2] = trans_x
        A[:, 1, 2] = trans_y

        # affine_grid output shape is (B, res, res, 2) — channel-count independent
        grid = F.affine_grid(A, [B, 3, resolution, resolution], align_corners=False)
        imgs_out       = F.grid_sample(imgs,       grid, mode='bilinear', align_corners=False, padding_mode='zeros')
        masks_out      = F.grid_sample(masks,      grid, mode='nearest', align_corners=False, padding_mode='zeros')
        pointmaps_out  = F.grid_sample(pointmaps,  grid, mode='nearest', align_corners=False, padding_mode='border')
        depth_maps_out = F.grid_sample(depth_maps, grid, mode='nearest', align_corners=False, padding_mode='border')

        if return_grid:
            return imgs_out, masks_out, pointmaps_out, depth_maps_out, grid
        return imgs_out, masks_out, pointmaps_out, depth_maps_out

    def _load_item(self, idx):
        item = self.data[idx]
        npz_file_path = os.path.join(item, 'render_results.npz')
        npz_data = np.load(npz_file_path, allow_pickle=True)
        _data_len = len(npz_data['depths'])

        # Sample num_views random view indices (without replacement when possible)
        # image_indices = random.sample(range(_data_len), self.num_views)
        image_indice = random.sample(range(_data_len), 1)[0]
        image_indices = [(image_indice + i)%_data_len for i in range(self.num_views)]

        extrinsics_all = npz_data['extrinsics'].reshape(-1, 4, 4)
        intrinsics_all = npz_data['intrinsics'].reshape(-1, 3, 3)

        imgs_list       = []
        masks_list      = []
        pointmaps_list  = []
        depth_maps_list = []
        
        for image_idx in image_indices:
            # --- image ---
            image_file = os.path.join(item, 'renders_cond', str(image_idx).zfill(3) + '.png')
            image = load_image(image_file)  # H, W, 3, uint8
            image_tensor = torch.tensor(image).float() / 255.0  # H, W, 3
            image_tensor = image_tensor.permute(2, 0, 1)[:3]        # 3, H, W

            # --- mask ---
            mask = npz_data['mask'][image_idx]                  # H, W
            mask = (mask > 0).astype(np.uint8)
            mask_tensor = torch.tensor(mask).float().unsqueeze(0)  # 1, H, W

            # --- depth → pointmap ---
            depth_map  = npz_data['depths'][image_idx]           # H, W
            extrinsics = extrinsics_all[image_idx]               # 4, 4
            intrinsics = intrinsics_all[image_idx].copy()        # 3, 3  (copy to avoid in-place mutation)
            intrinsics[:2, :] *= depth_map.shape[0]
            point_map = blender_depth_2_nocs(
                depth_map[None],
                intrinsics[None].astype(np.float32),
                np.linalg.inv(extrinsics.astype(np.float32))[None]
            )[0]  # H, W, 3
            point_map[depth_map != 255] = (point_map[depth_map != 255] + 0.5).clip(0, 1)
            point_map[depth_map == 255] = -1
            depth_map[depth_map == 255] = -1
            point_map = torch.tensor(point_map).permute(2, 0, 1).float()  # 3, H, W

            depth_map_tensor = torch.tensor(depth_map).float().unsqueeze(0)  # 1, H, W

            imgs_list.append(image_tensor)
            masks_list.append(mask_tensor)
            pointmaps_list.append(point_map)
            depth_maps_list.append(depth_map_tensor)

        # Stack views: (V, C, H, W)
        imgs       = torch.stack(imgs_list,       dim=0)  # V, 3, H, W
        masks      = torch.stack(masks_list,      dim=0)  # V, 1, H, W
        pointmaps  = torch.stack(pointmaps_list,  dim=0)  # V, 3, H, W
        depth_maps = torch.stack(depth_maps_list, dim=0)  # V, 1, H, W

        # Crop + resize all modalities with the same affine transform
        imgs_out, masks_out, pointmaps_out, depth_maps_out = self._prepare_batch(
            imgs, masks, pointmaps, depth_maps, resolution=self.default_image_size
        )

        # --- Occlusion mask augmentation ---
        V, _, H_res, W_res = imgs_out.shape
        if self.rand_mask:
            occ_mask_list = []
            for v in range(V):
                img_np   = imgs_out[v].permute(1, 2, 0).cpu().numpy() * 255  # H, W, 3
                depth_np = depth_maps_out[v, 0].cpu().numpy()                 # H, W
                occ_mask = 1 - self.mask_generator.generate_mask_with_image_and_depth(img_np, depth_np)
                occ_mask_list.append(torch.tensor(occ_mask).float().unsqueeze(0))  # 1, H, W
            occ_masks = torch.stack(occ_mask_list, dim=0)  # V, 1, H, W
        else:
            occ_masks = torch.zeros(V, 1, H_res, W_res, dtype=torch.float32)

        # Apply occ_mask: zero out occluded regions in image and pointmap
        imgs_out      = imgs_out      * (1 - occ_masks)           # V, 3, H, W
        pointmaps_out = pointmaps_out * (1 - occ_masks)          # V, 3, H, W
        # Remove occluded pixels from foreground mask
        masks_out[occ_masks == 1.] = 0.         # V, 1, H, W

        # --- Transform pointmaps to first-view camera coordinate system ---
        # extrinsics_all[i] is w2c (world-to-camera), which is what blender_depth_2_nocs
        # already inverts (c2w) to produce world-space points.
        w2c_0 = torch.tensor(extrinsics_all[image_indices[0]], dtype=torch.float32)  # 4, 4
        R = w2c_0[:3, :3]  # 3, 3
        t = w2c_0[:3, 3]   # 3,

        # Valid pixels are where the foreground mask (after occ) is positive.
        # Their stored value = world_xyz + 0.5 (clipped to [0,1]).
        # Invalid pixels (background/occluded) are 0 and must stay 0 after transform.
        valid_flat = (masks_out > 0.5).reshape(V, 1, -1)          # V, 1, N
        pm_flat    = pointmaps_out.reshape(V, 3, -1)               # V, 3, N

        # Un-normalize → actual world coords in NOCS space [-0.5, 0.5]
        xyz_world = pm_flat                                   # V, 3, N

        # Apply w2c:  xyz_cam = R @ xyz_world + t
        xyz_cam = torch.einsum('ij,vjn->vin', R, xyz_world) \
                  + t.view(3, 1)                                    # V, 3, N

        # Re-normalize to [0,1] with the same +0.5 convention, zero invalid pixels
        # xyz_cam_norm = (xyz_cam + 0.5).clamp(0.0, 1.0)            # V, 3, N
        xyz_cam_norm = xyz_cam
        xyz_cam_norm = xyz_cam_norm * valid_flat.float()            # zero out bg/occ

        pointmaps_out = xyz_cam_norm.reshape(V, 3, H_res, W_res)   # V, 3, H, W

        # --- global shape voxel grid ---
        global_coord = torch.tensor(npz_data['coords']).to(torch.int32)  # N, 3
        global_ss = torch.zeros(64, 64, 64, dtype=torch.long)
        global_ss = global_ss.index_put_(
            (global_coord[:, 0], global_coord[:, 1], global_coord[:, 2]),
            torch.tensor(1, dtype=global_ss.dtype)
        )
        global_ss = global_ss[None].float()  # 1, 64, 64, 64

        data_dict = dict(
            image=imgs_out,          # V, 3, res, res
            mask=masks_out,          # V, 1, res, res
            pointmap=pointmaps_out,  # V, 3, res, res  (in first-view camera space)
            occ_mask=occ_masks,      # V, 1, res, res
            global_ss=global_ss,     # 1, 64, 64, 64
            w2c=w2c_0,               # 4, 4  (first-view world-to-camera matrix)
        )
        return data_dict


# ============================================================================
# HypersimMVSingleObjectDataset
# ----------------------------------------------------------------------------
# 把 HyperSim `single_objects_processed/<scene>/<obj>/` 数据接入 partgen 风格的
# 多视角单物体训练流程。出口 `data_dict` 与上面的 `MVDataset` 完全一致，因此
# `mv_custom_collate` / pipeline 接口 0 改动。
#
# 与 partgen `MVDataset` 的字段级差异详见 HYPERSIM_DATASET_NOTES.md §1。每一处
# 与 partgen 不同的代码段都标了 `# DIFF vs partgen: ...` 注释。
#
# 必须先跑过 `scripts/hypersim_so/precompute_object_meta.py`，每个 (scene, obj)
# 目录下会有：
#   - voxel.npz         coords (M,3 int16) + resolution
#   - object_meta.json  world_bbox_meters / num_views / ...
# ============================================================================
from pathlib import Path as _Path

def _voxel_yaw_rotation(k: int) -> np.ndarray:
    """绕 voxel grid 第 3 轴（canonical z，竖直）转 k·90° 的 3×3 旋转：k=1 把 (x,y)→(-y,x)。"""
    k = int(k) % 4
    c, s_ = [1, 0, -1, 0][k], [0, 1, 0, -1][k]
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _apply_voxel_yaw(global_ss: torch.Tensor, w2c_0_nocs: torch.Tensor, k: int):
    """[2026-10-10] 两阶段解冻 shape 的 stage-1：把 GT 体素绕 grid 中心 (31.5,31.5) 的竖直轴转 k·90°，
    让 shape 目标与 base 生成朝向一致（4 选 1，见 scripts/hypersim_so/shape_yaw_align_20261010.py）。
    同步右乘 w2c_0_nocs：NOCS_05 = (idx+0.5)/64，grid 中心即 NOCS 0.5；p' = R(p-0.5)+0.5，
    w2c' = w2c @ [R^T | 0.5 - R^T·0.5]，使旋转后每个体素的世界/相机位置逐点不变（位姿监督目标不变）。
    返回新的 (global_ss, w2c_0_nocs)；k%4==0 时原样返回。"""
    k = int(k) % 4
    if k == 0:
        return global_ss, w2c_0_nocs
    idx = torch.nonzero(global_ss[0] > 0, as_tuple=False)            # N,3 (x,y,z)
    x, y, z = idx[:, 0], idx[:, 1], idx[:, 2]
    for _ in range(k):                                                 # (x,y) -> (63-y, x)，整数精确
        x, y = 63 - y, x
    rotated = torch.zeros_like(global_ss[0], dtype=torch.long)
    rotated = rotated.index_put_((x, y, z), torch.tensor(1, dtype=rotated.dtype))
    R = _voxel_yaw_rotation(k)
    A = np.eye(4, dtype=np.float32)
    A[:3, :3] = R.T
    A[:3, 3] = 0.5 - R.T @ np.full(3, 0.5, dtype=np.float32)
    w2c_new = (w2c_0_nocs.float() @ torch.from_numpy(A)).contiguous()
    return rotated[None].float(), w2c_new


_HYPERSIM_VOXEL_SOURCES = {
    'legacy': ('object_meta.json', 'voxel.npz'),
    'sam3d_posY': ('object_meta_sam3d_posY.json', 'voxel_sam3d_posY.npz'),
    'sam3d_negY': ('object_meta_sam3d_negY.json', 'voxel_sam3d_negY.npz'),
    'sam3d_oa': ('object_meta_sam3d_oa.json', 'voxel_sam3d_oa.npz'),
    'sam3d_oa_frontfix': ('object_meta_sam3d_oa_frontfix.json', 'voxel_sam3d_oa_frontfix.npz'),
    # TRELLIS-style: bbox-centered + scaled-to-[-0.5,0.5] + Open3D surface voxelization.
    # Meta carries voxel_canonical_center_asset (bbox-center offset) for pose recovery.
    'sam3d_oa_frontfix_o3d': ('object_meta_sam3d_oa_frontfix_o3d.json', 'voxel_sam3d_oa_frontfix_o3d.npz'),
}


def _validated_world_bbox(bbox, context='world_bbox_meters'):
    """Return a validated bbox center and scalar max extent.

    Legacy HyperSim metadata stores ``max_extent`` directly, while MARCO
    stores only ``lo``/``hi``.  Preserve the explicit legacy value when it is
    available; otherwise derive the same scalar used by the precompute code.
    """
    if not isinstance(bbox, dict):
        raise ValueError(f'{context}: bbox must be a JSON object')

    try:
        center = np.asarray(bbox['center'], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'{context}: missing or invalid center') from exc
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError(f'{context}: center must contain 3 finite values, got {center!r}')

    if 'max_extent' in bbox:
        try:
            max_extent = float(bbox['max_extent'])
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{context}: invalid max_extent={bbox["max_extent"]!r}') from exc
    else:
        try:
            lo = np.asarray(bbox['lo'], dtype=np.float32)
            hi = np.asarray(bbox['hi'], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{context}: max_extent is absent and lo/hi are missing or invalid') from exc
        if lo.shape != (3,) or hi.shape != (3,) or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError(f'{context}: lo/hi must each contain 3 finite values')
        extents = hi - lo
        if not np.all(extents > 0):
            raise ValueError(f'{context}: every hi-lo extent must be positive, got {extents.tolist()}')
        max_extent = float(extents.max())

    if not np.isfinite(max_extent) or max_extent <= 0:
        raise ValueError(f'{context}: max_extent must be finite and positive, got {max_extent!r}')
    return center, max_extent


def load_frame_allowlist(path):
    """读逐帧白名单 JSON: {"scene/obj": [0, 3, 7, ...]} → {key: frozenset(int)}。

    也接受 {"frames": {...}, ...} 的包装格式（生成脚本会带 meta 字段）。
    """
    with open(path) as stream:
        payload = json.load(stream)
    frames = payload.get('frames', payload) if isinstance(payload, dict) else payload
    if not isinstance(frames, dict) or not frames:
        raise ValueError(f'frame allowlist 为空或格式不对: {path}')
    allowlist = {}
    for key, views in frames.items():
        if '/' not in key:
            raise ValueError(f'frame allowlist key 需为 "scene/object"，收到 {key!r} ({path})')
        picked = frozenset(int(v) for v in views)
        if len(picked) < 2:
            raise ValueError(f'{key}: 白名单只有 {len(picked)} 帧，无法组成 2 帧对 ({path})')
        allowlist[key] = picked
    return allowlist


def apply_frame_allowlist(ds, path, label='train', strict=True, restrict_objects=True):
    """把逐帧白名单挂到（可能是 Mixed/Concat 包装的）dataset 上。

    restrict_objects=True 时把 ds.data 收缩到白名单里的物体——白名单生成脚本只收录
    "≥2 帧通过且存在满足 min_deg 视差的通过帧对" 的物体，所以这一步等价于物体级过滤。
    """
    allowlist = load_frame_allowlist(path) if not isinstance(path, dict) else path
    children = getattr(ds, 'datasets', None)
    if children is not None:
        for child in children:
            apply_frame_allowlist(child, allowlist, label=label, strict=strict,
                                  restrict_objects=restrict_objects)
        return ds
    ds._frame_allowlist = allowlist
    ds._frame_allowlist_strict = bool(strict)
    if restrict_objects:
        before = len(ds.data)
        ds.data = [(s, o) for (s, o) in ds.data if f'{s}/{o}' in allowlist]
        if not ds.data:
            raise RuntimeError(f'{label}: 逐帧白名单与物体名单无交集（{before} 个物体全被剔除）')
        print(f'[frame-allowlist] {label}: {before} → {len(ds.data)} 个物体, '
              f'白名单帧总数 {sum(len(allowlist[f"{s}/{o}"]) for s, o in ds.data)}')
    return ds


def _stack_views_on_common_canvas(imgs, masks, pointmaps, depths, pointmaps_meters=None):
    """Center-pad mixed portrait/landscape views, then stack each modality.

    MARCO scenes may switch sensor orientation between allowed frames.  The
    geometry has already been unprojected before this point, so padding all
    aligned modalities onto one canvas is sufficient and does not alter K.

    pointmaps_meters（可选，整帧路用）是**未经物体盒子归一化**的世界米制图，所以
    padding 不能用 -1（那在米制里是合法坐标，会变成假的背景点），必须用 NaN。
    """
    groups = (imgs, masks, pointmaps, depths)
    if pointmaps_meters is not None:
        groups = groups + (pointmaps_meters,)
    count = len(imgs)
    if count == 0 or any(len(group) != count for group in groups):
        raise ValueError('view modality lists must be non-empty and have equal length')
    heights = [int(tensor.shape[-2]) for tensor in imgs]
    widths = [int(tensor.shape[-1]) for tensor in imgs]
    for index in range(count):
        shape = (heights[index], widths[index])
        if any(tuple(group[index].shape[-2:]) != shape for group in groups[1:]):
            raise ValueError(f'view {index}: image/mask/pointmap/depth spatial shapes differ')
    target_h, target_w = max(heights), max(widths)

    def pad_group(group, value):
        padded = []
        for tensor in group:
            dh, dw = target_h - tensor.shape[-2], target_w - tensor.shape[-1]
            left, right = dw // 2, dw - dw // 2
            top, bottom = dh // 2, dh - dh // 2
            padded.append(F.pad(tensor, (left, right, top, bottom), value=value))
        return torch.stack(padded, dim=0)

    stacked = (
        pad_group(imgs, 0.0),
        pad_group(masks, 0.0),
        pad_group(pointmaps, -1.0),
        pad_group(depths, -1.0),
    )
    if pointmaps_meters is not None:
        stacked = stacked + (pad_group(pointmaps_meters, float('nan')),)
    return stacked


def camera_pointmap_from_nocs(pm_flat, valid_flat, R, t, sentinel=-1.):
    """裁剪路 NOCS pointmap (V,3,N) → view-0 相机米制；mask (V,1,N) 内的无效深度哨兵像素置 NaN。

    [2026-10-08] 第 6 步对无效深度写 `point_map[invalid] = -1`（NOCS [0,1] 域外的哨兵），这里换回米制时
    哨兵曾被当成真实点：变成 center − 1.5·max_extent·(1,1,1) 这个物体盒外的固定假点（有限值，
    PointPatchEmbed 的 isfinite 判不出）。MARCO 激光深度在 mask 内有 ~9.6% 这种像素（一半物体 >5%），
    其余三源为 0。改成 NaN → get_input 剔除 → invalid_xyz_token，与整帧路一致。mask 外像素与过去一样乘 0。
    """
    xyz_cam = torch.einsum('ij,vjn->vin', R, pm_flat) + t.view(3, 1)          # 全像素的 cam 坐标
    bad = (pm_flat == sentinel).all(dim=1, keepdim=True) & (valid_flat > 0.5)  # V, 1, N：mask 内的哨兵
    xyz_cam = xyz_cam.masked_fill(bad, float('nan'))
    return xyz_cam * valid_flat.float()


def _full_frame_camera_pointmap(pointmaps_meters, depths, w2c_0_meters, strict=False):
    """整帧 pointmap → view-0 相机米制，validity 由真实深度给出。

    pointmaps_meters : (V, 3, H, W) **世界米制**，未经物体盒子归一化，所以背景保持
                       真实距离。画布填充为 NaN。
    depths           : (V, 1, H, W) 米，无效像素与画布填充为 -1。
    w2c_0_meters     : (4, 4) 世界米 → view-0 PyTorch3D 相机米。
    strict           : 打开后拒绝取值域落在 [0, 1] 的输入（那是 NOCS 的指纹）。

    [2026-09-22] 这个函数存在的唯一原因是历史上 9b 误用了第 5-6 步 clip 到 [0, 1] 的
    NOCS 图，把整帧背景压到物体盒子表面，于是训练看到的"场景"只有物体那么大，而推理
    链给的是真实房间。两端不一致会让所有除以 SSI 场景尺度的目标（scale 恒是，
    translation 在 scene 归一化下也是）在训练与部署之间差一个倍数。
    """
    if pointmaps_meters.dim() != 4 or pointmaps_meters.shape[1] != 3:
        raise ValueError(f'pointmaps_meters must be (V, 3, H, W), got {tuple(pointmaps_meters.shape)}')
    if strict:
        finite = pointmaps_meters[torch.isfinite(pointmaps_meters)]
        if finite.numel() and float(finite.min()) >= 0.0 and float(finite.max()) <= 1.0:
            raise ValueError(
                'full-frame pointmap must be in world meters, not object-box NOCS: '
                'values all fall inside [0, 1]')
    views = pointmaps_meters.shape[0]
    rotation = w2c_0_meters[:3, :3].to(pointmaps_meters)
    translation = w2c_0_meters[:3, 3].to(pointmaps_meters)
    camera = torch.einsum('ij,vjn->vin', rotation,
                          pointmaps_meters.reshape(views, 3, -1)) + translation.view(3, 1)
    camera = camera.reshape(pointmaps_meters.shape)
    valid = depths > 0
    return torch.where(valid, camera, torch.full_like(camera, float('nan')))


def _select_view_pair(fas, dirs, V, min_deg, random_pair):
    """2 帧（视差感知）选帧。返回 [view0, view1]（view0=参考帧）。

    fas  : (V,) 每帧 apparent size（mask 前景/整图）。
    dirs : (V,3) 物体中心→相机中心单位向量（米-world），夹角=绕物体视差。
    选合法对（夹角 ≥ min_deg），对内 apparent 最大的 = view0。无逐帧可见度门槛
    （可见度只在物体级 build_2frame_subset 做）。
      random_pair=True  : 训练，随机合法对。
      random_pair=False : eval/infer，确定性（view0=全局 apparent 最大，
                          view1=与 view0 夹角≥min 的帧里 apparent 最大）。
    无任何 ≥min_deg 对时放宽为"夹角最大的一对"。
    """
    fas = np.asarray(fas); dirs = np.asarray(dirs, dtype=np.float64)
    cos_min = float(np.cos(np.deg2rad(min_deg)))
    pairs = [(i, j) for i in range(V) for j in range(i + 1, V)
             if float(np.clip(dirs[i] @ dirs[j], -1.0, 1.0)) <= cos_min]   # 夹角 ≥ min_deg
    if not pairs:                                # 放宽：取夹角最大（cos 最小）的一对
        i, j = min(((i, j) for i in range(V) for j in range(i + 1, V)),
                   key=lambda p: float(dirs[p[0]] @ dirs[p[1]]))
        pairs = [(i, j)]
    if random_pair:                              # 训练：随机合法对
        i, j = pairs[random.randrange(len(pairs))]
        return [i, j] if fas[i] >= fas[j] else [j, i]   # 对内 apparent 最大 = view-0
    # eval/infer：确定性 —— v0=全局 apparent 最大；v1=与 v0 夹角≥min 的帧里 apparent 最大
    v0 = int(max(range(V), key=lambda k: fas[k]))
    cand = [j for (i, j) in pairs if i == v0] + [i for (i, j) in pairs if j == v0]
    if not cand:                                 # v0 无合法搭档 → 取 apparent 和最大的合法对
        i, j = max(pairs, key=lambda p: fas[p[0]] + fas[p[1]])
        return [i, j] if fas[i] >= fas[j] else [j, i]
    return [v0, int(max(cand, key=lambda k: fas[k]))]


def _select_views_n(fas, dirs, V, n, min_deg, random_sel):
    """N 帧选帧，泛化 _select_view_pair。返回长度 n 的索引表（view0=参考帧）。

    min_deg（两两视差 ≥ min_deg 的硬门槛）**只对 n==2 生效**：2 帧随机抽可能挑到近乎
    重合的一对（几乎零基线 → pose 无约束），必须强制视差下限。n>2 不设此门槛——6 个
    spread 视角天然绕物体一圈、覆盖足够，硬门槛既没必要还会挤掉好的近正面视角。
      n==1 : apparent 最大帧（eval，与 _single_best_mode 同参考帧）/ 随机帧（训练）。
      n==2 : 委托 _select_view_pair（≥min_deg 视差配对，与 2 帧训练/评测逐字节一致）。
      n>2  :
        random_sel=True（训练）：全部视角里随机 spread 选 n 帧（无视差门槛），再把组内
          apparent 最大的帧转正为 view0（参考帧；与 2 帧"组内 apparent 最大"语义一致）。
        random_sel=False（eval/infer，确定性）：view0=全局 apparent 最大；其余用最远点
          采样（每步取"对已选集合最小夹角最大"的帧 → 覆盖最大化），确定、可复现、无门槛。
    V < n 时循环重复已选帧补齐（与 spread 的有放回语义一致，collate 需等长）。
    """
    if n == 2:
        return _select_view_pair(fas, dirs, V, min_deg, random_sel)
    fas = np.asarray(fas, dtype=np.float64)
    if n == 1:
        return [random.randrange(V)] if random_sel else [int(np.argmax(fas))]
    if random_sel:
        # 训练：随机 spread 选 n 帧（无视差门槛），view0 = 组内 apparent 最大。
        sel = random.sample(range(V), min(n, V))
        i0 = int(max(range(len(sel)), key=lambda i: fas[sel[i]]))
        sel[0], sel[i0] = sel[i0], sel[0]
    else:
        # eval：view0 = 全局 apparent 最大；其余最远点采样（覆盖最大化，确定性，无门槛）。
        dirs = np.asarray(dirs, dtype=np.float64)
        cosm = np.clip(dirs @ dirs.T, -1.0, 1.0)     # (V,V) 两两夹角余弦
        sel = [int(np.argmax(fas))]
        while len(sel) < min(n, V):
            rest = [k for k in range(V) if k not in sel]
            # 选与已选集合"最小夹角最大"(=离得最远)的帧；同分用 apparent 大者兜底
            k = int(min(rest, key=lambda k: (max(cosm[k, s] for s in sel), -fas[k])))
            sel.append(k)
    while len(sel) < n:                          # V < n：循环重复补齐
        sel.append(sel[len(sel) % max(V, 1)])
    return sel


class HypersimMVSingleObjectDataset(Dataset):
    # [2026-10-10] {abs obj_dir: k}，由 train 脚本 --voxel-yaw-align-json 设置；None=关闭
    _voxel_yaw_align = None

    def __init__(self,
                 data_files: str = '/root/chongjie/code/scenegens/hypersim_process/data/single_objects_processed',
                 task: str = 'rgb',
                 rand_mask: bool = False,
                 random_sample: int = -1,
                 num_views: int = 4,
                 test_mode: bool = False,
                 default_image_size: int = 518,
                 provide_full: bool = True,
                 view_sampling: str = 'consecutive',
                 voxel_source: str = 'legacy',
                 pointmap_source: str = 'gt',
                 moge_cache_name: str = 'moge_aligned',
                 depth_cache_root: str | None = None,
                 rand_crop: bool = False,
                 rand_crop_box_factor: float = 1.0,
                 w2c_dz_table: str | None = None,
                 skip_index_scan: bool = False):
        """
        w2c_dz_table: 可选 tsv（uid\tdz_m），对该 uid 的 pose 监督目标 w2c_0_nocs 在
        view-0 相机系 z 方向加 dz_m 米的平移修正（w2c[2,3] += dz_m）。用于 MARCO 深度
        修复（silhouette 拟合位姿深度盲 → 逐物体扫描出的修正量，见
        docs/marco_depth_repair_20260903.md）。只动 pose target，不动 pointmap/相机链。

        provide_full=True（默认）时额外产出官方 SAM3D 的"整帧(full)"三路 condition：
        rgb_image / rgb_image_mask / rgb_pointmap —— 即同一视角的**未裁剪整帧** RGB /
        物体 mask / 相机系 pointmap（保留带深度的背景几何，无深度像素→NaN）。这三路与
        裁剪三路 (image/mask/pointmap) 共享同一组 EmbedderFuser embedder，靠 learned
        idx_emb[full] 区分，给模型整帧全局上下文。

        view_sampling 控制每个 sample 怎么从该物体全部视角里挑 num_views 个：
          - 'consecutive'（默认）：随机起始点 + 连续 num_views 个（partgen 风格，
            overfit 子类靠 monkeypatch random.sample 做确定性视角，依赖这条路径）。
          - 'spread'：在全部视角里随机分散选 num_views 个（完整数据训练用，视角多样性更高）。
        """
        super().__init__()
        self.root = _Path(data_files)
        self.task = task
        self.rand_mask = rand_mask
        self.random_sample = random_sample
        self.num_views = num_views
        self.default_image_size = default_image_size
        self.provide_full = provide_full
        self.view_sampling = view_sampling
        if pointmap_source not in ('gt', 'moge_aligned', 'moge_scene_aligned',
                                   'mps_projected', 'mps_fused_1cm', 'vggt_scene_aligned',
                                   'vggt_pose_sim3_raw'):
            raise ValueError(
                "pointmap_source must be 'gt', 'moge_aligned', 'moge_scene_aligned', "
                "'mps_projected', 'mps_fused_1cm', 'vggt_scene_aligned', "
                "or 'vggt_pose_sim3_raw'"
            )
        self.pointmap_source = pointmap_source
        self.depth_cache_root = _Path(depth_cache_root) if depth_cache_root else None
        # ``moge_aligned`` is the legacy object-only calibration and is retained
        # for diagnostics. Production MoGe training uses the unique scene/frame
        # cache selected by ``moge_scene_aligned``; crop and full pointmaps are
        # both derived from that one loaded depth map below.
        self.moge_cache_name = (
            '_moge_scene_aligned'
            if pointmap_source == 'moge_scene_aligned' and moge_cache_name == 'moge_aligned'
            else str(moge_cache_name)
        )
        self._vggt_png_variant = {
            'vggt_pose_sim3_raw': 'pose_sim3_scene_z',
            'vggt_scene_aligned': 'pose_sim3_shared_scene_affine_z',
        }.get(pointmap_source)
        # Filtered datasets may remap retained views to contiguous local
        # indices, while every external depth cache remains indexed by the
        # original prepared-data view.  Cache that generic local->source
        # mapping and use it for both VGGT and MPS.
        self._source_views_cache = {}
        self._scene_moge_qa = {}
        self._scene_moge_qa_loaded = False
        if pointmap_source == 'moge_scene_aligned':
            qa_path = self.root / self.moge_cache_name / 'qa_manifest.json'
            if qa_path.exists():
                qa = json.load(open(qa_path))
                self._scene_moge_qa = qa.get('frames', qa)
                self._scene_moge_qa_loaded = True
        # Released SAM 3D centered random bbox crop; enabled for train only.
        self.rand_crop = rand_crop
        self.rand_crop_box_factor = rand_crop_box_factor
        self._w2c_dz = {}
        if w2c_dz_table:
            for _ln in open(w2c_dz_table):
                _p = _ln.rstrip('\n').split('\t')
                if len(_p) == 2:
                    self._w2c_dz[_p[0]] = float(_p[1])
            print(f'[dz-repair] loaded {len(self._w2c_dz)} w2c z-corrections from {w2c_dz_table}')
        if voxel_source not in _HYPERSIM_VOXEL_SOURCES:
            raise ValueError(
                f"Unknown voxel_source={voxel_source!r}. "
                f"Expected one of {sorted(_HYPERSIM_VOXEL_SOURCES)}"
            )
        self.voxel_source = voxel_source
        self.meta_filename, self.voxel_filename = _HYPERSIM_VOXEL_SOURCES[voxel_source]
        # 逐帧白名单（见 apply_frame_allowlist）。None = 旧行为（全部帧可采）。
        self._frame_allowlist = None
        self._frame_allowlist_strict = True

        # Exact-list callers validate every listed meta/voxel pair themselves.
        # Avoid scanning the entire root (including unrelated objects) first.
        if skip_index_scan:
            self.data = []
            if self.rand_mask:
                self.mask_generator = create_default_mask_generator()
            return

        # DIFF vs partgen: 索引单位是 (scene, obj) 对（partgen 是 case 文件夹一级）
        self.data = []
        for scene_dir in sorted(self.root.iterdir()):
            # 跳过非场景目录：隐藏/下划线开头（如 LASA 的 _depth_ray_lowres / _oa_v2_renders）。
            # 之前硬性要求 'ai_' 前缀，排除了 NymeriaPlus 场景（20230607_s0_...）；改为
            # 只跳过 _/. 目录，其余靠下面的 meta+voxel 逐物体门槛过滤。
            if not scene_dir.is_dir() or scene_dir.name[:1] in ('_', '.'):
                continue
            for obj_dir in sorted(scene_dir.iterdir()):
                # 只接受跑过对应 voxel_source 预处理的 (scene, obj)
                if (obj_dir / self.meta_filename).exists() and (obj_dir / self.voxel_filename).exists():
                    self.data.append((scene_dir.name, obj_dir.name))

        if not self.data:
            raise RuntimeError(
                f"{self.root} 下没有任何带 {self.meta_filename} + {self.voxel_filename} "
                f"的 (scene, obj)。请先跑对应 voxel 预处理脚本。"
            )

        # 留 1% 作为 test split
        n_test = max(1, len(self.data) // 100)
        if test_mode:
            self.data = self.data[-n_test:]
        else:
            self.data = self.data[:-n_test]

        if self.rand_mask:
            self.mask_generator = create_default_mask_generator()

    def __len__(self):
        return len(self.data)

    def _source_cache_view(self, obj_dir, vidx):
        """Resolve a dataset-local view to the original external-cache view."""
        obj_dir = _Path(obj_dir)
        cache_key = str(obj_dir)
        source_views = self._source_views_cache.get(cache_key)
        if source_views is None:
            meta_path = obj_dir / self.meta_filename
            meta = json.load(open(meta_path))
            num_views = int(meta['num_views'])
            source_views = meta.get('sam3_source_views')
            if source_views is None:
                source_views = list(range(num_views))
            source_views = [int(value) for value in source_views]
            if len(source_views) != num_views:
                raise ValueError(
                    f'{meta_path}: sam3_source_views has {len(source_views)} entries '
                    f'but num_views={num_views}'
                )
            self._source_views_cache[cache_key] = source_views
        if not 0 <= int(vidx) < len(source_views):
            raise IndexError(
                f'{obj_dir}: local view {vidx} is outside '
                f'sam3_source_views[0:{len(source_views)}]'
            )
        return source_views[int(vidx)]

    # Backward-compatible name used by the existing VGGT audit helpers.
    def _vggt_cache_view(self, obj_dir, vidx):
        return self._source_cache_view(obj_dir, vidx)

    def _load_depth_for_view(self, obj_dir, vidx, camera=None):
        if self.pointmap_source in ('mps_projected', 'mps_fused_1cm',
                                    'vggt_scene_aligned', 'vggt_pose_sim3_raw'):
            scene_id = _Path(obj_dir).parent.name
            if self.depth_cache_root is not None:
                cache_vidx = self._source_cache_view(obj_dir, vidx)
                depth_path = (
                    self.depth_cache_root / scene_id / _Path(obj_dir).name
                    / self.moge_cache_name / 'depth' / f'{cache_vidx}.npz'
                )
            else:
                depth_path = _Path(obj_dir) / self.moge_cache_name / 'depth' / f'{vidx}.npz'
            if not depth_path.exists():
                if self._vggt_png_variant is not None and self.depth_cache_root is not None:
                    png_path = (
                        self.depth_cache_root / f"{scene_id}__{_Path(obj_dir).name}"
                        / 'depth_png_uint16' / self._vggt_png_variant / f'{cache_vidx}.png'
                    )
                    meta_path = png_path.with_suffix('.json')
                    if png_path.exists() and meta_path.exists():
                        encoded = np.asarray(Image.open(png_path), dtype=np.uint16)
                        meta = json.load(open(meta_path))
                        max_depth_m = float(meta.get('max_depth_m', 20.0))
                        depth = (encoded.astype(np.float32) - 1.0) / 65534.0 * max_depth_m
                        depth[encoded == 0] = np.nan
                        encoding = str(meta.get('encoding', ''))
                        if encoding == 'uint16_png_linear_projected_z_m':
                            if camera is None:
                                raise ValueError(
                                    f'{png_path}: projected-Z cache requires camera intrinsics'
                                )
                            K = np.asarray(camera.get('K') or [
                                [camera['intrinsics']['fx'], 0.0, camera['intrinsics']['cx']],
                                [0.0, camera['intrinsics']['fy'], camera['intrinsics']['cy']],
                                [0.0, 0.0, 1.0],
                            ], dtype=np.float64)
                            # The rest of this dataset uses Euclidean ray distance.
                            # Convert once here; _load_item later converts ray->Z
                            # before pinhole backprojection.
                            depth = projected_z_to_ray(depth, K)
                        elif encoding not in (
                            'uint16_png_linear_ray_distance_m',
                            'uint16_png_linear_ray_distance_meters',
                        ):
                            raise ValueError(
                                f'{meta_path}: unsupported VGGT depth encoding {encoding!r}'
                            )
                        return depth.astype(np.float32)
                raise FileNotFoundError(f"depth cache missing: {depth_path}")
            data = np.load(depth_path)
            key = 'depth' if 'depth' in data else list(data.keys())[0]
            return data[key].astype(np.float32)
        if self.pointmap_source == 'gt':
            return load_raw_depth(obj_dir, vidx)
        if self.pointmap_source == 'moge_scene_aligned':
            if camera is None:
                camera = json.load(open(_Path(obj_dir) / 'cameras' / f'{vidx}.json'))
            scene_id = _Path(obj_dir).parent.name
            aligned_z, _valid, _meta = load_scene_cache(
                self.root, scene_id, camera, self.moge_cache_name
            )
            return projected_z_to_ray(aligned_z, np.asarray(camera.get('K') or [
                [camera['intrinsics']['fx'], 0.0, camera['intrinsics']['cx']],
                [0.0, camera['intrinsics']['fy'], camera['intrinsics']['cy']],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)).astype(np.float32)
        depth_path = _Path(obj_dir) / self.moge_cache_name / 'depth' / f'{vidx}.npz'
        if depth_path.exists():
            data = np.load(depth_path)
            key = 'depth' if 'depth' in data else list(data.keys())[0]
            return data[key].astype(np.float32)

        # Storage-efficient cache: one raw MoGe projected-Z map per unique
        # frame, plus object-local scale/bias metadata. Legacy full aligned
        # depth files above remain fully supported and take precedence.
        meta_path = _Path(obj_dir) / self.moge_cache_name / 'meta' / f'{vidx}.json'
        if meta_path.exists():
            meta = json.load(open(meta_path))
            raw_path = meta.get('raw_cache')
            fit = meta.get('fit') or {}
            if raw_path and _Path(raw_path).exists() and 'scale' in fit and 'bias' in fit:
                raw = np.load(raw_path)
                key = 'depth' if 'depth' in raw else 'moge_z'
                projected_z = raw[key].astype(np.float32)
                valid = (raw['valid'].astype(bool) if 'valid' in raw
                         else np.isfinite(projected_z) & (projected_z > 0))
                aligned_z = float(fit['scale']) * projected_z + float(fit['bias'])
                valid &= np.isfinite(aligned_z) & (aligned_z > 0)
                aligned_z[~valid] = 0.0
                if camera is None:
                    camera = json.load(open(_Path(obj_dir) / 'cameras' / f'{vidx}.json'))
                K = np.asarray(camera.get('K') or [
                    [camera['intrinsics']['fx'], 0.0, camera['intrinsics']['cx']],
                    [0.0, camera['intrinsics']['fy'], camera['intrinsics']['cy']],
                    [0.0, 0.0, 1.0],
                ], dtype=np.float64)
                return projected_z_to_ray(aligned_z, K).astype(np.float32)

        raise FileNotFoundError(
            f"MoGe-aligned depth or parameter cache not found for {obj_dir} view {vidx}. "
            f"Run scripts/hypersim_so/precompute_moge_aligned_depth.py, "
            f"or use pointmap_source='gt'."
        )

    def _eligible_scene_moge_views(self, obj_dir, num_views_total):
        """Return local view indices whose shared scene-frame cache passed QA."""
        if self.pointmap_source != 'moge_scene_aligned':
            return list(range(num_views_total))
        scene_id = _Path(obj_dir).parent.name
        eligible = []
        for vidx in range(num_views_total):
            try:
                camera = json.load(open(_Path(obj_dir) / 'cameras' / f'{vidx}.json'))
                key = frame_cache_key(camera)
                qa = self._scene_moge_qa.get(f'{scene_id}/{key}')
                if self._scene_moge_qa_loaded and qa is None:
                    continue
                if qa is not None and not bool(qa.get('pass', False)):
                    continue
                _npz, meta_path = scene_cache_paths(
                    self.root, scene_id, camera, self.moge_cache_name)
                meta = json.load(open(meta_path))
                if meta.get('fit', {}).get('reliable') is False:
                    continue
                eligible.append(vidx)
            except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError):
                continue
        return eligible

    def __getitem__(self, idx):
        while True:
            try:
                return self._load_item(idx)
            except Exception as e:
                if getattr(self, '_strict_data_errors', False):
                    raise
                # Legacy behavior: skip malformed samples by drawing another
                # object. Formal ablations enable _strict_data_errors instead.
                idx = random.randint(0, len(self.data) - 1)

    def _load_item(self, idx):
        scene_id, obj_id = self.data[idx]
        obj_dir = self.root / scene_id / obj_id

        # ====================================================================
        # 0. 读离线 meta
        # ====================================================================
        # NEW (头号 bug fix): voxel 现在是从 canonical.glb 体素化 (HyperSim Z-up,
        # centered at canonical origin)，配合 T_obj_world + meters_per_asset_unit
        # 才能正确把 voxel grid 对到世界系。
        # 之前用 world_bbox_meters 算 T_m2n 隐含了从 mesh_watertight (人造旋转 + +0.5 偏移) 来的两个 bug。
        from native_multiview import load_object_meta, view_assets, read_mask, read_depth, filter_catalog_views
        om = load_object_meta(obj_dir, self.meta_filename)
        bbox = om.get('world_bbox_meters')
        center, max_extent = _validated_world_bbox(
            bbox, context=f'{obj_dir / self.meta_filename}: world_bbox_meters')

        # Read canonical-frame metadata (new fields from updated precompute)
        if 'T_obj_world_hyp_zup' in om and 'meters_per_asset_unit' in om:
            T_obj_world_hyp = np.array(om['T_obj_world_hyp_zup'], dtype=np.float32)        # (4,4) canonical_hyp→world_hyp, t in asset units
            m_per_unit      = float(om['meters_per_asset_unit'])
            can_lo_hyp      = np.array(om['canonical_bounds_hyp_zup_asset']['lo'], dtype=np.float32)
            can_hi_hyp      = np.array(om['canonical_bounds_hyp_zup_asset']['hi'], dtype=np.float32)
            v_pitch_asset   = float(om['voxel_pitch_asset_units'])
            # bbox-center offset of the voxel grid in canonical asset units. Legacy
            # origin-centered voxels omit this field → default [0,0,0] (no shift).
            # TRELLIS (open3d) voxels store the real bbox center so the grid → world
            # mapping recenters correctly instead of assuming bbox center == origin.
            v_center_asset  = np.array(om.get('voxel_canonical_center_asset', [0.0, 0.0, 0.0]),
                                       dtype=np.float32)
            use_canonical_frame = True
        else:
            T_obj_world_hyp = m_per_unit = can_lo_hyp = can_hi_hyp = v_pitch_asset = None
            v_center_asset = None
            use_canonical_frame = False

        # T_meters_to_nocs: 米世界 → NOCS [-0.5, 0.5] 系（4×4 affine）
        # (kept for backward compatibility with pointmap normalization path)
        T_m2n = np.eye(4, dtype=np.float32)
        T_m2n[:3, :3] = np.eye(3, dtype=np.float32) / max_extent
        T_m2n[:3,  3] = -center / max_extent

        num_views_total = int(om['num_views'])
        eligible_views = filter_catalog_views(om, self._eligible_scene_moge_views(obj_dir, num_views_total))
        # [2026-08-12] 逐帧质量白名单：two-frame-pair 每次 __getitem__ 重新随机抽一对，
        # 物体级名单挡不住坏帧，必须在 _select_view_pair 之前把可采样帧集合缩到通过帧。
        # 白名单缺该物体时按 _frame_allowlist_strict 报错（禁止静默用坏帧）或退回旧行为。
        _allowlist = getattr(self, '_frame_allowlist', None)
        if _allowlist is not None:
            allowed = _allowlist.get(f'{scene_id}/{obj_id}')
            if allowed is None:
                if getattr(self, '_frame_allowlist_strict', True):
                    raise RuntimeError(
                        f'{obj_dir}: 不在逐帧白名单里（strict）。请用与白名单配套的 include-list，'
                        f'或显式关闭 strict 以退回旧的全帧采样。')
            else:
                eligible_views = [v for v in eligible_views if v in allowed]
        if len(eligible_views) < min(self.num_views, 2 if self.num_views > 1 else 1):
            raise RuntimeError(
                f'{obj_dir}: only {len(eligible_views)} scene-MoGe views passed QA for {self.num_views}-view sample')
        sample_views_total = len(eligible_views)

        # ====================================================================
        # 1~2. 选视角
        #   'spread'      : 在全部视角里随机分散选 num_views 个（完整数据训练，视角多样性更高）
        #   'consecutive' : 随机起始点 + 连续 num_views 个（partgen 风格；overfit 子类靠
        #                   monkeypatch random.sample→[0] 做确定性视角，依赖这条路径）
        # ====================================================================
        # [2026-06-20] 显式视角覆盖：推理时按可见度筛帧后，把选好的帧索引直接传进来
        # （绕过随机/连续采样）。第一个索引是参考帧（pointmap 旋到它的相机系）。
        _forced_views = getattr(self, '_explicit_view_indices', None)
        # [2026-06-29] 2 帧视差配对：view0=参考帧(对内 apparent 最大)，view1=夹角≥min_deg 的搭档。
        # 训练 _pair_random=True 随机合法对；eval _pair_random=False 确定性固定对。
        # 缺 frame_apparent_size/frame_view_dir 字段 → image_indices=None → 落回下面旧采样。
        _pair_indices = None
        # [2026-06-30] 单帧确定性：view0 = 全局 apparent 最大帧（与 2 帧 view-0 同参考帧），
        # 用于"单帧 SAM3D"基线评测，与 2 帧模型同一参考视角下可比。需 num_views==1。
        if _forced_views is None and getattr(self, '_single_best_mode', False):
            _fas = om.get('frame_apparent_size')
            if _fas and len(_fas) == num_views_total and sample_views_total >= 1:
                _pair_indices = [int(np.argmax(np.asarray(_fas, dtype=np.float64)[eligible_views]))]
        if _forced_views is None and _pair_indices is None and getattr(self, '_view_pair_mode', False):
            _fas = om.get('frame_apparent_size')
            _dirs = om.get('frame_view_dir')
            if _fas and _dirs and len(_fas) == num_views_total \
                    and len(_dirs) == num_views_total and sample_views_total >= 2:
                # num_views==2 走 _select_view_pair 原路径；>2 泛化为贪心 N 帧视差选帧。
                _pair_indices = _select_views_n(
                    [ _fas[i] for i in eligible_views ], [ _dirs[i] for i in eligible_views ],
                    sample_views_total, self.num_views,
                    min_deg=getattr(self, '_pair_min_deg', 15.0),
                    random_sel=getattr(self, '_pair_random', False))
        if _forced_views is not None:
            image_indices = [int(i) % num_views_total for i in _forced_views]
            if self.pointmap_source == 'moge_scene_aligned' and any(
                    index not in eligible_views for index in image_indices):
                raise RuntimeError(f'{obj_dir}: explicitly requested view failed scene-MoGe QA')
        elif _pair_indices is not None:
            image_indices = [eligible_views[i] for i in _pair_indices]
        elif getattr(self, 'view_sampling', 'consecutive') == 'spread':
            # 始终返回正好 self.num_views 个索引（collate 需要 batch 内等长）；
            # 物体视角不够时用有放回采样补齐（少数低视角物体，重复视角无害）。
            if sample_views_total >= self.num_views:
                positions = sorted(random.sample(range(sample_views_total), self.num_views))
            else:
                base = list(range(sample_views_total))
                extra = random.choices(range(sample_views_total), k=self.num_views - sample_views_total)
                positions = sorted(base + extra)
            image_indices = [eligible_views[i] for i in positions]
        else:
            image_indice  = random.sample(range(sample_views_total), 1)[0]
            image_indices = [eligible_views[(image_indice + i) % sample_views_total]
                             for i in range(self.num_views)]

        imgs_list, masks_list, pointmaps_list, depth_maps_list = [], [], [], []
        pointmaps_meters_list = []          # 整帧路用的世界米制图（未按物体盒子归一化）
        extrinsics_meters_list = []

        for vidx in image_indices:
            # ----------------------------------------------------------------
            # 3. per-view: rgb / mask / depth / camera 文件读取
            # ----------------------------------------------------------------
            # DIFF vs partgen: partgen 从 npz 数组切片；这里每一视角是独立文件
            native_assets = view_assets(om, vidx)
            rgb = load_image(native_assets['rgb_path'] if native_assets else str(obj_dir / 'images' / f'{vidx}.jpg'))
            cam = native_assets['camera'] if native_assets else json.load(open(obj_dir / 'cameras' / f'{vidx}.json'))
            depth = read_depth(native_assets) if native_assets else self._load_depth_for_view(obj_dir, vidx, camera=cam)
            ray_lut = None
            ray_lut_path = cam.get('ray_lut_path')
            if str(cam.get('camera_model', '')).upper() == 'FISHEYE624':
                if not ray_lut_path:
                    raise RuntimeError(f'{obj_dir}/cameras/{vidx}.json: native fisheye camera has no ray_lut_path')
                ray_path = _Path(ray_lut_path)
                if not ray_path.is_absolute():
                    ray_path = obj_dir / ray_path
                ray_lut = np.load(ray_path).astype(np.float32)
                if ray_lut.shape != (*depth.shape, 3):
                    raise ValueError(
                        f'{ray_path}: ray LUT shape {ray_lut.shape} != depth shape {depth.shape} + (3,)'
                    )
            # DIFF vs partgen: HyperSim 的 intrinsics 已经在像素空间（fx≈886，cx=512），
            # 直接构造 K，**不需要** partgen 那行 `intrinsics[:2,:] *= depth.shape[0]`
            K = np.array([
                [cam['intrinsics']['fx'], 0,                       cam['intrinsics']['cx']],
                [0,                       cam['intrinsics']['fy'], cam['intrinsics']['cy']],
                [0,                       0,                       1                       ],
            ], dtype=np.float32)
            # DIFF vs partgen: HyperSim cameras 是 OpenGL/Blender 约定（look -z, y up），
            # blender_depth_2_nocs 内部按 OpenCV (look +z, y down) 计算，
            # 必须先做 cam-side flip。w2c_m 也要换成 OpenCV cam 系 → 米世界
            _flip_gl2cv = np.diag([1, -1, -1, 1]).astype(np.float32)
            w2c_m_gl = np.array(cam['extrinsics'], dtype=np.float32)                   # OpenGL: 米世界 → cam
            c2w_m_gl = np.linalg.inv(w2c_m_gl)
            c2w_m    = c2w_m_gl @ _flip_gl2cv                                          # OpenCV cam: 米世界 ← cam
            w2c_m    = np.linalg.inv(c2w_m).astype(np.float32)                          # OpenCV: 米世界 → cam

            mask_arr = read_mask(native_assets) if native_assets else np.array(Image.open(obj_dir / 'masks' / f'{vidx}.png'))
            if mask_arr.ndim == 3:
                mask_arr = mask_arr[..., 0]
            mask = (mask_arr > 0).astype(np.uint8)

            # ----------------------------------------------------------------
            # 4. depth → 米世界系 pointmap
            # ----------------------------------------------------------------
            # CRITICAL FIX: HyperSim depth is euclidean RAY DISTANCE (not projected z).
            # Treating it as projected_z inflates the unprojected 3D bbox by ~3×.
            # Convert: projected_z = ray_dist / sqrt(1 + ((u-cx)/fx)^2 + ((v-cy)/fy)^2)
            # before feeding to blender_depth_2_nocs (which uses the X = (u-cx)*Z/fx pinhole).
            c2w_m = np.linalg.inv(w2c_m)
            if ray_lut is not None:
                # Native FISHEYE624 path. ``depth`` is Euclidean ray distance and
                # ``ray_lut`` contains per-pixel OpenCV unit rays, so no pinhole K
                # or projected-Z conversion is involved.
                cam_xyz = ray_lut * depth[..., None]
                point_map = (
                    cam_xyz @ c2w_m[:3, :3].T + c2w_m[:3, 3][None, None, :]
                ).astype(np.float32)
            else:
                H_d, W_d = depth.shape
                uu, vv = np.meshgrid(np.arange(W_d), np.arange(H_d))
                ray_norm = np.sqrt(1.0 + ((uu - K[0, 2]) / K[0, 0]) ** 2 + ((vv - K[1, 2]) / K[1, 1]) ** 2)
                proj_z = (depth / ray_norm).astype(np.float32)
                point_map = blender_depth_2_nocs(
                    proj_z[None], K[None], c2w_m[None]
                )[0]                                                                 # H, W, 3 米

            # ----------------------------------------------------------------
            # 5. 米 → NOCS [-0.5, 0.5] 归一化
            # ----------------------------------------------------------------
            # DIFF vs partgen: partgen world 本来就是 NOCS，跳过这一步。
            # HyperSim 米单位 → 按 (pm - center) / max_extent 压进 NOCS。
            # DIFF vs partgen: invalid 像素判定。partgen 用 `depth==255`；HyperSim
            # 是真实米深度，用 (~finite) | (<=0)。
            invalid = (~np.isfinite(depth)) | (depth <= 0)
            if ray_lut is not None:
                invalid |= (~np.isfinite(ray_lut).all(axis=2)) | (np.linalg.norm(ray_lut, axis=2) < 0.5)
            # [2026-09-22] 整帧(full)路要的是**真实背景几何**，所以在按物体盒子归一化
            # 之前留一份世界米制副本。下面第 6 步的 clip(0, 1) 只服务裁剪路（那一路被
            # mask 掉背景，物体本身落在自己的盒子里、不受 clip 影响）；整帧路若用 clip
            # 过的图，整个房间会被压到物体盒子表面（见 _full_frame_camera_pointmap）。
            point_map_meters = point_map.copy()
            point_map = (point_map - center[None, None, :]) / max_extent

            # ----------------------------------------------------------------
            # 6. NOCS [-0.5,0.5] → [0,1] 并标记 invalid（与 partgen 末段完全一致）
            # ----------------------------------------------------------------
            point_map[~invalid] = (point_map[~invalid] + 0.5).clip(0, 1)
            point_map[invalid]  = -1
            depth_for_occ = depth.copy()
            depth_for_occ[invalid] = -1.0

            imgs_list.append(torch.tensor(rgb).float().permute(2, 0, 1) / 255.0)     # 3, H, W
            masks_list.append(torch.tensor(mask).float().unsqueeze(0))                # 1, H, W
            pointmaps_list.append(torch.tensor(point_map).permute(2, 0, 1).float())   # 3, H, W
            pointmaps_meters_list.append(
                torch.tensor(point_map_meters).permute(2, 0, 1).float())              # 3, H, W 世界米
            depth_maps_list.append(torch.tensor(depth_for_occ).float().unsqueeze(0))  # 1, H, W
            extrinsics_meters_list.append(w2c_m)

        imgs, masks, pointmaps, depth_maps, pointmaps_meters = _stack_views_on_common_canvas(
            imgs_list, masks_list, pointmaps_list, depth_maps_list, pointmaps_meters_list)

        # ====================================================================
        # 7. crop+resize（直接复用 MVDataset._prepare_batch；它不依赖 self 属性）
        # ------------------------------------------------------------------
        # 裁剪三路 (image/mask/pointmap) 始终去背景 (no_background=True)，对应官方
        # SAM3D 的 cropped 槽。整帧三路 (rgb_*) 另行从未裁剪帧构造（见下文 step 9）。
        # ====================================================================
        imgs_out, masks_out, pointmaps_out, depth_maps_out = MVDataset._prepare_batch(
            self, imgs, masks, pointmaps, depth_maps,
            resolution=self.default_image_size,
            no_background=True,
            rand_crop=getattr(self, 'rand_crop', False),
            rand_crop_box_factor=getattr(self, 'rand_crop_box_factor', 1.0),
        )

        # ====================================================================
        # 8. 遮挡增广（完全照搬 MVDataset 那段）
        # ====================================================================
        V, _, H_res, W_res = imgs_out.shape
        if self.rand_mask:
            occ_mask_list = []
            for v in range(V):
                img_np   = imgs_out[v].permute(1, 2, 0).cpu().numpy() * 255           # H, W, 3
                depth_np = depth_maps_out[v, 0].cpu().numpy()                          # H, W
                occ_mask = 1 - self.mask_generator.generate_mask_with_image_and_depth(img_np, depth_np)
                occ_mask_list.append(torch.tensor(occ_mask).float().unsqueeze(0))
            occ_masks = torch.stack(occ_mask_list, dim=0)
        else:
            occ_masks = torch.zeros(V, 1, H_res, W_res, dtype=torch.float32)

        # ---- apply occlusion (仅作用于裁剪三路) ----
        imgs_out      = imgs_out      * (1 - occ_masks)
        pointmaps_out = pointmaps_out * (1 - occ_masks)
        masks_out[occ_masks == 1.] = 0.

        # ====================================================================
        # 9. pointmap → view-0 cam 系 + 构造 w2c_0_nocs 用于 pose 监督
        # ====================================================================
        w2c_0_meters  = torch.tensor(extrinsics_meters_list[0], dtype=torch.float32)
        # [2026-06-11 坐标系对齐修复] SAM3D 网络期望 pointmap / pose 在 **PyTorch3D 相机系**
        # (+X左 +Y上 +Z前)，而本 dataset 此前产出的是 OpenCV 相机系 (+X右 +Y下 +Z前)：
        #   - 官方 compute_pointmap 的 depth_model 路径会对 MoGe(OpenCV)输出套
        #     camera_to_pytorch3d_camera = diag(-1,-1,1) → PyTorch3D，再喂网络；
        #   - 但外部传入 pointmap 的分支**不做**该变换，假定调用方已是 PyTorch3D 系；
        #   - 训练 get_input 也未做 → 此前 pointmap 条件 X/Y 方向与预训练权重输入分布相反。
        # 修复：对 view-0 相机帧左乘 P4 = diag(-1,-1,1,1)。w2c_0_meters 是
        # pointmap(经 w2c_0_for_pm)与 pose(经 w2c_0_nocs)的**唯一源头**，在此一处翻号，
        # 下游 pointmap / rgb_pointmap / pose target 全部自洽转到 PyTorch3D 系。
        _opencv_to_p3d = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=torch.float32))
        w2c_0_meters  = _opencv_to_p3d @ w2c_0_meters

        if use_canonical_frame:
            # NEW: w2c_0_nocs 把 voxel grid NOCS_05 [0, 1]^3 (canonical_hyp 系) 映到 view-0 cam meters
            # Chain: NOCS_05 → canonical_asset_hyp (centered) → canonical_meters → world_meters → cam_meters
            #
            # Voxel grid 在 canonical_hyp 系是 centered (canonical.glb origin == grid center)。
            # NOCS_05 ∈ [0, 1] 跟 voxel idx ∈ [0, 64) 关系: voxel_idx = NOCS_05 * 64 - 0.5
            # canonical_asset = (voxel_idx - 32) * v_pitch (centered grid)
            #                 = (NOCS_05 * 64 - 0.5 - 32) * v_pitch
            #                 = (NOCS_05 - 0.5078) * 64 * v_pitch
            # ≈ (NOCS_05 - 0.5) * 64 * v_pitch         # 忽略 0.5 voxel 微调
            grid_extent_asset = 64.0 * v_pitch_asset
            # T_NOCS_to_canonical_asset_hyp: NOCS_05 → canonical asset units (Hyp Z-up).
            # canonical_asset = (NOCS_05 - 0.5) * grid_extent + v_center_asset
            #   v_center_asset = [0,0,0] for legacy origin-centered voxels (grid at origin);
            #   for TRELLIS (bbox-centered) voxels it is the bbox center, so the grid is
            #   placed at the object's actual center instead of assuming origin == center.
            T_NOCS_to_can_asset = np.eye(4, dtype=np.float32)
            T_NOCS_to_can_asset[:3, :3] = np.eye(3, dtype=np.float32) * grid_extent_asset
            T_NOCS_to_can_asset[:3, 3]  = -0.5 * grid_extent_asset + v_center_asset
            # canonical_asset → canonical_meters: scale by m_per_unit
            T_can_asset_to_meters = np.eye(4, dtype=np.float32) * m_per_unit
            T_can_asset_to_meters[3, 3] = 1.0
            # T_obj_world_hyp's translation is in asset units → convert to meters
            T_can_meters_to_world = T_obj_world_hyp.copy()
            T_can_meters_to_world[:3, 3] = T_obj_world_hyp[:3, 3] * m_per_unit
            # Combined: NOCS_05 → world meters
            T_NOCS_to_world = T_can_meters_to_world @ T_can_asset_to_meters @ T_NOCS_to_can_asset
            # Finally: w2c_0_nocs = w2c_0_meters @ T_NOCS_to_world
            T_NOCS_to_world_t = torch.tensor(T_NOCS_to_world, dtype=torch.float32)
            w2c_0_nocs = (w2c_0_meters @ T_NOCS_to_world_t).contiguous()                    # (4, 4)
        else:
            # OLD path (kept for backward compat): w2c_0_meters @ inv(T_m2n)
            # Has the +0.5 shift bug from T_m2n stopping at [-0.5, 0.5] but pointmap stored as [0, 1].
            T_m2n_t     = torch.tensor(T_m2n, dtype=torch.float32)
            T_m2n_inv_t = torch.linalg.inv(T_m2n_t)
            w2c_0_nocs  = (w2c_0_meters @ T_m2n_inv_t).contiguous()

        # 把 pointmap（当前在 NOCS-shifted-to-[0,1] 系）转到 view-0 cam 米单位
        # Pointmap normalization (steps 5-6) is independent of voxel canonical frame —
        # uses world_bbox to map cam-meters → NOCS_05 (with the same +0.5 shift). We undo
        # it here by inv(T_m2n) (which is the inverse of how pointmap was normalized).
        # [v12 2026-05-28] Frame fix #1: pointmap was shifted +0.5 at line 1019 to fit [0,1],
        # but inv(T_m2n) un-normalizes assuming NO +0.5 shift. Net result: output pointmap = world + 0.5*max_extent.
        # This systematic offset doesn't match w2c_0_nocs (which is true-cam), causing the
        # pose-head translation residual ~0.06-0.09 floor across objects.
        # Fix: subtract 0.5*max_extent from inv(T_m2n)'s translation column so pm_01 → world (no offset).
        T_m2n_t        = torch.tensor(T_m2n, dtype=torch.float32)
        T_m2n_inv_t    = torch.linalg.inv(T_m2n_t)
        T_m2n_inv_t[:3, 3] = T_m2n_inv_t[:3, 3] - 0.5 * max_extent                          # remove the +0.5 shift bug
        w2c_0_for_pm   = (w2c_0_meters @ T_m2n_inv_t).contiguous()                         # used for pointmap only
        valid_flat = (masks_out > 0.5).reshape(V, 1, -1)            # V, 1, N
        pm_flat    = pointmaps_out.reshape(V, 3, -1)                # V, 3, N
        R = w2c_0_for_pm[:3, :3]
        t = w2c_0_for_pm[:3,  3]
        # [2026-10-08] mask 内的无效深度哨兵 → NaN（不再是物体盒外的假点），见 camera_pointmap_from_nocs。
        pointmaps_out = camera_pointmap_from_nocs(pm_flat, valid_flat, R, t).reshape(V, 3, H_res, W_res)

        # ====================================================================
        # 9b. 官方 SAM3D 整帧(full)三路：rgb_image / rgb_image_mask / rgb_pointmap
        # --------------------------------------------------------------------
        # 用「未裁剪整帧」imgs/masks 与 **pointmaps_meters**（世界米制，未按物体盒子归一化）。
        # 整帧 RGB 保留背景、不套 occ；整帧 pointmap 转到 view-0 cam 米，validity = 有效深度
        # （真正保留带深度的背景几何），无深度像素 → NaN（让 PointPatchEmbed 走
        # invalid_xyz_token）。归一化留给 get_input 用同一 shift/scale。
        # ====================================================================
        if self.provide_full:
            res = self.default_image_size
            # full RGB（保留背景）→ pad 成方形 + bilinear resize
            rgb_image_out = F.interpolate(
                pad_to_square_centered(imgs, value=0.0),
                size=(res, res), mode='bilinear', align_corners=False, antialias=True,
            )                                                                  # V,3,res,res
            # full 物体 mask → pad + nearest
            rgb_image_mask_out = F.interpolate(
                pad_to_square_centered(masks, value=0.0),
                size=(res, res), mode='nearest',
            )                                                                  # V,1,res,res
            # full pointmap → cam 米，invalid 深度 → NaN
            # [2026-09-22] 源张量是 **pointmaps_meters**（世界米制、未经物体盒子归一化），
            # 不是上面那份 clip 到 [0, 1] 的 NOCS 图 —— 后者会把整个房间压到物体盒子表面。
            # validity 也随之改由真实深度给出（米制里 -1 是合法坐标，不能再当 invalid 哨兵）。
            xyz_cam_full = _full_frame_camera_pointmap(
                pointmaps_meters, depth_maps, w2c_0_meters)                    # V,3,H,W
            rgb_pointmap_out = F.interpolate(
                pad_to_square_centered(xyz_cam_full, value=float('nan')),
                size=(res, res), mode='nearest',
            )                                                                  # V,3,res,res (NaN=invalid)

        # ====================================================================
        # 10. 读 voxel 文件构造 global_ss
        # ====================================================================
        # DIFF vs partgen: voxel 来自离线 voxelize 的 mesh_watertight.glb；
        # partgen 直接给 npz['coords']。结构 & 用法完全一致。
        vox = np.load(obj_dir / self.voxel_filename)
        coords = torch.from_numpy(np.asarray(vox['coords'], dtype=np.int32))
        global_ss = torch.zeros(64, 64, 64, dtype=torch.long)
        global_ss = global_ss.index_put_(
            (coords[:, 0], coords[:, 1], coords[:, 2]),
            torch.tensor(1, dtype=global_ss.dtype),
        )
        global_ss = global_ss[None].float()         # (1, 64, 64, 64)
        # [2026-10-10] 可选：GT 体素 yaw 4 选 1 对齐（类属性 _voxel_yaw_align: {abs obj_dir: k}；None=关闭，逐位不变）
        _yaw_map = getattr(type(self), '_voxel_yaw_align', None)
        if _yaw_map:
            _k = int(_yaw_map.get(str(obj_dir.absolute()), 0)) % 4
            if _k:
                global_ss, w2c_0_nocs = _apply_voxel_yaw(global_ss, w2c_0_nocs, _k)

        # [dz-repair] MARCO 深度修复：对 pose 监督目标在 cam-z 上加逐物体修正量。
        # 只动 w2c_0_nocs（物体→cam 的监督目标）；pointmap/相机链来自真实深度，本来就对。
        _dz = self._w2c_dz.get(f'{scene_id}/{obj_id}') if self._w2c_dz else None
        if _dz is not None:
            w2c_0_nocs = w2c_0_nocs.clone()
            w2c_0_nocs[2, 3] += _dz

        # ====================================================================
        # 11. 返回（基础 6-key dict；provide_full 时额外 rgb_* 整帧三路）
        # ====================================================================
        out = dict(
            image=imgs_out,           # V, 3, res, res   裁剪、去背景
            mask=masks_out,           # V, 1, res, res
            pointmap=pointmaps_out,   # V, 3, res, res   裁剪, view-0 cam meters
            occ_mask=occ_masks,       # V, 1, res, res
            global_ss=global_ss,      # 1, 64, 64, 64    canonical NOCS voxel
            pose_object_key=str(obj_dir.absolute()),
            w2c=w2c_0_nocs,           # 4, 4             NOCS → view-0 cam meters
            # [2026-10-08] world → view-0 PyTorch3D cam 的旋转块，供 --pose-box-frame world 在世界轴上取 AABB。
            w2c_world_rot=w2c_0_meters[:3, :3].clone(),   # 3, 3
        )
        if self.provide_full:
            out['rgb_image']      = rgb_image_out       # V, 3, res, res   整帧, 保留背景
            out['rgb_image_mask'] = rgb_image_mask_out  # V, 1, res, res   整帧物体 mask
            out['rgb_pointmap']   = rgb_pointmap_out     # V, 3, res, res   整帧 cam meters, NaN=invalid
        return out


class HypersimMVSingleObjectOverfitDataset(HypersimMVSingleObjectDataset):
    """
    单 (scene, obj) overfit 数据集：用来验证 data pipeline + 模型 + 训练 loop
    都跑通。把基类筛选出来的所有 (scene, obj) 列表缩减到只剩一个目标物体；
    __len__ 由 virtual_len 控制，让 DataLoader 能稳定 iterate 出训练 step。

    Args:
        target_scene / target_obj: 显式指定要 overfit 的 (scene, obj)。
            未指定时取基类筛选后第一个有 object_meta.json + voxel.npz 的物体。
        virtual_len: __len__ 返回值。`epoch_steps = virtual_len // batch_size`，
            想训 N step 就把它设大些（默认 200）。
        randomize_views: True 则每次 _getitem_ 内部还会随机选 num_views 个视角；
            False 则视角索引也固定为 0..num_views-1（更彻底的 overfit）。
    """

    def __init__(self, *args,
                 target_scene: Optional[str] = None,
                 target_obj:   Optional[str] = None,
                 virtual_len:  int = 200,
                 randomize_views: bool = True,
                 cache_in_memory: bool = True,
                 **kwargs):
        kwargs.setdefault('test_mode', False)
        # 临时关掉 test_mode 的 split，因为我们要从全集里挑一个具体目标
        kept = kwargs.pop('test_mode')
        super().__init__(*args, test_mode=False, **kwargs)

        # 我们要的可能在 split 切掉的那 1% 里，所以重新扫一次全集
        all_pairs = []
        for scene_dir in sorted(self.root.iterdir()):
            if not scene_dir.is_dir() or scene_dir.name[:1] in ('_', '.'):
                continue
            for obj_dir in sorted(scene_dir.iterdir()):
                if (obj_dir / self.meta_filename).exists() and (obj_dir / self.voxel_filename).exists():
                    all_pairs.append((scene_dir.name, obj_dir.name))

        if target_scene is not None and target_obj is not None:
            pick = (target_scene, target_obj)
            if pick not in all_pairs:
                raise RuntimeError(
                    f"target ({target_scene}, {target_obj}) 不在已 precompute 的列表里。"
                    f"当前 voxel_source={self.voxel_source} 需要 "
                    f"{self.meta_filename} + {self.voxel_filename}。"
                )
            self.data = [pick]
        else:
            if not all_pairs:
                raise RuntimeError(
                    f"{self.root} 下没有任何已 precompute 的 (scene, obj)。"
                )
            self.data = all_pairs[:1]
            print(f'[Overfit] 没指定 target_scene/obj，默认用 {self.data[0]}')

        self.virtual_len     = int(virtual_len)
        self.randomize_views = bool(randomize_views)
        # Overfit-only optimization: when both view selection and occlusion mask are
        # deterministic, _load_item returns identical content on every call. Cache it
        # to skip JPG/depth decode + crop/resize + voxel rebuild on every step.
        self._deterministic = (not self.randomize_views) and (not self.rand_mask)
        self._cache_in_memory = bool(cache_in_memory) and self._deterministic
        self._cached_item = None

    def __len__(self):
        return self.virtual_len

    def _load_item(self, idx):
        # 完全照搬基类逻辑，但 (scene, obj) 永远是 self.data[0]，
        # 视角是否随机由 self.randomize_views 控制。
        if self.randomize_views:
            return super()._load_item(0)

        # ---- 视角也固定 ----
        # 复刻基类 _load_item 但 image_indices 写死为 [0, 1, ..., num_views-1]
        # 简单做法：临时把 num_views_total / random.sample 替换掉
        import random as _random
        orig_sample = _random.sample
        try:
            _random.sample = lambda population, k: [0]  # always start at 0
            return super()._load_item(0)
        finally:
            _random.sample = orig_sample

    def __getitem__(self, idx):
        # 直接调 _load_item(0)，跳过基类那层 try/except 死循环
        if self._cache_in_memory:
            if self._cached_item is None:
                self._cached_item = self._load_item(idx)
            # Return CLONES of cached tensors. Shared tensor refs cause silently slower
            # convergence — observed empirically (val_loss @ step 400: 2.69 shared vs 0.82
            # cloned). Likely cause: an in-place op somewhere (even a no-op like
            # masks[zeros == 1] = 0) bumps the tensor's version counter, or PL/PyTorch
            # has subtle behavior when the same CPU tensor is repeatedly moved to GPU.
            # Cloning is cheap (CPU memcpy) compared to the JPG decode + crop savings.
            return {k: (v.clone() if torch.is_tensor(v) else v)
                    for k, v in self._cached_item.items()}
        return self._load_item(idx)


class MixedMVSingleObjectDataset(Dataset):
    """Weighted random mixture of compatible multi-view object datasets."""

    def __init__(self, datasets: list[Dataset], weights: list[float], names: list[str] | None = None):
        if len(datasets) < 2:
            raise ValueError("MixedMVSingleObjectDataset expects at least two datasets")
        if len(datasets) != len(weights):
            raise ValueError("datasets and weights must have the same length")
        if any(float(w) <= 0 for w in weights):
            raise ValueError(f"all mix weights must be positive, got {weights}")
        self.datasets = list(datasets)
        self.weights = [float(w) for w in weights]
        self.names = list(names) if names is not None else [f"source{i}" for i in range(len(datasets))]

    def __len__(self):
        return sum(len(ds) for ds in self.datasets)

    @property
    def data(self):
        out = []
        for name, ds in zip(self.names, self.datasets):
            for scene, obj in getattr(ds, "data", []):
                out.append((name, scene, obj))
        return out

    def __getitem__(self, idx):
        src = random.choices(range(len(self.datasets)), weights=self.weights, k=1)[0]
        ds = self.datasets[src]
        return ds[random.randint(0, len(ds) - 1)]


class NamedConcatMVSingleObjectDataset(Dataset):
    """Concatenate validation datasets while retaining source-qualified names."""

    def __init__(self, datasets: list[Dataset], names: list[str]):
        if len(datasets) != len(names):
            raise ValueError("datasets and names must have the same length")
        self.datasets = list(datasets)
        self.names = list(names)
        self.cumulative = []
        total = 0
        for ds in self.datasets:
            total += len(ds)
            self.cumulative.append(total)

    def __len__(self):
        return self.cumulative[-1] if self.cumulative else 0

    def _locate(self, idx: int) -> tuple[int, int]:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        start = 0
        for src, end in enumerate(self.cumulative):
            if idx < end:
                return src, idx - start
            start = end
        raise IndexError(idx)

    def __getitem__(self, idx):
        src, local_idx = self._locate(idx)
        return self.datasets[src][local_idx]

    def get_name(self, idx: int) -> str:
        src, local_idx = self._locate(idx)
        scene, obj = self.datasets[src].data[local_idx]
        return f"{self.names[src]}__{scene}__{obj}"

    @property
    def data(self):
        out = []
        for name, ds in zip(self.names, self.datasets):
            for scene, obj in getattr(ds, "data", []):
                out.append((name, scene, obj))
        return out


def mv_custom_collate(batch):
    """
    Collate function for MVDataset.
    Each sample contains: image (V,3,res,res), mask (V,1,res,res),
                          pointmap (V,3,res,res), occ_mask (V,1,res,res),
                          global_ss (1,64,64,64), w2c (4,4).
    Returns batched tensors with a leading batch dimension B.
    """
    batched_image     = []
    batched_mask      = []
    batched_pointmap  = []
    batched_occ_mask  = []
    batched_global_ss = []
    batched_w2c       = []

    # provide_full=True 时这 3 个整帧 key 会出现，自动 stack；否则保持向后兼容
    has_full = ('rgb_image' in batch[0])
    batched_rgb_image      = [] if has_full else None
    batched_rgb_image_mask = [] if has_full else None
    batched_rgb_pointmap   = [] if has_full else None

    for sample in batch:
        batched_image.append(sample['image'])
        batched_mask.append(sample['mask'])
        batched_pointmap.append(sample['pointmap'])
        batched_occ_mask.append(sample['occ_mask'])
        batched_global_ss.append(sample['global_ss'])
        batched_w2c.append(sample['w2c'])
        if has_full:
            batched_rgb_image.append(sample['rgb_image'])
            batched_rgb_image_mask.append(sample['rgb_image_mask'])
            batched_rgb_pointmap.append(sample['rgb_pointmap'])

    batch_data_dict = {
        'image':     torch.stack(batched_image,     dim=0),   # B, V, 3, res, res
        'mask':      torch.stack(batched_mask,      dim=0),   # B, V, 1, res, res
        'point_map': torch.stack(batched_pointmap,  dim=0),   # B, V, 3, res, res
        'occ_mask':  torch.stack(batched_occ_mask,  dim=0),   # B, V, 1, res, res
        'global_ss': torch.stack(batched_global_ss, dim=0),   # B, 1, 64, 64, 64
        'w2c':       torch.stack(batched_w2c,       dim=0),   # B, 4, 4
    }
    if all('pose_object_key' in sample for sample in batch):
        batch_data_dict['pose_object_key'] = [sample['pose_object_key'] for sample in batch]
    if all('w2c_world_rot' in sample for sample in batch):
        batch_data_dict['w2c_world_rot'] = torch.stack([sample['w2c_world_rot'] for sample in batch], dim=0)  # B, 3, 3
    if has_full:
        batch_data_dict['rgb_image']      = torch.stack(batched_rgb_image,      dim=0)
        batch_data_dict['rgb_image_mask'] = torch.stack(batched_rgb_image_mask, dim=0)
        batch_data_dict['rgb_pointmap']   = torch.stack(batched_rgb_pointmap,   dim=0)
    return batch_data_dict


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    # from augmentation import RandomOcclusion
    # Create output directory
    output_dir = './dataset_test_results'
    os.makedirs(output_dir, exist_ok=True)
    
    dataset = MVDataset(
        # data_files="/root/public-read/partgen_data",
        data_files="/root/public-read/partgen_xl_data",
        task='rgb',
        rand_mask=True,
        num_views=4
    )
    for i in range(1200):
        sample = dataset[i+random.randint(0,100)]
    print(f"Dataset size: {len(dataset)}")
    with open(os.path.join(output_dir, 'dataset_info.txt'), 'w') as f:
        f.write(f"Dataset size: {len(dataset)}\n")
        
        sample = dataset[0]
        f.write("\nSample keys: " + str(sample.keys()) + "\n")
        f.write("\nShapes:\n")
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                f.write(f"{key}: {value.shape}\n")
        
    # Save sample visualizations
    for i in range(min(5, len(dataset))):  # Save first 5 samples
        fig = plt.figure(figsize=(15, 5))
        sample = dataset[i]
        
        plt.subplot(132)
        plt.imshow(sample['source_image'].permute(1, 2, 0).numpy())
        plt.title('Source')
        plt.axis('off')
        
        from mpl_toolkits.mplot3d import Axes3D
        ax = fig.add_subplot(133, projection='3d')
        coords = sample['target_coords'][..., 1:].numpy() # [N, 3]
        ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], s=1)
        ax.set_xlim([0, 63])
        ax.set_ylim([0, 63])
        ax.set_zlim([0, 63])
        
        plt.savefig(os.path.join(output_dir, f'sample_{i}.png'), 
                   bbox_inches='tight', 
                   pad_inches=0.1,
                   dpi=300)
        plt.close(fig)
    
    print(f"Results saved to {output_dir}")
