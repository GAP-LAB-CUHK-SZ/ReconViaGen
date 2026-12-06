"""RGB-D input, exact legacy cropping, and explicit pose coordinate transforms."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'vendor'))
from pose_target_decoding import restore_scale_translation
from legacy_crop import _crop_resize

import os
CROP_INVALID_ZERO = os.environ.get('CB3_CROP_INVALID_ZERO', '0') == '1'

def backproject(depth, K, kind='z'):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(u)], -1)
    if kind == 'range':
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    elif kind != 'z':
        raise ValueError('depth_kind must be z or range')
    return (rays * depth[..., None]).astype(np.float32)


def pointmap_in_reference(depth, K, c2w, reference, kind='z'):
    pc = backproject(depth, K, kind)
    world = pc @ c2w[:3, :3].T + c2w[:3, 3]
    inv = np.linalg.inv(reference)
    pm = ((world @ inv[:3, :3].T + inv[:3, 3]) * [-1., -1., 1.]).astype(np.float32)
    pm[(depth <= 1e-6) | ~np.isfinite(depth)] = np.nan
    return pm


def _array(path):
    return np.load(path, allow_pickle=False) if path.suffix == '.npy' else np.asarray(Image.open(path))


def load_case(path):
    path = Path(path).resolve()
    case = json.loads(path.read_text())
    descriptions = case['frames']
    if len(descriptions) not in (1, 2):
        raise ValueError('Provide exactly 1 or 2 frames of the same object; use pairs for longer sequences')
    if len(descriptions) == 2 and any('c2w' not in f for f in descriptions):
        raise ValueError('Two views require OpenCV c2w matrices in a shared world/reference frame')
    frames = []
    for desc in descriptions:
        K = np.asarray(desc['K'], np.float64)
        c2w = np.asarray(desc.get('c2w', np.eye(4)), np.float64)
        if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            raise ValueError('K must be a finite 3x3 pinhole calibration with positive focal lengths')
        if not np.allclose(K[[0, 1], [1, 0]], 0) or not np.allclose(K[2], [0, 0, 1]):
            raise ValueError('Rectify skew/distortion before inference; K must use the documented pinhole form')
        if c2w.shape != (4, 4) or not np.isfinite(c2w).all() or not np.allclose(c2w[3], [0, 0, 0, 1]):
            raise ValueError('c2w must be a finite 4x4 camera-to-world transform')
        R = c2w[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(R), 1, atol=1e-4):
            raise ValueError('c2w rotation must be right-handed and orthonormal, without scale')
        rgb_path = path.parent / desc['rgb']
        rgb = _array(rgb_path)
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError('RGB must have shape H x W x 3, RGB channel order')
        if np.issubdtype(rgb.dtype, np.integer):
            if rgb.dtype != np.uint8:
                raise ValueError('Integer RGB must be uint8; use float32 [0,1] for NPY')
            rgb = rgb.astype(np.float32) / 255.
        else:
            rgb = rgb.astype(np.float32)
        if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError('Floating RGB must be finite and in [0,1]')
        mask = _array(path.parent / desc['mask'])
        if mask.ndim == 3:
            if not np.all(mask == mask[..., :1]):
                raise ValueError('Mask must be single-channel or replicated grayscale')
            mask = mask[..., 0]
        if 'mask_id' in desc:
            mask = mask == desc['mask_id']
        else:
            values = np.unique(mask)
            if len(values) > 2 or (len(values) == 2 and 0 not in values):
                raise ValueError('Multi-instance label maps require mask_id; otherwise supply a binary mask')
            mask = mask > 0
        scale = float(desc['depth_scale'])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('depth_scale must be positive; meters=1, millimeters=0.001')
        depth = _array(path.parent / desc['depth']).astype(np.float32) * scale
        if mask.shape != rgb.shape[:2] or depth.shape != rgb.shape[:2]:
            raise ValueError('RGB, mask, depth must share one aligned pixel grid; K must describe that grid')
        if not mask.any():
            raise ValueError('Empty foreground mask')
        y, x = np.where(mask)
        if min(np.ptp(x), np.ptp(y)) < 2:
            raise ValueError('Mask bounding box is degenerate')
        valid = np.isfinite(depth) & (depth > 1e-6)
        if (valid & mask).sum() < 3:
            raise ValueError('Fewer than 3 masked valid depth pixels')
        kind = desc.get('depth_kind', 'z')
        if kind not in ('z', 'range'):
            raise ValueError('depth_kind must be z or range')
        frames.append(dict(rgb=rgb, mask=mask.astype(np.float32), depth=depth,
                           K=K, c2w=c2w, depth_kind=kind))
    single = len(frames) == 1
    if single:
        frames.append(frames[0])
    return dict(id=str(case.get('id', path.parent.name)), frames=frames,
                single_view_duplicated=single, source=str(path))


def _pad(x, value):
    h, w = x.shape[-2:]
    d = abs(h-w); a = d//2; b = d-a
    return F.pad(x, (a, b, 0, 0) if h > w else (0, 0, a, b), value=value)


def build_batch(case, res=518):
    reference = case['frames'][0]['c2w']
    images, masks, points = [], [], []
    for frame in case['frames']:
        pm = pointmap_in_reference(frame['depth'], frame['K'], frame['c2w'], reference, frame['depth_kind'])
        images.append(torch.from_numpy(frame['rgb'].copy()).permute(2, 0, 1))
        masks.append(torch.from_numpy(frame['mask'].copy())[None])
        points.append(torch.from_numpy(pm).permute(2, 0, 1))
    groups = [(torch.stack(images), torch.stack(masks), torch.stack(points))] if len({tuple(x.shape) for x in images}) == 1 else [
        (i[None], m[None], p[None]) for i, m, p in zip(images, masks, points)]
    prepared = []
    for imgs, msk, pms in groups:
        # [2026-10-31] Invalid depth must stay NaN in the crop (-> invalid_xyz_token), like
        # the training pipeline. The old nan_to_num(0) turned holes inside the mask into fake
        # camera-origin points and pulled NRGBD placements ~18 cm toward the camera.
        # CB3_CROP_INVALID_ZERO=1 restores the legacy behaviour for reproducing old results.
        crop_pms = torch.nan_to_num(pms, nan=0.) if CROP_INVALID_ZERO else pms
        ic, mc, pc = _crop_resize(imgs, msk, crop_pms, res, no_background=True)
        imf = F.interpolate(_pad(imgs, 0.), size=(res, res), mode='bilinear', align_corners=False, antialias=True)
        mf = F.interpolate(_pad(msk, 0.), size=(res, res), mode='nearest')
        pf = F.interpolate(_pad(pms, float('nan')), size=(res, res), mode='nearest')
        prepared.append((ic, mc, pc, imf, mf, pf))
    ic, mc, pc, imf, mf, pf = (torch.cat(v, 0) for v in zip(*prepared))
    return dict(image=ic[None], mask=mc[None], point_map=pc[None], rgb_image=imf[None],
                rgb_image_mask=mf[None], rgb_pointmap=pf[None], occ_mask=torch.zeros(1, 2, 1, res, res),
                global_ss=torch.zeros(1, 1, 64, 64, 64), w2c=torch.eye(4)[None])


def pose_matrices(rotation, scale, translation, normalization, c2w):
    scale, translation = restore_scale_translation(scale, translation, translation_norm='object', scale_norm='scene')
    pose = np.eye(4); pose[:3, :3] = rotation * scale[None]; pose[:3, 3] = translation
    cam = np.diag([-1., -1., 1., 1.]) @ np.linalg.inv(normalization) @ pose
    world = c2w @ cam
    local_from_nocs = np.eye(4); local_from_nocs[:3, 3] = -.5
    return dict(pose_ssi_from_local=pose, camera0_cv_from_local=cam, world_from_local=world,
                world_from_nocs=world @ local_from_nocs, normalization=normalization)
