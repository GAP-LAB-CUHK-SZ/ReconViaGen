"""Galbot sensor depth to RGB-ray camera-space pointmaps; raw files are read-only."""
from pathlib import Path
from conghui.pipeline.resources import resource
from functools import lru_cache
import csv
import hashlib
import numpy as np
from PIL import Image

RAW = resource('galbot_raw')
POLICY = dict(raw_root=str(RAW), units='uint16 millimetres / 1000 -> metres',
              confidence='all nonzero depth; confidence recorded for review, not used to filter', invalid='all XYZ NaN; no hole filling; no MoGe fallback',
              sampling='nearest source ray: round-half-up(u * depth_width / rgb_width), edge clamped; no half-pixel offset',
              projection='unproject resampled Z at each RGB pixel with per-frame RGB K; OpenCV x-right y-down z-forward',
              interface='float32 CHW at full RGB resolution; model applies CV->PyTorch3D once')


@lru_cache(maxsize=3)
def odometry(scene):
    with (RAW / scene / 'odometry.csv').open() as f:
        return {int(float(r['frame'])): {k:float(r[k]) for k in ['fx','fy','cx','cy']}
                for r in csv.DictReader(f, skipinitialspace=True)}


def source(scene, view):
    fid = int(view['frame_id'])
    root = RAW / scene
    dp, cp = (root / folder / f'{fid:06d}.png' for folder in ['depth','confidence'])
    with Image.open(dp) as im: depth = np.asarray(im)
    with Image.open(cp) as im: conf = np.asarray(im)
    if depth.dtype != np.uint16 or depth.ndim != 2 or conf.shape != depth.shape:
        raise ValueError(f'Unexpected depth/confidence format: {scene}/{fid}')
    if not np.isin(conf, [0,1,2]).all():
        raise ValueError('Unknown confidence category')
    camera = view['camera']; k = np.asarray(camera['K'],dtype=np.float64)
    row = odometry(scene)[fid]
    expected = np.array([[row['fx'],0,row['cx']],[0,row['fy'],row['cy']],[0,0,1]])
    if not np.allclose(k, expected, atol=1e-6, rtol=0):
        raise ValueError(f'Per-frame K mismatch: {scene}/{fid}')
    return depth, conf, k, dict(frame_id=fid, depth_path=str(dp), confidence_path=str(cp),
        depth_sha256=hashlib.sha256(dp.read_bytes()).hexdigest(), confidence_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
        native_depth_shape=list(depth.shape), rgb_size=[camera['width'],camera['height']])


def resample(depth, conf, width, height):
    h,w = depth.shape
    ix = np.minimum(np.floor(np.arange(width)*w/width+.5).astype(int),w-1)
    iy = np.minimum(np.floor(np.arange(height)*h/height+.5).astype(int),h-1)
    z = depth[np.ix_(iy,ix)].astype(np.float32) / 1000
    valid = (z > 0) & np.isfinite(z)
    z[~valid] = np.nan
    return z, valid


def pointmap(scene, view, mask):
    depth, conf, k, meta = source(scene,view)
    height,width = mask.shape
    if [width,height] != meta['rgb_size']:
        raise ValueError('RGB mask/camera size mismatch')
    z,valid = resample(depth,conf,width,height)
    count = int((valid & mask).sum())
    h,w=depth.shape
    ix=np.minimum(np.floor(np.arange(width)*w/width+.5).astype(int),w-1)
    iy=np.minimum(np.floor(np.arange(height)*h/height+.5).astype(int),h-1)
    confidence=conf[np.ix_(iy,ix)]
    meta.update(mask_pixels=int(mask.sum()), valid_mask_pixels=count,
                valid_mask_fraction=count/int(mask.sum()), valid_scene_fraction=float(valid.mean()),
                high_confidence_mask_fraction=float((mask&valid&(confidence==2)).sum()/mask.sum()),
                confidence_mask_counts={str(c):int((mask&valid&(confidence==c)).sum()) for c in [0,1,2]})
    if count == 0:
        raise ValueError(f'No nonzero sensor depth in object mask: {scene}/{view["frame_id"]}')
    pm = np.empty((3,height,width),dtype=np.float32)
    pm[0] = (np.arange(width,dtype=np.float32)[None,:]-k[0,2])*z/k[0,0]
    pm[1] = (np.arange(height,dtype=np.float32)[:,None]-k[1,2])*z/k[1,1]
    pm[2] = z
    meta['mask_depth_median_metres'] = float(np.nanmedian(z[mask]))
    return pm,meta
