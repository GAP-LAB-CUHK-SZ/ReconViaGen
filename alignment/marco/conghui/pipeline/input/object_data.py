"""Read-only Galbot inputs, with explicit image and 3-D coordinate transforms."""

from conghui.pipeline.paths import resolve_path
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
import trimesh
from conghui.pipeline import coordinate_frames
from conghui.pipeline.input import sensor_depth

DEFAULT_SOURCE = resolve_path('/home/yuantao/conghui/runs/sensor_depth_generation_v1')


def sha256(path):
    h = hashlib.sha256()
    with resolve_path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(resolve_path(path).read_text())


def resize_xy(xy, source_size, target_size):
    """Integer-centre coordinates under PIL/align_corners=False image resizing."""
    return (np.asarray(xy, dtype=np.float64) + .5) * (np.asarray(target_size) / source_size) - .5


def sample_sensor(frame, xy):
    """Sample native Z without quantizing the original RGB floating point ray."""
    if frame.get('depth_policy') == 'synthetic_positive_alpha_z':
        from conghui.pipeline.input.muka_capture import sample_depth
        return sample_depth(frame, xy)
    if frame.get('depth_policy') == 'lasa1m_gt_depth_mm':
        from conghui.pipeline.input.lasa1m import sample_depth
        return sample_depth(frame, xy)
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    camera = frame['camera']; w, h = camera['width'], camera['height']
    raw = frame['raw_depth']; dh, dw = raw.shape
    inside = np.isfinite(xy).all(1) & (xy[:, 0] >= 0) & (xy[:, 0] <= w-1) & (xy[:, 1] >= 0) & (xy[:, 1] <= h-1)
    safe = np.nan_to_num(xy, nan=0., posinf=0., neginf=0.)
    ij = np.floor(safe * [dw/w, dh/h] + .5).astype(np.int64)
    ij = np.clip(ij, [0, 0], [dw-1, dh-1])
    z = raw[ij[:, 1], ij[:, 0]].astype(np.float64) / 1000
    valid = inside & (z > 0) & np.isfinite(z)
    conf = frame['raw_confidence'][ij[:, 1], ij[:, 0]]
    rays = np.c_[safe, np.ones(len(safe))] @ np.linalg.inv(np.asarray(camera['K'])).T
    camera_xyz = rays * z[:, None]
    c2w = np.asarray(camera['camera_to_world'])
    world = camera_xyz @ c2w[:3, :3].T + c2w[:3, 3]
    z[~valid] = np.nan; world[~valid] = np.nan
    return dict(depth=z, world=world, valid=valid, confidence=conf, native_xy=ij)


def observation(frame, width):
    """Targets on the renderer's exact resized pixel grid; Z remains nearest sampled."""
    from conghui.pipeline.rendering.mesh import scale_camera
    scaled = scale_camera(frame['camera'], width)
    h, w = scaled['height'], scaled['width']
    v, u = np.mgrid[:h, :w]
    full_xy = resize_xy(np.c_[u.ravel(), v.ravel()], [w, h], [frame['camera']['width'], frame['camera']['height']])
    sampled = sample_sensor(frame, full_xy)
    return dict(frame_id=frame['frame_id'], camera=frame['camera'], scaled_camera=scaled,
                rgb=np.array(Image.fromarray(frame['rgb']).resize((w, h), Image.Resampling.BILINEAR)),
                mask=np.array(Image.fromarray(frame['mask']).resize((w, h), Image.Resampling.NEAREST), dtype=bool),
                depth=sampled['depth'].reshape(h, w).astype(np.float32),
                valid_depth=sampled['valid'].reshape(h, w),
                confidence=sampled['confidence'].reshape(h, w))


@dataclass
class ObjectData:
    scene: str
    object_id: str
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    initial_transform: np.ndarray
    frames: list
    manifest: dict


def load_object(scene, object_id, source=DEFAULT_SOURCE):
    root = resolve_path(source).resolve() / scene / object_id
    if not root.resolve().is_relative_to(resolve_path(source).resolve()):
        raise ValueError('Object must be inside source experiment')
    inp = read_json(root / 'input.json')
    completed = read_json(root / 'result.json')
    if completed.get('status') != 'complete' or completed.get('moge_calls') != 0:
        raise ValueError('Source generation is not a completed external-depth result')
    if inp['settings'].get('depth_source') != 'galbot_sensor' or not inp['settings'].get('external_pointmaps'):
        raise ValueError('Expected completed sensor-conditioned generation')
    bundle_path = resolve_path(inp['bundle'])
    if sha256(bundle_path) != inp['bundle_sha256']:
        raise ValueError('Bundle changed since generation')
    bundle = read_json(bundle_path)
    step3 = bundle_path.parents[4]
    frames = []
    if [v['frame_id'] for v in bundle['views']] != inp['frame_ids']:
        raise ValueError('View order differs from generation')
    if len(inp['cameras']) != len(bundle['views']) or len(inp['sensor_depth']) != len(bundle['views']):
        raise ValueError('Incomplete saved camera or sensor source list')
    saved_sensor = {v['frame_id']: v for v in inp['sensor_depth']}
    for view, recorded_camera in zip(bundle['views'], inp['cameras']):
        if view['camera'] != recorded_camera:
            raise ValueError('Capture camera differs from generation')
        raw, confidence, _, meta = sensor_depth.source(scene, view)
        for key in ['depth_sha256', 'confidence_sha256']:
            if meta[key] != saved_sensor[view['frame_id']][key]:
                raise ValueError(f'Sensor source differs from generation: {key}')
        camera = view['camera']
        if not np.allclose(np.asarray(camera['camera_to_world']) @ camera['world_to_camera'], np.eye(4), atol=1e-7):
            raise ValueError('Camera inverse check failed')
        rgb_path, mask_path = step3 / view['rgb'], step3 / view['mask']
        for key, path in [('rgb', rgb_path), ('mask', mask_path)]:
            if sha256(path) != view['sha256'][key]:
                raise ValueError(f'Changed {key}: {path}')
        rgb = np.array(Image.open(rgb_path).convert('RGB'))
        mask = np.array(Image.open(mask_path).convert('L')) > 0
        if rgb.shape[:2] != mask.shape or mask.shape != (camera['height'], camera['width']) or not mask.any():
            raise ValueError('Invalid RGB/mask dimensions or empty mask')
        frames.append(dict(frame_id=view['frame_id'], camera=camera, rgb=rgb, mask=mask,
                           raw_depth=raw, raw_confidence=confidence, sensor_meta=meta,
                           rgb_path=str(rgb_path), mask_path=str(mask_path)))
    pose = read_json(root / 'model_pose.json')
    initial = coordinate_frames.glb_to_world(pose, frames[0]['camera']['camera_to_world'])
    verified = read_json(root / 'pose_verified_v2' / 'pose_projection.json')
    if not np.allclose(initial, verified['object_to_world'], atol=1e-8, rtol=0):
        raise ValueError('Initial transform differs from verified v2 render')
    mesh = trimesh.load(root / 'canonical.glb', force='mesh', process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not np.isfinite(mesh.vertices).all():
        raise ValueError('Invalid mesh')
    if mesh.visual.kind != 'vertex':
        raise ValueError(f'Explicit texture renderer required for visual kind {mesh.visual.kind}')
    colors = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(np.float32) / 255
    files = ['input.json', 'result.json', 'model_pose.json', 'canonical.glb', 'pose_verified_v2/pose_projection.json']
    manifest = dict(source_object=str(root), source_files={f: sha256(root / f) for f in files},
                    bundle=str(bundle_path), bundle_sha256=inp['bundle_sha256'],
                    initial_transform=initial.tolist(), frame_ids=inp['frame_ids'],
                    sensor_policy=sensor_depth.POLICY,
                    sensor_sources=[f['sensor_meta'] for f in frames],
                    mesh_vertices=len(mesh.vertices), mesh_faces=len(mesh.faces),
                    shape='frozen original canonical.glb; no recentering, normalization, deformation or scale factor',
                    transform='column-vector GLB canonical -> Galbot world metres; verified v2 initial pose',
                    image_resize='integer centres: u_small=s*(u_original+0.5)-0.5; same for v')
    return ObjectData(scene, object_id, np.asarray(mesh.vertices, dtype=np.float32),
                      np.asarray(mesh.faces, dtype=np.int32), colors, initial, frames, manifest)


def verify_source_unchanged(manifest):
    root = resolve_path(manifest['source_object'])
    changed = [f for f, expected in manifest['source_files'].items() if sha256(root / f) != expected]
    if changed:
        raise RuntimeError(f'Source integrity failed: {changed}')
    return True
