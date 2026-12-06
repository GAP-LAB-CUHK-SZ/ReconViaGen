"""LASA1M (ReconSceneNet) ANNOTATE objects -> the common ObjectData contract.

Added for ReconSceneNet; not part of the Conghui 2026-10-05 snapshot.
Inputs are read-only. Conventions (CONGHUI_MIGRATION_README section 5):

* Mesh: ``mesh.glb`` vertices exactly as stored (trimesh ``process=False``).
  The legacy ``MESH_SCALE = 2.0`` is NOT applied here; callers fold it into
  ``initial_transform`` instead (``legacy_pose @ diag(2, 2, 2, 1)``).
* Transform: column vectors, original mesh.glb -> CA-1M world metres.
* Camera: OpenCV x-right/y-down/z-forward, ``camera_to_world = gt_RT``.
  gt_RT is the FARO registration of the RGB frame and goes with the K that was
  registered with it: ``K_rgb = diag(2, 2, 1) @ gt_depth_K`` (direct scaling, not
  PIL's resize offset; CA-1M's own box_2d_proj is the per-frame box projected
  with exactly this K). ``wide_image_K`` is the device's nominal calibration;
  with gt_RT it lands 10-15 px (2-5 cm) off the RGB, so it is not used.
* Depth: ``depth/{index}.png`` is uint16 millimetre camera Z on the nominal
  grid, or on a downsampled grid that keeps the nominal K. Zero is missing.
  A floating RGB point reads the nearest depth pixel on its calibrated ray.
  The ray uses the
  floating RGB point and the RGB K. There is no sensor confidence channel.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from conghui.pipeline.input.object_data import ObjectData

DEPTH_POLICY = 'lasa1m_gt_depth_mm'
LEGACY_MESH_SCALE = 2.0
RGB_FROM_DEPTH_K = np.diag([2., 2., 1.])


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def legacy_to_object_to_world(legacy_pose):
    """Legacy MARCO poses act on ``mesh.glb * 2.0``; return ``(mesh.glb -> world, deviation)``.

    The legacy solver multiplies a scale into instances.json R, which is only
    orthonormal to ~5e-4, so its linear block is not an exact s*R. Project it
    to the nearest proper rotation with s = cbrt(det); ``deviation`` is the
    largest absolute change of the normalized rotation.
    """
    pose = np.asarray(legacy_pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError('Legacy pose must be a finite affine 4x4 matrix')
    determinant = np.linalg.det(pose[:3, :3])
    if determinant <= 0:
        raise ValueError('Legacy pose must have a positive determinant')
    scale = float(np.cbrt(determinant))
    u, _, vt = np.linalg.svd(pose[:3, :3] / scale)
    rotation = u @ vt
    deviation = float(np.abs(rotation - pose[:3, :3] / scale).max())
    if deviation > 1e-3:
        raise ValueError(f'Legacy pose is not a similarity transform (max deviation {deviation:.2e})')
    projected = pose.copy()
    projected[:3, :3] = scale * rotation
    return projected @ np.diag([LEGACY_MESH_SCALE] * 3 + [1.]), deviation


def rgb_intrinsics(depth_K, width, height):
    K = RGB_FROM_DEPTH_K @ np.asarray(depth_K, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError('RGB calibration must be a finite positive 3x3 intrinsic matrix')
    # Portrait and landscape captures both exist; a K of the other orientation
    # puts the principal point far from the image centre.
    if abs(K[0, 2] - (width - 1) / 2) > .1 * width or abs(K[1, 2] - (height - 1) / 2) > .1 * height:
        raise ValueError(f'gt_depth_K principal point {K[:2, 2].tolist()} does not fit a {width}x{height} RGB image')
    return K


def sample_depth(frame, xy):
    """Nearest native depth with the original subpixel RGB ray, in metres."""
    if frame.get('depth_policy') != DEPTH_POLICY:
        raise ValueError('Explicit LASA1M depth policy required')
    pixels = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    camera = frame['camera']
    width, height = camera['width'], camera['height']
    raw = frame['raw_depth']
    depth_height, depth_width = raw.shape
    inside = (np.isfinite(pixels).all(axis=1) & (pixels[:, 0] >= 0) & (pixels[:, 0] <= width - 1)
              & (pixels[:, 1] >= 0) & (pixels[:, 1] <= height - 1))
    safe = np.where(inside[:, None], pixels, 0.)
    rays = np.column_stack([safe, np.ones(len(safe))]) @ np.linalg.inv(np.asarray(camera['K'])).T
    nominal_size = np.asarray(frame.get('depth_nominal_size', [width / 2, height / 2]))
    depth_K = np.asarray(frame.get('depth_K', np.linalg.inv(RGB_FROM_DEPTH_K) @ np.asarray(camera['K'])))
    calibrated = rays @ depth_K.T
    calibrated = calibrated[:, :2] / calibrated[:, 2:3]
    native_float = calibrated * [depth_width / nominal_size[0], depth_height / nominal_size[1]]
    native = np.floor(native_float + .5).astype(np.int64)
    inside &= (native >= 0).all(1) & (native < [depth_width, depth_height]).all(1)
    native = np.clip(native, [0, 0], [depth_width - 1, depth_height - 1])
    depth = raw[native[:, 1], native[:, 0]].astype(np.float64) / 1000
    valid = inside & np.isfinite(depth) & (depth > 0)
    camera_xyz = rays * depth[:, None]
    transform = np.asarray(camera['camera_to_world'])
    world = camera_xyz @ transform[:3, :3].T + transform[:3, 3]
    depth[~valid], world[~valid] = np.nan, np.nan
    return dict(depth=depth, world=world, valid=valid,
                confidence=np.full(len(pixels), -1, dtype=np.int16), native_xy=native)


def _binary_mask(path):
    mask = np.asarray(Image.open(path))
    return (mask[..., 0] if mask.ndim == 3 else mask) > 0


def load_object(object_dir, initial_transform, *, scene_id, object_id):
    """Read one ANNOTATE object in frame_selection_metadata order.

    Frames whose image/mask/depth/camera is missing or whose mask is empty are
    left out and listed in ``manifest['skipped_frames']``; nothing is resampled.
    """
    from conghui.pipeline.input.adapters import validate_object
    root = Path(object_dir)
    info = {int(x['timestamp']): x for x in json.loads((root / 'info.json').read_text())}
    selection = json.loads((root / 'frame_selection_metadata.json').read_text())
    mesh_path = root / 'mesh.glb'
    mesh = trimesh.load(mesh_path, force='mesh', process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f'Invalid mesh: {mesh_path}')
    if mesh.visual.kind != 'vertex':
        raise ValueError(f'Vertex colours required, mesh visual kind is {mesh.visual.kind}')
    colors = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(np.float32) / 255
    frames, skipped = [], []
    for entry in selection:
        index, timestamp = int(entry['index']), int(entry['timestamp'])
        paths = dict(rgb=root / 'images' / f'{index}.png', mask=root / 'masks' / f'{index}.png',
                     depth=root / 'depth' / f'{index}.png')
        missing = [k for k, p in paths.items() if not p.is_file()] + ([] if timestamp in info else ['camera'])
        if missing:
            skipped.append(dict(frame_id=index, reason='missing ' + ','.join(missing)))
            continue
        rgb = np.asarray(Image.open(paths['rgb']).convert('RGB'))
        mask = _binary_mask(paths['mask'])
        depth = np.asarray(Image.open(paths['depth']))
        height, width = rgb.shape[:2]
        if mask.shape != (height, width):
            raise ValueError(f'frame {index}: mask {mask.shape} differs from RGB {(height, width)}')
        if depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError(f'frame {index}: expected 2-D uint16 millimetre depth, got {depth.dtype}{depth.shape}')
        if not mask.any():
            skipped.append(dict(frame_id=index, reason='empty mask'))
            continue
        calibration = info[timestamp]
        if calibration.get('wide_image_size') is not None and list(calibration['wide_image_size']) != [width, height]:
            raise ValueError(f'frame {index}: RGB dimensions differ from calibrated wide_image_size')
        camera_to_world = np.asarray(calibration['gt_RT'], dtype=np.float64)
        camera = dict(width=int(width), height=int(height),
                      K=rgb_intrinsics(calibration['gt_depth_K'], width, height).tolist(),
                      intrinsic_source='2x_gt_depth_K',
                      camera_to_world=camera_to_world.tolist(),
                      world_to_camera=np.linalg.inv(camera_to_world).tolist())
        frames.append(dict(frame_id=index, timestamp=timestamp, rgb=rgb, mask=mask, raw_depth=depth,
                           depth_K=calibration['gt_depth_K'],
                           depth_nominal_size=calibration.get('gt_depth_size') or [width // 2, height // 2],
                           depth_policy=DEPTH_POLICY, camera=camera,
                           **{f'{k}_path': str(p) for k, p in paths.items()}))
    if not frames:
        raise ValueError(f'No usable frames in {root}: {skipped}')
    initial = np.asarray(initial_transform, dtype=np.float64)
    manifest = dict(source_object=str(root), mesh_path=str(mesh_path), mesh_sha256=sha256(mesh_path),
                    mesh_vertices=len(mesh.vertices), mesh_faces=len(mesh.faces),
                    initial_transform=initial.tolist(), frame_ids=[f['frame_id'] for f in frames],
                    skipped_frames=skipped, depth_policy=DEPTH_POLICY,
                    shape='mesh.glb as stored (trimesh process=False); no MESH_SCALE, recentering or normalization',
                    transform='column vectors, original mesh.glb -> CA-1M world metres',
                    camera='OpenCV; camera_to_world = info.json gt_RT; K = diag(2,2,1) @ gt_depth_K (registered with gt_RT; wide_image_K unused)',
                    depth='uint16 mm camera Z / 1000; nearest pixel on RGB ray projected through gt_depth_K and native grid scale; zero is missing; no confidence')
    return validate_object(ObjectData(scene_id, object_id, np.asarray(mesh.vertices, dtype=np.float32),
                                      np.asarray(mesh.faces, dtype=np.int32), colors, initial, frames, manifest))


def load_native_object(object_dir, *, scene_id, object_id):
    """Load a completed Conghui generation without the legacy factor of two."""
    from conghui.pipeline.coordinate_frames import glb_to_world
    root = Path(object_dir)
    result = json.loads((root / 'result.json').read_text())
    record = json.loads((root / 'input.json').read_text())
    if (result.get('status') != 'complete' or result.get('generation_recipe') != 'conghui_200_25'
            or str(record.get('scene')) != str(scene_id) or str(record.get('object_id')) != str(object_id)):
        raise ValueError('Expected a completed Conghui generation for this scene/object')
    checks = result.get('output_sha256', {})
    for name in ['mesh.glb', 'canonical.glb', 'model_pose.json']:
        if name not in checks or sha256(root / name) != checks[name]:
            raise ValueError(f'Generation output changed or unaudited: {name}')
    if sha256(root / 'mesh.glb') != sha256(root / 'canonical.glb'):
        raise ValueError('mesh.glb must be the unchanged canonical GLB alias')
    selection = json.loads((root / 'frame_selection_metadata.json').read_text())
    if record['frame_ids'] != [f.get('frame_id', f['index']) for f in selection]:
        raise ValueError('Generation and pose frame order differ')
    case = Path(record['case'])
    for entry in record['input_files']:
        source = Path(entry['path'])
        if source.is_relative_to(case):
            local = root / source.relative_to(case)
            if not local.is_file() or sha256(local) != entry['sha256']:
                raise ValueError(f'Generation observation changed: {local}')
    info = {int(f['timestamp']): f for f in json.loads((root / 'info.json').read_text())}
    first_camera = info[int(selection[0]['timestamp'])]['gt_RT']
    model_pose = json.loads((root / 'model_pose.json').read_text())
    transform = glb_to_world(model_pose, first_camera)
    data = load_object(root, transform, scene_id=scene_id, object_id=object_id)
    if data.manifest['skipped_frames']:
        raise ValueError('Native pose requires the same complete ordered observations as generation')
    data.manifest.update(init_source='model_pose', model_pose_path=str(root / 'model_pose.json'),
                         model_pose_sha256=sha256(root / 'model_pose.json'), generation_record=str(root / 'input.json'))
    return data


def instance_box(instance):
    """CA-1M OBB from instances.json -> ``build_face_center_inits`` inputs.

    Returns ``(bbox, room_from_world_rotation, diagnostics)`` where the room
    frame is the OBB frame: ``world = R @ room`` with R the orthonormalized
    instance rotation (its columns are the box axes paired with ``scale``).
    Only the box geometry is used, so the legacy/new R_convention is irrelevant.
    """
    R = np.asarray(instance['R'], dtype=np.float64)
    position = np.asarray(instance['position'], dtype=np.float64)
    extents = np.asarray(instance['scale'], dtype=np.float64)
    if R.shape != (3, 3) or position.shape != (3,) or extents.shape != (3,):
        raise ValueError('instances.json entry needs R[3x3], position[3], scale[3]')
    if not np.isfinite([*R.ravel(), *position, *extents]).all() or np.any(extents <= 0):
        raise ValueError('instances.json OBB must be finite with positive extents')
    u, _, vt = np.linalg.svd(R)
    rotation = u @ vt
    if np.linalg.det(rotation) <= 0:
        raise ValueError('instances.json R is a reflection')
    deviation = float(np.abs(rotation - R).max())
    if deviation > 1e-3:
        raise ValueError(f'instances.json R is not a rotation (max deviation {deviation:.2e})')
    center = rotation.T @ position
    bbox = dict(min=(center - extents / 2).tolist(), max=(center + extents / 2).tolist())
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    half = signs * extents / 2
    diagnostics = dict(source='instances.json OBB (position, scale, R)',
                       rotation_orthonormalization_max_abs=deviation,
                       orthonormalized_corner_shift_m=float(np.linalg.norm(half @ (rotation - R).T, axis=1).max()),
                       stored_corner_max_error_m=None)
    if instance.get('corners'):
        # Audit the stored entry against its own (non-orthonormalized) R.
        stored = np.asarray(instance['corners'], dtype=np.float64)
        if stored.shape != (8, 3):
            raise ValueError('instances.json corners must be 8x3')
        distances = np.linalg.norm((position + half @ R.T)[:, None] - stored[None], axis=2)
        error = float(distances.min(axis=1).max())
        diagnostics['stored_corner_max_error_m'] = error
        if error > 1e-4 or len(set(distances.argmin(axis=1).tolist())) != 8:
            raise ValueError(f'instances.json corners disagree with position/scale/R (max {error:.2e} m)')
    return bbox, rotation.T, diagnostics
