"""Export decoded handoff meshes without changing geometry or model pose."""
from __future__ import annotations

from conghui.pipeline.paths import resolve_path

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh

from conghui.pipeline.coordinate_frames import EXPORT_ROW, glb_to_world

POSE_KEYS = (
    'rotation', 'translation', 'scale', 'quaternion', '6drotation',
    '6drotation_normalized', 'translation_scale', 'pointmap_scale',
    'pointmap_shift', 'downsample_factor', 'all_view_poses_decoded',
    'all_view_poses_raw',
)


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, 'detach') or isinstance(value, np.ndarray):
        return clean(array(value).tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_json(path, value):
    path = resolve_path(path)
    content = json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(content)
    temp.replace(path)


def file_record(path):
    path = resolve_path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return dict(path=str(path), sha256=digest.hexdigest(), bytes=path.stat().st_size)


def make_input_record(case, frames, images, settings, *, source=None, extra_files=()):
    """Keep original routing IDs when supplied, and audit actual handoff inputs."""
    case = resolve_path(case).resolve()
    frame_ids = [f.get('frame_id', f['index']) for f in frames]
    if not frames or len(images) != len(frames) or len(set(frame_ids)) != len(frame_ids):
        raise ValueError('Expected nonempty, unique, ordered input frames')
    record = dict(source or {})
    if source is not None and source.get('frame_ids') != frame_ids:
        raise ValueError('Source frame_ids must match frame_selection_metadata order/IDs')
    files = [case / 'frame_selection_metadata.json']
    for frame in frames:
        i = frame['index']
        files.extend([case / 'images' / f'{i}.png', case / 'masks' / f'{i}.png',
                      case / 'ca1m' / str(i) / 'pointmap_cv.npy',
                      case / 'ca1m' / str(i) / 'K_rgb.json',
                      case / 'ca1m' / str(i) / 'RT.json'])
        if settings['guided']:
            depth = case / 'depth' / f'{i}.npy'
            files.extend([depth if depth.exists() else case / 'depth' / f'{i}.png',
                          case / 'ca1m' / str(i) / 'K_depth.json'])
    if settings['guided']:
        files.extend([case / 'observations_world.npz', case / 'world_bbox.json'])
    if source is not None:
        record['source_generation_settings'] = source.get('settings')
    record.update(
        frame_ids=frame_ids, camera_sizes=[list(im.size) for im in images],
        settings=settings, case=str(case),
        frame_id_source='frame_id field, falling back to handoff index',
        input_files=[file_record(p) for p in [*files, *extra_files]],
    )
    return record


def mesh_with_vertex_colors(decoded):
    vertices = array(decoded.vertices).astype(np.float32)
    faces = array(decoded.faces)
    attrs = getattr(decoded, 'vertex_attrs', None)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError('Expected a finite, nonempty decoded mesh')
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError('Expected triangle indices')
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError('Mesh face index out of bounds')
    if attrs is None:
        raise ValueError('Decoded mesh has no vertex colors; refusing a silent gray fallback')
    colors = array(attrs)
    if colors.ndim != 2 or colors.shape[0] != len(vertices) or colors.shape[1] < 3 or not np.isfinite(colors[:, :3]).all():
        raise ValueError('Invalid decoded vertex colors')
    mesh = trimesh.Trimesh(vertices @ EXPORT_ROW, faces, process=False)
    # Same assignment/conversion as the old to_glb(... use_vertex_color=True).
    mesh.visual.vertex_colors = colors[:, :3]
    return mesh


def postprocess_output(self, outputs, *args, **kwargs):
    """Drop-in postprocessor; requires only the mesh decoder, not Gaussian."""
    outputs['glb'] = mesh_with_vertex_colors(outputs['mesh'][0])
    return outputs


def export_result(out, result, input_record, camera_to_world, summary):
    out = resolve_path(out)
    pose = {k: clean(result[k]) for k in POSE_KEYS if k in result}
    for key in ('rotation', 'translation', 'scale', 'downsample_factor'):
        if key not in pose or not np.isfinite(np.asarray(pose[key])).all():
            raise ValueError(f'Missing or invalid model pose field: {key}')
    factor = float(np.asarray(pose['downsample_factor']).reshape(()))
    if factor <= 0 or np.any(np.asarray(pose['scale']) <= 0):
        raise ValueError('Expected positive model scale and downsample factor')
    if not np.isclose(np.linalg.norm(np.asarray(pose['rotation'])), 1., atol=1e-4):
        raise ValueError('Expected unit wxyz quaternion')
    camera = np.asarray(camera_to_world, dtype=np.float64)
    if camera.shape != (4, 4) or not np.isfinite(camera).all() or not np.allclose(camera[3], [0, 0, 0, 1]):
        raise ValueError('Expected finite camera-to-world matrix')
    mesh = mesh_with_vertex_colors(result['mesh'][0])
    glb_world = glb_to_world(pose, camera)
    # Row: p_glb = p_raw @ EXPORT_ROW. Column homogeneous: p_glb = E.T @ p_raw.
    raw_to_glb = np.eye(4)
    raw_to_glb[:3, :3] = EXPORT_ROW.T
    raw_world = glb_world @ raw_to_glb
    raw_inverse = np.linalg.inv(raw_world)
    coords = array(result['coords'])
    completion = dict(summary)
    completion.update(
        status='complete', object_id=input_record['object_id'],
        scene=input_record['scene'], route=input_record.get('route'),
        views=len(input_record['frame_ids']), vertices=len(mesh.vertices), faces=len(mesh.faces),
        seconds=summary['inference_seconds'], peak_gpu_gib=summary['peak_vram_gb'],
        downsample_factor=factor, video_rendered=False,
        appearance=dict(vertex_colors=True, texture_baking=False, source='decoded mesh.vertex_attrs'),
        coordinate_contract=dict(
            canonical_glb='local Y-up; row (x,y,z) -> (x,z,-y)',
            mesh_canonical_ply='raw decoder local Z-up',
            pose_npz='canonical_to_world refers to raw PLY, not GLB',
            model_pose_json='native model pose; use conghui.coordinate_frames.glb_to_world',
            scale='model scale saved unchanged; downsample_factor recorded, not applied again',
        ),
    )
    # Fail JSON validation before publishing any assets.
    for record in (pose, input_record, completion, summary):
        json.dumps(clean(record), allow_nan=False)
    mesh.export(out / 'canonical.glb')
    # Byte-identical alias for the original handoff alignment/evaluation tools.
    (out / 'mesh.glb').write_bytes((out / 'canonical.glb').read_bytes())
    raw = result['mesh'][0]
    trimesh.Trimesh(array(raw.vertices).astype(np.float32), array(raw.faces), process=False).export(out / 'mesh_canonical.ply')
    np.savez(out / 'pose.npz', world_to_canonical=raw_inverse, canonical_to_world=raw_world,
             rotation=array(result['rotation']), translation=array(result['translation']),
             scale=array(result['scale']), coords=coords, downsample_factor=factor,
             glb_to_world=glb_world, world_to_glb=np.linalg.inv(glb_world))
    save_json(out / 'input.json', input_record)
    save_json(out / 'model_pose.json', pose)
    save_json(out / 'summary.json', summary)
    # Completion marker is written last.
    save_json(out / 'result.json', completion)
    return completion
