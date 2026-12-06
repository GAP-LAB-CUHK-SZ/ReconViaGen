"""Dataset-specific selection/loading; common algorithms receive unchanged arrays."""

from conghui.pipeline.paths import resolve_path
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(resolve_path(path).read_text())


def safe_id(value):
    if (not isinstance(value, str) or not value or value in ('.', '..')
            or '/' in value or '\\' in value):
        raise ValueError(f'Unsafe object identifier: {value!r}')
    return value


def validate_object(data):
    """Validate the common interface without rescaling or rotating any input."""
    from conghui.pipeline.initialization.face_center import _initial_transform
    _initial_transform(data.initial_transform)
    vertices, faces, colors = map(np.asarray, (data.vertices, data.faces, data.colors))
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or not len(vertices)
            or not np.isfinite(vertices).all() or colors.shape != vertices.shape
            or not np.isfinite(colors).all() or np.any((colors < 0) | (colors > 1))):
        raise ValueError('Invalid canonical vertices/colors')
    if (faces.ndim != 2 or faces.shape[1:] != (3,) or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError('Invalid canonical triangle indices')
    ids = [int(f['frame_id']) for f in data.frames]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Missing or duplicate input frames')
    for frame in data.frames:
        camera = frame['camera']
        h, w = camera['height'], camera['width']
        if type(h) is not int or type(w) is not int or min(h, w) <= 0:
            raise ValueError('Invalid camera dimensions')
        if (frame['rgb'].shape != (h, w, 3) or frame['mask'].shape != (h, w)
                or frame['mask'].dtype != np.bool_ or not frame['mask'].any()):
            raise ValueError('Invalid RGB/mask dimensions or foreground')
        k, c2w, w2c = (np.asarray(camera[key]) for key in ('K', 'camera_to_world', 'world_to_camera'))
        if any(m.shape != shape or not np.isfinite(m).all()
               for m, shape in ((k, (3, 3)), (c2w, (4, 4)), (w2c, (4, 4)))):
            raise ValueError('Invalid camera matrix')
        if (min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
                or not np.allclose(c2w[3], [0, 0, 0, 1], atol=1e-7)
                or not np.allclose(c2w @ w2c, np.eye(4), atol=1e-7)
                or not np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(c2w[:3, :3]), 1., atol=1e-6)):
            raise ValueError('Camera transforms must be rigid inverses')
        # Native depth grids differ between datasets: do not resize/normalize here.
        if np.asarray(frame['raw_depth']).ndim != 2:
            raise ValueError('Expected a native two-dimensional depth grid')
    return data


class MukaDataset:
    def __init__(self, config, capture=None):
        self.config = config
        self.capture = capture

    def object_sets(self):
        config = self.config
        routing = read(resolve_path(config.dataset['delivery']) / 'routing/routing.json')['instances']
        mvsam = sorted(x['object_id'] for x in routing if x['route'] == 'mvsam3d' and x['status'] == 'ready')
        gpt_results = []
        ready = {x['object_id'] for x in routing if x['route'] == 'gpt6_procedural' and x['status'] == 'ready'}
        for path in resolve_path(config.dataset['selection_results']).glob('*/result.json'):
            result = read(path)
            if result.get('object_id') in ready:
                assets = result.get('branch_assets', {}).get('better_a_free', [])
                values = [a['raw_iou'] for a in assets if a.get('raw_iou') is not None]
                gpt_results.append((sum(values) / len(values) if values else float('inf'), result['object_id']))
        divisor = config.protocol['selection']['gpt_fraction_divisor']
        gpt = [x[1] for x in sorted(gpt_results)[:max(1, len(gpt_results) // divisor)]]
        return {'mvsam3d': mvsam, 'gpt6_procedural': gpt}

    def shape_root(self, category):
        return resolve_path(self.config.dataset['shape_sources'][category])

    def load(self, category, object_id):
        from conghui.pipeline.input.muka_capture import MukaCapture
        from .muka import load_data
        if self.capture is None:
            self.capture = MukaCapture(self.config.dataset['delivery'])
        return validate_object(load_data(self.capture, safe_id(object_id), source_root=self.shape_root(category)))

    def bbox(self, data):
        boxes = read(self.config.dataset['bbox'])['boxes']
        entries = [b for b in boxes.values() if b.get('object_id') == data.object_id]
        if len(entries) != 1:
            raise ValueError(f'Expected one BBox for {data.object_id}, got {len(entries)}')
        room = read(self.config.dataset['room_frame'])['frame']['R']
        return entries[0], room, None


class GalbotDataset(MukaDataset):
    def shape_root(self, category):
        return resolve_path(self.config.dataset['shape_sources'][category]) / self.config.dataset['scene']

    def object_sets(self):
        source = self.shape_root('mvsam3d')
        if not source.is_dir():
            raise FileNotFoundError(source)
        objects = []
        for path in sorted(source.glob('*/result.json')):
            result = read(path)
            if result.get('status') == 'complete':
                objects.append(safe_id(path.parent.name))
        return {'mvsam3d': objects}

    def load(self, category, object_id):
        from conghui.pipeline.input.object_data import load_object
        return validate_object(load_object(self.config.dataset['scene'], safe_id(object_id),
            source=self.config.dataset['shape_sources'][category]))

    def bbox(self, data):
        geometry = read(data.manifest['bundle'])['geometry']
        boxes = read(self.config.dataset['bbox'])['boxes']
        entries = [b for b in boxes.values() if b.get('object_id') == data.object_id]
        if not entries:
            # Two original scene files use inst_NNN keys, while Step3 injects
            # object_id/instance_id into the bundle's copy of that same entry.
            recorded = geometry['bbox']
            instance = recorded.get('instance_id')
            if recorded.get('object_id') != data.object_id or type(instance) is not int:
                raise ValueError('Bundle lacks an explicit BBox identity')
            prefix = f'inst_{instance:03d}_'
            entries = [b for key, b in boxes.items() if key.startswith(prefix)
                       and b.get('object_id') in (None, data.object_id)
                       and b.get('label') == recorded.get('label')]
        if len(entries) != 1:
            raise ValueError(f'Expected one BBox for {data.object_id}, got {len(entries)}')
        entry = entries[0]
        room = read(self.config.dataset['room_frame'])['frame']['R']
        for key in ('min', 'max'):
            if not np.array_equal(entry[key], geometry['bbox'][key]):
                raise ValueError(f'Configured BBox differs from generation bundle: {data.object_id}/{key}')
        if not np.array_equal(room, geometry['room_from_world_rotation']):
            raise ValueError('Configured room rotation differs from generation bundle')
        return entry, room, geometry['bbox_corners_world']


def create_adapter(config, capture=None):
    adapters = {'muka_dataset_v1': MukaDataset, 'galbot_dataset_v1': GalbotDataset}
    return adapters[config.dataset['schema']](config, capture)
