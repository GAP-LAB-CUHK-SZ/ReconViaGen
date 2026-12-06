"""Shared paths, object loading and the v23 training gate for the multi-scene AHA3D-lite batch (after the 42445040 pilot,
outputs/aha3d_lite_lasa_42445040_20261027).

Targets are the objects the running v23 job rejected on geometry (state 'rejected', reason
below_strict_joint_geometry_gate): they have a published mesh, frames, masks and a v23 result whose 'original_T' is the
legacy init and whose 'candidates' are the v23 alignment (the pilot's baseline_v23). The v23 directory is only read.
manifest.json (build_manifest.py) lists them in priority order: scenes with more rejected objects first.

The gate is the v23 one verbatim: frames sorted by frame_id, fit = even positions, held-out = odd positions (two-view
objects: both, in-sample), CD90 on held-out frames, true 3-D box IoU against the CA-1M world box,
pass = rules.geometry_pass (CD90 <= 3 cm and box IoU >= 0.5)."""
import json, os, sys
from functools import lru_cache
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
RSC = Path(os.environ.get('RECONVIAGEN_REPO', _HERE.parents[1])).resolve()
RUN = Path(os.environ.get('AHA3D_RUN_DIR', RSC / 'outputs/aha3d_lite')).resolve()
V23 = Path(os.environ.get('AHA3D_V23_DIR', _HERE)).resolve()
MARCO = Path(os.environ.get('MARCO_ROOT', _HERE.parent / 'marco')).resolve()
for p in (_HERE, MARCO, MARCO / 'scripts', V23):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import depth_alignment as DA  # noqa: E402
from conghui.pipeline.input import lasa1m  # noqa: E402
from probe_full import box_metrics  # noqa: E402
from rules import geometry_pass  # noqa: E402
from claims import claim  # noqa: E402,F401
from meshopt_glb import is_meshopt, decompress  # noqa: E402


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f'.{os.getpid()}.tmp'); tmp.write_text(json.dumps(clean(x), indent=1)); tmp.replace(p)


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, (float, np.floating)): return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.bool_): return bool(x)
    return x


_manifest = {}


def manifest():
    """{uuid: {scene, path, category, rank}} in priority order, reloaded when build_manifest.py rewrites it."""
    p = RUN / 'manifest.json'; m = p.stat().st_mtime
    if _manifest.get('mtime') != m:
        _manifest.update(mtime=m, objects=read(p)['objects'])
    return _manifest['objects']


def meta(uuid):
    return manifest()[uuid]


def baseline(uuid):
    """The v23 result of the object (legacy init 'original_T', v23 alignment 'candidates', status)."""
    return read(V23 / 'objects' / uuid / 'result.json')


def legacy_init(uuid):
    return np.asarray(baseline(uuid)['original_T'], dtype=np.float64)


def input_dir(uuid):
    """The v23 input directory, or, when its mesh.glb has been meshopt-compressed (trimesh cannot read it), a shadow
    directory inputs_plain/<uuid> here: symlinks to the v23 files plus the decoded mesh.glb (meshopt_glb.py)."""
    src = V23 / 'inputs' / meta(uuid)['path']
    if not is_meshopt(src / 'mesh.glb'): return src
    dst = RUN / 'inputs_plain' / uuid
    if not (dst / 'mesh.glb').exists():
        tmp = dst.with_name(f'{uuid}.{os.getpid()}.tmp'); tmp.mkdir(parents=True, exist_ok=True)
        for f in os.listdir(src):
            if f != 'mesh.glb' and not (tmp / f).exists(): os.symlink(os.path.realpath(src / f), tmp / f)
        decompress(src / 'mesh.glb', tmp / 'mesh.glb')
        try: tmp.rename(dst)
        except OSError: pass  # another worker made it first
    return dst


@lru_cache(maxsize=64)
def scene_boxes(scene):
    return {b['id']: b for b in read(V23 / 'world_boxes' / f'{scene}.json')}


def split(uuid, init=None):
    """(object data, fit frames, held-out frames) with the v23 split."""
    data = lasa1m.load_object(input_dir(uuid), np.eye(4) if init is None else init, scene_id=meta(uuid)['scene'], object_id=uuid)
    frames = sorted(data.frames, key=lambda f: f['frame_id'])
    if len(frames) < 2: raise ValueError('fewer than two usable frames')
    return data, (frames if len(frames) == 2 else frames[::2]), (frames if len(frames) == 2 else frames[1::2])


class Context:
    """One object with one mesh: renderer, fit / held-out observations, world box and mesh samples."""

    def __init__(self, uuid, vertices=None, faces=None, colors=None, init=None, device='cuda:0'):
        from conghui.pipeline.rendering.mesh import MeshRenderer
        self.uuid = uuid
        data, self.fit_frames, self.test_frames = split(uuid, init)
        self.two_view = [f['frame_id'] for f in self.fit_frames] == [f['frame_id'] for f in self.test_frames]
        self.vertices = np.asarray(data.vertices if vertices is None else vertices, dtype=np.float32)
        self.faces = np.asarray(data.faces if faces is None else faces, dtype=np.int32)
        cols = data.colors if vertices is None else colors
        self.renderer = MeshRenderer(self.vertices, self.faces, cols, device=device)
        self.fit = DA.Observations(self.fit_frames, self.renderer.device)
        self.test = DA.Observations(self.test_frames, self.renderer.device)
        if any(len(it['cloud']) < 8 for it in self.fit.items + self.test.items):
            raise ValueError('too few independent masked sensor points')
        self.gt = scene_boxes(meta(uuid)['scene'])[uuid]
        self.box = DA.union_box(self.gt, [])
        self.samples = DA.mesh_samples(self.vertices, self.faces)
        self.category = self.gt.get('category') or meta(uuid).get('category')

    def fit_metrics(self, T):
        return DA.evaluate(self.renderer, T, self.fit, self.box, self.samples[0])

    def gate(self, T):
        held = DA.evaluate(self.renderer, T, self.test, self.box, self.samples[0])
        bm = box_metrics(self.vertices, np.asarray(T, dtype=np.float64), self.gt)
        return dict(cd90=held['cd90'], iou=held['iou'], bbox_iou=bm['bbox_iou'], center_error_cm=bm['center_error_cm'],
                    size_ratio=bm['size_ratio_gt_axes'], passed=bool(geometry_pass(held['cd90'], bm['bbox_iou'])),
                    evaluation_split='in_sample_two_view' if self.two_view else 'disjoint_fit_holdout')


def anisotropy(T):
    s = np.linalg.svd(np.asarray(T)[:3, :3], compute_uv=False)
    return float(s.max() / s.min())
