"""Read immutable native trajectories without materializing per-object frame copies.

Only the IO boundary changes. Historical dataset pair selection, reference-frame
ordering, geometric transforms, crop augmentation, and cache keys stay intact.
"""
from functools import lru_cache
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image


def candidate_record(trajectory, instance_label, center, completeness):
    if not np.isfinite(completeness) or completeness+1e-12 < .6:
        raise ValueError('Trajectory completeness is below 60%')
    frames=trajectory['frames'];indices=[];pixels=[];areas=[];directions=[]
    center=np.asarray(center,float)
    if center.shape!=(3,) or not np.isfinite(center).all():
        raise ValueError('Invalid GT world-bbox center')
    for i,f in enumerate(frames):
        n=int(f['counts'][instance_label]) if instance_label<len(f['counts']) else 0
        total=sum(f['counts'])
        if n<100:continue
        direction=np.asarray(f['camera_to_world'],float)[:3,3]-center
        norm=np.linalg.norm(direction)
        if not np.isfinite(norm) or norm<=0 or total<n:
            raise ValueError('Invalid native frame support or camera')
        indices.append(i);pixels.append(n);areas.append(n/total)
        directions.append((direction/norm).tolist())
    if len(indices)<2:raise ValueError('Fewer than two 100-pixel native frames')
    return dict(frame_indices=indices,mask_pixels=pixels,frame_apparent_size=areas,
        frame_view_dir=directions,instance_label=int(instance_label),
        trajectory_bbox_union_fraction=float(completeness))


def create_catalog(connection,root):
    connection.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL)')
    connection.execute('CREATE TABLE objects (key TEXT PRIMARY KEY,record TEXT NOT NULL)')
    connection.execute('INSERT INTO metadata VALUES (?,?)',('root',str(Path(root).absolute())))


@lru_cache(maxsize=4)
def _catalog(pid,path):
    connection=sqlite3.connect(Path(path).absolute().as_uri()+'?mode=ro&immutable=1',uri=True)
    root=Path(connection.execute("SELECT value FROM metadata WHERE key='root'").fetchone()[0])
    return connection,root


def load_object_meta(obj_dir,filename):
    obj_dir=Path(obj_dir);meta=json.loads((obj_dir/filename).read_text())
    path=os.environ.get('HYPERSCENE_MULTIVIEW_CATALOG')
    if not path:return meta
    connection,root=_catalog(os.getpid(),path)
    try:key=str(obj_dir.absolute().relative_to(root))
    except ValueError:return meta
    row=connection.execute('SELECT record FROM objects WHERE key=?',(key,)).fetchone()
    if row is None:
        raise ValueError('Missing required multiview catalog entry: '+key)
    record=json.loads(row[0])
    if record.get('legacy_passthrough'):
        meta['_native_eligible_views']=record['eligible_views']
        return meta
    meta.update(num_views=len(record['frame_indices']),
        frame_apparent_size=record['frame_apparent_size'],frame_view_dir=record['frame_view_dir'],
        native_multiview=record)
    return meta


@lru_cache(maxsize=32)
def _trajectory(pid,path):
    return json.loads(Path(path).read_text())


def view_assets(meta,index):
    record=meta.get('native_multiview')
    if record is None:return None
    source=record['frame_indices'][index]
    frame=_trajectory(os.getpid(),record['trajectory_path'])['frames'][source]
    # Same OpenCV-positive-Z -> OpenGL convention as common.camera_record.
    k=np.asarray(frame['K'],float);c2w=np.asarray(frame['camera_to_world'],float)
    camera=dict(intrinsics=dict(fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2])),
        extrinsics=(np.diag([1.,-1.,-1.,1.])@np.linalg.inv(c2w)).tolist(),
        depth_path=frame['depth_path'],depth_type='euclidean_ray_distance',depth_unit='meter',
        coordinate_frame='world_z_up',camera_convention='opengl_world_to_camera',
        pixel_center_convention='integer_uv',source_frame_id=f"{record['trajectory_path']}:{source}")
    return dict(camera=camera,rgb_path=frame['rgb_path'],label_path=frame['label_path'],
        source_frame=source,instance_label=record['instance_label'],expected_pixels=record['mask_pixels'][index])


def read_mask(assets):
    with Image.open(assets['label_path']) as image:labels=np.asarray(image)
    if labels.ndim!=2:raise ValueError('Native instance labels must be a single-channel integer image')
    mask=(labels==assets['instance_label']).astype(np.uint8)
    if int(mask.sum())!=assets['expected_pixels'] or int(mask.sum())<100:
        raise ValueError('Native instance mask changed or is below 100 pixels')
    return mask


def read_depth(assets):
    with np.load(assets['camera']['depth_path'],allow_pickle=False) as archive:
        depth=archive['depth'].astype(np.float32)
    if depth.ndim!=2:
        raise ValueError('Invalid original native ray depth')
    return depth


def filter_catalog_views(meta,eligible):
    allowed=meta.get('_native_eligible_views')
    return eligible if allowed is None else [i for i in eligible if i in allowed]


def validate_recipe(parent,plan):
    allowed={'--hyperscene-data-root','--hyperscene-include-list','--hyperscene-val-list',
        '--pose-generated-points','--pose-generated-latent','--save-dir'}
    def normalize(command):
        command=list(command)
        for flag in allowed:
            if flag in command:command[command.index(flag)+1]='<relocated>'
        return command
    if normalize(parent['command'])!=normalize(plan['command']):
        raise ValueError('Training recipe changed beyond approved HyperScene paths')
    for key in ['loss','base_checkpoint','source_order','source_weights','max_steps']:
        if parent[key]!=plan[key]:raise ValueError('Frozen training recipe changed: '+key)
    if not plan['loss']['dice_only'] or plan['base_checkpoint']['step']!=0:
        raise ValueError('Pure Dice and original SAM3D base required')


def physical_scene(key):
    scene=key.split('/')[0]
    return scene.split('__')[1] if '__' in scene else scene


def expanded_keys(original,native_train,available,heldout):
    additions={k for k in native_train if k in available and physical_scene(k) not in heldout}
    if any(physical_scene(k) in heldout for k in original):
        raise ValueError('Original train contains a heldout physical scene')
    return sorted(set(original)|additions)


def patch_dataset(source):
    """Patch a private historical snapshot; fail if its IO boundary differs."""
    replacements={
        "        om = json.load(open(obj_dir / self.meta_filename))":
        "        from native_multiview import load_object_meta, view_assets, read_mask, read_depth, filter_catalog_views\n        om = load_object_meta(obj_dir, self.meta_filename)",
        "        eligible_views = self._eligible_scene_moge_views(obj_dir, num_views_total)":
        "        eligible_views = filter_catalog_views(om, self._eligible_scene_moge_views(obj_dir, num_views_total))",
        "            rgb = load_image(str(obj_dir / 'images' / f'{vidx}.jpg'))               # H, W, 3 uint8\n\n            cam = json.load(open(obj_dir / 'cameras' / f'{vidx}.json'))":
        "            native_assets = view_assets(om, vidx)\n            rgb = load_image(native_assets['rgb_path'] if native_assets else str(obj_dir / 'images' / f'{vidx}.jpg'))\n            cam = native_assets['camera'] if native_assets else json.load(open(obj_dir / 'cameras' / f'{vidx}.json'))",
        "            mask_arr = np.array(Image.open(obj_dir / 'masks' / f'{vidx}.png'))":
        "            mask_arr = read_mask(native_assets) if native_assets else np.array(Image.open(obj_dir / 'masks' / f'{vidx}.png'))",
        "            depth = self._load_depth_for_view(obj_dir, vidx, camera=cam)   # H, W (米, ray distance)":
        "            depth = read_depth(native_assets) if native_assets else self._load_depth_for_view(obj_dir, vidx, camera=cam)",
    }
    for old,new in replacements.items():
        if source.count(old)!=1:raise ValueError('Private dataset IO boundary changed')
        source=source.replace(old,new)
    return source
