#!/usr/bin/env python3
"""Depth-aligned pose refinement for LASA1M ANNOTATE objects, as an independent stage.

Fits the fixed mesh.glb to the registered FARO depth and the visible masks
(algorithm: depth_alignment.py): ray scaling removes the scale<->depth
ambiguity left by silhouette-only poses, then a gravity-locked similarity is
refined on silhouette IoU + depth residual + visible-surface chamfer. A 180
deg flip and, for poor fits, a global yaw search (the Init's up axis is kept
unless --allow_up_axis_change) are scored the same way; the candidate with the
lowest (1 - IoU) + CD90 / 5 cm is selected.

Box prior (default; --no_bbox_prior turns it off): the amodal CA-1M box. With
--world_boxes it is the scene's CA-1M world.gt box (authoritative); otherwise the
instances.json box merged with every per-frame box in info.json (CA-1M clips each
frame's box to its view, and instances.json keeps the first frame's), which is
smaller for an object no frame sees whole. The fit
penalizes mesh outside the box grown by 15% + 3 cm, re-placing the Init into the box is
an extra start, and the containment term joins the selection score.

Init (--init_pose): a legacy MARCO pose (acts on mesh.glb * 2.0; folded into
an explicit mesh.glb -> world transform), or model_pose of a completed
Conghui generation. Legacy poses must carry the current coordinate version
(pose_contract); --accept_unversioned_legacy instead admits unversioned poses
whose instances.json entry has no R_convention (the pre-v2 solver, whose base
rotation equals v3 exactly) and whose mesh +Y is world up.

Reads (never modified):
  {annotate_root}/{scene}/{obj}/  mesh.glb images/ masks/ depth/ info.json frame_selection_metadata.json
  {annotate_root}/{scene}/instances.json        (box prior; unversioned legacy check)
  --world_boxes with {scene} filled               (CA-1M world.gt instances.json, box prior)
  {aligned_root}/{scene}/{obj}/{init_pose}       (legacy Init)
  {masks_root}/{scene}/{obj}/{frame_id}.png      (optional replacement masks, e.g. cleaned)
Writes only {output_root}/{scene}/{obj}/:
  previews/{init,final}/  object_to_world.npy (complete only)  .low_quality  pose_v4.json (written last)

object_to_world.npy maps the ORIGINAL mesh.glb vertices to CA-1M world metres:
apply it once, with mesh_scale 1.0.
env: reconscenenet (nvdiffrast)
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # models/MARCO: vendored conghui
sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_alignment as DA  # noqa: E402
from pose_contract import POSE_COORDINATE_VERSION, legacy_final_current, legacy_ransac_current  # noqa: E402
from conghui.pipeline.input import lasa1m  # noqa: E402
from conghui.pipeline.rendering import previews  # noqa: E402

DATA_ROOT = Path(os.environ.get("RECONSCENENET_DATA_ROOT", Path(__file__).resolve().parents[3] / "data"))
ANNOTATE_ROOT = Path(os.environ.get("LASA1M_ANNOTATE_ROOT", DATA_ROOT / "LASA1M_ANNOTATE"))
INIT_CHOICES = ("world_pose_final.npy", "world_pose_constrained_ransac.npy", "model_pose")
METHOD = "depth_silhouette_chamfer_box_v2"


def check_unversioned_legacy(pose, instances_path, obj):
    """Admit a pre-v2 legacy pose: unlabelled OBB basis (solved exactly as v3) and an upright mesh."""
    entries = [e for e in json.loads(Path(instances_path).read_text()) if e.get('id') == obj]
    if len(entries) != 1:
        raise ValueError(f'expected one instances.json entry for {obj}, found {len(entries)}')
    if 'R_convention' in entries[0]:
        raise ValueError(f"instances.json carries R_convention={entries[0]['R_convention']}; "
                         'such a legacy pose needs the coordinate-version marker')
    R = np.asarray(pose, dtype=np.float64)[:3, :3]
    up = R[2, 1] / np.linalg.norm(R[:, 1])
    if up < .99:
        raise ValueError(f'legacy pose is not upright (mesh +Y . world Z = {up:.4f})')
    return dict(basis='unversioned pre-v2 legacy pose admitted', mesh_y_dot_world_z=float(up))


def load(args, annotate_dir, legacy_path):
    if args.init_pose == 'model_pose':
        data = lasa1m.load_native_object(annotate_dir, scene_id=args.scene_id, object_id=args.object_id)
        return data, data.initial_transform, annotate_dir / 'model_pose.json', dict(basis='native model pose')
    legacy = np.load(legacy_path, allow_pickle=False)
    current = legacy_final_current if args.init_pose == 'world_pose_final.npy' else legacy_ransac_current
    if current(legacy_path.parent):
        admitted = dict(basis=f'pose_coordinate_version {POSE_COORDINATE_VERSION}')
    elif args.accept_unversioned_legacy:
        admitted = check_unversioned_legacy(legacy, Path(args.annotate_root) / args.scene_id / 'instances.json',
                                            args.object_id)
    else:
        raise ValueError('Legacy Init is stale/unversioned; rerun the corrected MARCO chain '
                         'or pass --accept_unversioned_legacy')
    init, deviation = lasa1m.legacy_to_object_to_world(legacy)
    data = lasa1m.load_object(annotate_dir, init, scene_id=args.scene_id, object_id=args.object_id)
    admitted['legacy_rotation_projection_max_abs'] = deviation
    return data, init, legacy_path, admitted


def instance_entry(path, obj):
    entries = [e for e in json.loads(Path(path).read_text()) if e.get('id') == obj]
    if len(entries) != 1:
        raise ValueError(f'expected one entry for {obj} in {path}, found {len(entries)}')
    return entries[0]


def bbox_variant(args):
    return None if args.no_bbox_prior else 'world' if args.world_boxes else 'union'


def load_box(args, annotate_dir):
    """(box, source, instances.json entry): the world.gt box when given, else the per-frame union."""
    entry = instance_entry(Path(args.annotate_root) / args.scene_id / 'instances.json', args.object_id)
    if args.world_boxes:
        path = Path(args.world_boxes.format(scene=args.scene_id))
        return DA.union_box(instance_entry(path, args.object_id), []), f'CA-1M world.gt box: {path}', entry
    return (DA.union_box(entry, json.loads((Path(annotate_dir) / 'info.json').read_text())),
            'instances.json box merged with the info.json per-frame CA-1M boxes (gt_RT), in its box frame', entry)


def replace_masks(data, masks_dir):
    for frame in data.frames:
        path = Path(masks_dir) / f"{frame['frame_id']}.png"
        mask = lasa1m._binary_mask(path)
        if mask.shape != frame['mask'].shape or not mask.any():
            raise ValueError(f'{path}: replacement mask must be nonempty and match the RGB size')
        frame['mask'], frame['mask_path'] = mask, str(path)


def fingerprint(data, init_path, args):
    root = Path(args.annotate_root) / args.scene_id / args.object_id
    paths = {Path(data.manifest['mesh_path']), Path(init_path), Path(__file__), Path(DA.__file__),
             Path(lasa1m.__file__), root / 'info.json', root / 'frame_selection_metadata.json'}
    if not args.no_bbox_prior:
        paths.add(Path(args.annotate_root) / args.scene_id / 'instances.json')
        if args.world_boxes:
            paths.add(Path(args.world_boxes.format(scene=args.scene_id)))
    paths.update(Path(f[k]) for f in data.frames for k in ['rgb_path', 'mask_path', 'depth_path'])
    files = {str(p.resolve()): lasa1m.sha256(p) for p in sorted(paths)}
    payload = dict(files=files, global_search=args.global_search, allow_up_axis_change=args.allow_up_axis_change,
                   bbox_prior=bbox_variant(args), method=METHOD)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), files


def save(path, payload):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, indent=1) + '\n')
    tmp.replace(path)


def silhouette(renderer, data, T, output):
    """The stages' common IoU: per-frame half-res RGB grid, alpha > .5 vs resized capture mask."""
    assets = previews.render_assets_all_sizes(renderer, data, np.asarray(T, dtype=np.float64), output)
    per_frame = {str(a['frame_id']): a['raw_iou'] for a in assets}
    return dict(per_frame_iou=per_frame, mean_iou=float(np.mean(list(per_frame.values()))), previews=str(output))


def process(args):
    scene, obj = str(args.scene_id), str(args.object_id)
    annotate_dir = Path(args.annotate_root) / scene / obj
    out = Path(args.output_root) / scene / obj
    pose_path = out / 'pose_v4.json'
    variant = dict(method=METHOD, init_pose=args.init_pose, masks_root=args.masks_root, global_search=args.global_search,
                   allow_up_axis_change=args.allow_up_axis_change, bbox_prior=bbox_variant(args))
    done = json.loads(pose_path.read_text()) if pose_path.is_file() else None
    if done is not None:
        if done.get('variant') != variant:
            raise ValueError(f"{out} holds variant {done.get('variant')}; use a separate --output_root per variant")
        if not args.force_recompute and not args.skip_if_done:
            raise FileExistsError(f'{pose_path} exists; pass --skip_if_done or --force_recompute')
    data, init, init_path, admitted = load(args, annotate_dir, Path(args.aligned_root or '') / scene / obj / args.init_pose)
    if args.masks_root:
        replace_masks(data, Path(args.masks_root) / scene / obj)
    box = None
    if not args.no_bbox_prior:
        box, box_source, instance = load_box(args, annotate_dir)
    digest, sources = fingerprint(data, init_path, args)
    if done is not None and args.skip_if_done and not args.force_recompute:
        matrix = out / 'object_to_world.npy'
        if (done.get('status') == 'complete' and done.get('input_fingerprint') == digest and matrix.is_file()
                and np.array_equal(np.load(matrix), np.asarray(done['object_to_world']))):
            print(f'SKIP {scene}/{obj} (verified complete pose_v4)')
            return 0
        print(f'RECOMPUTE {scene}/{obj} (incomplete, stale or corrupt pose_v4)')
    if out.exists():
        if out.resolve() == annotate_dir.resolve() or out.resolve() in annotate_dir.resolve().parents:
            raise ValueError('Output must be separate from its input data')
        if any(out.iterdir()) and (done is None or done.get('schema') != 'reconscenenet_pose_v4'):
            raise FileExistsError(f'Refusing to replace unowned output: {out}')
        shutil.rmtree(out)
    out.mkdir(parents=True)
    pose = dict(schema='reconscenenet_pose_v4', method=METHOD, variant=variant, scene_id=scene, object_id=obj,
                matrix='column vectors: p_world = T @ [p_mesh, 1]; proper rotation, uniform positive scale',
                canonical=data.manifest['shape'], world='CA-1M world of info.json gt_RT, metres',
                assembly='apply once to mesh.glb with mesh_scale 1.0 (not the legacy 2.0)',
                source_mesh=dict(path=data.manifest['mesh_path'], sha256=data.manifest['mesh_sha256'],
                                 vertices=data.manifest['mesh_vertices'], faces=data.manifest['mesh_faces']),
                pose_coordinate_version=POSE_COORDINATE_VERSION, input_fingerprint=digest, source_files=sources,
                init=dict(source=args.init_pose, path=str(init_path), sha256=lasa1m.sha256(init_path),
                          transform=np.asarray(init).tolist(), **admitted),
                masks=str(Path(args.masks_root) / scene / obj) if args.masks_root else 'annotate masks/',
                frames=[int(f['frame_id']) for f in data.frames], skipped_frames=data.manifest['skipped_frames'],
                camera=data.manifest['camera'], depth=data.manifest['depth'], status='running',
                bbox_prior=None if box is None else dict(
                    source=box_source, R=box['R'].tolist(), center=box['center'].tolist(), size=box['size'].tolist(), frames=box['frames'],
                    instances_size=instance['scale'], grow=DA.BOX_GROW, margin_m=DA.BOX_MARGIN, sigma_m=DA.BOX_SIGMA, weight=DA.BOX_WEIGHT))
    save(pose_path, pose)
    try:
        from conghui.pipeline.rendering.mesh import MeshRenderer
        renderer = MeshRenderer(data.vertices, data.faces, data.colors, device='cuda:0')
        obs = DA.Observations(data.frames, renderer.device)
        candidates, selected = DA.align(renderer, data.vertices, data.faces, init, obs, args.global_search,
                                        allow_up_axis_change=args.allow_up_axis_change, box=box)
        final = candidates[selected]['T']
        evaluation = dict(init=silhouette(renderer, data, init, out / 'previews' / 'init'),
                          final=silhouette(renderer, data, final, out / 'previews' / 'final'))
        m = candidates[selected]['metrics']
        accepted = evaluation['final']['mean_iou'] >= args.min_mean_iou and m['cd90'] <= args.max_cd90_m
        np.save(out / 'object_to_world.npy', final)
        if not accepted:
            (out / '.low_quality').write_text(f"mean_iou={evaluation['final']['mean_iou']:.6f} cd90_m={m['cd90']:.6f}\n")
        pose.update(status='complete', object_to_world=final.tolist(), selected_candidate=selected,
                    orientation=dict(init_up_axis=candidates['init']['up_axis'], final_up_axis=candidates[selected]['up_axis'],
                                     changed=candidates['init']['up_axis'] != candidates[selected]['up_axis']),
                    candidates={k: dict(T=np.asarray(c['T']).tolist(), loss=c['loss'], up_axis=c['up_axis'],
                                        ray_scale=c.get('ray_scale'), metrics=c['metrics'])
                                for k, c in candidates.items()},
                    evaluation=dict(silhouette_grid='aspect-preserving half-res RGB grid per frame; IoU of alpha>0.5 '
                                                    'vs nearest-resized capture mask; frames weighted equally',
                                    depth_grid='stored depth PNG grid; masked sensor points vs rendered visible surface',
                                    selection='min (1 - depth-grid IoU) + CD90 / 5 cm (+ box containment term)',
                                    min_mean_iou=args.min_mean_iou,
                                    max_cd90_m=args.max_cd90_m, accepted=accepted, **evaluation))
        save(pose_path, pose)
        print(f"DEPTH_ALIGN_OK {scene}/{obj} selected={selected} iou={evaluation['init']['mean_iou']:.4f}->"
              f"{evaluation['final']['mean_iou']:.4f} cd90={candidates['init']['metrics']['cd90']:.4f}->{m['cd90']:.4f}m")
        return 0
    except Exception as exc:
        pose.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        (out / 'object_to_world.npy').unlink(missing_ok=True)
        save(pose_path, pose)
        raise


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scene_id', required=True)
    ap.add_argument('--object_id', required=True)
    ap.add_argument('--output_root', required=True, help='new root; one variant per root')
    ap.add_argument('--annotate_root', default=str(ANNOTATE_ROOT))
    ap.add_argument('--aligned_root', help='legacy MARCO_ALIGNED root (legacy Init only)')
    ap.add_argument('--init_pose', choices=INIT_CHOICES, default=INIT_CHOICES[0])
    ap.add_argument('--accept_unversioned_legacy', action='store_true',
                    help='admit unversioned legacy poses whose instances entry has no R_convention and whose mesh +Y is up')
    ap.add_argument('--masks_root', help='replacement masks {masks_root}/{scene}/{obj}/{frame_id}.png')
    ap.add_argument('--global_search', choices=('auto', 'always', 'never'), default='auto',
                    help='auto: search mesh up axis x yaw only when the best local fit has CD90 > 3 cm, '
                         'IoU < 0.5, or IoU more than 0.05 below the Init')
    ap.add_argument('--allow_up_axis_change', action='store_true',
                    help='let the global search send another mesh axis to world up (flagged in pose_v4 orientation)')
    ap.add_argument('--no_bbox_prior', action='store_true', help='fit without the amodal CA-1M box (v1 behaviour)')
    ap.add_argument('--world_boxes', help="CA-1M world.gt instances.json, '{scene}' filled in "
                                          '(e.g. LASA1M/{scene}/instances.json.bak); default: per-frame union')
    ap.add_argument('--min_mean_iou', type=float, default=0.5, help='quality label only (.low_quality)')
    ap.add_argument('--max_cd90_m', type=float, default=0.03, help='quality label only (.low_quality)')
    ap.add_argument('--skip_if_done', action='store_true', help='skip verified complete results')
    ap.add_argument('--force_recompute', action='store_true', help='recompute objects with pose_v4.json')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.init_pose != 'model_pose' and not args.aligned_root:
        raise SystemExit('--aligned_root is required for a legacy Init')
    return process(args)


if __name__ == '__main__':
    sys.exit(main())
