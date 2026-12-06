#!/usr/bin/env python3
"""LASA1M Better A pose refinement (Conghui handoff 2026-10-05), as an independent stage.

Init: a legacy pose (--init_pose, default world_pose_final.npy; it
acts on mesh.glb * 2.0) folded into an explicit mesh.glb -> world transform, then
the production default --init_branch auto evaluates face-centre fusion with the
CA-1M OBB (translation only) and uses it only when silhouette IoU improves.
--init_branch bbox_fusion reproduces unconditional fusion; t0 skips it.
Each of three rounds (updates 0/40/80) re-renders the
fixed mesh at the current pose in every capture camera, matches render <-> capture
with MARCO (dilated capture-mask clipping) and runs 40 bounded Adam updates.
Bounds stay anchored to the branch Init. --gravity_lock (not part of the Conghui
recipes) restricts rotation updates to yaw about world +Z. Auto preserves the
actual refined pose and selects the best-IoU complete candidate for assembly.

Recipes (CONGHUI_MIGRATION_README section 2; do not mix their settings):
  point3d_90   world-space 3D correspondence loss, rotation <= 90 deg, translation
               <= 0.5 D, no pose prior (recent MUKA44 combination)
  reproj2d_45  robust 2D reprojection loss, rotation <= 45 deg, translation
               <= clip(0.5 D, 2.5 cm, 30 cm), prior weight 0.02 (public default)

Reads (never modified):
  {annotate_root}/{scene}/{obj}/  mesh.glb images/ masks/ depth/ info.json
                                  frame_selection_metadata.json
  {annotate_root}/{scene}/instances.json
  {aligned_root}/{scene}/{obj}/{world_pose_final,world_pose_constrained_ransac}.npy
Writes only {output_root}/{scene}/{obj}/:
  bbox_alignment.json config.json optimization/round_{000,040,080}/ result.json
  previews/{legacy_init,fusion_init,refined,final}/ object_to_world.npy (complete only)
  refined_object_to_world.npy (auto only, actual optimization result)
  .low_iou (complete but below --min_mean_iou)  pose_v4.json (written last)

object_to_world.npy maps the ORIGINAL mesh.glb vertices to CA-1M world metres:
apply it once, with mesh_scale 1.0.

Exit codes: 0 complete, 6 partial (too few matches), 7 face-centre Init failed.
env: reconscenenet (MARCO + nvdiffrast)
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from copy import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # models/MARCO: vendored conghui
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose_contract import POSE_COORDINATE_VERSION, legacy_ransac_current, legacy_final_current

from conghui.pipeline.initialization.face_center import build_face_center_inits  # noqa: E402
from conghui.pipeline.input import lasa1m  # noqa: E402
from conghui.pipeline.input.adapters import validate_object  # noqa: E402
from conghui.pipeline.matching.marco import MatchingConfig  # noqa: E402
from conghui.pipeline.matching.mask_clip import object_correspondences  # noqa: E402
from conghui.pipeline.refinement import point3d, reprojection, schedule  # noqa: E402
from conghui.pipeline.refinement.dense import _decompose  # noqa: E402
from conghui.pipeline.rendering import previews  # noqa: E402

DATA_ROOT = Path(os.environ.get("RECONSCENENET_DATA_ROOT", Path(__file__).resolve().parents[3] / "data"))
ANNOTATE_ROOT = Path(os.environ.get("LASA1M_ANNOTATE_ROOT", DATA_ROOT / "LASA1M_ANNOTATE"))
LEGACY_INITS = ("world_pose_final.npy", "world_pose_constrained_ransac.npy")
INIT_CHOICES = (*LEGACY_INITS, "model_pose")
TOTAL_UPDATES, BLOCK_UPDATES = 120, 40
RECIPES = ("point3d_90", "reproj2d_45")

# conghui/experiments/bbox_fusion_dilated_better_a/config.json, protocol section.
REPROJ2D_PROTOCOL = dict(
    optimizer=dict(lr=.01, sigma_uv_px=8., sigma_z_m=.02, direct_depth_weight=0., prior_weight=.02,
                   max_rotation_deg=45., min_scale_ratio=.7, max_scale_ratio=1.4,
                   prior_rotation_deg=20., prior_log_scale=.2, gradient_clip=10.,
                   near_z_m=.01, cheirality_weight=10.),
    translation=dict(extent_fraction=.5, min_m=.025, max_m=.30, prior_fraction=.5),
)


def optimizer_config(data, branch_init, recipe):
    """Settings of one 40-update block. D is fixed at the branch Init."""
    if recipe == "reproj2d_45":
        return schedule.fit_config(data, branch_init, BLOCK_UPDATES, REPROJ2D_PROTOCOL)
    if recipe != "point3d_90":
        raise ValueError(f"unknown recipe {recipe!r}")
    # Same as handoff recipes/point3d_better_a.py::optimizer_config.
    _, _, _, scale = _decompose(branch_init)
    diagonal = float(np.linalg.norm(np.ptp(data.vertices, axis=0)) * scale)
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Branch Init must have a finite positive mesh diagonal")
    return dict(reprojection.CONFIG, steps=BLOCK_UPDATES, max_rotation_deg=90., prior_weight=0.,
                max_translation_m=.5 * diagonal, prior_translation_m=.25 * diagonal,
                sigma_3d_m=.02 * diagonal, reference_diagonal_m=diagonal, direct_depth_weight=0.)


def make_matcher(data, model, renderer):
    """Per-frame half-resolution render at the current pose, dilated mask clipping."""
    def matcher(transform, destination):
        points, views, configurations = [], [], []
        for frame in data.frames:
            subset = copy(data)
            subset.initial_transform = np.asarray(transform, dtype=np.float64)
            subset.frames = [frame]
            config = MatchingConfig(render_width=previews.render_width_for_frame(frame))
            matched = object_correspondences(model, renderer, subset,
                                             destination / f'{int(frame["frame_id"]):06d}', config, mode="dilated")
            points.extend(matched["points"])
            views.extend(matched["views"])
            configurations.append(dict(frame_id=int(frame["frame_id"]), matching=asdict(config)))
        return dict(points=points, views=views, configs=configurations,
                    mask_policy=dict(mode="dilated", dilation_factor=1, all_frames=True))
    return matcher


def refine(data, branch_init, model, renderer, output, recipe, gravity_lock=False):
    """Three rematched rounds into ``output``; returns (block config, schedule result)."""
    validate_object(data)
    cfg = optimizer_config(data, branch_init, recipe)
    if gravity_lock:
        # Rotation updates only about world +Z (CA-1M gravity); see dense._project_parameters.
        cfg["rotation_axis_world"] = [0., 0., 1.]
    point_loss = recipe == "point3d_90"
    frame_ids = [int(frame["frame_id"]) for frame in data.frames]
    schedule.save(Path(output) / "config.json", dict(
        recipe=recipe, optimizer=cfg, total_updates=TOTAL_UPDATES,
        rematch_steps=list(range(0, TOTAL_UPDATES, BLOCK_UPDATES)),
        reference_initial_transform=np.asarray(branch_init).tolist(), frame_ids=frame_ids,
        loss_mode="point3d" if point_loss else "uv",
        matching=dict(asdict(MatchingConfig()), render_width="aspect-preserving half resolution per frame",
                      mask_mode="dilated")))
    result = schedule.run_rematched(
        data, np.asarray(branch_init, dtype=np.float64), frame_ids, Path(output), "optimization",
        total_steps=TOTAL_UPDATES, block_steps=BLOCK_UPDATES, config=cfg,
        matcher=make_matcher(data, model, renderer),
        fit_block=point3d.fit_block if point_loss else schedule.bounded_fit,
        prepare_points=point3d.prepare if point_loss else None,
        loss_mode="point3d" if point_loss else "uv")
    schedule.save(Path(output) / "result.json", result)
    return cfg, result


def evaluate(renderer, data, transform, output):
    """Silhouette IoU per frame on each frame's half-resolution grid (view-equal mean)."""
    assets = previews.render_assets_all_sizes(renderer, data, np.asarray(transform, dtype=np.float64), output)
    per_frame = {str(a["frame_id"]): a["raw_iou"] for a in assets}
    return dict(per_frame_iou=per_frame, mean_iou=float(np.mean(list(per_frame.values()))),
                previews=str(output))


def input_fingerprint(data, init_path, instances_path, args):
    paths = {Path(data.manifest['mesh_path']), Path(init_path), Path(__file__),
             Path(args.annotate_root) / args.scene_id / args.object_id / 'info.json',
             Path(args.annotate_root) / args.scene_id / args.object_id / 'frame_selection_metadata.json'}
    paths.update(Path(frame[k]) for frame in data.frames for k in ['rgb_path', 'mask_path', 'depth_path'])
    paths.update(Path(lasa1m.__file__).parents[1].rglob('*.py'))
    paths.add(Path(lasa1m.__file__).parents[2] / 'configs/resources.json')
    if args.init_branch != 't0':
        paths.add(instances_path)
    files = {str(p.resolve()): lasa1m.sha256(p) for p in sorted(paths)}
    payload = dict(files=files, min_mean_iou=args.min_mean_iou, pose_coordinate_version=POSE_COORDINATE_VERSION)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), files


def saved_transform_matches(path, transform):
    try:
        return np.array_equal(np.load(path, allow_pickle=False), transform)
    except (OSError, ValueError, EOFError, TypeError):
        return False


def process(args, model=None, provenance=None):
    scene, obj = str(args.scene_id), str(args.object_id)
    annotate_dir = Path(args.annotate_root) / scene / obj
    legacy_path = Path(args.aligned_root) / scene / obj / args.init_pose
    out = Path(args.output_root) / scene / obj
    pose_path = out / "pose_v4.json"
    variant = dict(recipe=args.recipe, init_pose=args.init_pose, init_branch=args.init_branch,
                   gravity_lock=args.gravity_lock)
    done = None
    if pose_path.is_file():
        done = json.loads(pose_path.read_text())
        if done.get("variant") != variant:
            raise ValueError(f"{out} holds variant {done.get('variant')}; use a separate --output_root per variant")
        if not args.force_recompute and not args.skip_if_done:
            raise FileExistsError(f"{pose_path} exists; pass --skip_if_done or --force_recompute")
    if args.init_pose == 'model_pose':
        data = lasa1m.load_native_object(annotate_dir, scene_id=scene, object_id=obj)
        legacy_init, legacy_deviation = data.initial_transform, 0.
        legacy_path = annotate_dir / 'model_pose.json'
    else:
        current = legacy_final_current if args.init_pose == 'world_pose_final.npy' else legacy_ransac_current
        if not current(legacy_path.parent):
            raise ValueError('Legacy Init is stale/unversioned; rerun the corrected MARCO chain first')
        legacy = np.load(legacy_path, allow_pickle=False)
        legacy_init, legacy_deviation = lasa1m.legacy_to_object_to_world(legacy)
        data = lasa1m.load_object(annotate_dir, legacy_init, scene_id=scene, object_id=obj)
    instances_path = Path(args.annotate_root) / scene / "instances.json"
    fingerprint, sources = input_fingerprint(data, legacy_path, instances_path, args)
    if done is not None and args.skip_if_done and not args.force_recompute:
        if done.get('input_fingerprint') not in (None, fingerprint):
            raise ValueError('Inputs/configuration changed; use a new output root or --force_recompute')
        matrix_path = out / 'object_to_world.npy'
        if (done.get('status') == 'complete' and done.get('input_fingerprint') == fingerprint
                and done.get('pose_coordinate_version') == POSE_COORDINATE_VERSION and matrix_path.is_file()
                and saved_transform_matches(matrix_path, done.get('object_to_world'))):
            print(f'SKIP {scene}/{obj} (verified complete pose_v4)')
            return 0
        print(f'RECOMPUTE {scene}/{obj} (incomplete, stale or corrupt pose_v4)')
    if out.exists():
        if out.resolve() == annotate_dir.resolve() or out.resolve() in annotate_dir.resolve().parents:
            raise ValueError('Better A output must be separate from its input data')
        if any(out.iterdir()) and (done is None or done.get('schema') != 'reconscenenet_pose_v4'):
            raise FileExistsError(f'Refusing to replace unowned output: {out}')
        shutil.rmtree(out)
    out.mkdir(parents=True)
    frame_ids = [int(f["frame_id"]) for f in data.frames]
    pose = dict(schema="reconscenenet_pose_v4", recipe=args.recipe, variant=variant, scene_id=scene, object_id=obj,
                matrix="column vectors: p_world = T @ [p_mesh, 1]; proper rotation, uniform positive scale",
                canonical=data.manifest["shape"], world="CA-1M world of info.json gt_RT, metres",
                assembly="apply once to mesh.glb with mesh_scale 1.0 (not the legacy 2.0)",
                source_mesh=dict(path=data.manifest["mesh_path"], sha256=data.manifest["mesh_sha256"],
                                 vertices=data.manifest["mesh_vertices"], faces=data.manifest["mesh_faces"]),
                pose_coordinate_version=POSE_COORDINATE_VERSION, input_fingerprint=fingerprint, source_files=sources,
                init=dict(source=args.init_pose, legacy_pose=str(legacy_path), legacy_pose_sha256=lasa1m.sha256(legacy_path),
                          legacy_mesh_scale=1. if args.init_pose == 'model_pose' else lasa1m.LEGACY_MESH_SCALE,
                          legacy_transform=legacy_init.tolist(),
                          legacy_rotation_projection_max_abs=legacy_deviation, branch=args.init_branch),
                frames=frame_ids, skipped_frames=data.manifest["skipped_frames"],
                camera=data.manifest["camera"], depth=data.manifest["depth"])
    pose['status'] = 'running'
    schedule.save(pose_path, pose)
    try:
        from conghui.pipeline.rendering.mesh import MeshRenderer
        renderer = MeshRenderer(data.vertices, data.faces, data.colors, device="cuda:0")
        evaluation = dict(legacy_init=evaluate(renderer, data, legacy_init, out / 'previews' / 'legacy_init'))
        branch_init = legacy_init
        if args.init_branch in ("bbox_fusion", "auto"):
            entries = [e for e in json.loads(instances_path.read_text()) if e.get("id") == obj]
            if len(entries) != 1:
                raise ValueError(f"expected one instances.json entry for {obj}, found {len(entries)}")
            try:
                bbox, room_from_world, box_diagnostics = lasa1m.instance_box(entries[0])
                transforms, diagnostics = build_face_center_inits(
                    data.vertices, legacy_init, bbox, room_from_world, data.frames, frame_ids)
            except ValueError as exc:
                if args.init_branch == 'bbox_fusion':
                    pose.update(status="failed", failed_stage="face_center_init", error=str(exc))
                    schedule.save(pose_path, pose)
                    print(f"BETTER_A_FAIL {scene}/{obj} face_center_init: {exc}")
                    return 7
                pose['init'].update(selected_branch='t0', fusion_rejected_reason=str(exc))
            else:
                diagnostics["lasa1m_box"] = box_diagnostics
                schedule.save(out / "bbox_alignment.json", diagnostics)
                fusion = np.asarray(transforms["fusion"], dtype=np.float64)
                evaluation['fusion_init'] = evaluate(renderer, data, fusion, out / 'previews' / 'fusion_init')
                use_fusion = (args.init_branch == 'bbox_fusion' or
                              evaluation['fusion_init']['mean_iou'] > evaluation['legacy_init']['mean_iou'])
                branch_init = fusion if use_fusion else legacy_init
                pose["init"].update(instances=str(instances_path), bbox_alignment="bbox_alignment.json",
                    fusion_transform=fusion.tolist(), selected_branch='bbox_fusion' if use_fusion else 't0',
                    selection_metric='full-mesh silhouette IoU on the same original training observations')

        if model is None:
            from conghui.pipeline.matching.marco import load_marco
            model, provenance = load_marco("cuda:0")
        try:
            cfg, result = refine(data, branch_init, model, renderer, out, args.recipe, args.gravity_lock)
        except Exception as exc:
            pose.update(status='failed', failed_stage='refinement', error=str(exc))
            schedule.save(pose_path, pose)
            raise
        complete = result["status"] == "complete"
        evaluation["final"] = evaluate(renderer, data, result["T"], out / "previews" / "final")
        selected_transform = np.asarray(result['T'], dtype=np.float64)
        if args.init_branch == 'auto':
            # The point3d objective does not guarantee silhouette improvement.
            # Keep the original valid pose when the new candidate regresses;
            # retain the actual optimizer output and every measured score for audit.
            evaluation['refined'] = dict(evaluation['final'])
            candidates = dict(legacy_init=legacy_init, refined=selected_transform)
            if 'fusion_init' in evaluation:
                candidates['fusion_init'] = fusion
            selected = max(candidates, key=lambda name: evaluation[name]['mean_iou'])
            selected_transform = candidates[selected]
            raw_preview = out / 'previews' / 'final'
            refined_preview = out / 'previews' / 'refined'
            if raw_preview.exists():
                raw_preview.rename(refined_preview)
            evaluation['refined']['previews'] = str(refined_preview)
            evaluation['final'] = dict(evaluation[selected])
            chosen_preview = Path(evaluation[selected]['previews'])
            if chosen_preview.exists():
                shutil.copytree(chosen_preview, raw_preview)
            evaluation['final']['previews'] = str(raw_preview)
            pose['selection'] = dict(policy='best_iou', selected_source=selected,
                candidate_mean_ious={name:evaluation[name]['mean_iou'] for name in candidates},
                observations='original training frames; no held-out evaluation',
                reason='Prevent unconditional bbox translation and sparse point3d refinement from replacing a better silhouette pose')
            pose['refinement_object_to_world'] = result['T']
            np.save(out/'refined_object_to_world.npy', np.asarray(result['T'], dtype=np.float64))
        accepted = complete and evaluation["final"]["mean_iou"] >= args.min_mean_iou
        if complete:
            np.save(out / "object_to_world.npy", selected_transform)
            if not accepted:
                (out / ".low_iou").write_text(
                    f"final_mean_iou={evaluation['final']['mean_iou']:.6f} threshold={args.min_mean_iou:.6f}\n")
        pose.update(status=result["status"], object_to_world=selected_transform.tolist() if complete else None,
                    optimizer=cfg, total_updates=TOTAL_UPDATES, optimizer_updates=result["optimizer_updates"],
                    rematch_steps=result["rematch_steps"], result="result.json",
                    evaluation=dict(render_grid="aspect-preserving half resolution per frame; IoU of alpha>0.5 "
                                                "vs nearest-resized capture mask; frames weighted equally",
                                    min_mean_iou=args.min_mean_iou, accepted=accepted, **evaluation),
                    marco=provenance)
        schedule.save(pose_path, pose)
        print(f"BETTER_A_{'OK' if complete else 'PARTIAL'} {scene}/{obj} recipe={args.recipe} "
              + " ".join(f"{k}={v['mean_iou']:.4f}" for k, v in evaluation.items()))
        return 0 if complete else 6
    except Exception as exc:
        pose.update(status='failed', failed_stage=pose.get('failed_stage', 'execution'), error=str(exc))
        (out / 'object_to_world.npy').unlink(missing_ok=True)
        schedule.save(pose_path, pose)
        raise


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene_id", required=True)
    ap.add_argument("--object_id", required=True)
    ap.add_argument("--recipe", required=True, choices=RECIPES)
    ap.add_argument("--aligned_root", required=True, help="legacy MARCO_ALIGNED root holding the RANSAC Init")
    ap.add_argument("--output_root", required=True, help="new root; one variant (recipe/Init/branch/gravity) per root")
    ap.add_argument("--annotate_root", default=str(ANNOTATE_ROOT))
    ap.add_argument("--init_pose", choices=INIT_CHOICES, default=LEGACY_INITS[0],
                    help="versioned legacy pose, or model_pose from a completed Conghui generation")
    ap.add_argument("--init_branch", choices=("bbox_fusion", "t0", "auto"), default="auto",
                    help="auto: compare original/fusion Init and guard final IoU; bbox_fusion and t0 preserve unguarded research branches")
    ap.add_argument("--gravity_lock", action="store_true",
                    help="rotate only about world +Z (yaw); translation and scale stay free within bounds")
    ap.add_argument("--min_mean_iou", type=float, default=0.7,
                    help="quality label only: below it a complete pose is still saved and tagged .low_iou")
    ap.add_argument("--skip_if_done", action="store_true", help="skip verified complete results; retry incomplete results")
    ap.add_argument("--force_recompute", action="store_true", help="recompute objects with pose_v4.json")
    return ap


def main(argv=None):
    return process(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
