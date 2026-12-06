"""Face-center translation hypotheses from two independently oriented boxes.

This is a point-anchor heuristic, not plane registration: choose an observed
box face using a training camera, match its signed outward normal to a face of
the generated mesh's own canonical OBB, and use the full 3D center difference.
No rotation, scale, vertices, physical-plane test, or normal-only projection is
changed/applied here. All coordinates below are column-vector world metres.
"""
from itertools import product

import numpy as np
import trimesh


AXIS_NAMES = ('x', 'y', 'z')


def _json(value):
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _initial_transform(transform):
    T = np.asarray(transform, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('Initial transform must be a finite 4x4 matrix')
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-10, rtol=0):
        raise ValueError('Initial transform must be affine')
    determinant = float(np.linalg.det(T[:3, :3]))
    if determinant <= 0:
        raise ValueError('Initial transform must have positive uniform scale')
    scale = float(np.cbrt(determinant))
    rotation = T[:3, :3] / scale
    if np.max(np.abs(rotation.T @ rotation - np.eye(3))) > 2e-5:
        raise ValueError('Initial transform contains anisotropic scale or shear')
    return T.copy(), scale


def _faces(center, basis, extents, prefix, linear=None, translation=None):
    """Build six signed local faces; optionally transform them to world."""
    result = []
    if linear is None:
        linear, translation = np.eye(3), np.zeros(3)
    normal_transform = np.linalg.inv(linear).T
    for axis in range(3):
        for sign in (-1, 1):
            local_center = center + sign * extents[axis] * .5 * basis[:, axis]
            local_normal = sign * basis[:, axis]
            normal = normal_transform @ local_normal
            normal /= np.linalg.norm(normal)
            result.append(dict(face_id=f'{prefix}_{AXIS_NAMES[axis]}{"+" if sign > 0 else "-"}',
                               axis=axis, sign=sign,
                               center_world=linear @ local_center + translation,
                               outward_normal_world=normal))
    return result


def _observed_box(bbox, room_from_world_rotation, bbox_corners_world):
    lower, upper = np.asarray(bbox['min'], dtype=np.float64), np.asarray(bbox['max'], dtype=np.float64)
    R = np.asarray(room_from_world_rotation, dtype=np.float64)
    if lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all() or np.any(upper <= lower):
        raise ValueError('Observed bbox needs three finite positive room-space extents')
    if R.shape != (3, 3) or not np.isfinite(R).all() or not np.allclose(R @ R.T, np.eye(3), atol=1e-8, rtol=0) or np.linalg.det(R) <= 0:
        raise ValueError('Room-from-world rotation must be a proper orthogonal 3x3 matrix')
    # Existing Step3 writes row-vector world corners = room corners @ R.
    # Equivalently, a column-vector world point is R.T @ room point.
    room_corners = np.asarray([[upper[j] if i & (1 << j) else lower[j] for j in range(3)] for i in range(8)])
    world_corners = room_corners @ R
    corner_error = None
    if bbox_corners_world is not None:
        supplied = np.asarray(bbox_corners_world, dtype=np.float64)
        if supplied.shape != (8, 3) or not np.isfinite(supplied).all():
            raise ValueError('Expected eight finite world bbox corners')
        distances = np.linalg.norm(world_corners[:, None] - supplied[None, :], axis=2)
        nearest = distances.argmin(axis=1)
        corner_error = float(distances[np.arange(8), nearest].max())
        if len(set(nearest.tolist())) != 8 or corner_error > 1e-8:
            raise ValueError('Observed bbox world corners disagree with room min/max and frame rotation')
    faces = _faces((lower + upper) * .5, np.eye(3), upper - lower, 'capture', R.T, np.zeros(3))
    return faces, dict(min_room=lower, max_room=upper, room_from_world_rotation=R,
                       world_from_room_rotation=R.T, corners_world=world_corners,
                       corner_audit_performed=bbox_corners_world is not None,
                       corner_reconstruction_max_error_m=corner_error,
                       center_world=R.T @ ((lower + upper) * .5),
                       basis_world_columns=R.T, extents_m=upper-lower)


def _generated_box(vertices, T):
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError('Expected at least four finite mesh vertices')
    singular = np.linalg.svd(vertices - vertices.mean(axis=0), compute_uv=False)
    if singular[0] <= 0 or singular[-1] / singular[0] <= 1e-7:
        raise ValueError('Generated shape is rank deficient; no arbitrary OBB-axis fallback')
    to_origin, reported_extents = trimesh.bounds.oriented_bounds(vertices, angle_digits=1, ordered=True)
    to_origin = np.asarray(to_origin, dtype=np.float64)
    if to_origin.shape != (4, 4) or not np.isfinite(to_origin).all():
        raise ValueError('Canonical OBB transform is invalid')
    basis = to_origin[:3, :3].T.copy()
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-8, rtol=0) or np.linalg.det(basis) <= 0:
        raise ValueError('Canonical OBB basis is not a proper rotation')
    local = vertices @ basis
    lower, upper = local.min(axis=0), local.max(axis=0)
    extents = upper - lower
    center = basis @ ((lower + upper) * .5)
    if extents.min() / extents.max() <= 1e-7:
        raise ValueError('Generated canonical OBB has a degenerate extent')
    containment = float(np.maximum(np.abs((vertices - center) @ basis) - extents * .5, 0).max())
    faces = _faces(center, basis, extents, 'generation', T[:3, :3], T[:3, 3])
    return faces, dict(method='trimesh.bounds.oriented_bounds', trimesh_version=trimesh.__version__,
                       angle_digits=1, ordered=True, basis_canonical_columns=basis,
                       center_canonical=center, extents_canonical=extents,
                       reported_extents_canonical=reported_extents,
                       center_world=T[:3, :3] @ center + T[:3, 3],
                       containment_error_canonical=containment, vertex_count=len(vertices),
                       world_or_room_aabb_used=False)


def build_face_center_inits(vertices, initial_transform, bbox, room_from_world_rotation,
                            frames, train_frame_ids, *, bbox_corners_world=None):
    """Return ``({'single': T, 'fusion': T}, JSON-serializable diagnostics)``.

    ``frames`` uses existing ObjectData entries (frame_id, camera.camera_to_world).
    Only explicit ``train_frame_ids`` are read for camera selection. Duplicate
    face pairs use their maximum facing score once; fusion is the weighted mean
    of full center-difference vectors. Failure raises, never invents a fallback.
    """
    T0, scale = _initial_transform(initial_transform)
    capture_faces, observed = _observed_box(bbox, room_from_world_rotation, bbox_corners_world)
    generation_faces, generated = _generated_box(vertices, T0)
    train_ids = [int(fid) for fid in train_frame_ids]
    if not train_ids or len(train_ids) != len(set(train_ids)):
        raise ValueError('Training frame IDs must be nonempty and unique')
    frame_lookup = {}
    all_ids = []
    for frame in frames:
        fid = int(frame['frame_id'])
        if fid in all_ids:
            raise ValueError('Duplicate input frame ID')
        all_ids.append(fid)
        if fid in train_ids:
            frame_lookup[fid] = frame
    if set(train_ids) != set(frame_lookup):
        raise ValueError('Some explicit training frames are absent')
    capture_centers = np.asarray([f['center_world'] for f in capture_faces])
    capture_normals = np.asarray([f['outward_normal_world'] for f in capture_faces])
    generation_normals = np.asarray([f['outward_normal_world'] for f in generation_faces])
    candidates = []
    unique = {}
    for fid in train_ids:
        c2w = np.asarray(frame_lookup[fid]['camera']['camera_to_world'], dtype=np.float64)
        if c2w.shape != (4, 4) or not np.isfinite(c2w).all() or not np.allclose(c2w[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
            raise ValueError(f'Invalid training camera-to-world matrix for frame {fid}')
        camera_center = c2w[:3, 3]
        towards_camera = camera_center - capture_centers
        lengths = np.linalg.norm(towards_camera, axis=1)
        if np.any(lengths <= 1e-12):
            raise ValueError(f'Training camera {fid} coincides with an observed face center')
        scores = np.sum(capture_normals * (towards_camera / lengths[:, None]), axis=1)
        ci = int(np.argmax(scores))
        score = float(scores[ci])
        if score <= 0:
            raise ValueError(f'Training camera {fid} sees no front-facing observed box face')
        normal_scores = generation_normals @ capture_normals[ci]
        gi = int(np.argmax(normal_scores))
        cf, gf = capture_faces[ci], generation_faces[gi]
        pair_id = cf['face_id'] + '__' + gf['face_id']
        delta = cf['center_world'] - gf['center_world']
        candidate = dict(frame_id=fid, camera_center_world=camera_center,
                         all_capture_facing_scores=scores,
                         capture_face_id=cf['face_id'], generation_face_id=gf['face_id'],
                         pair_id=pair_id, facing_score=score,
                         all_generation_normal_scores=normal_scores,
                         normal_similarity=float(normal_scores[gi]),
                         normal_angle_deg=float(np.degrees(np.arccos(np.clip(normal_scores[gi], -1, 1)))),
                         capture_face_center_world=cf['center_world'], generation_face_center_world=gf['center_world'],
                         translation_delta_world_m=delta)
        candidates.append(candidate)
        if pair_id not in unique:
            unique[pair_id] = dict(pair_id=pair_id, capture_face_id=cf['face_id'],
                                  generation_face_id=gf['face_id'], translation_delta_world_m=delta,
                                  contributing_frame_ids=[], representative_frame_id=fid,
                                  weight_max_facing_score=score)
        entry = unique[pair_id]
        entry['contributing_frame_ids'].append(fid)
        if score > entry['weight_max_facing_score']:
            entry['weight_max_facing_score'] = score
            entry['representative_frame_id'] = fid
    best_index = max(range(len(candidates)), key=lambda i: candidates[i]['facing_score'])
    selected = candidates[best_index]
    pairs = list(unique.values())
    weights = np.asarray([p['weight_max_facing_score'] for p in pairs])
    pair_deltas = np.asarray([p['translation_delta_world_m'] for p in pairs])
    normalized = weights / weights.sum()
    for pair, weight in zip(pairs, normalized):
        pair['normalized_weight'] = float(weight)
    deltas = dict(single=selected['translation_delta_world_m'], fusion=np.sum(pair_deltas * normalized[:, None], axis=0))
    transforms, branches = {}, {}
    for name, delta in deltas.items():
        T = T0.copy()
        T[:3, 3] += delta
        assert np.array_equal(T[:3, :3], T0[:3, :3])
        residuals = np.linalg.norm(pair_deltas - delta, axis=1)
        transforms[name] = T
        branches[name] = dict(transform=T, translation_delta_world_m=delta,
                              translation_distance_m=float(np.linalg.norm(delta)),
                              linear_block_exactly_unchanged=True, uniform_scale=scale,
                              face_pair_center_residuals_m=residuals,
                              weighted_squared_center_residual_m2=float(np.sum(normalized * residuals ** 2)))
    branches['single'].update(selected_candidate_index=best_index, selected_frame_id=selected['frame_id'], selected_pair_id=selected['pair_id'])
    branches['fusion'].update(unique_pair_count=len(pairs), weight_sum=float(weights.sum()))
    metadata = dict(schema='face_center_translation_init_v1', status='complete',
                    original_transform=T0, original_uniform_scale=scale,
                    train_frame_ids=train_ids, excluded_frame_ids=[fid for fid in all_ids if fid not in train_ids],
                    capture_bbox=observed, canonical_obb=generated,
                    capture_faces=capture_faces, generation_faces=generation_faces,
                    candidates=candidates, unique_face_pairs=pairs, branches=branches,
                    physical_surface_correspondence_verified=False,
                    policy='Signed normal selects face correspondence; full world-space center difference changes translation only. Boxes may differ in orientation and size.',
                    single_policy='Maximum positive face-facing score across explicit training cameras; stable first occurrence breaks exact ties.',
                    fusion_policy='Deduplicate identical capture/generation face pairs; use maximum positive facing score per pair once; weighted mean of full translation vectors.',
                    no_rotation_correction=True, no_scale_correction=True,
                    no_depth_plane_fit=True, no_matching_score_selection=True,
                    no_holdout_camera_selection=True)
    return transforms, _json(metadata)
