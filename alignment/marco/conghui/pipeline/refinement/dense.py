"""Fixed-mesh, camera-calibrated pose refinement with conservative visibility.

Transforms map original GLB vertices to capture world coordinates.  Optimization
changes a rotation, a translation and one positive uniform scale only.  Depth is
camera Z in metres; missing depth is never treated as observed free space.
"""
from copy import deepcopy
import math

import numpy as np
from scipy.spatial.transform import Rotation
import torch


DEFAULT_CONFIG = {
    "render_width": 384,
    "steps": 120,
    "lr": 0.01,
    "max_rotation_deg": 45.0,
    "max_translation_m": 0.30,
    "min_scale_ratio": 0.70,
    "max_scale_ratio": 1.40,
    "occlusion_margin_m": 0.02,
    "depth_delta_m": 0.02,
    "depth_missing_cost": 1.05,
    "silhouette_weight": 1.0,
    "depth_weight": 1.0,
    "coverage_weight": 0.5,
    "free_space_weight": 1.0,
    "prior_weight": 0.02,
    "prior_translation_m": 0.15,
    "prior_rotation_deg": 20.0,
    "prior_log_scale": 0.20,
    "gradient_clip": 10.0,
    "improvement_epsilon": 1e-7,
}
MODES = ("silhouette", "depth", "combined")


def _config(config):
    result = dict(DEFAULT_CONFIG)
    if config is not None:
        result.update(dict(config))
    if int(result["render_width"]) < 1 or int(result["steps"]) < 0:
        raise ValueError("render_width must be positive and steps nonnegative")
    for key in ("lr", "depth_delta_m", "prior_translation_m",
                "prior_rotation_deg", "prior_log_scale", "gradient_clip"):
        if not math.isfinite(float(result[key])) or result[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("max_rotation_deg", "max_translation_m", "occlusion_margin_m",
                "silhouette_weight", "depth_weight", "coverage_weight",
                "free_space_weight", "prior_weight", "improvement_epsilon"):
        if not math.isfinite(float(result[key])) or result[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if (not math.isfinite(float(result["min_scale_ratio"]))
            or not math.isfinite(float(result["max_scale_ratio"]))
            or not 0 < result["min_scale_ratio"] <= 1 <= result["max_scale_ratio"]):
        raise ValueError("scale bounds must be positive and contain reference scale")
    if result["depth_missing_cost"] < 1 or not math.isfinite(result["depth_missing_cost"]):
        raise ValueError("depth_missing_cost must be >= the robust Z loss upper bound, 1")
    return result


def _decompose(transform):
    if torch.is_tensor(transform):
        transform = transform.detach().cpu().numpy()
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("pose must be a finite 4x4 transform")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7, rtol=0):
        raise ValueError("pose must be an affine transform")
    linear = transform[:3, :3]
    determinant = np.linalg.det(linear)
    if determinant <= 0:
        raise ValueError("pose must have positive uniform scale and proper rotation")
    scale = float(np.cbrt(determinant))
    rotation = linear / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-5, rtol=2e-5):
        raise ValueError("pose must have uniform scale; shear/anisotropic scale unsupported")
    return transform.copy(), rotation, transform[:3, 3].copy(), scale


def _device_dtype(renderer):
    device = torch.device(renderer.device)
    vertices = getattr(renderer, "vertices", None)
    dtype = vertices.dtype if torch.is_tensor(vertices) and vertices.is_floating_point() else torch.float32
    if dtype not in (torch.float32, torch.float64):
        dtype = torch.float32
    return device, dtype


def _prepare_frames(frames, device, dtype, cfg):
    if not frames:
        raise ValueError("at least one capture view is required")
    prepared = []
    for frame in frames:
        camera = frame["camera"]
        width = int(cfg["render_width"])
        height = round(camera["height"] * width / camera["width"])
        mask = torch.as_tensor(frame["mask"], dtype=torch.bool, device=device)
        depth = torch.as_tensor(frame["depth"], dtype=dtype, device=device)
        valid = torch.as_tensor(frame["valid_depth"], dtype=torch.bool, device=device)
        if mask.shape != (height, width) or depth.shape != mask.shape or valid.shape != mask.shape:
            raise ValueError(f"frame {frame['frame_id']}: targets must match render size {(height, width)}")
        if not bool(mask.any()):
            raise ValueError(f"frame {frame['frame_id']}: empty target mask")
        valid = valid & torch.isfinite(depth) & (depth > 0)
        prepared.append(dict(camera=camera, frame_id=int(frame["frame_id"]), mask=mask,
                             depth=torch.nan_to_num(depth, nan=0., posinf=0., neginf=0.),
                             valid_depth=valid))
    return prepared


def _so3_exp(vector):
    zero = vector[0] * 0
    x, y, z = vector.unbind()
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    return torch.matrix_exp(skew)


def _compose(rotation_delta, translation_delta, log_scale, initial_rotation,
             initial_translation, initial_scale):
    # Scale local vertices; do not scale the object's world-space translation.
    linear = (_so3_exp(rotation_delta) @ initial_rotation) * (initial_scale * log_scale.exp())
    top = torch.cat((linear, (initial_translation + translation_delta)[:, None]), dim=1)
    return torch.cat((top, top.new_tensor([[0., 0., 0., 1.]])), dim=0)


def _bounds(transform, reference, cfg):
    _, rotation, translation, scale = _decompose(transform)
    _, ref_rotation, ref_translation, ref_scale = _decompose(reference)
    angle = float(np.degrees(Rotation.from_matrix(rotation @ ref_rotation.T).magnitude()))
    distance = float(np.linalg.norm(translation - ref_translation))
    ratio = scale / ref_scale
    inside = (angle <= cfg["max_rotation_deg"] + 2e-4
              and distance <= cfg["max_translation_m"] + 2e-6
              and cfg["min_scale_ratio"] - 2e-6 <= ratio <= cfg["max_scale_ratio"] + 2e-6)
    return dict(within_bounds=bool(inside), rotation_from_reference_deg=angle,
                translation_from_reference_m=distance, scale_ratio_to_reference=ratio)


def _project_parameters(parameters, initial, reference, cfg):
    rotation_delta, translation_delta, log_scale = parameters
    _, initial_r, initial_t, initial_s = initial
    _, ref_r, ref_t, ref_s = reference
    with torch.no_grad():
        axis = cfg.get("rotation_axis_world")
        if axis is not None:
            # ReconSceneNet addition: the update is left-multiplied in world
            # coordinates, so keeping only its component along one world axis
            # (gravity) leaves the object's tilt equal to the block start.
            axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
            along = float(rotation_delta.detach().cpu().numpy() @ axis)
            rotation_delta.copy_(rotation_delta.new_tensor(axis * along))
        current_r = Rotation.from_rotvec(rotation_delta.detach().cpu().numpy()).as_matrix() @ initial_r
        absolute_vector = Rotation.from_matrix(current_r @ ref_r.T).as_rotvec()
        angle = np.linalg.norm(absolute_vector)
        limit = math.radians(cfg["max_rotation_deg"])
        if angle > limit:
            absolute_vector *= limit / angle
            desired_r = Rotation.from_rotvec(absolute_vector).as_matrix() @ ref_r
            rotation_delta.copy_(rotation_delta.new_tensor(Rotation.from_matrix(desired_r @ initial_r.T).as_rotvec()))
        displacement = initial_t + translation_delta.detach().cpu().numpy() - ref_t
        distance = np.linalg.norm(displacement)
        if distance > cfg["max_translation_m"]:
            displacement *= cfg["max_translation_m"] / distance
            translation_delta.copy_(translation_delta.new_tensor(ref_t + displacement - initial_t))
        lower = math.log(cfg["min_scale_ratio"] * ref_s / initial_s)
        upper = math.log(cfg["max_scale_ratio"] * ref_s / initial_s)
        log_scale.clamp_(lower, upper)


def _mean_on(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1.)


def _bounded_robust(residual, delta):
    # Geman-McClure is in [0,1); missing prediction costs >=1, so hiding a
    # difficult target pixel cannot improve the target-depth term.
    ratio = residual / delta
    return ratio.square() / (1. + ratio.square())


def _view_loss(rendered, frame, cfg, mode):
    alpha = rendered["alpha"]
    depth_raw = rendered["depth"]
    valid = rendered["valid"].bool()
    mask, target_depth, target_valid = frame["mask"], frame["depth"], frame["valid_depth"]
    if alpha.shape != mask.shape or depth_raw.shape != mask.shape or valid.shape != mask.shape:
        raise ValueError("renderer output and target dimensions differ")
    if not bool(torch.isfinite(alpha).all()) or not bool(torch.isfinite(depth_raw[valid]).all()):
        raise ValueError("renderer returned non-finite foreground values")
    alpha = alpha.clamp(0, 1)
    depth = torch.nan_to_num(depth_raw, nan=0., posinf=0., neginf=0.)
    valid = valid & (depth > 0)
    m = mask.to(alpha.dtype)
    measured_target = mask & target_valid
    measured_float = measured_target.to(alpha.dtype)
    predicted_depth_weight = alpha * valid.to(alpha.dtype)
    # Only measured nearer surfaces outside the visible instance can explain
    # occlusion. Unknown outside-mask depth is excluded, never called free space.
    occluded = (~mask) & target_valid & valid & (depth > target_depth + cfg["occlusion_margin_m"])
    evaluated = mask | (target_valid & ~occluded)
    visible_alpha = alpha * evaluated.to(alpha.dtype)
    silhouette = 1 - (2 * (alpha * m).sum() + 1e-6) / (visible_alpha.sum() + m.sum() + 1e-6)
    robust = _bounded_robust(depth - target_depth, cfg["depth_delta_m"])
    depth_residual = _mean_on(predicted_depth_weight * robust, measured_float)
    depth_missing = _mean_on(1 - predicted_depth_weight, measured_float) * cfg["depth_missing_cost"]
    coverage_missing = _mean_on(1 - alpha, m)
    free_distance = (target_depth - depth - cfg["occlusion_margin_m"]).clamp_min(0)
    free_weight = ((~mask) & target_valid & valid).to(alpha.dtype) * alpha
    free_space = (free_weight * _bounded_robust(free_distance, cfg["depth_delta_m"])).sum() / m.sum()
    zero = alpha.sum() * 0
    data_loss = zero
    if mode in ("silhouette", "combined"):
        data_loss = data_loss + cfg["silhouette_weight"] * silhouette
    if mode in ("depth", "combined"):
        data_loss = data_loss + cfg["depth_weight"] * (depth_residual + depth_missing)
        data_loss = data_loss + cfg["coverage_weight"] * coverage_missing + cfg["free_space_weight"] * free_space
    values = dict(data_loss=data_loss, silhouette_loss=silhouette, depth_residual_loss=depth_residual,
                  depth_missing_loss=depth_missing, missing_coverage_loss=coverage_missing,
                  free_space_loss=free_space, mask_coverage=1 - coverage_missing,
                  depth_coverage=_mean_on(predicted_depth_weight, measured_float),
                  valid_depth_mask_pixels=measured_target.sum(), mask_pixels=mask.sum())
    with torch.no_grad():
        binary = alpha > .5
        visible_binary = binary & evaluated
        overlap = binary & valid & measured_target
        errors = (depth - target_depth)[overlap].abs()
        values.update(raw_iou=(binary & mask).sum() / (binary | mask).sum().clamp_min(1),
                      visible_iou=(visible_binary & mask).sum() / (visible_binary | mask).sum().clamp_min(1),
                      depth_overlap_pixels=overlap.sum(),
                      mean_absolute_depth_error_m=errors.mean() if errors.numel() else None,
                      median_absolute_depth_error_m=errors.median() if errors.numel() else None,
                      occluded_prediction_pixels=(binary & occluded).sum(),
                      unknown_depth_outside_prediction_pixels=(binary & ~mask & ~target_valid).sum())
    return data_loss, values


def _objective(renderer, frames, transform, reference, cfg, mode):
    view_values, losses = [], []
    for frame in frames:
        rendered = renderer.render(transform, frame["camera"], width=int(cfg["render_width"]))
        loss, values = _view_loss(rendered, frame, cfg, mode)
        losses.append(loss)
        view_values.append((frame["frame_id"], values))
    data_loss = torch.stack(losses).mean()  # Each view, not each pixel, has equal weight.
    scale = torch.linalg.vector_norm(transform[:3, 0])
    rotation = transform[:3, :3] / scale
    ref_scale = torch.linalg.vector_norm(reference[:3, 0])
    ref_rotation = reference[:3, :3] / ref_scale
    translation_prior = ((transform[:3, 3] - reference[:3, 3]) / cfg["prior_translation_m"]).square().sum()
    rotation_prior = (rotation - ref_rotation).square().sum() / (2 * math.radians(cfg["prior_rotation_deg"]) ** 2)
    scale_prior = (torch.log(scale / ref_scale) / cfg["prior_log_scale"]).square()
    prior = translation_prior + rotation_prior + scale_prior
    objective = data_loss + cfg["prior_weight"] * prior
    return objective, data_loss, prior, view_values


def _metrics(view_values):
    rows = []
    counts = {"valid_depth_mask_pixels", "mask_pixels", "depth_overlap_pixels",
              "occluded_prediction_pixels", "unknown_depth_outside_prediction_pixels"}
    for frame_id, values in view_values:
        row = {"frame_id": frame_id}
        for key, value in values.items():
            row[key] = None if value is None else int(value.detach().item()) if key in counts else float(value.detach().item())
        rows.append(row)
    return rows


def evaluate_pose(renderer, frames, transform, reference_transform=None, mode="combined", config=None):
    """Evaluate the same objective used by refinement, without changing any pose.

    Supply the same original ``reference_transform`` for all competing candidates
    so both the prior and the absolute bounds have the same meaning.
    """
    if mode not in MODES:
        raise ValueError(f"unknown refinement mode: {mode}")
    cfg = _config(config)
    matrix = _decompose(transform)[0]
    reference = _decompose(matrix if reference_transform is None else reference_transform)[0]
    device, dtype = _device_dtype(renderer)
    prepared = _prepare_frames(frames, device, dtype, cfg)
    with torch.no_grad():
        objective, data_loss, prior, values = _objective(renderer, prepared,
            torch.as_tensor(matrix, dtype=dtype, device=device),
            torch.as_tensor(reference, dtype=dtype, device=device), cfg, mode)
    if not bool(torch.isfinite(objective)):
        raise ValueError("pose objective is non-finite")
    return dict(objective=float(objective), data_loss=float(data_loss), prior_loss=float(prior),
                mode=mode, metrics=_metrics(values), **_bounds(matrix, reference, cfg))


def refine_pose(renderer, frames, initial_transform, reference_transform=None, mode="combined", config=None):
    """Optimize a fixed mesh; retain the initial candidate and every better state.

    Best-state evaluation and copying happen before each optimizer step, including
    the final post-step evaluation. Rejected/out-of-bounds initialization falls
    back to the original reference pose. No file or model state is modified.
    """
    if mode not in MODES:
        raise ValueError(f"unknown refinement mode: {mode}")
    cfg = _config(config)
    initial = _decompose(initial_transform)
    reference = _decompose(initial[0] if reference_transform is None else reference_transform)
    if not _bounds(initial[0], reference[0], cfg)["within_bounds"]:
        evaluated = evaluate_pose(renderer, frames, reference[0], reference[0], mode, cfg)
        return dict(T=reference[0].tolist(), status="initial_out_of_bounds", mode=mode, config=cfg,
                    initial_transform=initial[0].tolist(), reference_transform=reference[0].tolist(),
                    history=[], best=dict(iteration=0, **evaluated), metrics=evaluated["metrics"])
    device, dtype = _device_dtype(renderer)
    prepared = _prepare_frames(frames, device, dtype, cfg)
    tensors = [torch.as_tensor(x, dtype=dtype, device=device) for x in initial[1:]]
    ref_tensor = torch.as_tensor(reference[0], dtype=dtype, device=device)
    parameters = [torch.zeros(3, device=device, dtype=dtype, requires_grad=True),
                  torch.zeros(3, device=device, dtype=dtype, requires_grad=True),
                  torch.zeros((), device=device, dtype=dtype, requires_grad=True)]
    optimizer = torch.optim.Adam(parameters, lr=cfg["lr"])
    history, best, initial_record, error = [], None, None, None
    for iteration in range(int(cfg["steps"]) + 1):
        try:
            optimizer.zero_grad(set_to_none=True)
            transform = _compose(*parameters, *tensors)
            objective, data_loss, prior, values = _objective(renderer, prepared, transform, ref_tensor, cfg, mode)
            if not bool(torch.isfinite(objective)):
                raise ValueError("non-finite optimization objective")
            record = dict(iteration=iteration, objective=float(objective.detach()),
                          data_loss=float(data_loss.detach()), prior_loss=float(prior.detach()))
            history.append(record)
            if best is None or record["objective"] < best["objective"] - cfg["improvement_epsilon"]:
                # Save the transform that produced this exact objective, before step().
                best = dict(**record, T=transform.detach().cpu().numpy().copy(), metrics=_metrics(values))
            if initial_record is None:
                initial_record = dict(**record, metrics=_metrics(values))
            if iteration == int(cfg["steps"]):
                break
            objective.backward()
            if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in parameters):
                raise ValueError("non-finite or disconnected pose gradient")
            torch.nn.utils.clip_grad_norm_(parameters, cfg["gradient_clip"])
            optimizer.step()
            _project_parameters(parameters, initial, reference, cfg)
        except Exception as exc:
            if best is None:
                raise
            error = f"{type(exc).__name__}: {exc}"
            break
    improved = best["objective"] < initial_record["objective"] - cfg["improvement_epsilon"]
    matrix = best.pop("T")
    bounds = _bounds(matrix, reference[0], cfg)
    if not bounds["within_bounds"]:
        raise RuntimeError("optimizer returned a pose outside absolute reference bounds")
    result = dict(T=matrix.tolist(), status="failed" if error else "improved" if improved else "unchanged",
                  mode=mode, config=deepcopy(cfg), initial_transform=initial[0].tolist(),
                  reference_transform=reference[0].tolist(), initial=initial_record,
                  history=history, best=dict(**best, **bounds), metrics=best["metrics"])
    if error:
        result["error"] = error
    return result
