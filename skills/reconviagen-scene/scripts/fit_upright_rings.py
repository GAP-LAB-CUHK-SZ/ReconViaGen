"""Fit level circular features to calibrated RGB landmarks in gravity-aligned metres."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


def fit(data):
    views = data["views"]
    train = [view for view in views if view["split"] == "fit"]
    witness = [view for view in views if view["split"] == "witness"]
    if len({view["frame"] for view in views}) != len(views):
        raise ValueError("A frame may be used only once")
    if len(train) < 2 or not witness:
        raise ValueError("Supply at least two fit cameras and a separate witness")
    if len({tuple(np.asarray(view["c2w"])[:3, 3]) for view in train}) < 2:
        raise ValueError("Fitting requires distinct camera centres")
    angle = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    circle = np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))

    def residual(parameters, view):
        x, y, z, height, base_radius, rim_radius = parameters
        camera = np.asarray(view["c2w"])
        errors = []
        for name, radius, level in [("base", base_radius, z), ("top", rim_radius, z + height)]:
            if name not in view["bounds"]:
                continue
            points = circle * radius + [x, y, level]
            camera_points = (points - camera[:3, 3]) @ camera[:3, :3]
            pixels = camera_points @ np.asarray(view["K"]).T
            if np.any(pixels[:, 2] <= 0):
                raise ValueError("Initial geometry must be in front of the cameras")
            xy = pixels[:, :2] / pixels[:, 2:]
            errors.extend(np.r_[xy.min(0), xy.max(0)] - view["bounds"][name])
        return errors

    for name in ("base", "top"):
        if sum(name in view["bounds"] for view in train) < 2:
            raise ValueError(f"Both fit cameras must observe {name}")
    initial = np.asarray(data["initial"], dtype=float)
    if "support_z" in data:
        initial[2] = data["support_z"]
    if "height_m" in data:
        if data["height_m"] <= 0:
            raise ValueError("Measured height must be positive")
        initial[3] = data["height_m"]
    fixed = {index for index, key in [(2, "support_z"), (3, "height_m")] if key in data}
    free = [index for index in range(6) if index not in fixed]

    def expand(values):
        parameters = initial.copy()
        parameters[free] = values
        return parameters

    lower = np.array([-np.inf] * 3 + [1e-5] * 3)
    result = least_squares(
        lambda values: np.concatenate([residual(expand(values), v) for v in train]),
        initial[free], bounds=(lower[free], np.inf), loss="soft_l1", f_scale=1.5,
    )
    if not result.success or np.linalg.matrix_rank(result.jac) < len(free):
        raise ValueError("The observations do not constrain this profile")
    parameters = expand(result.x)
    errors = {}
    for view in views:
        delta = np.asarray(residual(parameters, view))
        errors[view["frame"]] = {
            "split": view["split"], "rms_px": float(np.sqrt(np.mean(delta ** 2))),
            "max_px": float(np.max(abs(delta))),
        }
    return dict(center_xyz_m=parameters[:3].tolist(), height_m=parameters[3],
                base_radius_m=parameters[4], top_radius_m=parameters[5], views=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(fit(json.loads(args.observations.read_text())), indent=2))
