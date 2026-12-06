"""Compare horizontal tabletop edges measured in the same metric, gravity-aligned frame."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull


def measure(edge_points, floor_z):
    points = np.asarray(edge_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Tabletop edges need at least three finite 3D points")
    hull = points[ConvexHull(points[:, :2]).vertices, :2]
    edges = np.roll(hull, -1, axis=0) - hull
    u = edges / np.linalg.norm(edges, axis=1)[:, None]
    v = np.column_stack([-u[:, 1], u[:, 0]])
    along, across = np.ptp(hull @ u.T, axis=0), np.ptp(hull @ v.T, axis=0)
    idx = np.argmin(along * across)
    length, width = sorted([along[idx], across[idx]], reverse=True)
    return dict(length_m=float(length), width_m=float(width),
                height_m=float(np.median(points[:, 2]) - floor_z))


def compare(record):
    observed = measure(record["observed_top_xyz"], record["floor_z"])
    model = measure(record["model_top_xyz"], record["floor_z"])
    measured = set(record["observed_dimensions"])
    return dict(name=record["name"], frames=record["frames"], model=model,
                observed={key: val if key in measured else None for key, val in observed.items()},
                delta_m={key: model[key] - observed[key] if key in measured else None for key in model})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON list with one record per physical table")
    args = parser.parse_args()
    print(json.dumps([compare(r) for r in json.loads(args.input.read_text())], indent=2))
