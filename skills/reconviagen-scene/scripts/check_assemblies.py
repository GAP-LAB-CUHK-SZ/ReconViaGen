"""Check whether unmapped observed IDs overlap an installed assembly in the delivered geometry (GT-3D-free)."""

import argparse
import csv
from pathlib import Path
import numpy as np
import open3d as o3d
from audit_desks import read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", required=True, type=Path)
    p.add_argument(
        "--obs-anchors",
        type=Path,
        help="Observation-only obs_anchors.json from prepare_equal_inputs.py (defaults to audit['obs_anchors'])",
    )
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--parents", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    audit = read(a.audit)
    obs_path = a.obs_anchors or (Path(audit["obs_anchors"]) if audit.get("obs_anchors") else None)
    if obs_path is None or not obs_path.is_file():
        raise ValueError("Supply --obs-anchors pointing to observation-only obs_anchors.json (zero GT 3D .ply)")
    obs_root = obs_path.resolve().parent
    anc_by_id = {int(r["id"]): r for r in read(obs_path).get("anchors", [])}
    trees = {}
    for k in a.parents:
        with np.load(a.geometry / (str(k) + ".npz")) as z:
            tree = o3d.t.geometry.RaycastingScene(nthreads=2)
            tree.add_triangles(
                o3d.core.Tensor(z["v"].astype("f4")),
                o3d.core.Tensor(z["f"].astype("u4")),
            )
        trees[k] = tree
    with a.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "label",
                "nearest_parent",
                "median_obs_to_parent_mm",
                "fraction_under_20mm",
            ]
        )
        for row in audit["instances"]:
            if row["state"] != "no_installed_instance":
                continue
            oid = int(row["id"])
            anc = anc_by_id.get(oid)
            if not anc:
                continue
            cloud_path = Path(anc["cloud"]) if anc.get("cloud") else (obs_root / "obs_clouds" / f"{oid}.npy")
            if not cloud_path.is_file():
                continue
            pts = np.load(cloud_path).astype("f4")
            if len(pts) == 0:
                continue
            q = o3d.core.Tensor(pts)
            dist = {k: t.compute_distance(q).numpy() for k, t in trees.items()}
            parent = min(dist, key=lambda k: np.median(dist[k]))
            writer.writerow(
                [
                    oid,
                    row["label"],
                    parent,
                    round(1000 * np.median(dist[parent]), 2),
                    round(float(np.mean(dist[parent] < 0.02)), 4),
                ]
            )


if __name__ == "__main__":
    main()
