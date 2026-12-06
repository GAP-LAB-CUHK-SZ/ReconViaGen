"""Inventory small observed objects over measured tabletops in local metric coordinates (GT-3D-free)."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from mask_review import approved


def read(path):
    return json.loads(path.read_text())


def support(points, tables, slack, stack_height):
    bottom = np.quantile(points[:, 2], 0.05)
    matches = []
    for table, t in tables.items():
        dz = bottom - t["z"]
        if not -slack <= dz <= stack_height:
            continue
        yaw = t["yaw"]
        axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        xy = (points[:, :2] - t["xy"]) @ axes
        fraction = np.mean(
            (abs(xy) <= np.array([t["length"], t["depth"]]) / 2 + slack).all(axis=1)
        )
        if fraction >= 0.5:
            matches.append((fraction, -abs(dz), table, dz))
    if matches:
        fraction, _, table, dz = max(matches)
        return dict(
            desk=table,
            footprint_fraction=round(fraction, 3),
            height_above_mm=round(1000 * dz),
            support="near_top" if abs(dz) <= slack else "above_top",
        )


def eligible_frames(key, roots, split, include_unreviewed=False):
    # Roots are chronological revisions. An explicit later decision supersedes an older mask.
    accepted = {}
    for root in roots:
        path = root / "observations" / key / "frames.json"
        rows = {row["frame"]: row for row in read(path)} if path.is_file() else {}
        for f in set(rows) | set(accepted):
            log = root / "masks" / (f + ".json")
            if not log.is_file():
                continue
            meta = read(log).get(key)
            if meta is None:
                continue
            accepted.pop(f, None)
            row = rows.get(f)
            if (
                not row
                or meta.get("eligible") is not True
                or row["n"] <= 0
                or f not in split
                or meta["roi"] != row["roi"]
            ):
                continue
            archive = log.with_suffix(".npz")
            if not archive.is_file():
                continue
            with np.load(archive) as masks:
                review = meta.get("mask_review")
                if key in masks and (
                    include_unreviewed
                    or approved(review, masks[key], row["roi"], f, key)
                ):
                    accepted[f] = dict(
                        row,
                        mask_review=review,
                        evidence=str(root.resolve()),
                        split=split[f],
                    )
    return [accepted[f] for f in sorted(accepted)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["scene", "reference", "tables", "inventory", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--obs-anchors",
        type=Path,
        required=True,
        help="Observation-only obs_anchors.json from prepare_equal_inputs.py (zero GT 3D .ply)",
    )
    p.add_argument("--observations", type=Path, nargs="+", default=[])
    p.add_argument("--removed", type=Path)
    p.add_argument(
        "--include-unreviewed",
        action="store_true",
        help="Include legacy rows in the review worklist",
    )
    p.add_argument("--size", type=float, default=0.65)
    p.add_argument("--slack", type=float, default=0.04)
    p.add_argument("--stack-height", type=float, default=0.25)
    args = p.parse_args()
    obs_data = read(args.obs_anchors)
    obs_root = args.obs_anchors.resolve().parent
    tables, installed = read(args.tables), read(args.inventory)
    removed = read(args.removed) if args.removed else {}
    if set(removed) & set(installed):
        raise ValueError("Delivery inventory contradicts omission record")
    camera_data = read(args.scene / "dslr/nerfstudio/transforms_undistorted.json")
    split = {
        Path(f["file_path"]).stem: k
        for k in ["frames", "test_frames"]
        for f in camera_data[k]
        if not f.get("is_bad", False)
    }
    rows, frames = [], {}
    for g in obs_data.get("anchors", []):
        key = str(g["id"])
        lbl = str(g.get("label", f"instance_{key}"))
        if key in tables or lbl.lower() in {"remove", "split"}:
            continue
        cloud_path = Path(g["cloud"]) if g.get("cloud") else (obs_root / "obs_clouds" / f"{key}.npy")
        if cloud_path.is_file():
            pts = np.load(cloud_path).astype(np.float64)
        else:
            # Fallback to 3D grid inside observed point-cloud quantiles [lo, hi]
            lo, hi = np.asarray(g["lo"], dtype=np.float64), np.asarray(g["hi"], dtype=np.float64)
            gx, gy, gz = np.meshgrid(
                np.linspace(lo[0], hi[0], 3),
                np.linspace(lo[1], hi[1], 3),
                np.linspace(lo[2], hi[2], 3),
            )
            pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        if len(pts) < 6:
            continue
        extent = np.ptp(np.quantile(pts, [0.01, 0.99], axis=0), axis=0).max()
        if extent > args.size:
            continue
        match = support(pts, tables, args.slack, args.stack_height)
        if not match:
            continue
        views = eligible_frames(key, args.observations, split, args.include_unreviewed)
        train = sum(
            r["split"] == "frames"
            and (r.get("mask_review") or {}).get("decision") == "pass"
            for r in views
        )
        present = bool(installed.get(key))
        state = (
            "installed"
            if present
            else ("rejected_shape" if key in removed else "no_installed_instance")
        )
        route = (
            "check_appearance"
            if present
            else ("prepare_model_inputs" if train >= 2 else "discover_or_repair_masks")
        )
        rows.append(
            dict(
                scene=args.scene.name,
                id=int(key),
                label=lbl,
                **match,
                size_mm=round(extent * 1000),
                state=state,
                eligible_train=train,
                eligible_test=sum(
                    r["split"] == "test_frames"
                    and (r.get("mask_review") or {}).get("decision") == "pass"
                    for r in views
                ),
                next_step=route,
            )
        )
        frames[key] = views
    rows.sort(key=lambda r: (int(r["desk"]), r["id"]))
    result = dict(
        scene=str(args.scene.resolve()),
        reference=str(args.reference.resolve()),
        obs_anchors=str(args.obs_anchors.resolve()),
        gt_3d_used=False,
        thresholds=dict(
            size_m=args.size, slack_m=args.slack, stack_height_m=args.stack_height
        ),
        desks=tables,
        instances=rows,
        frames=frames,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "desk-audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1)
    )
    with (args.out / "desk-audit.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = (
            list(rows[0])
            if rows
            else ["scene", "id", "label", "desk", "state", "next_step"]
        )
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(
        args.scene.name,
        len(rows),
        "candidates",
        [
            (r["id"], r["label"], r["eligible_train"])
            for r in rows
            if r["state"] != "installed"
        ],
    )


if __name__ == "__main__":
    main()
