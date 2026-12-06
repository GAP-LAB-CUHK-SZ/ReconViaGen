"""Place an isolated candidate using training observations, then render withheld camera crops."""

import argparse
import itertools
from pathlib import Path
import sys
import json
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
import open3d as o3d
import trimesh
from audit_desks import read


_AXIS_ALIGN_MATS = {
    "+Z": np.eye(3),
    "-Z": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
    "+Y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),   # Y-up -> Z-up (Rx +90)
    "-Y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),   # -Y-up -> Z-up (Rx -90)
    "+X": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),   # X-up -> Z-up (Ry -90)
    "-X": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),   # -X-up -> Z-up (Ry +90)
}

# Small tie-breaker bias (meters) favoring the input's already-upright +Z / Y-up (+Y) axes
# so symmetric boxes/cabinets do not flip upside-down (-Z) on tied Chamfer scores.
_AXIS_PRIOR_PENALTY = {"+Z": 0.0, "+Y": 0.0005, "+X": 0.001, "-X": 0.0015, "-Y": 0.002, "-Z": 0.003}


def fit(v, f, xyz, sample, gravity_lock=True, allowed_up_axes=("+Z", "+Y", "-Y", "+X", "-X", "-Z")):
    """Fit a similarity transform to observed RGB-D points.
    When `gravity_lock=True` (default for upright/grounded/wall-mounted objects):
      1. Restricts upright alignment to DISCRETE canonical axes in `allowed_up_axes` mapped cleanly
         to world +Z (supports Z-up, Y-up, and X-up reconstructed meshes without hardcoding one
         convention; pass e.g. `('+Z', '+Y')` when canonical up is known to be Z-up or Y-up).
      2. Freezes the winning discrete axis rotation `R_axis` and optimizes strictly 5-DOF
         `(delta_yaw_around_Z, log_scale, tx, ty, tz)` — guaranteeing 0.00 deg continuous pitch/roll
         so single-sided depth clouds NEVER tilt cabinets, appliances, or bins backward/sideways.
    Set `gravity_lock=False` ONLY for genuinely non-upright/leaning props (e.g. leaning boards).
    """
    source = sample(v, f, 3500, 143)[0].astype(float)
    center = np.median(source, axis=0)
    source -= center
    lo, hi = np.quantile(xyz, [0.02, 0.98], axis=0)
    target = (lo + hi) / 2
    xyz = xyz[np.all((xyz >= lo - 0.01) & (xyz <= hi + 0.01), axis=1)]
    pts = xyz[
        np.random.default_rng(111).choice(len(xyz), min(3500, len(xyz)), replace=False)
    ]
    tree = cKDTree(pts)
    native = cKDTree(source)

    def cost(R, s, t):
        d1 = tree.query(source @ R.T * s + t)[0]
        d2 = native.query((pts - t) @ R / s)[0] * s
        return (
            np.minimum(d1, np.quantile(d1, 0.94)).mean()
            + np.minimum(d2, np.quantile(d2, 0.94)).mean()
        )

    options = []
    if gravity_lock:
        axes = list(allowed_up_axes) if allowed_up_axes else ["+Z", "+Y"]
        for ax_name in axes:
            R_ax = _AXIS_ALIGN_MATS[ax_name]
            pen = _AXIS_PRIOR_PENALTY.get(ax_name, 0.002)
            for deg in range(0, 360, 15):
                R = Rotation.from_euler("z", deg, degrees=True).as_matrix() @ R_ax
                l, h = np.quantile(source @ R.T, [0.02, 0.98], axis=0)
                s = np.dot(hi - lo, h - l) / max(np.dot(h - l, h - l), 1e-10)
                s = max(0.01, s)
                t = target - (h + l) * s / 2
                options.append((cost(R, s, t) + pen, R, s, t))
    else:
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product([-1.0, 1.0], repeat=3):
                R = np.eye(3)[list(perm)] * np.array(signs)[:, None]
                if np.linalg.det(R) < 0:
                    continue
                l, h = np.quantile(source @ R.T, [0.02, 0.98], axis=0)
                s = np.dot(hi - lo, h - l) / max(np.dot(h - l, h - l), 1e-10)
                s = max(0.01, s)
                t = target - (h + l) * s / 2
                options.append((cost(R, s, t), R, s, t))
    _, R, s, t = min(options, key=lambda r: r[0])
    diam = np.linalg.norm(hi - lo)

    if gravity_lock:
        # 5-DOF fine optimization: R = Rz(delta_yaw) @ R_init (discrete axis LOCKED, 0 deg pitch/roll!)
        def params5(x):
            return (
                Rotation.from_euler("z", x[0]).as_matrix() @ R,
                s * np.exp(x[1]),
                t + diam * x[2:],
            )

        result = minimize(
            lambda x: cost(*params5(x)),
            np.zeros(5),
            method="Nelder-Mead",
            options={
                "maxiter": 185,
                "initial_simplex": np.vstack([np.zeros(5), np.eye(5) * 0.04]),
            },
        )
        R, s, t = params5(result.x)
    else:
        def params(x):
            return (
                Rotation.from_rotvec(x[:3]).as_matrix() @ R,
                s * np.exp(x[3]),
                t + diam * x[4:],
            )

        result = minimize(
            lambda x: cost(*params(x)),
            np.zeros(7),
            method="Nelder-Mead",
            options={
                "maxiter": 185,
                "initial_simplex": np.vstack([np.zeros(7), np.eye(7) * 0.035]),
            },
        )
        R, s, t = params(result.x)
    return ((v - center) @ R.T * s + t).astype("f4")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["audit", "job", "repo"]:
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument(
        "--truth",
        type=Path,
        help="Optional post-seal offline GT 3D reference NPZ (NEVER use during candidate selection)",
    )
    p.add_argument("--id", type=int, required=True)
    p.add_argument("--old", type=Path)
    p.add_argument(
        "--upright-container",
        action="store_true",
        help="Test a separate can body supported by a measured tabletop",
    )
    a = p.parse_args()
    audit = read(a.audit)
    raw = Path(audit["scene"])
    tag = f"{raw.name}_{a.id:04}"
    run = a.job / "stage2_ours" / tag
    d = a.job / ("container-inspection" if a.upright_container else "inspection") / tag
    d.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(a.repo / "outputs/scannetpp_office_seed_retry/scene3d"))
    from surfaces import surface_sample, tree, distance, stats

    sys.path.insert(0, str(a.repo / "outputs/muka_abc_eval_20261022"))
    from geometry_diagnostics import world_vertices

    m = trimesh.load(run / "canonical_stage2.glb", force="mesh", process=False)
    factor = read(run / "done.json")["factor"]
    W = np.array(read(a.job / "cache" / (tag + ".json"))["world"])
    v = world_vertices(
        np.asarray(m.vertices)
        @ (np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) * factor).T,
        W,
        read(a.job / "poses" / (tag + ".json")),
    )
    f = np.array(m.faces, "i4")
    color = np.asarray(m.visual.vertex_colors)[:, :3]
    listed = read(a.job / "cases" / tag / "views.json")
    views = {r["frame"]: r for r in audit["frames"][str(a.id)]}
    wanted = set(listed["train_used"])
    chunks = []
    for root in {Path(views[name]["evidence"]) for name in wanted}:
        folder = root / "observations" / str(a.id)
        with np.load(folder / "cloud.npz") as z:
            cloud = z["xyz"]
            off = z["offsets"]
            records = read(folder / "frames.json")
            if len(off) != len(records) + 1:
                raise ValueError("Invalid fusion row offsets")
            chunks += [
                cloud[off[n] : off[n + 1]]
                for n, r in enumerate(records)
                if r["frame"] in wanted and Path(views[r["frame"]]["evidence"]) == root
            ]
    trs = read(raw / "dslr/nerfstudio/transforms_undistorted.json")
    cams = {
        Path(c["file_path"]).stem: c
        for group in ["frames", "test_frames"]
        for c in trs[group]
    }
    ref = np.array(read(Path(audit["reference"]))["local_from_scan"])
    component = None
    obs_pts = np.concatenate(chunks)
    if a.upright_container:
        from container_body import recover

        for row in views.values():
            row["_id"] = a.id
        desk = next(r["desk"] for r in audit["instances"] if r["id"] == a.id)
        fitted, f, color, component = recover(
            v, f, color, views, wanted, raw, trs, cams, ref, audit["desks"][desk]
        )
    else:
        fitted = fit(v, f, obs_pts, surface_sample)
    np.savez_compressed(d / "candidate.npz", v=fitted, f=f, c=color)
    trimesh.Trimesh(fitted, f, vertex_colors=color, process=False).export(
        d / "candidate.ply"
    )
    d_obs = distance(tree(fitted, f), obs_pts.astype(np.float64))
    report = {
        "observed_surface": {
            "obs_f_2cm": round(float(np.mean(d_obs <= 0.02)), 4),
            "obs_cd_mm": round(float(np.mean(d_obs) * 1000.0), 2),
        },
        "gt_3d_used": bool(a.truth),
        "status": "candidate_only",
        "train_views": len(wanted),
    }
    if a.truth:
        g = np.load(a.truth)
        gt = tree(g["v"], g["f"])
        target = surface_sample(g["v"], g["f"], 30000, 7355)[0]

        def metric(vertex, faces):
            return stats(
                distance(gt, surface_sample(vertex, faces, 30000, 5172 + a.id)[0]),
                distance(tree(vertex, faces), target),
            )

        report["offline_gt_eval"] = metric(fitted, f)
        if a.old:
            with np.load(a.old) as old:
                report["old_rejected_mesh"] = metric(old["v"], old["f"])
    if component:
        report["component"] = component
    trs = read(raw / "dslr/nerfstudio/transforms_undistorted.json")
    cams = {
        Path(c["file_path"]).stem: c
        for group in ["frames", "test_frames"]
        for c in trs[group]
    }
    ref = np.array(read(Path(audit["reference"]))["local_from_scan"])
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    names = list(
        dict.fromkeys(
            sorted(listed["official"], key=lambda k: -views[k]["n"])[:1]
            + sorted(listed["witness"], key=lambda k: -views[k]["n"])[:2]
        )
    )
    inter = tree(fitted, f)
    panels = []
    for name in names:
        assert name not in wanted
        row = views[name]
        l, t, r, b = row["roi"]
        K = np.array(
            [[trs["fl_x"], 0, trs["cx"]], [0, trs["fl_y"], trs["cy"]], [0, 0, 1.0]]
        )
        cam = cams[name]
        pose = ref @ swap @ cam["transform_matrix"] @ np.diag([1, -1, -1, 1])
        with (
            Image.open(
                raw / "dslr/resized_undistorted_images" / cam["file_path"]
            ) as pic,
            Image.open(Path(row["evidence"]) / "projection" / (name + "-z.png")) as dep,
        ):
            sx, sy = pic.width / dep.width, pic.height / dep.height
            box = np.rint(np.array([l * sx, t * sy, r * sx, b * sy])).astype(int)
            photo = pic.convert("RGB").crop(box)
        w, h = photo.size
        K[:2, 2] -= box[:2]
        factor = min(3, 350 / max(w, h))
        width, height = max(1, round(w * factor)), max(1, round(h * factor))
        K[0] *= width / w
        K[1] *= height / h
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(K), o3d.core.Tensor(np.linalg.inv(pose)), width, height
        )
        hit = inter.cast_rays(rays)
        ok = np.isfinite(hit["t_hit"].numpy())
        ix = hit["primitive_ids"].numpy()[ok]
        uv = hit["primitive_uvs"].numpy()[ok]
        weights = np.column_stack([1 - uv.sum(1), uv])
        rgb = np.full((height, width, 3), 222, np.uint8)
        rgb[ok] = np.clip((color[f[ix]] * weights[:, :, None]).sum(1), 0, 255).astype(
            "u1"
        )
        panels.append(
            (
                name,
                photo.resize((width, height), Image.Resampling.LANCZOS),
                Image.fromarray(rgb),
            )
        )
    if panels:
        width = max(im.width for _, im, _ in panels)
        h = sum(im.height + 24 for _, im, _ in panels)
        sheet = Image.new("RGB", (2 * width, h), "#eeeeea")
        draw = ImageDraw.Draw(sheet)
        y = 0
        for name, im, render in panels:
            draw.text((2, y), name + "  DSLR", fill="black")
            draw.text((width + 2, y), "candidate", fill="black")
            sheet.paste(im, (0, y + 22))
            sheet.paste(render, (width, y + 22))
            y += im.height + 24
        sheet.save(d / "witness.jpg", quality=94)
    report["witness_frames"] = names
    (d / "metrics.json").write_text(json.dumps(report, indent=1))
    print(tag, report)


if __name__ == "__main__":
    main()
