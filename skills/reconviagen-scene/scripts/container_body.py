"""Recover a separate cylindrical body using its mesh topology and masked training RGB-D."""

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def recover(v, f, color, views, wanted, raw, cal, cams, ref, table):
    a, b, c = f.T
    graph = coo_matrix(
        (np.ones(3 * len(f), bool), (np.r_[a, b, c], np.r_[b, c, a])),
        shape=(len(v), len(v)),
    )
    _, labels = connected_components(graph, directed=False)
    counts = np.bincount(labels)
    candidates = []
    for k in np.flatnonzero(counts >= max(500, 0.10 * len(v))):
        indices = np.flatnonzero(labels == k)
        pts = v[indices]
        ctr = np.median(pts, axis=0)
        pc = np.linalg.eigh(np.cov(pts.T))[1][:, ::-1]
        q = (pts - ctr) @ pc
        length, wx, wy = np.ptp(np.quantile(q, [0.02, 0.98], axis=0), axis=0)
        if length < max(wx, wy) or min(wx, wy) < 0.55 * max(wx, wy):
            continue
        xy = q[:, 1:]
        cen = (np.quantile(xy, 0.98, axis=0) + np.quantile(xy, 0.02, axis=0)) / 2
        rad = np.linalg.norm(xy - cen, axis=1)
        spread = (np.quantile(rad, 0.88) - np.quantile(rad, 0.25)) / max(
            np.median(rad), 1e-7
        )
        candidates.append((spread, k, indices, pc[:, 0]))
    if not candidates:
        raise ValueError("No separate elongated round body")
    spread, k, indices, axis = min(candidates, key=lambda x: x[0])
    if spread > 0.55:
        raise ValueError("Body radii vary too much")
    keep = labels[f[:, 0]] == k
    faces = np.searchsorted(indices, f[keep])
    pts = v[indices]
    colors = color[indices]
    # The end nearest the discarded attachment is the mouth, even if the native model is upside down.
    z = (pts - pts.mean(0)) @ axis
    caps = np.quantile(z, [0.03, 0.97])
    other = np.flatnonzero((labels != k) & (counts[labels] >= 0.1 * len(v)))
    if not len(other):
        raise ValueError("No major attachment to diagnose orientation")
    neighbor = v[other].mean(0)
    sign = 1 if (neighbor - pts.mean(0)) @ axis > 0 else -1
    axis = sign * axis
    # Use body chromaticity to disambiguate foreground vegetation in the masked depth.
    chrom = colors / (colors.sum(1, keepdims=True) + 1e-6)
    tone = np.median(chrom, axis=0)
    data = []
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    from pathlib import Path

    for name in sorted(wanted):
        row = views[name]
        root = Path(row["evidence"])
        l, t, r, b = row["roi"]
        camera = cams[name]
        with np.load(root / "masks" / (name + ".npz")) as m:
            mask = m[str(row["_id"])]
        with (
            Image.open(root / "projection" / (name + "-z.png")) as dep,
            Image.open(
                raw / "dslr/resized_undistorted_images" / camera["file_path"]
            ) as photo,
        ):
            sx, sy = photo.width / dep.width, photo.height / dep.height
            box = np.rint(np.array([l, t, r, b]) * [sx, sy, sx, sy]).astype(int)
            rgb = np.asarray(
                photo.convert("RGB")
                .crop(box)
                .resize((r - l, b - t), Image.Resampling.BOX)
            ).astype(float)
            depth = np.asarray(dep.crop((l, t, r, b))) * 0.001
        ch = rgb / (rgb.sum(2, keepdims=True) + 1e-6)
        y, x = np.where(
            mask
            & (depth > 0)
            & (abs(depth - row["depth_med"]) < row["band"])
            & (np.linalg.norm(ch - tone, axis=2) < 0.115)
        )
        if len(x) < 8:
            continue
        idx = np.linspace(0, len(x) - 1, min(300, len(x))).astype(int)
        y, x = y[idx], x[idx]
        zz = depth[y, x]
        xyz = (
            np.column_stack(
                [
                    ((x + l + 0.5) * sx - cal["cx"]) / cal["fl_x"],
                    ((y + t + 0.5) * sy - cal["cy"]) / cal["fl_y"],
                    np.ones(len(x)),
                ]
            )
            * zz[:, None]
        )
        C = ref @ swap @ camera["transform_matrix"] @ np.diag([1, -1, -1, 1])
        data.append(xyz @ C[:3, :3].T + C[:3, 3])
    if len(data) < 3:
        raise ValueError("Insufficient independent body color observations")
    world = np.concatenate(data)
    lo, hi = np.quantile(world, [0.05, 0.95], axis=0)
    world = world[((world >= lo - 0.012) & (world <= hi + 0.012)).all(axis=1)]
    z0 = table["z"]
    top = np.quantile(world[:, 2], 0.995)
    bottom = np.quantile(world[:, 2], 0.01)
    if abs(bottom - z0) > 0.045:
        raise ValueError("Desk support is unresolved")
    height = top - max(bottom, z0)
    zbase = max(bottom, z0)
    xy = world[:, :2]
    zdist = (world[:, 2] - zbase)[:, None]
    init = np.r_[
        np.median(xy, axis=0),
        [0, 0],
        max(0.005, np.linalg.norm(hi[:2] - lo[:2]) * 0.33),
    ]

    def errors(x):
        return np.linalg.norm(xy - x[:2] - zdist * x[2:4], axis=1) - x[4]

    par = least_squares(
        errors,
        init,
        loss="soft_l1",
        f_scale=0.0025,
        bounds=(
            np.r_[lo[:2] - 0.03, [-0.45, -0.45, 0.004]],
            np.r_[hi[:2] + 0.03, [0.45, 0.45, 0.18]],
        ),
    ).x
    measured = np.r_[par[2:4], 1.0]
    measured /= np.linalg.norm(measured)
    R = Rotation.align_vectors([measured], [axis])[0].as_matrix()
    q = (pts - pts.mean(0)) @ R.T
    h = q @ measured
    axial = np.quantile(h, [0.002, 0.998])
    base_sel = h <= np.quantile(h, 0.10)
    base_ctr = np.median(q[base_sel], axis=0)
    base_ctr += (axial[0] - base_ctr @ measured) * measured
    scale = (height / measured[2]) / (axial[1] - axial[0])
    output = (q - base_ctr) * scale + np.r_[par[:2], zbase]
    info = dict(
        selected_faces=int(len(faces)),
        total_faces=int(len(f)),
        train_color_views=len(data),
        radial_spread=float(spread),
        height_mm=float(1000 * height),
        upright_tilt_deg=float(np.degrees(np.arccos(measured[2]))),
    )
    return output.astype("f4"), faces, colors, info
