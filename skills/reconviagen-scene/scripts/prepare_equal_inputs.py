"""Build a strictly equal-footing, GT-3D-free shared input package for a ScanNet++ room.

Both Hybrid (in-house foreground + Astra) and Pure Astra read ONLY from this package:
  - Calibrated training DSLR RGB + privacy masks (test/official splits strictly excluded)
  - Shared GT metric depth maps on training views (`depth/{frame}-z.png`, mm uint16)
  - Shared 2D instance masks on training views (`masks/{frame}.png`, uint16 ID+1)
  - Purely observation-derived `obs_anchors.json` (backprojected ONLY from training
    `masks + depth` — ZERO GT 3D mesh vertices and ZERO GT 3D bboxes!)
  - Purely observation-derived room depth summary (`room_depth_summary.json`) and
    4-band horizontal height-slice maps (`depth_maps.jpg`) for Astra/shell authoring
  - Color-coded instance-ID mask overlay boards (`mask_boards/board_*.jpg`) and
    per-instance best-view RGB crops (`instance_crops/`) so Pure Astra has exact
    equal access to the shared 2D masks and GT depth.

Usage:
  python prepare_equal_inputs.py --scene /path/to/scannetpp/data/<sid> \
      --projection /path/to/train_projections --reference /path/to/reference.json \
      --labels /path/to/id_to_label.json --out shared_inputs/<sid>
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, find_objects


def rd(path: Path):
    return json.loads(path.read_text())


def wr(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))


def palette_color(iid: int):
    rng = np.random.default_rng(1009 + int(iid) * 37)
    c = rng.integers(55, 245, size=3)
    return tuple(int(x) for x in c)


def make_overlay(rgb: np.ndarray, owner: np.ndarray, id_labels: dict):
    out = rgb.astype(np.float32).copy()
    h, w = owner.shape
    if (rgb.shape[0], rgb.shape[1]) != (h, w):
        owner_im = Image.fromarray(owner).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)
        owner = np.asarray(owner_im)
    ids = [int(v) - 1 for v in np.unique(owner) if v > 0]
    centers = []
    for iid in ids:
        m = owner == (iid + 1)
        if m.sum() < 40:
            continue
        col = np.array(palette_color(iid), dtype=np.float32)
        out[m] = 0.62 * out[m] + 0.38 * col
        edge = m ^ binary_erosion(m, iterations=1)
        out[edge] = col
        ys, xs = np.where(m)
        centers.append((iid, int(np.median(xs)), int(np.median(ys))))
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for iid, cx, cy in centers:
        lbl = id_labels.get(str(iid), "")
        txt = f"{iid}:{lbl[:8]}" if lbl else str(iid)
        dr.rectangle([cx - 2, cy - 2, cx + 6 * len(txt) + 2, cy + 11], fill=(20, 20, 24))
        dr.text((cx, cy - 1), txt, fill=(255, 255, 255))
    return im


def fps_frames(names, poses, n):
    names = sorted(names)
    if len(names) <= n:
        return names
    vec = np.array([np.r_[poses[f][:3, 3], poses[f][:3, 2] * 1.5] for f in names])
    chosen = [len(names) // 2]
    dist = np.full(len(names), 1e10)
    for _ in range(n - 1):
        dist = np.minimum(dist, np.square(vec - vec[chosen[-1]]).sum(axis=1))
        chosen.append(int(dist.argmax()))
    return [names[i] for i in sorted(chosen)]


def build_depth_maps(room_pts: np.ndarray, out_path: Path):
    lo, hi = np.percentile(room_pts, [0.3, 99.7], axis=0)
    a, b = np.floor(lo), np.ceil(hi)
    scale = min(650.0 / max(b[0] - a[0], 0.5), 580.0 / max(b[1] - a[1], 0.5))
    bands = [(0.05, 0.55), (0.55, 1.25), (1.25, 2.05), (2.05, 3.60)]
    sheets = []
    for z0, z1 in bands:
        pic = Image.new("RGB", (740, 650), "white")
        dr = ImageDraw.Draw(pic)
        p = room_pts[(room_pts[:, 2] >= z0) & (room_pts[:, 2] < z1)]
        if len(p):
            step = max(1, len(p) // 120000)
            p = p[::step]
            px = np.rint(40 + (p[:, 0] - a[0]) * scale).astype(int)
            py = np.rint(32 + (b[1] - p[:, 1]) * scale).astype(int)
            ok = (px >= 0) & (px < 740) & (py >= 0) & (py < 650)
            arr = np.asarray(pic).copy()
            arr[py[ok], px[ok]] = [34, 50, 58]
            pic = Image.fromarray(arr)
            dr = ImageDraw.Draw(pic)
        for gx in np.arange(a[0], b[0] + 0.01, 0.5):
            x = int(40 + (gx - a[0]) * scale)
            dr.line([(x, 32), (x, 620)], fill=(210, 215, 220))
            dr.text((x + 2, 12), f"{gx:.1f}", fill=(90, 90, 95))
        for gy in np.arange(a[1], b[1] + 0.01, 0.5):
            y = int(32 + (b[1] - gy) * scale)
            dr.line([(40, y), (720, y)], fill=(210, 215, 220))
            dr.text((4, y - 6), f"{gy:.1f}", fill=(90, 90, 95))
        dr.text((42, 628), f"Depth slice Z in [{z0:.2f}m, {z1:.2f}m] (from shared training depth)", fill="black")
        sheets.append(pic)
    grid = Image.new("RGB", (1480, 1300), "white")
    for idx, im in enumerate(sheets):
        grid.paste(im, ((idx % 2) * 740, (idx // 2) * 650))
    grid.save(out_path, quality=92)
    return lo.round(3).tolist(), hi.round(3).tolist()


ARCH_KEYWORDS = (
    "wall", "floor", "ceiling", "door", "window", "frame", "mirror", "sink", "basin",
    "toilet", "urinal", "bathtub", "shower", "pipe", "plumb", "heater", "radiator",
    "vent", "duct", "beam", "column", "pillar", "stair", "curtain", "blind", "molding",
    "baseboard", "trim", "cabinet", "counter", "worktop", "shelf", "rack", "wardrobe",
    "closet", "locker", "bed", "desk", "table", "sofa", "couch", "bench", "lamp", "light",
    "faucet", "tap", "switch", "socket", "outlet", "panel", "board", "partition",
)


def is_arch_label(lbl: str) -> bool:
    ll = str(lbl).lower()
    return any(k in ll for k in ARCH_KEYWORDS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True, help="ScanNet++ scene dir (only dslr/ is read)")
    p.add_argument("--projection", type=Path, required=True, help="Dir with training {frame}.png (ID+1) & {frame}-z.png (mm)")
    p.add_argument("--reference", type=Path, required=True, help="JSON with local_from_scan 4x4 matrix")
    p.add_argument("--labels", type=Path, help="Optional JSON mapping instance ID -> semantic label string")
    p.add_argument("--exclude-splits", type=Path, nargs="*", default=[], help="Optional split JSONs (e.g. select.json official.json) to exclude from training inputs")
    p.add_argument("--board-views", type=int, default=24, help="Number of training views on shared overlay boards")
    p.add_argument("--out", type=Path, required=True, help="Output shared_inputs/<scene> directory")
    args = p.parse_args()

    out = args.out.resolve()
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(parents=True, exist_ok=True)
    (out / "mask_boards").mkdir(parents=True, exist_ok=True)
    (out / "instance_crops").mkdir(parents=True, exist_ok=True)

    cal = rd(args.scene / "dslr/nerfstudio/transforms_undistorted.json")
    split_path = args.scene / "dslr/train_test_lists.json"
    train_allow = None
    if split_path.is_file():
        sp = rd(split_path)
        train_allow = {Path(f).stem for f in sp["train"]} - {Path(f).stem for f in sp["test"]}
    excluded_frames = set()
    for ep in args.exclude_splits:
        if ep.is_file():
            excluded_frames.update(c["frame"] for c in rd(ep))

    T = np.asarray(rd(args.reference)["local_from_scan"], dtype=np.float64)
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    id_labels = rd(args.labels) if args.labels and args.labels.is_file() else {}

    K_full = np.array(
        [[cal["fl_x"], 0.0, cal["cx"]], [0.0, cal["fl_y"], cal["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    W_full, H_full = int(cal["w"]), int(cal["h"])

    cameras = {}
    inst_points = defaultdict(list)
    inst_srgbs = defaultdict(list)
    inst_views = defaultdict(list)
    inst_best_crop = {}
    room_cloud_chunks = []
    rng = np.random.default_rng(42)

    for c in cal["frames"]:
        if c.get("is_bad", False):
            continue
        f = Path(c["file_path"]).stem
        if (train_allow is not None and f not in train_allow) or f in excluded_frames:
            continue
        mp = args.projection / f"{f}.png"
        zp = args.projection / f"{f}-z.png"
        if not mp.is_file() or not zp.is_file():
            continue

        # Symlink strictly training-split masks & depth into shared_inputs (no test leakage)
        dst_m = out / "masks" / f"{f}.png"
        dst_z = out / "depth" / f"{f}-z.png"
        if not dst_m.exists():
            dst_m.symlink_to(mp.resolve())
        if not dst_z.exists():
            dst_z.symlink_to(zp.resolve())

        C = T @ swap @ np.asarray(c["transform_matrix"], dtype=np.float64) @ np.diag([1.0, -1.0, -1.0, 1.0])
        cameras[f] = {
            "frame": f,
            "file_path": str((args.scene / "dslr/resized_undistorted_images" / c["file_path"]).resolve()),
            "privacy_mask": str((args.scene / "dslr/resized_undistorted_masks" / f"{f}.png").resolve()),
            "width": W_full,
            "height": H_full,
            "K": K_full.tolist(),
            "c2w": C.tolist(),
        }

        owner = np.asarray(Image.open(mp))
        dep_mm = np.asarray(Image.open(zp))
        dep = dep_mm.astype(np.float32) * 0.001
        h, w = dep.shape
        sx, sy = W_full / float(w), H_full / float(h)
        rgb_small = np.asarray(
            Image.open(cameras[f]["file_path"]).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        )

        # Subsample room depth points for room height-slice plan maps (zero GT mesh!)
        ys_r, xs_r = np.where((dep[::4, ::4] > 0.15) & (dep[::4, ::4] < 8.5))
        if len(xs_r):
            yr, xr = ys_r * 4, xs_r * 4
            zr = dep[yr, xr]
            px_r = np.column_stack([
                ((xr + 0.5) * sx - cal["cx"]) / cal["fl_x"],
                ((yr + 0.5) * sy - cal["cy"]) / cal["fl_y"],
                np.ones(len(zr)),
            ]) * zr[:, None]
            room_cloud_chunks.append((px_r @ C[:3, :3].T + C[:3, 3]).astype("f4"))

        # Backproject each instance purely from shared 2D mask + shared training depth
        slices = find_objects(owner)
        for idx, sl in enumerate(slices):
            if sl is None:
                continue
            iid = idx  # owner stores iid + 1
            sy_sl, sx_sl = sl
            sub_m = owner[sl] == (iid + 1)
            area = int(sub_m.sum())
            if area < 15:
                continue
            # Light erosion when large enough to suppress depth boundary bleeding
            inner = binary_erosion(sub_m, iterations=1) if area >= 120 else sub_m
            if inner.sum() < 8:
                inner = sub_m
            sub_z = dep[sl]
            valid = inner & (sub_z > 0.08) & (sub_z < 8.5)
            if valid.sum() < 6:
                continue
            zs = sub_z[valid]
            med = float(np.median(zs))
            mad = float(np.median(np.abs(zs - med)))
            band = max(0.02, 4.0 * mad)
            yy, xx = np.where(valid & (np.abs(sub_z - med) <= band))
            if len(xx) < 6:
                continue
            take = rng.choice(len(xx), min(250, len(xx)), replace=False) if len(xx) > 250 else np.arange(len(xx))
            u = (xx[take] + sx_sl.start + 0.5) * sx
            v = (yy[take] + sy_sl.start + 0.5) * sy
            zz = sub_z[yy[take], xx[take]]
            pts_cam = np.column_stack([(u - cal["cx"]) / cal["fl_x"], (v - cal["cy"]) / cal["fl_y"], np.ones(len(zz))]) * zz[:, None]
            pts_w = (pts_cam @ C[:3, :3].T + C[:3, 3]).astype("f4")
            inst_points[iid].append(pts_w)
            inst_srgbs[iid].append(rgb_small[yy[take] + sy_sl.start, xx[take] + sx_sl.start])
            clipped = bool(sy_sl.start == 0 or sx_sl.start == 0 or sy_sl.stop == h or sx_sl.stop == w)
            inst_views[iid].append({
                "frame": f,
                "pixels": area,
                "clipped": clipped,
                "roi": [int(sx_sl.start), int(sy_sl.start), int(sx_sl.stop), int(sy_sl.stop)],
            })
            prev = inst_best_crop.get(iid)
            score = area * (0.4 if clipped else 1.0)
            if prev is None or score > prev[0]:
                inst_best_crop[iid] = (score, f, [int(sx_sl.start), int(sy_sl.start), int(sx_sl.stop), int(sy_sl.stop)], w, h)

    # Build room height-slice maps + wall mode peaks from shared training depth FIRST so room_bounds is available
    room_pts = np.concatenate(room_cloud_chunks, axis=0)
    lo_r, hi_r = build_depth_maps(room_pts, out / "depth_maps.jpg")

    # Build observation-only anchors + subsampled observed point clouds (ZERO GT 3D mesh, ZERO GT 3D bbox!)
    clouds_dir = out / "obs_clouds"
    clouds_dir.mkdir(parents=True, exist_ok=True)
    anchors = []
    for iid in sorted(inst_points):
        pts = np.concatenate(inst_points[iid], axis=0)
        if len(pts) < 12:
            continue
        if len(pts) > 2500:
            pts_save = pts[rng.choice(len(pts), 2500, replace=False)]
        else:
            pts_save = pts
        np.save(clouds_dir / f"{iid}.npy", pts_save.astype("f4"))
        lo = np.quantile(pts, 0.02, axis=0)
        hi = np.quantile(pts, 0.98, axis=0)
        sz = np.maximum(hi - lo, 0.002)
        z_q = np.quantile(pts[:, 2], [0.005, 0.995])
        srgb_all = np.concatenate(inst_srgbs[iid], axis=0)
        med_srgb = [int(round(float(x))) for x in np.median(srgb_all, axis=0)]
        lbl = id_labels.get(str(iid), f"instance_{iid}")
        anchors.append({
            "id": int(iid),
            "label": lbl,
            "is_arch": is_arch_label(lbl),
            "source": "observed_train_masks_plus_depth_only",
            "cloud": str(clouds_dir / f"{iid}.npy"),
            "n_points": int(len(pts)),
            "n_train_views": int(len(inst_views[iid])),
            "lo": [round(float(x), 3) for x in lo],
            "hi": [round(float(x), 3) for x in hi],
            "size": [round(float(x), 3) for x in sz],
            "center": [round(float(x), 3) for x in (lo + hi) / 2.0],
            "srgb": med_srgb,
            "z_band_005_995": [round(float(z_q[0]), 4), round(float(z_q[1]), 4)],
            "views": sorted(inst_views[iid], key=lambda r: -r["pixels"])[:12],
        })

    wr(out / "obs_anchors.json", {
        "scene": args.scene.name,
        "provenance": "Computed exclusively from shared training 2D masks + shared training GT depth + training DSLR RGB. Zero GT 3D mesh or GT 3D bbox used.",
        "room_bounds": [lo_r, hi_r],
        "anchors": anchors,
    })

    def mode_peaks(vals, step=0.10):
        bins = np.arange(np.percentile(vals, 0.2) - step, np.percentile(vals, 99.8) + 2 * step, step)
        hh, ee = np.histogram(vals, bins=bins)
        return sorted([round(float((ee[k] + ee[k + 1]) / 2.0), 2) for k in np.argsort(hh)[-7:]])

    wr(out / "room_depth_summary.json", {
        "scene": args.scene.name,
        "provenance": "Shared training depth only (no GT 3D mesh).",
        "bounds_m": [lo_r, hi_r],
        "plane_peaks_xyz_m": [mode_peaks(room_pts[:, k]) for k in range(3)],
        "n_train_cameras": len(cameras),
    })

    # Build shared mask-overlay contact boards for equal-footing visual access (Pure Astra + Hybrid)
    poses = {f: np.asarray(c["c2w"]) for f, c in cameras.items()}
    picked = fps_frames(list(cameras.keys()), poses, args.board_views)
    for bi in range(0, len(picked), 6):
        chunk = picked[bi : bi + 6]
        canvas = Image.new("RGB", (1200, len(chunk) * 220), "#1f2226")
        dr = ImageDraw.Draw(canvas)
        for row_i, f in enumerate(chunk):
            cam = cameras[f]
            pic = Image.open(cam["file_path"]).convert("RGB")
            priv = Image.open(cam["privacy_mask"]).convert("L")
            pic = Image.composite(pic, Image.new("RGB", pic.size, (80, 80, 80)), priv)
            pic_s = pic.resize((590, 196), Image.Resampling.LANCZOS)
            owner = np.asarray(Image.open(out / "masks" / f"{f}.png"))
            ov = make_overlay(np.asarray(pic_s), owner, id_labels)
            canvas.paste(pic_s, (4, row_i * 220 + 20))
            canvas.paste(ov, (604, row_i * 220 + 20))
            dr.text((6, row_i * 220 + 3), f"{f}  DSLR (left) | Shared 2D Instance Masks (right)", fill="white")
        canvas.save(out / "mask_boards" / f"board_{bi // 6}.jpg", quality=90)

    # Save best-view RGB crop per instance for equal-footing Pure Astra / review inspection
    for iid, (_, f, roi, rw, rh) in inst_best_crop.items():
        cam = cameras[f]
        pic = Image.open(cam["file_path"]).convert("RGB")
        sx, sy = pic.width / float(rw), pic.height / float(rh)
        l, t, r, b = roi
        pad = max(12, round(0.35 * max(r - l, b - t)))
        box = (
            max(0, int(round((l - pad) * sx))),
            max(0, int(round((t - pad) * sy))),
            min(pic.width, int(round((r + pad) * sx))),
            min(pic.height, int(round((b + pad) * sy))),
        )
        crop = pic.crop(box)
        crop.thumbnail((320, 320))
        crop.save(out / "instance_crops" / f"{iid:04d}_{f}.jpg", quality=92)

    wr(out / "cameras.json", cameras)
    wr(out / "manifest.json", {
        "scene": args.scene.name,
        "equal_footing_contract": True,
        "gt_3d_mesh_used": False,
        "gt_3d_bbox_used": False,
        "shared_inputs": [
            "cameras.json (train split only)",
            "masks/{frame}.png (shared 2D instance masks, ID+1)",
            "depth/{frame}-z.png (shared training GT metric depth, mm)",
            "obs_anchors.json (observed 3D point-cloud stats from masks+depth only)",
            "room_depth_summary.json + depth_maps.jpg",
            "mask_boards/board_*.jpg + instance_crops/",
        ],
        "n_instances": len(anchors),
        "n_train_cameras": len(cameras),
    })
    print(f"Prepared equal-footing shared inputs for {args.scene.name}: {len(cameras)} train views, {len(anchors)} observed instances -> {out}")


if __name__ == "__main__":
    main()
