"""Create SAM3 positive/negative prompts from calibrated, privacy-filtered scan projections."""

import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, find_objects
from audit_desks import read
from mask_review import ChairHeights


def clicks(mask, count):
    score = distance_transform_edt(mask)
    yy, xx = np.indices(mask.shape)
    result = []
    for _ in range(count):
        y, x = np.unravel_index(score.argmax(), score.shape)
        if score[y, x] < 1:
            break
        result.append([int(x), int(y)])
        score *= np.minimum(
            1, np.hypot(yy - y, xx - x) / max(3, 0.5 * np.sqrt(mask.sum()))
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", required=True, type=Path)
    p.add_argument("--projection", required=True, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--views",
        type=int,
        help="Optional pilot limit per instance; default all available training views",
    )
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--skip-coverage", type=Path, action="append", default=[],
                   help="Prepare remaining object/views after an earlier coverage.json. Repeat for multiple batches.")
    a = p.parse_args()
    audit = read(a.audit)
    raw = Path(audit["scene"])
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "points").mkdir()
    target = {
        r["id"]: r
        for r in audit["instances"]
        if r["next_step"] == "discover_or_repair_masks"
        and (a.ids is None or r["id"] in a.ids)
    }
    cal = read(raw / "dslr/nerfstudio/transforms_undistorted.json")
    frames = cal["frames"]
    split_path = raw / "dslr/train_test_lists.json"
    train = None
    if split_path.is_file():
        split = read(split_path)
        train = {Path(f).stem for f in split["train"]} - {Path(f).stem for f in split["test"]}
    skipped = {i: set() for i in target}
    for prior in a.skip_coverage:
        for key, names in read(prior).items():
            if int(key) in target:
                skipped[int(key)].update(names)
    search = {"searched_train_frames": [], "missing_projections": [], "instances": {}}
    heights = (
        ChairHeights(a.projection.parent)
        if any("chair" in r["label"].lower() for r in target.values())
        else None
    )
    available = {k: [] for k in target}
    max_id = max([int(r["id"]) for r in audit["instances"]] + [0])
    for c in frames:
        name = Path(c["file_path"]).stem
        path = a.projection / (name + ".png")
        if c.get("is_bad") or (train is not None and name not in train):
            continue
        if not path.is_file():
            search["missing_projections"].append(name)
            continue
        search["searched_train_frames"].append(name)
        with Image.open(path) as im:
            owner = np.asarray(im)
        if max_id + 1 > np.iinfo(owner.dtype).max:
            raise ValueError(
                "Instance IDs exceed label raster capacity; reproject with uint16"
            )
        slices = find_objects(owner)
        for i in target:
            sl = slices[i] if i < len(slices) else None
            if not sl:
                continue
            y, x = sl
            area = np.sum(owner[sl] == i + 1)
            if area >= 12 and min(y.stop - y.start, x.stop - x.start) >= 3:
                available[i].append((c, area, [x.start, y.start, x.stop, y.stop]))
    work = []
    coverage = {}
    for i, rows in available.items():
        visible = [Path(row[0]["file_path"]).stem for row in rows]
        search["instances"][str(i)] = {"visible": visible,
                                      "previously_prompted": sorted(skipped[i].intersection(visible))}
        rows = [row for row in rows if Path(row[0]["file_path"]).stem not in skipped[i]]
        selected = []
        rows = sorted(rows, key=lambda x: -x[1])
        if a.views and rows:
            selected.append(rows.pop(0))
            while rows and len(selected) < a.views:

                def score(row):
                    xyz = np.array(row[0]["transform_matrix"])[:3, 3]
                    sep = min(
                        np.linalg.norm(xyz - np.array(v[0]["transform_matrix"])[:3, 3])
                        for v in selected
                    )
                    return np.sqrt(row[1]) * min(1, sep / 0.4)

                selected.append(
                    rows.pop(max(range(len(rows)), key=lambda idx: score(rows[idx])))
                )
        else:
            selected = rows
        coverage[str(i)] = []
        for c, _, bounds in selected:
            name = Path(c["file_path"]).stem
            key = f"{raw.name}_{i:04}_{name}"
            folder = root / key
            folder.mkdir()
            with (
                Image.open(a.projection / (name + ".png")) as im,
                Image.open(
                    raw / "dslr/resized_undistorted_images" / c["file_path"]
                ) as pic,
            ):
                left, t, r, b = bounds
                pad = max(12, round(0.55 * max(r - left, b - t)))
                box = [
                    max(0, left - pad),
                    max(0, t - pad),
                    min(im.width, r + pad),
                    min(im.height, b + pad),
                ]
                scale = np.array([pic.width / im.width, pic.height / im.height] * 2)
                roi = np.rint(np.array(box) * scale).astype(int)
                crop = pic.convert("RGB").crop(roi)
                crop.save(folder / "rgb.png")
                visible = np.asarray(im) == i + 1
                pr = (
                    np.asarray(im.crop(box).resize(crop.size, Image.Resampling.NEAREST))
                    == i + 1
                )
                with Image.open(
                    raw / "dslr/resized_undistorted_masks" / (name + ".png")
                ) as v:
                    valid = (
                        np.asarray(
                            v.convert("L")
                            .resize(pic.size, Image.Resampling.NEAREST)
                            .crop(roi)
                        )
                        > 0
                    )
            m = pr & valid
            dist = distance_transform_edt(~m)
            pos = clicks(m, 3)
            if heights and "chair" in target[i]["label"].lower():
                with Image.open(a.projection / (name + "-z.png")) as dep:
                    zones = heights.parts(i, visible, np.asarray(dep) * 0.001, c, cal)
                pos = []
                for zone in zones.values():
                    component = np.asarray(
                        Image.fromarray(zone)
                        .crop(box)
                        .resize(crop.size, Image.Resampling.NEAREST)
                    )
                    pos.extend(clicks(component & m, 3))

            neg = clicks(
                valid & (dist >= 2) & (dist <= max(6, 0.25 * np.sqrt(m.sum()))), 4
            )
            if not pos or not neg:
                continue
            Image.fromarray(m).save(folder / "old.png")
            Image.fromarray(valid).save(folder / "valid.png")
            (root / "points" / (key + ".json")).write_text(
                json.dumps(dict(key=key, status="points", positive=pos, negative=neg))
            )
            work.append(
                dict(
                    key=key,
                    category=target[i]["label"],
                    rgb_crop=str(folder / "rgb.png"),
                    old_mask=str(folder / "old.png"),
                    valid_mask=str(folder / "valid.png"),
                    frame=name,
                    instance_id=i,
                    roi=roi.tolist(),
                )
            )
            coverage[str(i)].append(name)
    (root / "worklist.json").write_text(json.dumps(work, indent=1))
    (root / "coverage.json").write_text(json.dumps(coverage, indent=1))
    (root / "frame-search.json").write_text(json.dumps(search, indent=1))
    shutil.copy2(
        a.repo / "outputs/scannetpp_all_small/mask_repair/predict_sam.py",
        root / "predict_sam.py",
    )
    print(len(work), "mask prompts", len(coverage), "IDs")


if __name__ == "__main__":
    main()
