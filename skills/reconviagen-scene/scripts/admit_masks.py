"""Convert SAM3 proposals that pass point, depth and ownership checks into fusion observations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from audit_desks import read
from mask_review import ChairHeights, compare_visible


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ["audit", "work", "projection", "out"]:
        p.add_argument("--" + n, required=True, type=Path)
    a = p.parse_args()
    audit = read(a.audit)
    raw = Path(audit["scene"])
    out = a.out.resolve()
    work = read(a.work / "worklist.json")
    props = {r["key"]: read(a.work / "proposals" / (r["key"] + ".json")) for r in work}
    out.mkdir(exist_ok=False, parents=True)
    (out / "masks").mkdir()
    (out / "projection").symlink_to(a.projection.resolve(), target_is_directory=True)
    cal = read(raw / "dslr/nerfstudio/transforms_undistorted.json")
    cams = {Path(v["file_path"]).stem: v for v in cal["frames"] if not v.get("is_bad")}
    T = np.array(read(Path(audit["reference"]))["local_from_scan"])
    swap = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    byframe = defaultdict(list)
    byid = defaultdict(list)
    summary = []
    for r in work:
        byframe[r["frame"]].append(r)
    heights = (
        ChairHeights(a.projection.parent)
        if any("chair" in r["category"].lower() for r in work)
        else None
    )
    for f, rows in byframe.items():
        cam = cams[f]
        with (
            Image.open(
                raw / "dslr/resized_undistorted_images" / cam["file_path"]
            ) as im,
            Image.open(a.projection / (f + "-z.png")) as image,
        ):
            z = np.array(image) * 0.001
            sx, sy = im.width / image.width, im.height / image.height
        with Image.open(a.projection / (f + ".png")) as im:
            owner = np.array(im)
        C = T @ swap @ cam["transform_matrix"] @ np.diag([1, -1, -1, 1])
        masks = {}
        receipts = {}
        for r in rows:
            i = r["instance_id"]
            key = str(i)
            prop = props[r["key"]]
            left, t, rr, b = np.rint(np.array(r["roi"]) / [sx, sy, sx, sy]).astype(int)
            receipt = dict(
                eligible=False,
                roi=list(map(int, [left, t, rr, b])),
                source="sam3",
                proposal=prop["status"],
            )
            receipts[key] = receipt
            if prop["status"] != "proposed":
                continue
            with Image.open(prop["mask"]) as im:
                mask = (
                    np.array(im.resize((rr - left, b - t), Image.Resampling.NEAREST))
                    > 0
                )
            masks[key] = mask
            visible = owner == i + 1
            parts = (
                heights.parts(i, visible, z, cam, cal)
                if heights and "chair" in r["category"].lower()
                else None
            )
            review = compare_visible(
                mask, receipt["roi"], f, key, visible, parts=parts, label=r["category"]
            )
            receipt["mask_review"] = review
            if review["decision"] != "pass":
                continue
            own = visible[t:b, left:rr]
            dep = z[t:b, left:rr]
            hit = mask & own & (dep > 0)
            # Use labelled interior hits to estimate target depth. Neighboring surfaces at similar depths
            # can survive ordinary depth tests; require the proposed region to remain anchored as well.
            if hit.sum() < 8 or hit.sum() < 0.45 * max(mask.sum(), 1):
                receipt["reason"] = "insufficient_owned_depth"
                continue
            mid = float(np.median(dep[hit]))
            band = max(0.012, float(4.5 * np.median(abs(dep[hit] - mid))))
            y, x = np.where(mask & (dep > 0) & (abs(dep - mid) <= band))
            if len(x) < 8:
                receipt["reason"] = "insufficient_surface_points"
                continue
            receipt["eligible"] = True
            take = np.random.default_rng(i).choice(
                len(x), min(650, len(x)), replace=False
            )
            xx = (x[take] + left + 0.5) * sx
            yy = (y[take] + t + 0.5) * sy
            zz = dep[y[take], x[take]]
            pts = (
                np.column_stack(
                    [
                        (xx - cal["cx"]) / cal["fl_x"],
                        (yy - cal["cy"]) / cal["fl_y"],
                        np.ones(len(zz)),
                    ]
                )
                * zz[:, None]
            )
            pts = (pts @ C[:3, :3].T + C[:3, 3]).astype("f4")
            byid[key].append(
                (
                    dict(
                        frame=f,
                        n=len(x),
                        roi=receipt["roi"],
                        depth_med=mid,
                        band=band,
                        source="sam3",
                    ),
                    pts,
                )
            )
        (out / "masks" / (f + ".json")).write_text(json.dumps(receipts))
        if masks:
            np.savez_compressed(out / "masks" / (f + ".npz"), **masks)
        summary.extend(dict(frame=f, id=k, **m) for k, m in receipts.items())
    for key, rows in byid.items():
        path = out / "observations" / key
        path.mkdir(exist_ok=True, parents=True)
        (path / "frames.json").write_text(json.dumps([r for r, _ in rows]))
        parts = [p for _, p in rows]
        np.savez_compressed(
            path / "cloud.npz",
            xyz=np.concatenate(parts),
            offsets=np.cumsum([0] + list(map(len, parts))),
        )
    (out / "admissions.json").write_text(json.dumps(summary, indent=1))
    print(len(summary), sum(r["eligible"] for r in summary), "admitted")


if __name__ == "__main__":
    main()
