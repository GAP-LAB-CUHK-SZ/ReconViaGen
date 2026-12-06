"""Review archived masks against full-frame visible instances or independent multiview RGB decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mask_review import ChairHeights, VERSION, approved, compare_visible, receipt


def read(path):
    return json.loads(path.read_bytes())


def image_review(picture, mask, roi, visible, path):
    # Include the full scene to expose a wrong object or a crop that excluded half the target.
    left, t, r, b = roi
    canvas = Image.new("L", picture.size)
    canvas.paste(Image.fromarray(mask.astype("uint8") * 255), (left, t))
    if visible is not None:
        ref = Image.fromarray(visible.astype("uint8") * 255)
        combined = np.asarray(canvas, dtype=bool) | visible
        box = Image.fromarray(combined).getbbox()
    else:
        box = roi
    box = box or roi
    pad = max(20, int(0.45 * max(box[2] - box[0], box[3] - box[1])))
    box = (
        max(0, box[0] - pad),
        max(0, box[1] - pad),
        min(picture.width, box[2] + pad),
        min(picture.height, box[3] + pad),
    )
    overlay = Image.composite(
        Image.blend(picture, Image.new("RGB", picture.size, "springgreen"), 0.45),
        picture,
        canvas,
    )
    context = picture.copy()
    ImageDraw.Draw(context).rectangle(box, outline="orange", width=2)
    tiles = [context, picture.crop(box), overlay.crop(box)]
    if visible is not None:
        tiles.append(
            Image.composite(
                Image.blend(
                    picture, Image.new("RGB", picture.size, "deepskyblue"), 0.45
                ),
                picture,
                ref,
            ).crop(box)
        )
    result = Image.new("RGB", (300 * len(tiles), 210), "#eee")
    for j, tile in enumerate(tiles):
        tile.thumbnail((296, 206))
        result.paste(
            tile, (300 * j + (300 - tile.width) // 2, (210 - tile.height) // 2)
        )
    result.save(path, quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("audit", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--owners", type=Path, help="Independent, depth-tested scan ID+1 PNGs"
    )
    parser.add_argument(
        "--id-map",
        type=Path,
        help="Explicit track to scan ID JSON, or empty for unassigned tracks",
    )
    parser.add_argument(
        "--scan-ids",
        action="store_true",
        help="Audit uses the original scan instance IDs",
    )
    parser.add_argument(
        "--decisions", type=Path, help="RGB review JSON keyed by mask digest"
    )
    parser.add_argument(
        "--reference-scene",
        type=Path,
        help="Annotated scene used for independent owner projections in a retrospective review",
    )
    parser.add_argument("--ids", nargs="+", type=int)
    args = parser.parse_args()
    if args.owners and not (args.id_map or args.scan_ids):
        parser.error("--owners requires --id-map or --scan-ids")
    decisions = read(args.decisions) if args.decisions else {}
    mapping = read(args.id_map) if args.id_map else {}
    audit = read(args.audit)
    scene = Path(audit["scene"])
    reference_scene = args.reference_scene or scene
    if reference_scene.name != scene.name:
        raise ValueError("Owner projections and input must refer to the same scene")
    cal = read(scene / "dslr/nerfstudio/transforms_undistorted.json")
    cameras = {Path(c["file_path"]).stem: c for c in cal["frames"] + cal["test_frames"]}
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cards = out / "frames"
    cards.mkdir(exist_ok=True)
    reports = []
    heights = None
    for obj in audit["instances"]:
        key = str(obj["id"])
        if args.ids and obj["id"] not in args.ids:
            continue
        refid = obj["id"] if args.scan_ids else mapping.get(key)
        for row in audit["frames"].get(key, []):
            frame = row["frame"]
            root = Path(row["evidence"])
            path = root / "masks" / (frame + ".json")
            meta = read(path).get(key, {})
            veto = meta.get("eligible") is not True or row.get("eligible") is False
            archive = path.with_suffix(".npz")
            mask = None
            if archive.is_file():
                with np.load(archive) as data:
                    if key in data:
                        mask = data[key].astype(bool)
            if mask is None or meta.get("roi") != row["roi"]:
                row["eligible"] = False
                reports.append(
                    dict(
                        id=key,
                        frame=frame,
                        split=row["split"],
                        file=None,
                        decision="reject",
                        reason="missing_mask_or_mismatched_roi",
                    )
                )
                continue
            roi = row["roi"]
            depth = root / "projection" / (frame + "-z.png")
            with Image.open(depth) as im:
                z = np.asarray(im) * 0.001
            cam = cameras[frame]
            im = Image.open(
                scene / "dslr/resized_undistorted_images" / cam["file_path"]
            ).convert("RGB")
            privacy = Image.open(
                scene / "dslr/resized_undistorted_masks" / (frame + ".png")
            ).convert("L")
            picture = Image.composite(im, Image.new("RGB", im.size), privacy).resize(
                (z.shape[1], z.shape[0])
            )
            owners = args.owners / (frame + ".png") if args.owners else None
            visible = None
            if owners and refid is not None and owners.is_file():
                with Image.open(owners) as im:
                    visible = np.asarray(im) == int(refid) + 1
                if visible.shape != z.shape:
                    raise ValueError(f"Different depth/owner raster for {frame}")
                parts = None
                if "chair" in obj["label"].lower():
                    if heights is None:
                        heights = ChairHeights(args.owners.parent if args.owners else None)
                    parts = heights.parts(int(refid), visible, z, cam, cal)
                review = compare_visible(
                    mask, roi, frame, key, visible, label=obj["label"], parts=parts
                )
            elif approved(row.get("mask_review"), mask, roi, frame, key):
                review = row["mask_review"]
            elif approved(meta.get("mask_review"), mask, roi, frame, key):
                review = meta["mask_review"]
            else:
                review = receipt(
                    mask, roi, frame, key, "review", "independent_rgb_review_needed"
                )
            visual = decisions.get(review["sha256"])
            if visual:
                outcome = visual["decision"]
                if outcome not in ("pass", "reject", "review") or not visual.get(
                    "reason"
                ):
                    raise ValueError(
                        "Supply a review decision and concrete visual evidence"
                    )
                others = set(visual.get("corroborating_frames", [])) - {frame}
                same_split = {
                    v["frame"]
                    for v in audit["frames"][key]
                    if v["split"] == row["split"]
                }
                if outcome == "pass" and (
                    not others.intersection(same_split)
                    or not all(
                        visual.get(k) is True
                        for k in (
                            "identity",
                            "visible_parts_complete",
                            "neighbors_excluded",
                        )
                    )
                ):
                    raise ValueError(
                        "Visual passes require complete visible parts and an independent same-split camera"
                    )
                review = dict(
                    review,
                    decision=outcome,
                    reason=visual["reason"],
                    visual=visual,
                    projection_decision=review["decision"],
                )
            if (
                obj["label"].lower()
                in {"glass", "clear cup", "wine glass", "transparent cup"}
                and visible is None
                and review["decision"] == "pass"
                and not (visual or {}).get("target_depth_evidence")
            ):
                review = dict(
                    review,
                    decision="review",
                    outline_decision="pass",
                    reason="transparent_surface_depth_unverified",
                )
            if veto:
                row["eligible"] = False
                prior = meta.get("mask_review") or {}
                review = dict(
                    review,
                    decision="reject",
                    reason=meta.get("reason")
                    or prior.get("reason")
                    or "previously_ineligible",
                )
            row["mask_review"] = review
            file = cards / f"{key}-{frame}.jpg"
            image_review(picture, mask, roi, visible, file)
            reports.append(
                dict(id=key, frame=frame, split=row["split"], file=str(file), **review)
            )
        valid = [
            r
            for r in audit["frames"].get(key, [])
            if r.get("mask_review", {}).get("decision") == "pass"
            and r.get("eligible") is not False
        ]
        obj["eligible_train"] = sum(r["split"] == "frames" for r in valid)
        obj["eligible_test"] = sum(r["split"] == "test_frames" for r in valid)
        if obj["state"] != "installed":
            obj["next_step"] = (
                "prepare_model_inputs"
                if obj["eligible_train"] >= 2
                else "discover_or_repair_masks"
            )
    if args.ids:
        audit["instances"] = [r for r in audit["instances"] if r["id"] in args.ids]
        audit["frames"] = {
            str(o["id"]): audit["frames"].get(str(o["id"]), [])
            for o in audit["instances"]
        }
    (out / "reviews.json").write_text(json.dumps(reports, indent=1))
    (out / "reviewed-audit.json").write_text(json.dumps(audit, indent=1))
    print(
        VERSION,
        len(reports),
        "reviewed",
        sum(r["decision"] == "pass" for r in reports),
        "passed",
    )


if __name__ == "__main__":
    main()
