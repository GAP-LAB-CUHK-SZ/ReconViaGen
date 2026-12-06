"""Rank surfaces by their share of whole-view RGB error on the fixed training split."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image


def rank_surfaces(inputs, renders):
    def read(name):
        return json.loads((inputs / name).read_text())

    cameras = read("train_cameras.json")
    frames = read("eval_splits.json")["full48"]
    if not frames or len(set(frames)) != len(frames):
        raise ValueError("The full-room training split requires distinct frames")
    names = {a["id"]: a["label"] for a in read("obs_anchors.json")["anchors"]}
    errors = defaultdict(float)
    coverage = defaultdict(float)
    evidence = defaultdict(dict)
    for frame in frames:
        camera = cameras[frame]
        with Image.open(renders / (frame + ".png")) as image:
            prediction = np.array(image.convert("RGB"), dtype=np.float32)
            size = image.size
        with Image.open(inputs / camera["image_path"]) as image:
            reference = np.array(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
        with Image.open(inputs / camera["mask_path"]) as image:
            ids = np.array(image.resize(size, Image.Resampling.NEAREST), dtype=np.int32)
        valid = reference.max(axis=2) > 2
        if not valid.any():
            raise ValueError(f"No valid training pixels in {frame}")
        squared_error = np.square(reference[valid] - prediction[valid]).mean(axis=1)
        # A fractional reduction in a frame's MSE gives the same PSNR change
        # regardless of its initial MSE. Give each camera equal weight.
        count = np.bincount(ids[valid])
        by_id = np.bincount(ids[valid], weights=squared_error)
        frame_error = max(float(by_id.sum()), np.finfo(float).tiny)
        for mask_id in np.flatnonzero(count):
            instance = int(mask_id) - 1
            share = float(by_id[mask_id] / frame_error)
            errors[instance] += share
            coverage[instance] += float(count[mask_id] / count.sum())
            evidence[instance][frame] = share
    labels = defaultdict(list)
    for instance in errors:
        labels[names.get(instance, "unlabelled")].append(instance)
    surfaces = []
    for label, instances in labels.items():
        ranked = sorted(instances, key=lambda i: (-errors[i], i))
        views = defaultdict(float)
        for instance in ranked:
            for frame, share in evidence[instance].items():
                views[frame] += share
        surfaces.append(dict(label=label,
                             error_share=sum(errors[i] for i in ranked) / len(frames),
                             pixel_share=sum(coverage[i] for i in ranked) / len(frames),
                             leading_instances=ranked[:5],
                             witness_frames=sorted(views, key=lambda f: (-views[f], f))[:3]))
    return dict(frames=len(frames),
                surfaces=sorted(surfaces, key=lambda row: (-row["error_share"], row["label"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("renders", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(rank_surfaces(args.inputs, args.renders), indent=2) + "\n")
