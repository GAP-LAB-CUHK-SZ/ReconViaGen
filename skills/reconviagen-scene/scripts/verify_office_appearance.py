"""Verify original-office appearance and native readback receipts for a sealed revision."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def verify(room, textures):
    seal = read(room / "seal.json")
    lighting = read(room / "office-light/light-choice.json")
    scores = lighting["validation"]
    presets = {"candidate", "soft", "contrast", "original", "dim", "lower"}
    if set(scores) != presets or scores[lighting["preset"]] != max(scores.values()):
        raise ValueError("Incomplete light trials or selected preset disagrees with scores")
    native = read(room / "blender-check.json")
    if not native["lights"] or native["external_images"]:
        raise ValueError("Native readback has missing lights or external image dependencies")
    accepted = set(read(textures / "accept.json"))
    metrics = read(textures / "tune-metrics.json")
    items = read(textures / "items.json")
    if accepted != {k for k, v in metrics.items() if v["accept"]} or not accepted <= items.keys():
        raise ValueError("Accepted vertex bakes disagree with tuning evidence")
    for key in accepted:
        if not (textures / "layers" / (key + ".npz")).is_file():
            raise FileNotFoundError("Missing vertex colors for " + key)
    if not (textures / "final.blend").is_file():
        raise FileNotFoundError("Missing final Blender file")
    return dict(assembly=seal["chosen"], light_preset=lighting["preset"],
                native_lights=len(native["lights"]), packed_images=native["packed_images"],
                bake_candidates=len(items), accepted_bakes=sorted(accepted, key=int))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room", type=Path)
    parser.add_argument("textures", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.room, args.textures), indent=2))
