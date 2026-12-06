"""Reopen a room in Blender, then reconcile reviewed instances with visible meshes."""
import argparse
import json
import sys
from pathlib import Path

import bpy


def visible_names(scene):
    layer = bpy.context.view_layer

    def collect(branch):
        if branch.exclude or branch.collection.hide_render:
            return set()
        names = {obj.name for obj in branch.collection.objects if obj.type == "MESH"
                 and not obj.hide_render and len(obj.data.polygons) > 0}
        for child in branch.children:
            names.update(collect(child))
        return names

    return collect(layer.layer_collection).intersection(scene.objects.keys())


def verify(manifest, names, photo_census=None):
    issues, assigned, ids = [], {}, set()
    expected = set(map(str, manifest.get("expected_ids", [])))
    if photo_census is not None:
        if photo_census["scene"] != manifest["scene"]:
            issues.append("Photographic census and release identify different scenes")
        photographed = [str(row["id"]) for row in photo_census["targets"]]
        if len(photographed) != len(set(photographed)):
            issues.append("Duplicate ID in the photographic census")
        expected.update(photographed)
    for row in manifest["items"]:
        key = str(row["id"])
        if key in ids:
            issues.append(f"{key}: duplicate instance entry")
        ids.add(key)
        chosen = row["decision"]
        installed = row["object_names"]
        fit, review = set(row["fit_frames"]), set(row["witness_frames"])
        if chosen not in ("keep", "accept", "omit"):
            issues.append(f"{key}: unknown decision {chosen}")
        if not row["reason"].strip() or fit & review:
            issues.append(f"{key}: missing decision reason or reused witness camera")
        extra_trials = names.intersection(row.get("candidate_names", [])) - set(installed)
        if extra_trials:
            issues.append(f"{key}: unselected trial meshes are still visible: {sorted(extra_trials)}")
        if chosen == "omit":
            if installed:
                issues.append(f"{key}: an omitted mesh is still installed")
            continue
        if not installed or not review:
            issues.append(f"{key}: missing mesh or witness")
        for obj in installed:
            if obj not in names:
                issues.append(f"{key}: {obj} is absent or hidden from render")
            if obj in assigned:
                issues.append(f"{key}: {obj} is already assigned to {assigned[obj]}")
            assigned[obj] = key
    for key in sorted(expected - ids):
        issues.append(f"{key}: photographed instance has no release decision")
    return issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--photo-census", type=Path,
                        help="Independent scene and targets list, including provisional IDs discovered in RGB")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    data = json.loads(args.manifest.read_text())
    if not data["items"]:
        raise ValueError("Empty recovery manifest")
    visible = visible_names(bpy.context.scene)
    census = json.loads(args.photo_census.read_text()) if args.photo_census else None
    issues = verify(data, visible, census)
    args.output.write_text(json.dumps({
        "scene": data["scene"], "blend": bpy.data.filepath, "items": len(data["items"]),
        "visible_mesh_count": len(visible), "issues": issues,
        "omitted": [row["id"] for row in data["items"] if row["decision"] == "omit"],
        "installed": {row["id"]: row["object_names"] for row in data["items"] if row["object_names"]},
    }, indent=2))
    if issues:
        raise ValueError("\n".join(issues))
