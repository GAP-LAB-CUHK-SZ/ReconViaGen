"""Run in Blender background mode on the saved room, passing -- OUTPUT.json."""
import json
import sys
from pathlib import Path

import bpy


def read_native(scene):
    lights = {}
    baked_objects = {}
    for obj in scene.objects:
        if obj.hide_render:
            continue
        if obj.type == "LIGHT":
            lights[obj.name] = {"type": obj.data.type, "power_w": obj.data.energy}
        if obj.type == "MESH" and obj.get("appearance_source") == "occlusion-checked multi-view albedo":
            attribute = obj.data.color_attributes.active_color
            baked_objects[obj.name] = {
                "vertices_updated": int(obj["baked_vertices"]),
                "color_attribute": attribute.name if attribute else None,
            }
    files = [im for im in bpy.data.images if im.source == "FILE" and im.filepath]
    return {
        "scene": scene.get("scene_id"),
        "view_transform": scene.view_settings.view_transform,
        "exposure": scene.view_settings.exposure,
        "lights": lights,
        "packed_images": sum(bool(im.packed_file) for im in files),
        "external_images": [im.filepath for im in files if not im.packed_file],
        "baked_objects": baked_objects,
    }


if __name__ == "__main__":
    (output,) = sys.argv[sys.argv.index("--") + 1:]
    Path(output).write_text(json.dumps(read_native(bpy.context.scene), indent=2))
