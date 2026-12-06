"""Blender helper for generic multi-view delighting vertex albedo projection & surface color calibration.

Subcommands (after `--`):
  stage <room_dir> <work_dir>
      Exports all visible `inhouse/` foreground meshes (world v/f/rgb) + all visible Astra meshes
      (world v/f + obj/mat ids), computes OCIO inverse display-view LUT (`inverse.npy`), and saves
      `neutral.blend` (where `inhouse/` meshes get Neutral 0.35 material for delighting).
  render <samples> <cam_json_1> <out_dir_1> [<cam_json_2> <out_dir_2> ...]
      Renders camera splits on GPU Cycles in a single Blender open.
  apply_fg <work_dir> <mode:all|accepted> <out_blend>
      Applies baked vertex albedo (`layers/{id}.npz`) to selected `inhouse/` objects.
  apply_surfaces <work_dir> <mode:mat_only|mat_and_spatial> <out_blend>
      Applies calibrated per-material RGB gains (`surface_mat_gains.json`) and optionally smooth
      low-frequency 2D spatial surface gain maps (`surface_maps.json`, packed 16-bit PNGs) onto
      Astra materials' Principled BSDF Base Color while preserving procedural textures.
"""
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

args = sys.argv[sys.argv.index("--") + 1 :]
cmd = args[0]


def rd(p):
    return json.loads(Path(p).read_bytes())


def wr(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2))


def configure_cycles(samples=24):
    sc = bpy.context.scene
    if not sc.camera:
        cd = bpy.data.cameras.new("eval_cam")
        sc.camera = bpy.data.objects.new("eval_cam", cd)
        sc.collection.objects.link(sc.camera)
    sc.camera.animation_data_clear()
    sc.camera.data.animation_data_clear()
    sc.render.engine = "CYCLES"
    sc.cycles.samples = int(samples)
    sc.cycles.use_denoising = True
    sc.render.use_persistent_data = True
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    try:
        pref = bpy.context.preferences.addons["cycles"].preferences
        pref.compute_device_type = "CUDA"
        pref.refresh_devices()
        for dev in pref.devices:
            dev.use = dev.type == "CUDA"
        sc.cycles.device = "GPU" if any(d.use for d in pref.devices) else "CPU"
    except (RuntimeError, TypeError):
        sc.cycles.device = "CPU"
    return sc


def cmd_stage(work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    sc = bpy.context.scene

    # 1. Compute exact OCIO inverse display->linear LUT for current color management & exposure
    import PyOpenColorIO as ocio

    cfg_path = Path(bpy.utils.resource_path("LOCAL")) / "datafiles/colormanagement/config.ocio"
    config = ocio.Config.CreateFromFile(str(cfg_path))
    t = ocio.DisplayViewTransform(
        src="Linear Rec.709",
        display=sc.display_settings.display_device,
        view=sc.view_settings.view_transform,
    )
    t.setDirection(ocio.TRANSFORM_DIR_INVERSE)
    lin = np.stack(np.meshgrid(*[np.linspace(0.0, 1.0, 65, dtype="f4")] * 3, indexing="ij"), -1)
    config.getProcessor(t).getDefaultCPUProcessor().applyRGB(lin.reshape(-1, 3))
    exposure = float(sc.view_settings.exposure)
    np.save(work_dir / "inverse.npy", lin / (2.0 ** exposure))

    # 2. Export all visible in-house foreground meshes in exact installed world coordinates
    fg_dir = work_dir / "fg_meshes"
    fg_dir.mkdir(exist_ok=True)
    fg_items = {}
    depsgraph = bpy.context.evaluated_depsgraph_get()

    all_v = []
    all_f = []
    all_mat_idx = []
    all_obj_idx = []
    v_offset = 0
    mat_meta = {}
    mat_name_to_id = {}
    obj_names = []

    def get_mat_id(mat):
        if mat is None:
            return 0
        if mat.name not in mat_name_to_id:
            mid = len(mat_name_to_id) + 1
            mat_name_to_id[mat.name] = mid
            bsdf = None
            if mat.use_nodes and mat.node_tree:
                for n in mat.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED":
                        bsdf = n
                        break
            emit = 0.0
            trans = 0.0
            alpha = 1.0
            metal = 0.0
            if bsdf is not None:
                if "Emission Strength" in bsdf.inputs:
                    emit = float(bsdf.inputs["Emission Strength"].default_value)
                if "Transmission Weight" in bsdf.inputs:
                    trans = float(bsdf.inputs["Transmission Weight"].default_value)
                if "Alpha" in bsdf.inputs:
                    alpha = float(bsdf.inputs["Alpha"].default_value)
                if "Metallic" in bsdf.inputs:
                    metal = float(bsdf.inputs["Metallic"].default_value)
            mat_meta[str(mid)] = {
                "name": mat.name,
                "has_bsdf": bsdf is not None,
                "emission": emit,
                "transmission": trans,
                "alpha": alpha,
                "metallic": metal,
                "is_inhouse": mat.name == "InHouse_VertexColor",
            }
        return mat_name_to_id[mat.name]

    for o in sc.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        T = np.asarray(o.matrix_world, dtype=np.float64)
        oid_scene = len(obj_names) + 1
        obj_names.append(o.name)

        # In-house dense foreground mesh with vertex color attribute
        if o.name.startswith("inhouse/") and o.get("instance_id") is not None:
            m = o.data
            ca = m.color_attributes.get("Color") or m.color_attributes.active_color
            if ca and ca.domain == "POINT" and len(m.vertices) >= 50:
                v = np.empty((len(m.vertices), 3), dtype=np.float32)
                m.vertices.foreach_get("co", v.ravel())
                vw = (v.astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
                m.calc_loop_triangles()
                f = np.empty((len(m.loop_triangles), 3), dtype=np.int32)
                m.loop_triangles.foreach_get("vertices", f.ravel())
                c = np.empty((len(v), 4), dtype=np.float32)
                ca.data.foreach_get("color_srgb", c.ravel())
                rgb = np.rint(255.0 * np.clip(c[:, :3], 0.0, 1.0)).astype(np.uint8)
                iid = int(o["instance_id"])
                np.savez_compressed(fg_dir / f"{iid}.npz", v=vw, f=f, rgb=rgb)
                fg_items[str(iid)] = {
                    "id": iid,
                    "name": o.name,
                    "layer": ca.name,
                    "vertices": int(len(vw)),
                    "category": str(o.get("category", "")),
                }
                # Also add to full-scene raycast mesh (tagged as inhouse material)
                mid = get_mat_id(m.materials[0] if len(m.materials) else None)
                all_v.append(vw)
                all_f.append(f + v_offset)
                all_mat_idx.append(np.full(len(f), mid, dtype=np.int32))
                all_obj_idx.append(np.full(len(f), oid_scene, dtype=np.int32))
                v_offset += len(vw)
                continue

        # Astra / architectural / furniture mesh (evaluated with modifiers)
        eo = o.evaluated_get(depsgraph)
        me = eo.to_mesh()
        if len(me.vertices) > 0 and len(me.polygons) > 0:
            v = np.empty((len(me.vertices), 3), dtype=np.float32)
            me.vertices.foreach_get("co", v.ravel())
            vw = (v.astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
            me.calc_loop_triangles()
            f = np.empty((len(me.loop_triangles), 3), dtype=np.int32)
            me.loop_triangles.foreach_get("vertices", f.ravel())
            pmi = np.empty(len(me.loop_triangles), dtype=np.int32)
            me.loop_triangles.foreach_get("material_index", pmi)
            slot_to_mid = [
                get_mat_id(o.material_slots[s].material) if s < len(o.material_slots) else 0
                for s in range(max(len(o.material_slots), 1))
            ]
            slot_arr = np.asarray(slot_to_mid, dtype=np.int32)
            tri_mid = slot_arr[np.clip(pmi, 0, len(slot_arr) - 1)]
            all_v.append(vw)
            all_f.append(f + v_offset)
            all_mat_idx.append(tri_mid)
            all_obj_idx.append(np.full(len(f), oid_scene, dtype=np.int32))
            v_offset += len(vw)
        eo.to_mesh_clear()

    wr(work_dir / "fg_items.json", fg_items)
    wr(
        work_dir / "scene_meta.json",
        {
            "materials": mat_meta,
            "objects": {str(i + 1): n for i, n in enumerate(obj_names)},
            "view_transform": sc.view_settings.view_transform,
            "exposure": exposure,
        },
    )
    if all_v:
        np.savez_compressed(
            work_dir / "scene_raycast.npz",
            v=np.concatenate(all_v, axis=0),
            f=np.concatenate(all_f, axis=0),
            mat_idx=np.concatenate(all_mat_idx, axis=0),
            obj_idx=np.concatenate(all_obj_idx, axis=0),
        )

    # 3. Save neutral.blend where all in-house foreground meshes have Neutral 0.35 diffuse material
    neutral = bpy.data.materials.new("Neutral_0.35_Delight")
    neutral.use_nodes = True
    bsdf = neutral.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.35, 0.35, 0.35, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.78
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.14
    for row in fg_items.values():
        o = sc.objects[row["name"]]
        o.data.materials.clear()
        o.data.materials.append(neutral)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(work_dir / "neutral.blend"), compress=True)
    print(
        f"[stage] Exported {len(fg_items)} in-house foregrounds, {len(mat_meta)} materials, "
        f"{v_offset} total raycast verts -> {work_dir / 'neutral.blend'}",
        flush=True,
    )


def cmd_render(samples: int, pairs):
    sc = configure_cycles(samples)
    for cam_json, out_dir in pairs:
        out_dir.mkdir(parents=True, exist_ok=True)
        cams = rd(cam_json)
        for c in cams:
            k = c["K"]
            w, h = int(c["width"]), int(c["height"])
            fx, fy = float(k[0][0]), float(k[1][1])
            cam_obj = sc.camera
            cam_obj.matrix_world = Matrix(c["c2w"]) @ Matrix.Diagonal((1, -1, -1, 1))
            cd = cam_obj.data
            cd.type = "PERSP"
            cd.sensor_fit = "HORIZONTAL"
            cd.sensor_width = 36.0
            cd.lens = 36.0 * fx / w
            cd.shift_x = (w / 2.0 - float(k[0][2])) / w
            cd.shift_y = (float(k[1][2]) - h / 2.0) * fx / fy / w
            cd.clip_start = 0.01
            cd.clip_end = 200.0
            sc.render.pixel_aspect_x = max(1.0, fy / fx)
            sc.render.pixel_aspect_y = max(1.0, fx / fy)
            sc.render.resolution_x = w
            sc.render.resolution_y = h
            sc.render.resolution_percentage = 100
            sc.render.filepath = str(out_dir / f"{c['frame']}.png")
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            with (out_dir / "timing.jsonl").open("a") as fh:
                fh.write(json.dumps({"frame": c["frame"], "device": sc.cycles.device, "s": round(time.time() - t0, 3)}) + "\n")


def cmd_apply_fg(work_dir: Path, mode: str, out_blend: Path):
    fg_items = rd(work_dir / "fg_items.json")
    if mode == "all":
        cov = rd(work_dir / "bake_coverage.json")
        selected = {str(r["id"]) for r in cov if r.get("observed", 0) > 0}
    else:
        choice = rd(work_dir / "bake_choice.json")
        selected = {str(i) for i in choice.get("accepted", [])}

    sc = bpy.context.scene
    # Tune InHouse_VertexColor to matte low-specular dielectric so dark screens/beanbags/chairs stay deep & faithful
    inhouse_mat = bpy.data.materials.get("InHouse_VertexColor")
    if inhouse_mat and inhouse_mat.use_nodes and inhouse_mat.node_tree:
        for n in inhouse_mat.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                n.inputs["Roughness"].default_value = 0.78
                if "Specular IOR Level" in n.inputs:
                    n.inputs["Specular IOR Level"].default_value = 0.14
    applied = 0
    for sid in sorted(selected, key=int):
        if sid not in fg_items:
            continue
        row = fg_items[sid]
        o = sc.objects.get(row["name"])
        if o is None or o.type != "MESH":
            continue
        lay = o.data.color_attributes.get(row["layer"]) or o.data.color_attributes.active_color
        if lay is None:
            continue
        rgb = np.load(work_dir / "layers" / f"{sid}.npz")["c"]
        if len(rgb) != len(lay.data):
            continue
        arr = np.column_stack([rgb.astype(np.float32) / 255.0, np.ones(len(rgb), dtype=np.float32)])
        lay.data.foreach_set("color_srgb", arr.ravel())
        o["appearance_source"] = "Multiview neutral-light calibrated vertex albedo"
        applied += 1

    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f"[apply_fg:{mode}] Applied baked vertex albedo to {applied} objects -> {out_blend}", flush=True)


def multiply_bsdf_base_color_scalar(mat, gain_rgb):
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False
    nt = mat.node_tree
    bsdfs = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]
    if not bsdfs:
        return False
    for bsdf in bsdfs:
        col = bsdf.inputs["Base Color"]
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = "MULTIPLY"
        mul.label = "Calibrated_RGB_Gain"
        if col.is_linked:
            src_sock = col.links[0].from_socket
            nt.links.remove(col.links[0])
            nt.links.new(src_sock, mul.inputs[0])
        else:
            mul.inputs[0].default_value = tuple(col.default_value[:3])
        mul.inputs[1].default_value = tuple(float(x) for x in gain_rgb)
        clamp = nt.nodes.new("ShaderNodeVectorMath")
        clamp.operation = "MINIMUM"
        clamp.inputs[1].default_value = (1.0, 1.0, 1.0)
        nt.links.new(mul.outputs["Vector"], clamp.inputs[0])
        nt.links.new(clamp.outputs["Vector"], col)
    return True


def attach_spatial_gain_map(mat, desc):
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False
    nt = mat.node_tree
    bsdfs = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]
    if not bsdfs:
        return False
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    uv = nt.nodes.new("ShaderNodeCombineXYZ")
    for axis in range(2):
        dot = nt.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        nt.links.new(geom.outputs["Position"], dot.inputs[0])
        dot.inputs[1].default_value = tuple(float(x) for x in desc["axes"][axis])
        add = nt.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        add.inputs[1].default_value = float(desc["add"][axis])
        nt.links.new(dot.outputs["Value"], add.inputs[0])
        nt.links.new(add.outputs["Value"], uv.inputs[axis])
    img = bpy.data.images.load(desc["path"], check_existing=True)
    img.colorspace_settings.name = "Non-Color"
    if not img.packed_file:
        img.pack()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "EXTEND"
    nt.links.new(uv.outputs["Vector"], tex.inputs["Vector"])
    amp = nt.nodes.new("ShaderNodeVectorMath")
    amp.operation = "SCALE"
    amp.inputs["Scale"].default_value = 2.0
    nt.links.new(tex.outputs["Color"], amp.inputs[0])

    for bsdf in bsdfs:
        col = bsdf.inputs["Base Color"]
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = "MULTIPLY"
        mul.label = "Spatial_Surface_Gain"
        if col.is_linked:
            src_sock = col.links[0].from_socket
            nt.links.remove(col.links[0])
            nt.links.new(src_sock, mul.inputs[0])
        else:
            mul.inputs[0].default_value = tuple(col.default_value[:3])
        nt.links.new(amp.outputs["Vector"], mul.inputs[1])
        clamp = nt.nodes.new("ShaderNodeVectorMath")
        clamp.operation = "MINIMUM"
        clamp.inputs[1].default_value = (1.0, 1.0, 1.0)
        nt.links.new(mul.outputs["Vector"], clamp.inputs[0])
        nt.links.new(clamp.outputs["Vector"], col)
    return True


def cmd_apply_surfaces(work_dir: Path, mode: str, out_blend: Path):
    mat_gains = rd(work_dir / "surface_mat_gains.json")
    n_mat = 0
    for mat_name, rec in mat_gains.items():
        mat = bpy.data.materials.get(mat_name)
        if mat is not None and multiply_bsdf_base_color_scalar(mat, rec["gain"]):
            n_mat += 1

    n_sp = 0
    if mode == "mat_and_spatial" and (work_dir / "surface_maps.json").exists():
        maps = rd(work_dir / "surface_maps.json")
        cache = {}
        for ob in bpy.context.scene.objects:
            if ob.type != "MESH" or ob.hide_render or ob.name not in maps:
                continue
            desc = maps[ob.name]
            for slot in ob.material_slots:
                old = slot.material
                if old is None or not old.use_nodes or old.node_tree is None:
                    continue
                if not any(n.type == "BSDF_PRINCIPLED" for n in old.node_tree.nodes):
                    continue
                key = (ob.name, old.name)
                if key not in cache:
                    copied = old.copy()
                    copied.name = f"{old.name}__sp_{ob.name[:24]}"
                    attach_spatial_gain_map(copied, desc)
                    cache[key] = copied
                slot.link = "OBJECT"
                slot.material = cache[key]
                n_sp += 1

    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(
        f"[apply_surfaces:{mode}] Calibrated {n_mat} materials, {n_sp} spatial slots -> {out_blend}",
        flush=True,
    )


def cmd_apply_lights(cfg_json: Path, out_blend: Path):
    """Apply a physics-based global light white-balance & energy preset cleanly to scene lights & world."""
    cfg = rd(cfg_json)
    indoor_rgb = cfg.get("indoor_rgb")
    window_rgb = cfg.get("window_rgb")
    blend_alpha = float(cfg.get("blend_alpha", 0.0))
    energy_scale = float(cfg.get("energy_scale", 1.0))
    world_rgb = cfg.get("world_rgb")
    world_scale = float(cfg.get("world_scale", 1.0))

    sc = bpy.context.scene
    n_lights = 0
    for o in sc.objects:
        if o.type != "LIGHT":
            continue
        ld = o.data
        orig_c = np.array(list(ld.color), dtype=np.float64)
        low_name = o.name.lower()
        is_window = any(k in low_name for k in ("window", "daylight", "sun", "sky", "ext"))
        target = window_rgb if (is_window and window_rgb is not None) else indoor_rgb
        if target is not None and blend_alpha > 0.0:
            new_c = (1.0 - blend_alpha) * orig_c + blend_alpha * np.array(target, dtype=np.float64)
            # Preserve luminance so energy_scale independently controls brightness
            old_lum = float(0.2126 * orig_c[0] + 0.7152 * orig_c[1] + 0.0722 * orig_c[2])
            new_lum = float(0.2126 * new_c[0] + 0.7152 * new_c[1] + 0.0722 * new_c[2])
            if new_lum > 1e-4 and old_lum > 1e-4:
                ld.energy = float(ld.energy) * (old_lum / new_lum)
            ld.color = tuple(np.clip(new_c, 0.05, 1.0).tolist())
        ld.energy = float(ld.energy) * energy_scale
        n_lights += 1

    if sc.world and sc.world.use_nodes and sc.world.node_tree:
        for n in sc.world.node_tree.nodes:
            if n.type == "BACKGROUND":
                orig_w = np.array(list(n.inputs[0].default_value[:3]), dtype=np.float64)
                if world_rgb is not None and blend_alpha > 0.0:
                    nw = (1.0 - blend_alpha) * orig_w + blend_alpha * np.array(world_rgb, dtype=np.float64)
                    n.inputs[0].default_value = (*np.clip(nw, 0.05, 1.0).tolist(), 1.0)
                n.inputs[1].default_value = float(n.inputs[1].default_value) * world_scale * energy_scale

    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f"[apply_lights] Updated {n_lights} lights (alpha={blend_alpha}, E={energy_scale:.3f}) -> {out_blend}", flush=True)


if cmd == "stage":
    cmd_stage(Path(args[1]).resolve())
elif cmd == "render":
    samples = int(args[1])
    rest = args[2:]
    pairs = [(Path(rest[i]).resolve(), Path(rest[i + 1]).resolve()) for i in range(0, len(rest), 2)]
    cmd_render(samples, pairs)
elif cmd == "apply_fg":
    cmd_apply_fg(Path(args[1]).resolve(), args[2], Path(args[3]).resolve())
elif cmd == "apply_surfaces":
    cmd_apply_surfaces(Path(args[1]).resolve(), args[2], Path(args[3]).resolve())
elif cmd == "apply_lights":
    cmd_apply_lights(Path(args[1]).resolve(), Path(args[2]).resolve())
else:
    raise ValueError(f"Unknown subcommand: {cmd}")
