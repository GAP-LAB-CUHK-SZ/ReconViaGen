"""Build a 100% FROM-SCRATCH editable Blender scene (read_factory_settings(use_empty=True)).
Imports ONLY:
  1. Pure local in-house fill_ten RGB-D foreground meshes (from foreground_manifest.json)
  2. Metered GenUX Astra Stage A shell script (shell.py)
  3. Optional metered GenUX Astra Stage B/C supplement & incremental repair scripts
ZERO old shells, ZERO old Astra blends, ZERO old baked textures!

FIXED BUGS (v2):
  1. Supports `npz_world` directly (exact room-space v/f/c from fill_ten candidate.npz — 0.0000m pose
     error and full vertex colors preserved).
  2. Fixed `glb_world_matrix` fallback: transforms raw canonical mesh vertices (WITHOUT Blender's GLTF
     Y-up->Z-up +90deg X `mo.matrix_world` double-rotation!) and preserves BOTH vertex color attributes
     AND UV layers + materials cleanly.
  3. Automated Shell-vs-Foreground Encroachment Audit (`encroachment_audit.json`): detects any visible
     small/medium foreground object whose vertices are >=25% buried inside an Astra architectural panel
     so Stage B/C immediately trims the encroaching wall instead of swallowing toothbrushes/soap/etc.
  4. Added right-handed `stencil_text(name, text, center, normal, height, m)` helper using Blender's
     native FONT curve-to-mesh oriented with outward `normal`, eliminating backwards/mirrored text (`S0X`).
  5. Added pure-local zero-leakage multi-view vertex-color sharpening option (when enabled) using ONLY
     training/review/detail views (NEVER held-out select/official views).
"""
import ast, bpy, json, math, sys
from math import *
from pathlib import Path
import numpy as np
from mathutils import Vector, Matrix, Euler

args = sys.argv[sys.argv.index('--') + 1:]
rdir = Path(args[0])
out_blend = Path(args[1])
code_paths = [Path(p) for p in args[2:]]

# 1. LITERAL EMPTY BLENDER SCENE — zero inherited geometry/lights/materials
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system = 'METRIC'
sc.render.engine = 'CYCLES'
sc.cycles.samples = 24
sc.cycles.use_denoising = True
sc.view_settings.view_transform = 'AgX'
sc.view_settings.exposure = 0.0

world = bpy.data.worlds.new('ScratchWorld')
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
bg.inputs[0].default_value = (0.75, 0.78, 0.84, 1.0)
bg.inputs[1].default_value = 0.25
sc.world = world

# 2. Import ONLY pure local in-house fill_ten foreground meshes
fg_coll = bpy.data.collections.new('InHouse_Foregrounds')
sc.collection.children.link(fg_coll)
fg_manifest = json.loads((rdir / 'foreground_manifest.json').read_text())

def make_vcol_mat():
    m = bpy.data.materials.new('InHouse_VertexColor')
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    bsdf.inputs['Roughness'].default_value = 0.78
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.14
    vc = nt.nodes.new('ShaderNodeVertexColor')
    vc.layer_name = 'Color'
    nt.links.new(vc.outputs['Color'], bsdf.inputs['Base Color'])
    return m

vcol_mat = make_vcol_mat()
fg_by_id = {}
fg_by_name = {}
fg_inventory = []
fg_sample_verts = {}  # id -> Nx3 sampled world vertices for exact encroachment audit

def _register_npz_mesh(item, vs, fs, colors):
    name = f"inhouse/{item['tag']} {item['label']}"
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(vs))
    me.vertices.foreach_set('co', np.ascontiguousarray(vs, dtype='f4').ravel())
    me.loops.add(fs.size)
    me.loops.foreach_set('vertex_index', np.ascontiguousarray(fs, dtype='i4').ravel())
    me.polygons.add(len(fs))
    me.polygons.foreach_set('loop_start', np.arange(0, fs.size, 3, dtype='i4'))
    me.polygons.foreach_set('use_smooth', np.ones(len(fs), bool))
    me.update(calc_edges=True)
    me.materials.append(vcol_mat)
    col_attr = me.color_attributes.new(name='Color', type='BYTE_COLOR', domain='POINT')
    c_norm = colors.astype('f4')
    if c_norm.max() > 1.5:
        c_norm = c_norm / 255.0
    rgba = np.column_stack([np.clip(c_norm[:, :3], 0, 1), np.ones(len(c_norm), dtype='f4')]).astype('f4')
    col_attr.data.foreach_set('color_srgb', rgba.ravel())
    ob = bpy.data.objects.new(name, me)
    ob['instance_id'] = int(item['id'])
    ob['source_id'] = item['tag']
    ob['category'] = item['label']
    ob['shape_source'] = f"inhouse_fill_ten_seed{item.get('seed', 'local')}"
    fg_coll.objects.link(ob)
    fg_by_id[int(item['id'])] = ob
    fg_by_id[str(item['id'])] = ob
    fg_by_id[item['tag']] = ob
    fg_by_name[name] = ob
    lo = np.round(vs.min(axis=0), 3).tolist()
    hi = np.round(vs.max(axis=0), 3).tolist()
    step = max(1, len(vs) // 400)
    fg_sample_verts[int(item['id'])] = vs[::step].copy()
    fg_inventory.append({
        'id': int(item['id']),
        'tag': item['tag'],
        'name': name,
        'label': item['label'],
        'bounds': [lo, hi],
        'polys': int(len(fs)),
        'witness_iou': item.get('witness_iou'),
    })

fmt = fg_manifest['format']
if fmt == 'npz_local_from_scan':
    T = np.asarray(fg_manifest['local_from_scan'], dtype=np.float64)
    for item in fg_manifest['items']:
        src = np.load(item['npz'])
        vs = (src['v'] @ T[:3, :3].T + T[:3, 3]).astype('f4')
        fs = src['f'].astype('i4')
        colors = src['c']
        _register_npz_mesh(item, vs, fs, colors)

elif fmt == 'npz_world':
    # Exact room-space v, f, c from fill_ten candidate.npz (0.0000m error, full vertex colors!)
    for item in fg_manifest['items']:
        src = np.load(item['npz'])
        vs = np.ascontiguousarray(src['v'], dtype='f4')
        fs = np.ascontiguousarray(src['f'], dtype='i4')
        colors = src['c']
        _register_npz_mesh(item, vs, fs, colors)

elif fmt == 'glb_world_matrix':
    # FIXED GLB fallback:
    # 1. Undo Blender's GLTF Y-up->Z-up (+90deg X) import wrapper when applying canonical-space M,
    #    so vertices match M @ raw_glb_verts with 0.0000m error!
    # 2. Preserve BOTH vertex colors (color_attributes) AND UV layers + image textures (no from_pydata stripping!).
    Rx_neg90 = Matrix.Rotation(math.radians(-90.0), 4, 'X')
    for item in fg_manifest['items']:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=item['glb'])
        added = [o for o in bpy.data.objects if o not in before]
        meshes = [o for o in added if o.type == 'MESH']
        M = Matrix(item['matrix_world_from_canonical'])
        kept_obs = []
        for mo in meshes:
            # Strip Blender's GLTF root +90 X rotation before applying canonical-space M
            mw_canon = Rx_neg90 @ mo.matrix_world
            mw_final = M @ mw_canon
            mo.parent = None
            mo.matrix_world = mw_final
            # If the GLB had vertex colors (ColorVisuals) and no textured material, bind vcol_mat
            if mo.data.color_attributes and not mo.data.materials:
                attr_name = mo.data.color_attributes[0].name
                if attr_name != 'Color':
                    mo.data.color_attributes[0].name = 'Color'
                mo.data.materials.append(vcol_mat)
            elif mo.data.color_attributes and mo.data.materials:
                # Ensure Principled BSDF reads vertex color if material has no image texture
                mat0 = mo.data.materials[0]
                if mat0 and mat0.use_nodes:
                    has_tex = any(n.type == 'TEX_IMAGE' for n in mat0.node_tree.nodes)
                    has_vc = any(n.type in ('VERTEX_COLOR', 'ATTRIBUTE') for n in mat0.node_tree.nodes)
                    if not has_tex and not has_vc:
                        bsdf = next((n for n in mat0.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
                        if bsdf:
                            vc = mat0.node_tree.nodes.new('ShaderNodeVertexColor')
                            vc.layer_name = mo.data.color_attributes[0].name
                            mat0.node_tree.links.new(vc.outputs['Color'], bsdf.inputs['Base Color'])
            for old_c in list(mo.users_collection):
                old_c.objects.unlink(mo)
            fg_coll.objects.link(mo)
            kept_obs.append(mo)
        for o in added:
            if o not in kept_obs:
                bpy.data.objects.remove(o, do_unlink=True)
        if not kept_obs:
            continue
        if len(kept_obs) > 1:
            bpy.ops.object.select_all(action='DESELECT')
            for o in kept_obs:
                o.select_set(True)
            bpy.context.view_layer.objects.active = kept_obs[0]
            bpy.ops.object.join()
        ob = kept_obs[0]
        name = f"inhouse/{item['tag']} {item['label']}"
        ob.name = name
        ob.data.name = name
        ob['instance_id'] = int(item['id'])
        ob['source_id'] = item['tag']
        ob['category'] = item['label']
        ob['shape_source'] = f"inhouse_fill_ten_glb_seed{item.get('seed')}"
        fg_by_id[int(item['id'])] = ob
        fg_by_id[str(item['id'])] = ob
        fg_by_id[item['tag']] = ob
        fg_by_name[name] = ob
        bpy.context.view_layer.update()
        pts_w = np.array([list(ob.matrix_world @ v.co) for v in ob.data.vertices], dtype='f4')
        lo = np.round(pts_w.min(axis=0), 3).tolist()
        hi = np.round(pts_w.max(axis=0), 3).tolist()
        step = max(1, len(pts_w) // 400)
        fg_sample_verts[int(item['id'])] = pts_w[::step].copy()
        fg_inventory.append({
            'id': int(item['id']),
            'tag': item['tag'],
            'name': name,
            'label': item['label'],
            'bounds': [lo, hi],
            'polys': int(len(ob.data.polygons)),
            'witness_depth_f_2cm': item.get('witness_depth_f_2cm'),
            'selection_score_gtfree': item.get('selection_score_gtfree'),
        })

# 3. Rich procedural PBR material & geometry API for from-scratch Astra scripts
def hex_to_linear(h):
    if isinstance(h, (list, tuple, np.ndarray)):
        vals = [float(x) for x in h[:3]]
        if max(vals) > 1.0:
            vals = [x / 255.0 for x in vals]
        return tuple(max(0.0, min(1.0, v)) ** 2.2 for v in vals)
    s = str(h).strip().lstrip('#')
    if len(s) == 3:
        s = ''.join(c * 2 for c in s)
    return tuple((int(s[i:i+2], 16) / 255.0) ** 2.2 for i in (0, 2, 4))

def _hex_to_srgb01(h):
    if isinstance(h, (list, tuple, np.ndarray)):
        vals = [float(x) for x in h[:3]]
        if max(vals) > 1.0:
            vals = [x / 255.0 for x in vals]
        return np.array([max(0.0, min(1.0, v)) for v in vals], dtype=np.float32)
    s = str(h).strip().lstrip('#')
    if len(s) == 3:
        s = ''.join(c * 2 for c in s)
    return np.array([int(s[i:i+2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


class _TexCanvas:
    """Fast pure-NumPy 2D procedural texture canvas (no PIL needed inside Blender)."""
    def __init__(self, w, h, bg='#CCCCCC'):
        self.w = int(np.clip(w, 16, 1024))
        self.h = int(np.clip(h, 16, 1024))
        self.arr = np.empty((self.h, self.w, 3), dtype=np.float32)
        self.fill(bg)

    def _px(self, x, y):
        xf = float(x) * self.w if -0.001 <= float(x) <= 1.001 and isinstance(x, float) else float(x)
        yf = float(y) * self.h if -0.001 <= float(y) <= 1.001 and isinstance(y, float) else float(y)
        return int(round(xf)), int(round(yf))

    def fill(self, color):
        self.arr[:, :] = _hex_to_srgb01(color)

    def rect(self, x0, y0, x1, y1, color, border=None, border_w=2):
        ix0, iy0 = self._px(x0, y0)
        ix1, iy1 = self._px(x1, y1)
        xa, xb = max(0, min(ix0, ix1)), min(self.w, max(ix0, ix1))
        ya, yb = max(0, min(iy0, iy1)), min(self.h, max(iy0, iy1))
        if xa >= xb or ya >= yb:
            return
        self.arr[ya:yb, xa:xb] = _hex_to_srgb01(color)
        if border is not None and border_w > 0:
            bw = int(max(1, border_w))
            bc = _hex_to_srgb01(border)
            self.arr[ya:min(yb, ya + bw), xa:xb] = bc
            self.arr[max(ya, yb - bw):yb, xa:xb] = bc
            self.arr[ya:yb, xa:min(xb, xa + bw)] = bc
            self.arr[ya:yb, max(xa, xb - bw):xb] = bc

    def circle(self, cx, cy, r, color):
        icx, icy = self._px(cx, cy)
        ir = float(r) * min(self.w, self.h) if isinstance(r, float) and r <= 1.0 else float(r)
        yy, xx = np.ogrid[:self.h, :self.w]
        mask = (xx - icx) ** 2 + (yy - icy) ** 2 <= ir * ir
        self.arr[mask] = _hex_to_srgb01(color)

    def line(self, x0, y0, x1, y1, color, width=2):
        ix0, iy0 = self._px(x0, y0)
        ix1, iy1 = self._px(x1, y1)
        steps = max(2, int(math.hypot(ix1 - ix0, iy1 - iy0) * 1.5))
        xs = np.linspace(ix0, ix1, steps)
        ys = np.linspace(iy0, iy1, steps)
        col = _hex_to_srgb01(color)
        rad = max(0, int(width) // 2)
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                px = np.clip(np.round(xs + dx).astype(int), 0, self.w - 1)
                py = np.clip(np.round(ys + dy).astype(int), 0, self.h - 1)
                self.arr[py, px] = col

    def gradient(self, c_top, c_bot, axis='y'):
        ca, cb = _hex_to_srgb01(c_top), _hex_to_srgb01(c_bot)
        if axis == 'x':
            t = np.linspace(0.0, 1.0, self.w, dtype=np.float32)[None, :, None]
        else:
            t = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None, None]
        self.arr[:, :] = (1.0 - t) * ca + t * cb

    def stripes(self, axis='x', count=16, c1='#B88A58', c2='#9C7042', jitter=0.04, seed=7):
        rng = np.random.default_rng(int(seed))
        ca, cb = _hex_to_srgb01(c1), _hex_to_srgb01(c2)
        n = max(2, int(count))
        for i in range(n):
            base = ca if i % 2 == 0 else cb
            c = np.clip(base * (1.0 + rng.uniform(-jitter, jitter, 3)), 0.0, 1.0)
            if axis == 'x':
                a, b = int(i * self.w / n), int((i + 1) * self.w / n)
                self.arr[:, a:b] = c
            else:
                a, b = int(i * self.h / n), int((i + 1) * self.h / n)
                self.arr[a:b, :] = c

    def grid(self, nx, ny, c_bg='#303540', c_line='#1E222A', line_w=2, vary=0.04, seed=11):
        rng = np.random.default_rng(int(seed))
        bg = _hex_to_srgb01(c_bg)
        lc = _hex_to_srgb01(c_line)
        nx, ny = max(1, int(nx)), max(1, int(ny))
        lw = max(1, int(line_w))
        for iy in range(ny):
            ya, yb = int(iy * self.h / ny), int((iy + 1) * self.h / ny)
            for ix in range(nx):
                xa, xb = int(ix * self.w / nx), int((ix + 1) * self.w / nx)
                c = np.clip(bg * (1.0 + rng.uniform(-vary, vary)), 0.0, 1.0)
                self.arr[ya:yb, xa:xb] = c
                self.arr[ya:min(yb, ya + lw), xa:xb] = lc
                self.arr[ya:yb, xa:min(xb, xa + lw)] = lc

    def noise(self, strength=0.06, scale=12.0, anisotropic=(1.0, 1.0), seed=19):
        rng = np.random.default_rng(int(seed))
        gx = max(4, int(round(self.w / max(1.0, float(scale) * float(anisotropic[0])))))
        gy = max(4, int(round(self.h / max(1.0, float(scale) * float(anisotropic[1])))))
        coarse = rng.uniform(-1.0, 1.0, (gy, gx)).astype(np.float32)
        ys = np.linspace(0, gy - 1, self.h)
        xs = np.linspace(0, gx - 1, self.w)
        y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, gy - 1); fy = (ys - y0)[:, None]
        x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, gx - 1); fx = (xs - x0)[None, :]
        n_img = ((1 - fy) * ((1 - fx) * coarse[y0][:, x0] + fx * coarse[y0][:, x1]) +
                 fy * ((1 - fx) * coarse[y1][:, x0] + fx * coarse[y1][:, x1]))
        self.arr = np.clip(self.arr + float(strength) * n_img[:, :, None], 0.0, 1.0)

    def bars(self, x0, y0, x1, y1, n_lines=6, color='#333333', gap=0.45, seed=23):
        rng = np.random.default_rng(int(seed))
        ix0, iy0 = self._px(x0, y0)
        ix1, iy1 = self._px(x1, y1)
        xa, xb = max(0, min(ix0, ix1)), min(self.w, max(ix0, ix1))
        ya, yb = max(0, min(iy0, iy1)), min(self.h, max(iy0, iy1))
        n = max(1, int(n_lines))
        step = (yb - ya) / float(n)
        bar_h = max(1, int(step * (1.0 - float(gap))))
        col = _hex_to_srgb01(color)
        for i in range(n):
            yy = int(ya + i * step)
            w_frac = float(rng.uniform(0.55, 1.0)) if i == n - 1 else float(rng.uniform(0.82, 1.0))
            bx1 = min(self.w, xa + max(2, int((xb - xa) * w_frac)))
            self.arr[yy:min(yb, yy + bar_h), xa:bx1] = col


def make_tex_mat(name, canvas_arr, rough=0.50, metal=0.0, emission=0.0, bump_strength=0.03, repeat=(1.0, 1.0)):
    h, w, _ = canvas_arr.shape
    # Blender image pixels are bottom-to-top linear RGBA float32
    flipped = np.ascontiguousarray(canvas_arr[::-1, :, :], dtype=np.float32)
    lin_rgb = np.power(np.clip(flipped, 0.0, 1.0), 2.2)
    rgba = np.concatenate([lin_rgb, np.ones((h, w, 1), dtype=np.float32)], axis=2)
    bimg = bpy.data.images.new(name=f"tex_{name}", width=w, height=h, alpha=True)
    bimg.colorspace_settings.name = 'Linear Rec.709'
    bimg.pixels.foreach_set(rgba.ravel())
    bimg.pack()

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(bsdf.outputs['BSDF'], out_node.inputs['Surface'])
    bsdf.inputs['Roughness'].default_value = float(np.clip(rough, 0.02, 1.0))
    bsdf.inputs['Metallic'].default_value = float(np.clip(metal, 0.0, 1.0))

    tc = nt.nodes.new('ShaderNodeTexCoord')
    mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = (float(repeat[0]), float(repeat[1]), 1.0)
    nt.links.new(tc.outputs['UV'], mp.inputs['Vector'])
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = bimg
    nt.links.new(mp.outputs['Vector'], tex.inputs['Vector'])
    nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    if float(emission) > 0.0:
        nt.links.new(tex.outputs['Color'], bsdf.inputs['Emission Color'])
        bsdf.inputs['Emission Strength'].default_value = float(np.clip(emission, 0.0, 20.0))
    if float(bump_strength) > 0.0:
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = float(np.clip(bump_strength, 0.0, 0.4))
        nt.links.new(tex.outputs['Color'], bump.inputs['Height'])
        nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return m


def make_pbr_mat(name, color, kind='paint', rough=0.55, metal=0.0, emission=0.0, alpha=1.0, tile_scale=3.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(bsdf.outputs['BSDF'], out_node.inputs['Surface'])
    lin = hex_to_linear(color)
    k = str(kind).lower()
    bsdf.inputs['Base Color'].default_value = (*lin, 1.0)
    bsdf.inputs['Roughness'].default_value = float(np.clip(rough, 0.02, 1.0))
    bsdf.inputs['Metallic'].default_value = float(np.clip(metal, 0.0, 1.0))

    if k == 'mirror':
        bsdf.inputs['Base Color'].default_value = (0.92, 0.92, 0.91, 1.0)
        bsdf.inputs['Metallic'].default_value = 1.0
        bsdf.inputs['Roughness'].default_value = 0.025
    elif emission > 0 or k == 'emission':
        em_val = float(emission) if emission > 0 else 5.0
        bsdf.inputs['Emission Color'].default_value = (*lin, 1.0)
        bsdf.inputs['Emission Strength'].default_value = em_val
    elif k == 'glass':
        if 'Transmission Weight' in bsdf.inputs:
            bsdf.inputs['Transmission Weight'].default_value = 0.88
        bsdf.inputs['Roughness'].default_value = float(np.clip(rough, 0.02, 0.15))
        bsdf.inputs['IOR'].default_value = 1.48
    elif k == 'tile':
        tc = nt.nodes.new('ShaderNodeTexCoord')
        sep = nt.nodes.new('ShaderNodeSeparateXYZ')
        nt.links.new(tc.outputs['Object'], sep.inputs['Vector'])
        add_xy = nt.nodes.new('ShaderNodeMath'); add_xy.operation = 'ADD'
        nt.links.new(sep.outputs['X'], add_xy.inputs[0])
        nt.links.new(sep.outputs['Y'], add_xy.inputs[1])
        geom = nt.nodes.new('ShaderNodeNewGeometry')
        sep_n = nt.nodes.new('ShaderNodeSeparateXYZ')
        nt.links.new(geom.outputs['Normal'], sep_n.inputs['Vector'])
        abs_nz = nt.nodes.new('ShaderNodeMath'); abs_nz.operation = 'ABSOLUTE'
        nt.links.new(sep_n.outputs['Z'], abs_nz.inputs[0])
        is_horiz = nt.nodes.new('ShaderNodeMath'); is_horiz.operation = 'GREATER_THAN'; is_horiz.inputs[1].default_value = 0.7
        nt.links.new(abs_nz.outputs['Value'], is_horiz.inputs[0])
        comb_w = nt.nodes.new('ShaderNodeCombineXYZ')
        nt.links.new(add_xy.outputs['Value'], comb_w.inputs['X'])
        nt.links.new(sep.outputs['Z'], comb_w.inputs['Y'])
        comb_f = nt.nodes.new('ShaderNodeCombineXYZ')
        nt.links.new(sep.outputs['X'], comb_f.inputs['X'])
        nt.links.new(sep.outputs['Y'], comb_f.inputs['Y'])
        mix_uv = nt.nodes.new('ShaderNodeMix'); mix_uv.data_type = 'VECTOR'
        nt.links.new(is_horiz.outputs['Value'], mix_uv.inputs['Factor'])
        nt.links.new(comb_w.outputs['Vector'], mix_uv.inputs['A'])
        nt.links.new(comb_f.outputs['Vector'], mix_uv.inputs['B'])
        brick = nt.nodes.new('ShaderNodeTexBrick')
        brick.offset = 0.0
        brick.inputs['Scale'].default_value = float(np.clip(tile_scale, 0.8, 12.0))
        brick.inputs['Brick Width'].default_value = 1.6
        brick.inputs['Row Height'].default_value = 0.85
        brick.inputs['Mortar Size'].default_value = 0.010
        brick.inputs['Mortar Smooth'].default_value = 0.20
        brick.inputs['Color1'].default_value = (*[c * 0.95 for c in lin], 1.0)
        brick.inputs['Color2'].default_value = (*[min(1.0, c * 1.04) for c in lin], 1.0)
        brick.inputs['Mortar'].default_value = (*[c * 0.65 for c in lin], 1.0)
        nt.links.new(mix_uv.outputs['Result'], brick.inputs['Vector'])
        nt.links.new(brick.outputs['Color'], bsdf.inputs['Base Color'])
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = 0.10
        nt.links.new(brick.outputs['Fac'], bump.inputs['Height'])
        nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    elif k == 'wood':
        tc = nt.nodes.new('ShaderNodeTexCoord')
        mp = nt.nodes.new('ShaderNodeMapping')
        mp.inputs['Scale'].default_value = (1.4, 7.5, 1.4)
        nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])
        noise = nt.nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = 5.0
        noise.inputs['Detail'].default_value = 6.0
        noise.inputs['Distortion'].default_value = 1.4
        nt.links.new(mp.outputs['Vector'], noise.inputs['Vector'])
        mix = nt.nodes.new('ShaderNodeMix')
        mix.data_type = 'RGBA'
        mix.inputs['A'].default_value = (*[c * 0.74 for c in lin], 1.0)
        mix.inputs['B'].default_value = (*[min(1.0, c * 1.18) for c in lin], 1.0)
        nt.links.new(noise.outputs['Fac'], mix.inputs['Factor'])
        nt.links.new(mix.outputs['Result'], bsdf.inputs['Base Color'])
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = 0.06
        nt.links.new(noise.outputs['Fac'], bump.inputs['Height'])
        nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    elif k in ('cloth', 'carpet', 'plaster', 'stone', 'vinyl'):
        tc = nt.nodes.new('ShaderNodeTexCoord')
        noise = nt.nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = 60.0 if k in ('cloth', 'carpet', 'vinyl') else 16.0
        noise.inputs['Detail'].default_value = 5.0
        nt.links.new(tc.outputs['Object'], noise.inputs['Vector'])
        mix = nt.nodes.new('ShaderNodeMix')
        mix.data_type = 'RGBA'
        mix.inputs['A'].default_value = (*[c * 0.87 for c in lin], 1.0)
        mix.inputs['B'].default_value = (*[min(1.0, c * 1.12) for c in lin], 1.0)
        nt.links.new(noise.outputs['Fac'], mix.inputs['Factor'])
        nt.links.new(mix.outputs['Result'], bsdf.inputs['Base Color'])
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Strength'].default_value = 0.10 if k in ('cloth', 'carpet') else 0.04
        nt.links.new(noise.outputs['Fac'], bump.inputs['Height'])
        nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    if alpha < 1.0 and 'Alpha' in bsdf.inputs:
        bsdf.inputs['Alpha'].default_value = float(np.clip(alpha, 0.0, 1.0))
    return m

def rot_pts(pts, r_deg):
    r = np.asarray(r_deg, float)
    if np.max(np.abs(r)) < 1e-9:
        return pts
    M = np.array(Euler(np.radians(r), 'XYZ').to_matrix())
    return pts @ M.T

astra_shell_panels = []  # Track Astra boxes/objects from shell zones for encroachment audit
astra_all_panels = []    # Track ALL Astra object parts (shell + cabinets + fixtures) for cavity/plumbing audits
fg_adj_cum_scale = {}    # Track cumulative adjust_object scale per foreground id to prevent MARCO distortion
fg_adj_cum_offset = {}   # Track cumulative adjust_object offset per foreground id

def execute_code_file(code_path, zone_tag):
    coll = bpy.data.collections.new(f"Astra_{zone_tag}")
    sc.collection.children.link(coll)
    materials = {}
    objects_spec = {}
    lights_spec = []
    text_spec = []
    decal_spec = []
    active_obj = None

    def _resolve_fg(ref):
        if ref in fg_by_id:
            return fg_by_id[ref]
        if isinstance(ref, str) and ref in fg_by_name:
            return fg_by_name[ref]
        if isinstance(ref, str):
            hits = [o for n, o in fg_by_name.items() if ref in n]
            if len(hits) == 1:
                return hits[0]
        return None

    def hide_objects(refs):
        for r in refs:
            ob = _resolve_fg(r)
            if ob is not None:
                ob.hide_render = True
                ob.hide_viewport = True

    def unhide_objects(refs):
        for r in refs:
            ob = _resolve_fg(r)
            if ob is not None:
                ob.hide_render = False
                ob.hide_viewport = False

    def adjust_object(ref, offset=(0, 0, 0), scale=(1, 1, 1), rotation_deg=(0, 0, 0), rgb_gain=None):
        ob = _resolve_fg(ref)
        if ob is None or ob.type != 'MESH':
            return
        oid_key = int(ob.get('instance_id', -1))
        prev_off = fg_adj_cum_offset.get(oid_key, np.zeros(3, float))
        prev_scl = fg_adj_cum_scale.get(oid_key, np.ones(3, float))
        # Guard MARCO/AHA3D Lite poses against destructive distortion while allowing real alignment fixes:
        # Allow alignment offset <= 0.45m, rotation <= 45 deg, near-uniform scale in [0.80, 1.25] (anisotropy <= 1.08).
        req_delta = np.asarray(offset, float)
        new_off = np.clip(prev_off + req_delta, -0.45, 0.45)
        delta = new_off - prev_off
        req_scl = np.clip(np.asarray(scale, float), 0.82, 1.22)
        gmean = float(np.cbrt(np.prod(req_scl)))
        req_scl = np.clip(req_scl, gmean / 1.04, gmean * 1.04)
        new_scl = np.clip(prev_scl * req_scl, 0.80, 1.25)
        gmean_cum = float(np.cbrt(np.prod(new_scl)))
        new_scl = np.clip(new_scl, gmean_cum / 1.04, gmean_cum * 1.04)
        scl = new_scl / np.maximum(prev_scl, 1e-6)
        rdeg = np.clip(np.asarray(rotation_deg, float), -45.0, 45.0)
        if (np.max(np.abs(req_delta - delta)) > 1e-3 or
                np.max(np.abs(np.asarray(scale, float) - scl)) > 1e-3 or
                np.max(np.abs(np.asarray(rotation_deg, float) - rdeg)) > 1e-2):
            print(f"[adjust_object GUARD] id={oid_key} ({ob.name}): clamped req offset={np.round(req_delta,3).tolist()} scale={np.round(np.asarray(scale,float),3).tolist()} -> applied offset={np.round(delta,3).tolist()} scale={np.round(scl,3).tolist()} (cum_scale={np.round(new_scl,3).tolist()})")
        fg_adj_cum_offset[oid_key] = new_off
        fg_adj_cum_scale[oid_key] = new_scl
        center = sum((ob.matrix_world @ Vector(v) for v in ob.bound_box), Vector((0, 0, 0))) / 8
        rot_mat = Euler(np.radians(rdeg), 'XYZ').to_matrix().to_4x4()
        ob.matrix_world = (Matrix.Translation(Vector(delta) + center) @ rot_mat @ Matrix.Diagonal([*scl, 1]) @
                           Matrix.Translation(-center) @ ob.matrix_world)
        if rgb_gain is not None:
            g = np.clip(np.asarray(rgb_gain, float), 0.4, 2.0)
            attr = ob.data.color_attributes.get('Color')
            if attr:
                a = np.empty(len(attr.data) * 4, 'f4')
                attr.data.foreach_get('color_srgb', a)
                a = a.reshape(-1, 4)
                a[:, :3] = np.clip(a[:, :3] * g, 0, 1)
                attr.data.foreach_set('color_srgb', a.ravel())

    def set_exposure(val=0.0):
        sc.view_settings.exposure = float(np.clip(val, -2.0, 2.0))

    def set_world(color='#C8D4E6', strength=0.25):
        lin = hex_to_linear(color)
        bg.inputs[0].default_value = (*lin, 1.0)
        bg.inputs[1].default_value = float(np.clip(strength, 0.0, 4.0))

    def scale_existing_lights(gain=1.0, color_mult=None):
        g = float(np.clip(gain, 0.15, 4.0))
        for l in bpy.data.lights:
            l.energy *= g
            if color_mult is not None:
                cm = np.clip(np.asarray(color_mult, float), 0.2, 2.0)
                l.color = tuple(float(np.clip(c * m, 0.0, 1.0)) for c, m in zip(l.color, cm))

    def _name_match(full_name, name_substr):
        fn = str(full_name).lower()
        sub = str(name_substr).lower()
        if sub in fn:
            return True
        if sub.startswith('scene/') and sub[6:] in fn:
            return True
        return False

    def remove_light(name_substr):
        for o in list(sc.objects):
            if o.type == 'LIGHT' and _name_match(o.name, name_substr):
                o.hide_render = True
                o.hide_viewport = True
                if o.data is not None:
                    o.data.energy = 0.0
        lights_spec[:] = [ls for ls in lights_spec if not _name_match(ls['name'], name_substr)]

    def edit_light(name_substr, power=None, power_gain=None, color=None, color_mult=None):
        for o in sc.objects:
            if o.type != 'LIGHT' or o.hide_render or o.data is None:
                continue
            if not _name_match(o.name, name_substr):
                continue
            l = o.data
            if power is not None:
                hi_p = 20.0 if l.type == 'SUN' else 5000.0
                l.energy = float(np.clip(power, 0.0, hi_p))
            if power_gain is not None:
                l.energy = float(np.clip(l.energy * float(power_gain), 0.0, 5000.0))
            if color is not None:
                l.color = tuple(float(np.clip(c, 0.0, 1.0)) for c in color[:3])
            if color_mult is not None:
                cm = np.clip(np.asarray(color_mult, float), 0.2, 2.0)
                l.color = tuple(float(np.clip(c * m, 0.0, 1.0)) for c, m in zip(l.color, cm))
        for ls in lights_spec:
            if not _name_match(ls['name'], name_substr):
                continue
            if power is not None:
                hi_p = 20.0 if ls['type'] == 'SUN' else 5000.0
                ls['power'] = float(np.clip(power, 0.0, hi_p))
            if power_gain is not None:
                ls['power'] = float(np.clip(ls['power'] * float(power_gain), 0.0, 5000.0))
            if color is not None:
                ls['color'] = [float(np.clip(c, 0.0, 1.0)) for c in color[:3]]
            if color_mult is not None:
                cm = np.clip(np.asarray(color_mult, float), 0.2, 2.0)
                ls['color'] = [float(np.clip(c * m, 0.0, 1.0)) for c, m in zip(ls['color'], cm)]

    def edit_material(name_substr, color=None, rough=None, metal=None, emission=None, color_gain=None):
        for m in bpy.data.materials:
            if not _name_match(m.name, name_substr) or not m.use_nodes:
                continue
            nt = m.node_tree
            bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if not bsdf:
                continue
            if color is not None:
                lin = hex_to_linear(color)
                bsdf.inputs['Base Color'].default_value = (*lin, 1.0)
                for nd in nt.nodes:
                    if nd.type == 'TEX_BRICK':
                        nd.inputs['Color1'].default_value = (*[c * 0.95 for c in lin], 1.0)
                        nd.inputs['Color2'].default_value = (*[min(1.0, c * 1.04) for c in lin], 1.0)
                        nd.inputs['Mortar'].default_value = (*[c * 0.65 for c in lin], 1.0)
                    elif nd.type == 'MIX' and nd.data_type == 'RGBA':
                        nd.inputs['A'].default_value = (*[c * 0.85 for c in lin], 1.0)
                        nd.inputs['B'].default_value = (*[min(1.0, c * 1.12) for c in lin], 1.0)
            if color_gain is not None:
                cg = np.clip(np.asarray(color_gain, float), 0.2, 2.5)
                bc = list(bsdf.inputs['Base Color'].default_value)
                bsdf.inputs['Base Color'].default_value = (min(1.0, bc[0]*cg[0]), min(1.0, bc[1]*cg[1]), min(1.0, bc[2]*cg[2]), 1.0)
                for nd in nt.nodes:
                    if nd.type == 'TEX_BRICK':
                        for k in ('Color1', 'Color2', 'Mortar'):
                            v = list(nd.inputs[k].default_value)
                            nd.inputs[k].default_value = (min(1.0, v[0]*cg[0]), min(1.0, v[1]*cg[1]), min(1.0, v[2]*cg[2]), 1.0)
                    elif nd.type == 'MIX' and nd.data_type == 'RGBA':
                        for k in ('A', 'B'):
                            v = list(nd.inputs[k].default_value)
                            nd.inputs[k].default_value = (min(1.0, v[0]*cg[0]), min(1.0, v[1]*cg[1]), min(1.0, v[2]*cg[2]), 1.0)
            if rough is not None:
                bsdf.inputs['Roughness'].default_value = float(np.clip(rough, 0.02, 1.0))
            if metal is not None:
                bsdf.inputs['Metallic'].default_value = float(np.clip(metal, 0.0, 1.0))
            if emission is not None:
                bsdf.inputs['Emission Strength'].default_value = float(np.clip(emission, 0.0, 30.0))

    def hide_astra(name_substr):
        for o in sc.objects:
            if o.name.startswith('inhouse/'):
                continue
            if _name_match(o.name, name_substr):
                o.hide_render = True
                o.hide_viewport = True

    def mat(key, color, kind='paint', rough=0.55, metal=0.0, emission=0.0, alpha=1.0, tile_scale=3.0):
        mk = f"{zone_tag}/{key}"
        materials[mk] = make_pbr_mat(mk, color, kind=kind, rough=rough, metal=metal, emission=emission, alpha=alpha, tile_scale=tile_scale)
        return key

    def tex_mat(key, w=256, h=256, draw_fn=None, bg='#CCCCCC', rough=0.50, metal=0.0, emission=0.0, bump_strength=0.03, repeat=(1.0, 1.0)):
        """Create a UV-mapped procedural 2D texture material (pure NumPy canvas, packed into .blend)."""
        mk = f"{zone_tag}/{key}"
        cv = _TexCanvas(w, h, bg=bg)
        if callable(draw_fn):
            draw_fn(cv)
        materials[mk] = make_tex_mat(mk, cv.arr, rough=rough, metal=metal, emission=emission,
                                     bump_strength=bump_strength, repeat=repeat)
        return key

    def decal(name, center, normal, size_wh, m, up=None):
        """Place a crisp, non-mirrored UV [0..1]x[0..1] textured quad in WORLD coordinates (posters, screens, whiteboards, signs)."""
        mk = f"{zone_tag}/{m}"
        if mk not in materials:
            # Allow referencing an existing material from an earlier module by substring
            found = next((bm for bm in bpy.data.materials if _name_match(bm.name, m)), None)
            if found is not None:
                materials[mk] = found
            else:
                materials[mk] = make_pbr_mat(mk, '#DDDDDD')
        decal_spec.append(dict(
            name=f"{zone_tag}/{name}",
            center=list(map(float, center)),
            normal=list(map(float, normal)),
            size_wh=[float(size_wh[0]), float(size_wh[1])],
            up=list(map(float, up)) if up is not None else None,
            mk=mk,
        ))

    def obj(oid, at=(0, 0, 0), yaw=0.0):
        nonlocal active_obj
        key = f"{zone_tag}/{oid}"
        if key in objects_spec:
            k = 2
            while f"{key}.{k}" in objects_spec: k += 1
            key = f"{key}.{k}"
        active_obj = dict(key=key, at=list(map(float, at)), yaw=float(yaw), parts=[])
        objects_spec[key] = active_obj
        return key

    def _emit(name, v, f, m, smooth=False):
        if active_obj is None:
            obj('auto_group')
        mk = f"{zone_tag}/{m}"
        if mk not in materials:
            materials[mk] = make_pbr_mat(mk, '#888888')
        v = np.asarray(v, float)
        assert v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all(), (name, v.shape)
        active_obj['parts'].append((str(name), v, [tuple(int(i) for i in face) for face in f], mk, bool(smooth)))

    def mesh(name, verts, faces, m, smooth=False): _emit(name, verts, faces, m, smooth)

    def box(name, p, s, m, bevel=0.0, r=(0, 0, 0)):
        h = np.maximum(np.abs(np.asarray(s, float)) / 2.0, 0.0005)
        b = float(np.clip(bevel, 0.0, float(np.min(h)) * 0.9))
        verts = []; faces = []; ids = {}
        for axis in range(3):
            j, k = (axis + 1) % 3, (axis + 2) % 3
            def samples(w): return np.unique(np.round(np.array([-w, -w + b * 0.38, -w + b, w - b, w - b * 0.38, w]), 9))
            aa, bb = samples(h[j]), samples(h[k])
            for sg in (-1, 1):
                grid = []
                for a in aa:
                    row = []
                    for z in bb:
                        pt = np.zeros(3); pt[axis] = sg * h[axis]; pt[j] = a; pt[k] = z
                        ident = tuple(np.round(pt, 8))
                        if ident not in ids:
                            inset = np.clip(pt, -h + b, h - b); delta = pt - inset
                            ids[ident] = len(verts)
                            verts.append(inset + b * delta / max(np.linalg.norm(delta), 1e-12) if b > 0 else pt)
                        row.append(ids[ident])
                    grid.append(row)
                for u in range(len(aa) - 1):
                    for v in range(len(bb) - 1):
                        face = (grid[u][v], grid[u + 1][v], grid[u + 1][v + 1], grid[u][v + 1])
                        faces.append(face if sg > 0 else face[::-1])
        _emit(name, rot_pts(np.array(verts), r) + np.asarray(p, float), faces, m, b > 0)

    def _ringmesh(name, arr, m, closed=False, caps=True, smooth=True):
        arr = np.asarray(arr, float)
        l, n = arr.shape[:2]; faces = []
        for j in range(l if closed else l - 1):
            for i in range(n):
                a = j * n + i; b = j * n + (i + 1) % n
                c = ((j + 1) % l) * n + (i + 1) % n; d = ((j + 1) % l) * n + i
                faces.append((a, b, c, d))
        if caps and not closed:
            faces.extend([tuple(range(n - 1, -1, -1)), tuple((l - 1) * n + i for i in range(n))])
        _emit(name, arr.reshape(-1, 3), faces, m, smooth)

    def lathe(name, p, rz, m, r=(0, 0, 0)):
        t = np.arange(36) * 2 * pi / 36
        arr = np.asarray([np.c_[rad * np.cos(t), rad * np.sin(t), np.full(len(t), zz)] for rad, zz in rz])
        _ringmesh(name, rot_pts(arr.reshape(-1, 3), r).reshape(arr.shape) + np.asarray(p, float), m)

    def soft(name, p, s, m, power=0.48, r=(0, 0, 0)):
        t = np.arange(28) * 2 * pi / 28
        ph = np.linspace(-pi / 2 + 1e-4, pi / 2 - 1e-4, 17)
        def q(x): return np.sign(x) * np.abs(x) ** float(np.clip(power, 0.1, 2.0))
        sz = np.asarray(s, float) / 2.0
        rings = [np.c_[q(np.cos(t)) * q(cos(a)), q(np.sin(t)) * q(cos(a)), np.full(len(t), q(sin(a)))] * sz for a in ph]
        _ringmesh(name, rot_pts(np.asarray(rings).reshape(-1, 3), r).reshape(np.asarray(rings).shape) + np.asarray(p, float), m)

    def _tube_impl(name, path, radii, m, closed):
        path = np.asarray(path, float)
        keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]
        path = path[keep]; radii = np.asarray(radii, float)[keep]
        if closed and len(path) > 1 and np.linalg.norm(path[0] - path[-1]) < 1e-5:
            path = path[:-1]; radii = radii[:-1]
        if len(path) < 2: return
        tang = np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0)
        if not closed: tang[0] = path[1] - path[0]; tang[-1] = path[-1] - path[-2]
        tang /= np.maximum(np.linalg.norm(tang, axis=1)[:, None], 1e-12)
        n = np.eye(3)[np.argmin(np.abs(tang[0]))]
        angs = np.arange(12) * 2 * pi / 12; arr = []
        for pos, tvec, rad in zip(path, tang, radii):
            n = n - tvec * (tvec @ n)
            if np.linalg.norm(n) < 1e-6: n = np.cross(tvec, np.eye(3)[np.argmin(np.abs(tvec))])
            n /= max(np.linalg.norm(n), 1e-9); bi = np.cross(tvec, n)
            arr.append(pos + rad * (np.cos(angs)[:, None] * n + np.sin(angs)[:, None] * bi))
        _ringmesh(name, arr, m, closed)

    def rod(name, a, b, diam, m, diam2=None):
        _tube_impl(name, [a, b], [diam / 2.0, (diam if diam2 is None else diam2) / 2.0], m, False)

    def tube(name, path, diam, m, closed=False):
        _tube_impl(name, path, np.full(len(path), diam / 2.0), m, closed)

    def prism(name, xy, z0, z1, m):
        pts = np.asarray(xy, float)
        if np.linalg.norm(pts[0] - pts[-1]) < 1e-6: pts = pts[:-1]
        if np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - pts[:, 1] * np.roll(pts[:, 0], -1)) < 0: pts = pts[::-1]
        _ringmesh(name, [np.c_[pts, np.full(len(pts), z)] for z in [z0, z1]], m, smooth=False)

    def cabinet(name, center, size, yaw, mat_body, mat_door, mat_handle, n_doors=2,
                door_gap=0.004, open_angles=None, plinth_h=0.0, shelves=2,
                handle_pos='mid', handle_len=0.14, wall_thickness=0.018, door_thickness=0.020,
                open_top=False):
        """Build a 100% gravity-aligned (+Z vertical) editable cabinet with true outer-edge hinged doors!
        `center`: world (x, y, z) center of full bounding box; `size`: (width_X, depth_Y, height_Z).
        Local +Y is the FRONT door face; `yaw` rotates CCW around +Z (0=>front faces +Y, 180=>-Y, 90=>-X, -90=>+X).
        `open_angles`: list of n_doors swing angles in degrees (0=closed, >0 swings outward around its outer vertical hinge).
        `open_top`: set True for sink/cooktop base cabinets so no solid top slab seals a recessed basin or cutout!
        """
        w, d, h = [float(x) for x in size]
        t = float(np.clip(wall_thickness, 0.010, min(w, d, h) * 0.25))
        dt = float(np.clip(door_thickness, 0.012, d * 0.35))
        ph = float(np.clip(plinth_h, 0.0, h * 0.25))
        obj(name, at=center, yaw=yaw)
        # Carcass sits behind the front door plane (local y from -d/2 to +d/2 - dt)
        cd = max(0.04, d - dt)
        cy = -dt / 2.0
        z_bot = -h / 2.0 + ph
        ch = max(0.05, h - ph)
        zc = z_bot + ch / 2.0
        if ph > 0.005:
            box('plinth', (0, cy - 0.02, -h / 2.0 + ph / 2.0), (w - 0.01, max(0.03, cd - 0.04), ph), mat_body)
        # Back, left, right, bottom (and optional top) carcass panels
        box('back', (0, -d / 2.0 + t / 2.0, zc), (w, t, ch), mat_body)
        box('side_L', (-w / 2.0 + t / 2.0, cy, zc), (t, cd, ch), mat_body, bevel=0.001)
        box('side_R', (w / 2.0 - t / 2.0, cy, zc), (t, cd, ch), mat_body, bevel=0.001)
        box('bottom', (0, cy, z_bot + t / 2.0), (w - 2 * t, cd, t), mat_body)
        if not open_top:
            box('top', (0, cy, h / 2.0 - t / 2.0), (w - 2 * t, cd, t), mat_body)
        for si in range(int(max(0, shelves))):
            sz = z_bot + ch * (si + 1) / (int(shelves) + 1)
            box(f'shelf_{si}', (0, cy - 0.01, sz), (w - 2 * t - 0.002, max(0.03, cd - 0.02), t), mat_body)
        # Hinged doors with exact outer-edge vertical pivot kinematics
        nd = int(max(0, min(4, n_doors)))
        if nd > 0:
            angles = list(open_angles) if open_angles is not None else [0.0] * nd
            while len(angles) < nd:
                angles.append(0.0)
            leaf_w = (w - (nd + 1) * door_gap) / nd
            leaf_h = ch - 2 * door_gap
            y_front = d / 2.0 - dt / 2.0
            for di in range(nd):
                x0 = -w / 2.0 + door_gap + di * (leaf_w + door_gap)
                x1 = x0 + leaf_w
                # Outer hinge: left door hinges at left edge x0 (swings CCW +deg -> -angle in local XY? Check: front is +Y, left edge is x0, swinging outward toward +Y means rotating around +Z by -ang for left hinge!)
                hinge_left = (di < nd / 2.0) if nd > 1 else True
                hx = x0 if hinge_left else x1
                hy = d / 2.0
                ang = float(np.clip(angles[di], 0.0, 165.0))
                rz = -ang if hinge_left else +ang
                # Build door panel & handle in hinge-local frame, then rotate around (hx, hy)
                dx_c = (+leaf_w / 2.0) if hinge_left else (-leaf_w / 2.0)
                dy_c = -dt / 2.0
                c_rad = math.radians(rz)
                ca, sa = math.cos(c_rad), math.sin(c_rad)
                def _rot_xy(lx, ly):
                    return (hx + lx * ca - ly * sa, hy + lx * sa + ly * ca)
                px, py = _rot_xy(dx_c, dy_c)
                box(f'door_{di}', (px, py, zc), (leaf_w, dt, leaf_h), mat_door, bevel=0.002, r=(0, 0, rz))
                # Handle on inner (free) edge of leaf
                hx_loc = (leaf_w - 0.045) if hinge_left else (-leaf_w + 0.045)
                hz = zc if handle_pos == 'mid' else (z_bot + 0.14 if handle_pos == 'low' else h / 2.0 - 0.14)
                hl = float(np.clip(handle_len, 0.04, leaf_h * 0.5))
                p_top = _rot_xy(hx_loc, 0.026)
                p_base1 = _rot_xy(hx_loc, 0.0)
                rod(f'handle_bar_{di}', (p_top[0], p_top[1], hz - hl / 2.0), (p_top[0], p_top[1], hz + hl / 2.0), 0.012, mat_handle)
                rod(f'handle_st1_{di}', (p_base1[0], p_base1[1], hz - hl / 2.0 + 0.01), (p_top[0], p_top[1], hz - hl / 2.0 + 0.01), 0.009, mat_handle)
                rod(f'handle_st2_{di}', (p_base1[0], p_base1[1], hz + hl / 2.0 - 0.01), (p_top[0], p_top[1], hz + hl / 2.0 - 0.01), 0.009, mat_handle)

    def stencil_text(name, text, center, normal, height, m, extrude=0.002, up=None):
        """Place crisp, GUARANTEED NON-MIRRORED 3D text in WORLD coordinates!
        `center`: world (x, y, z) on surface; `normal`: outward unit vector pointing TOWARD viewer.
        Optional `up`: world vector for text top direction (useful on horizontal lids/tops).
        Right-handed basis: local +X = right when facing surface (cross(up, normal)), +Y = up, +Z = normal.
        """
        mk = f"{zone_tag}/{m}"
        if mk not in materials:
            materials[mk] = make_pbr_mat(mk, '#A03E32')
        text_spec.append(dict(
            name=f"{zone_tag}/{name}",
            text=str(text),
            center=list(map(float, center)),
            normal=list(map(float, normal)),
            up=list(map(float, up)) if up is not None else None,
            height=float(np.clip(height, 0.01, 1.0)),
            extrude=float(np.clip(extrude, 0.0005, 0.02)),
            mk=mk,
        ))

    def light(name, p, target, power, size, color=(1.0, 0.95, 0.88)):
        lights_spec.append(dict(type='AREA', name=f"{zone_tag}/{name}", p=list(map(float, p)),
                                target=list(map(float, target)), power=float(power),
                                size=list(map(float, size)), color=list(map(float, color))))

    def point(name, p, power, color=(1.0, 0.95, 0.88), radius=0.05):
        lights_spec.append(dict(type='POINT', name=f"{zone_tag}/{name}", p=list(map(float, p)),
                                power=float(power), color=list(map(float, color)), radius=float(radius)))

    def sun(name, direction, power=3.0, color=(1.0, 0.98, 0.94), angle=2.0):
        lights_spec.append(dict(type='SUN', name=f"{zone_tag}/{name}", direction=list(map(float, direction)),
                                power=float(power), color=list(map(float, color)), angle=float(angle)))

    raw = code_path.read_text()
    if '```' in raw:
        blocks = raw.split('```')
        cand = [b for i, b in enumerate(blocks) if i % 2 == 1]
        code = max(cand, key=len) if cand else raw
        if code.lstrip().startswith('python'): code = code.lstrip()[6:]
    else:
        code = raw
    import unicodedata as _ud
    code = ''.join(
        str(_ud.digit(ch)) if (ord(ch) > 127 and _ud.category(ch) == 'Nd') else ch
        for ch in code
    )
    tree = ast.parse(code, str(code_path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.With)):
            raise ValueError(f"Disallowed statement: {ast.dump(node)}")
    import builtins
    allowed_b = 'abs all any bool dict enumerate float int len list map max min range reversed round set sorted str sum tuple zip pow isinstance print slice divmod iter next filter chr ord ValueError RuntimeError'.split()
    scope = {k: v for k, v in globals().items() if k in vars(math) or k in ('math', 'np')}
    scope.update({f.__name__: f for f in (
        mat, tex_mat, decal, obj, box, soft, rod, tube, lathe, prism, mesh, cabinet, stencil_text,
        light, point, sun, hide_objects, unhide_objects, hide_astra,
        adjust_object, edit_material, set_exposure, set_world, scale_existing_lights,
        remove_light, edit_light
    )})
    scope['begin_object'] = obj
    scope['end_object'] = lambda: None
    scope['__builtins__'] = {k: getattr(builtins, k) for k in allowed_b}
    exec(compile(tree, str(code_path), 'exec'), scope)

    created = 0
    for key, spec in objects_spec.items():
        if not spec['parts']: continue
        verts = []; faces = []; mat_list = []; mat_idx_map = {}; face_mats = []; smooth_flags = []
        part_boxes = []
        all_part_boxes = []
        M_obj = Matrix.Translation(Vector(spec['at'])) @ Euler((0.0, 0.0, math.radians(spec['yaw'])), 'XYZ').to_matrix().to_4x4()
        R3 = np.array(M_obj.to_3x3())
        t3 = np.array(M_obj.to_translation())
        is_shell_like = (zone_tag == 'shell' or 'wall' in key.lower() or 'partition' in key.lower() or 'return' in key.lower())
        # Coplanar Z-fighting de-overlap guard: prevents Cycles self-shadow black faces
        # when Astra layers a thin laminate/veneer box coplanar (0.000m gap) with a core slab!
        part_list = [(pname, np.asarray(pv, float).copy(), pf, mk, sm) for pname, pv, pf, mk, sm in spec['parts']]
        p_aabbs = [(p[1].min(axis=0), p[1].max(axis=0)) for p in part_list]
        for j in range(len(part_list)):
            loj, hij = p_aabbs[j]
            szj = hij - loj
            # Check horizontal thin top veneer/laminate (<= 2.2cm thick) coplanar with a thicker core slab
            if szj[2] <= 0.022 and (szj[0] * szj[1]) >= 0.03:
                for i in range(len(part_list)):
                    if i == j:
                        continue
                    loi, hii = p_aabbs[i]
                    szi = hii - loi
                    if szi[2] <= szj[2] + 0.001 and i > j:
                        continue
                    if abs(hij[2] - hii[2]) < 0.0012:
                        ix = max(0.0, min(hij[0], hii[0]) - max(loj[0], loi[0]))
                        iy = max(0.0, min(hij[1], hii[1]) - max(loj[1], loi[1]))
                        if (ix * iy) / max(1e-6, min(szj[0] * szj[1], szi[0] * szi[1])) >= 0.70:
                            part_list[j][1][:, 2] += 0.0015
                            p_aabbs[j] = (part_list[j][1].min(axis=0), part_list[j][1].max(axis=0))
                            break
        for pname, pv, pf, mk, sm in part_list:
            if mk not in mat_idx_map:
                mat_idx_map[mk] = len(mat_list)
                mat_list.append(materials[mk])
            mi = mat_idx_map[mk]
            off = len(verts)
            verts.extend(pv.tolist())
            for face in pf:
                faces.append(tuple(off + idx for idx in face))
                face_mats.append(mi)
                smooth_flags.append(sm)
            # Track individual solid part world AABBs for encroachment, sink-cavity & open-plumbing audits
            pw = pv @ R3.T + t3
            plo_p, phi_p = pw.min(axis=0), pw.max(axis=0)
            all_part_boxes.append((pname, plo_p, phi_p))
            if is_shell_like:
                part_boxes.append((pname, plo_p, phi_p))
        me = bpy.data.meshes.new(key)
        me.from_pydata(verts, [], faces)
        for m in mat_list: me.materials.append(m)
        for poly, mi, sm in zip(me.polygons, face_mats, smooth_flags):
            poly.material_index = mi; poly.use_smooth = sm
        me.update()
        # Generate clean box-projected UVs (normalized per object bounds) so tex_mat() renders crisply on any box/mesh!
        if len(me.polygons) > 0:
            uv_layer = me.uv_layers.new(name='UVMap')
            v_arr = np.array([list(v.co) for v in me.vertices], dtype=np.float32)
            v_lo = v_arr.min(axis=0)
            v_span = np.maximum(v_arr.max(axis=0) - v_lo, 1e-4)
            for poly in me.polygons:
                nx, ny, nz = abs(poly.normal.x), abs(poly.normal.y), abs(poly.normal.z)
                for li in poly.loop_indices:
                    co = v_arr[me.loops[li].vertex_index]
                    if nz >= nx and nz >= ny:
                        u, v_c = (co[0] - v_lo[0]) / v_span[0], (co[1] - v_lo[1]) / v_span[1]
                    elif nx >= ny:
                        u, v_c = (co[1] - v_lo[1]) / v_span[1], (co[2] - v_lo[2]) / v_span[2]
                    else:
                        u, v_c = (co[0] - v_lo[0]) / v_span[0], (co[2] - v_lo[2]) / v_span[2]
                    uv_layer.data[li].uv = (float(u), float(v_c))
        ob = bpy.data.objects.new(key, me)
        ob.location = Vector(spec['at'])
        ob.rotation_euler = Euler((0.0, 0.0, math.radians(spec['yaw'])), 'XYZ')
        ob['method'] = f"from_scratch_astra_{zone_tag}"
        coll.objects.link(ob)
        for pname, plo, phi in part_boxes:
            astra_shell_panels.append((ob, f"{key}::{pname}", plo, phi))
        for pname, plo, phi in all_part_boxes:
            astra_all_panels.append((ob, zone_tag, key, pname, plo, phi))
        created += 1

    # Materialize crisp right-handed UV [0..1]x[0..1] textured decal quads
    for ds in decal_spec:
        n = np.asarray(ds['normal'], float)
        nn = np.linalg.norm(n)
        n = np.array([0.0, -1.0, 0.0]) if nn < 1e-6 else (n / nn)
        up = np.asarray(ds['up'], float) if ds.get('up') is not None else (np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.95 else np.array([0.0, -1.0, 0.0]))
        right = np.cross(up, n)
        if np.linalg.norm(right) < 1e-6:
            up = np.array([1.0, 0.0, 0.0])
            right = np.cross(up, n)
        right /= max(np.linalg.norm(right), 1e-9)
        up = np.cross(n, right)
        c0 = np.asarray(ds['center'], float)
        hw, hh = 0.5 * ds['size_wh'][0], 0.5 * ds['size_wh'][1]
        qverts = [
            (c0 - hw * right - hh * up).tolist(),
            (c0 + hw * right - hh * up).tolist(),
            (c0 + hw * right + hh * up).tolist(),
            (c0 - hw * right + hh * up).tolist(),
        ]
        dme = bpy.data.meshes.new(ds['name'])
        dme.from_pydata(qverts, [], [(0, 1, 2, 3)])
        dme.materials.append(materials[ds['mk']])
        dme.update()
        uvl = dme.uv_layers.new(name='UVMap')
        for li, uv_pt in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
            uvl.data[li].uv = uv_pt
        dob = bpy.data.objects.new(ds['name'], dme)
        dob['method'] = f"from_scratch_astra_{zone_tag}"
        coll.objects.link(dob)
        created += 1

    # Materialize right-handed 3D stencil text objects
    for ts in text_spec:
        n = np.asarray(ts['normal'], float)
        n_norm = np.linalg.norm(n)
        if n_norm < 1e-6:
            n = np.array([0.0, -1.0, 0.0])
        else:
            n = n / n_norm
        if ts.get('up') is not None:
            up = np.asarray(ts['up'], float)
        else:
            up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.95 else np.array([0.0, -1.0, 0.0])
        right = np.cross(up, n)
        if np.linalg.norm(right) < 1e-6:
            up = np.array([1.0, 0.0, 0.0])
            right = np.cross(up, n)
        right /= max(np.linalg.norm(right), 1e-9)
        up = np.cross(n, right)
        # Rotation matrix whose columns are (right, up, n) -> local +X=right, +Y=up, +Z=outward normal!
        R = Matrix(((right[0], up[0], n[0], ts['center'][0]),
                    (right[1], up[1], n[1], ts['center'][1]),
                    (right[2], up[2], n[2], ts['center'][2]),
                    (0.0, 0.0, 0.0, 1.0)))
        cd = bpy.data.curves.new(ts['name'], type='FONT')
        cd.body = ts['text']
        cd.size = ts['height']
        cd.align_x = 'CENTER'
        cd.align_y = 'CENTER'
        cd.extrude = ts['extrude']
        tob = bpy.data.objects.new(ts['name'], cd)
        tob.matrix_world = R
        tob.data.materials.append(materials[ts['mk']])
        coll.objects.link(tob)
        created += 1

    for ls in lights_spec:
        if ls['type'] == 'AREA':
            ld = bpy.data.lights.new(ls['name'], type='AREA')
            ld.energy = float(np.clip(ls['power'], 0.5, 5000.0))
            ld.color = tuple(np.clip(ls['color'], 0.0, 1.0))
            ld.shape = 'RECTANGLE'
            ld.size = float(np.clip(ls['size'][0], 0.05, 8.0))
            ld.size_y = float(np.clip(ls['size'][1], 0.05, 8.0))
            lob = bpy.data.objects.new(ls['name'], ld)
            p = Vector(ls['p']); tgt = Vector(ls['target'])
            lob.location = p
            dvec = tgt - p
            if dvec.length > 1e-5: lob.rotation_euler = dvec.to_track_quat('-Z', 'Y').to_euler()
            coll.objects.link(lob)
        elif ls['type'] == 'POINT':
            ld = bpy.data.lights.new(ls['name'], type='POINT')
            ld.energy = float(np.clip(ls['power'], 0.5, 3000.0))
            ld.color = tuple(np.clip(ls['color'], 0.0, 1.0))
            ld.shadow_soft_size = float(np.clip(ls.get('radius', 0.05), 0.01, 1.0))
            lob = bpy.data.objects.new(ls['name'], ld)
            lob.location = Vector(ls['p'])
            coll.objects.link(lob)
        elif ls['type'] == 'SUN':
            ld = bpy.data.lights.new(ls['name'], type='SUN')
            ld.energy = float(np.clip(ls['power'], 0.1, 20.0))
            ld.color = tuple(np.clip(ls['color'], 0.0, 1.0))
            ld.angle = math.radians(float(np.clip(ls.get('angle', 2.0), 0.1, 45.0)))
            lob = bpy.data.objects.new(ls['name'], ld)
            lob.rotation_euler = Vector(ls['direction']).to_track_quat('-Z', 'Y').to_euler()
            coll.objects.link(lob)
    print(f"Zone {zone_tag}: created {created} objects ({len(text_spec)} stencil texts), {len(lights_spec)} lights")

for idx, cp in enumerate(code_paths):
    ztag = cp.parent.name if cp.stem == 'scene' and cp.parent.name else cp.stem
    execute_code_file(cp, ztag)

# 4. AUTOMATED SHELL-VS-FOREGROUND ENCROACHMENT AUDIT
# Detect any visible in-house foreground object whose vertices are buried inside a visible Astra shell panel!
encroachments = []
for item in fg_inventory:
    iid = int(item['id'])
    ob = fg_by_id.get(iid)
    if ob is None or ob.hide_render:
        continue
    pts = fg_sample_verts.get(iid)
    if pts is None or len(pts) == 0:
        continue
    # Skip large architectural-scale foregrounds (e.g., full kitchen counters/cabinets); focus on objects < 0.35 m^3
    lo, hi = np.array(item['bounds'][0]), np.array(item['bounds'][1])
    vol = float(np.prod(np.maximum(hi - lo, 0.001)))
    if vol > 0.35:
        continue
    for aob, panel_name, plo, phi in astra_shell_panels:
        if aob.hide_render:
            continue
        # Only check solid structural panels with thickness >= 2cm (ignore thin floor/ceiling slabs outside object Z)
        psize = phi - plo
        if float(np.min(psize)) < 0.015:
            continue
        # Ignore giant floor/ceiling slabs (area > 2 m^2 and thin in Z)
        if psize[2] < 0.12 and psize[0] * psize[1] > 1.5:
            continue
        inside = np.all((pts >= plo - 0.003) & (pts <= phi + 0.003), axis=1)
        frac = float(np.mean(inside))
        if frac >= 0.25:
            encroachments.append({
                'kind': 'SHELL_BURY_FG',
                'fg_id': iid,
                'fg_label': item['label'],
                'fg_bounds': item['bounds'],
                'buried_fraction': round(frac, 3),
                'encroaching_panel': panel_name,
                'panel_bounds': [np.round(plo, 3).tolist(), np.round(phi, 3).tolist()],
            })

# 4a-extra. ARCHITECTURAL CAVITY & OPEN-PLUMBING AUDIT (catches sealed sinks & hallucinated under-sink cabinets)
# STRICTLY GT-3D-FREE: reads ONLY observation-derived `obs_anchors.json` (from shared training 2D masks + GT depth).
# NEVER reads GT 3D bbox file `raw_arch_anchors.json`.
obs_audit_path = rdir / 'obs_anchors.json'
if (rdir / 'raw_arch_anchors.json').exists() and not obs_audit_path.exists():
    print("WARNING: Ignoring GT-3D `raw_arch_anchors.json`; supply observation-only `obs_anchors.json` from prepare_equal_inputs.py.")
if obs_audit_path.exists():
    raw_anchors = json.loads(obs_audit_path.read_text()).get('anchors', [])
    SINK_EXCLUDE = ('pipe', 'faucet', 'tap', 'rack', 'caddy', 'brush', 'soap', 'sponge', 'mat', 'cabinet', 'dispenser')
    CAB_ANCHOR_KEYS = ('cabinet', 'cupboard', 'vanity', 'dishwasher', 'washing machine', 'washer', 'drawer')
    PIPE_ANCHOR_KEYS = ('sink pipe', 'drain pipe', 'plumbing', 'radiator')

    # (i) SINK_BASIN_SEALED: flag any visible Astra solid top/shelf/counter slab slicing across a recessed sink bowl
    sink_anchors = [
        a for a in raw_anchors
        if any(k in a['label'].lower() for k in ('sink', 'basin'))
        and not any(ex in a['label'].lower() for ex in SINK_EXCLUDE)
    ]
    seen_sink_hits = set()
    for sa in sink_anchors:
        slo = np.asarray(sa['lo'], float)
        shi = np.asarray(sa['hi'], float)
        ssz = shi - slo
        if float(ssz[0]) < 0.18 or float(ssz[1]) < 0.18 or float(ssz[2]) < 0.05:
            continue
        # Inner 70% XY of basin and upper-interior Z band below the rim
        ix0, ix1 = slo[0] + 0.15 * ssz[0], shi[0] - 0.15 * ssz[0]
        iy0, iy1 = slo[1] + 0.15 * ssz[1], shi[1] - 0.15 * ssz[1]
        inner_area = max(1e-6, (ix1 - ix0) * (iy1 - iy0))
        z_mid = slo[2] + 0.25 * ssz[2]
        z_rim = shi[2] - 0.005
        for aob, ztag, okey, pname, plo, phi in astra_all_panels:
            if aob.hide_render:
                continue
            ok_l = okey.lower()
            pn_l = pname.lower()
            # Exempt actual recessed sink bowl/faucet/drain/pipe parts, NEVER exempt cabinet 'top'/'shelf' or solid counter slabs
            is_top_or_shelf = (pn_l == 'top' or pn_l.startswith('shelf'))
            if not is_top_or_shelf and any(k in ok_l or k in pn_l for k in ('bowl', 'basin', 'faucet', 'tap', 'spout', 'drain', 'pipe', 'strainer')):
                continue
            psize = phi - plo
            if float(np.min(psize)) < 0.004:
                continue
            # Ignore room-wide floor/ceiling slabs and tall rotated exterior backdrop walls
            if psize[2] < 0.12 and psize[0] * psize[1] > 4.0:
                continue
            if psize[2] > 1.5 and psize[0] * psize[1] > 2.5:
                continue
            if not (plo[2] < z_rim and phi[2] > z_mid):
                continue
            ox = max(0.0, min(float(phi[0]), ix1) - max(float(plo[0]), ix0))
            oy = max(0.0, min(float(phi[1]), iy1) - max(float(plo[1]), iy0))
            xy_cov = (ox * oy) / inner_area
            if xy_cov >= 0.45:
                sig = (int(sa['id']), okey, pname)
                if sig not in seen_sink_hits:
                    seen_sink_hits.add(sig)
                    encroachments.append({
                        'kind': 'SINK_BASIN_SEALED',
                        'fg_id': int(sa['id']),
                        'fg_label': sa['label'],
                        'fg_bounds': [sa['lo'], sa['hi']],
                        'buried_fraction': round(xy_cov, 3),
                        'encroaching_panel': f"{okey}::{pname}",
                        'panel_bounds': [np.round(plo, 3).tolist(), np.round(phi, 3).tolist()],
                        'fix_hint': 'Pass open_top=True (and shelves=0) to sink base cabinet(...) or cut countertop cleanly around sink bowl; NEVER seal a recessed sink!',
                    })

    # (ii) OPEN_PLUMBING_ENCLOSED: flag hallucinated cabinets/boxes sealing exposed sink pipes/plumbing with no cabinet anchor
    pipe_anchors = [a for a in raw_anchors if any(k in a['label'].lower() for k in PIPE_ANCHOR_KEYS)]
    cab_anchors = [a for a in raw_anchors if any(k in a['label'].lower() for k in CAB_ANCHOR_KEYS)]
    # Group visible Astra non-shell objects by world AABB (catches hollow cabinets enclosing open pipes!)
    astra_obj_boxes = {}
    for aob, ztag, okey, pname, plo, phi in astra_all_panels:
        if aob.hide_render:
            continue
        if okey not in astra_obj_boxes:
            astra_obj_boxes[okey] = [aob, ztag, plo.copy(), phi.copy()]
        else:
            astra_obj_boxes[okey][2] = np.minimum(astra_obj_boxes[okey][2], plo)
            astra_obj_boxes[okey][3] = np.maximum(astra_obj_boxes[okey][3], phi)
    for pa in pipe_anchors:
        plo_a = np.asarray(pa['lo'], float)
        phi_a = np.asarray(pa['hi'], float)
        parea = max(1e-6, (phi_a[0] - plo_a[0]) * (phi_a[1] - plo_a[1]))
        pvol = max(1e-6, float(np.prod(np.maximum(phi_a - plo_a, 1e-3))))
        # Check if a genuine base-cabinet anchor covers this plumbing footprint in raw annotations
        has_real_cab = False
        for ca in cab_anchors:
            clo, chi = np.asarray(ca['lo'], float), np.asarray(ca['hi'], float)
            if clo[2] < phi_a[2] and chi[2] > plo_a[2]:
                ox = max(0.0, min(chi[0], phi_a[0]) - max(clo[0], plo_a[0]))
                oy = max(0.0, min(chi[1], phi_a[1]) - max(clo[1], plo_a[1]))
                if (ox * oy) / parea >= 0.30:
                    has_real_cab = True
                    break
        if has_real_cab:
            continue
        for okey, (aob, ztag, olo, ohi) in astra_obj_boxes.items():
            ok_l = okey.lower()
            if any(k in ok_l for k in ('pipe', 'tube', 'hose', 'trap', 'drain', 'plumb', 'radiator', 'floor', 'ceiling', 'wall', 'room')):
                continue
            osz = ohi - olo
            if float(np.prod(np.maximum(osz, 1e-3))) < 0.06:
                continue
            if osz[0] * osz[1] > 4.0 and osz[2] < 0.15:
                continue
            inter = np.maximum(0.0, np.minimum(ohi, phi_a) - np.maximum(olo, plo_a))
            vfrac = float(np.prod(inter)) / pvol
            if vfrac >= 0.25:
                encroachments.append({
                    'kind': 'OPEN_PLUMBING_ENCLOSED',
                    'fg_id': int(pa['id']),
                    'fg_label': pa['label'],
                    'fg_bounds': [pa['lo'], pa['hi']],
                    'buried_fraction': round(vfrac, 3),
                    'encroaching_panel': okey,
                    'panel_bounds': [np.round(olo, 3).tolist(), np.round(ohi, 3).tolist()],
                    'fix_hint': 'Exposed plumbing has NO base cabinet anchor! Remove hallucinated base cabinet with hide_astra(...) and leave the under-sink bay open!',
                })

    # (iii) EXTERIOR_OUTLIER_MESH: flag any visible Astra mesh placed far (>0.55m) outside observed room bounds
    # (prevents giant exterior backdrop walls 2-3m behind windows from destroying 3D Scene CD & F@5cm!)
    room_bounds_raw = json.loads(obs_audit_path.read_text()).get('room_bounds')
    if room_bounds_raw is None and (rdir / 'room_depth_summary.json').exists():
        room_bounds_raw = json.loads((rdir / 'room_depth_summary.json').read_text()).get('room_bounds')
    if room_bounds_raw and len(room_bounds_raw) == 2:
        rlo = np.asarray(room_bounds_raw[0], float)
        rhi = np.asarray(room_bounds_raw[1], float)
        for okey, (aob, ztag, olo, ohi) in astra_obj_boxes.items():
            if aob.hide_render:
                continue
            over_xy = max(
                float(rlo[0] - olo[0]), float(ohi[0] - rhi[0]),
                float(rlo[1] - olo[1]), float(ohi[1] - rhi[1]),
            )
            over_z = max(float(rlo[2] - 0.50 - olo[2]), float(ohi[2] - (rhi[2] + 0.80)))
            if over_xy > 0.55 or over_z > 0.0:
                encroachments.append({
                    'kind': 'EXTERIOR_OUTLIER_MESH',
                    'fg_id': -1,
                    'fg_label': okey,
                    'fg_bounds': [np.round(rlo, 3).tolist(), np.round(rhi, 3).tolist()],
                    'buried_fraction': round(max(over_xy, over_z), 3),
                    'encroaching_panel': okey,
                    'panel_bounds': [np.round(olo, 3).tolist(), np.round(ohi, 3).tolist()],
                    'fix_hint': f'Astra mesh "{okey}" extends {over_xy:.2f}m outside observed room_bounds! NEVER build exterior backdrop walls/courtyards >0.35m outside windows (it blows up 3D Scene CD). Call hide_astra("{okey}") and, if a window backing is needed, place a thin flush plane <=0.15m behind the glass.',
                })

    # (iv) FIXTURE_MISSING_OR_HIDDEN: flag primary anchored fixtures (sink/counter/workbench/toilet/stove) with zero visible geometry
    # (catches accidental Stage C `hide_astra(...)` deleting a sink or counter without rebuilding it!)
    PRIMARY_FIXTURE_KEYS = ('sink', 'basin', 'kitchen counter', 'countertop', 'workbench', 'laboratory bench', 'toilet', 'bathtub', 'stove')
    PRIMARY_FIXTURE_EX = ('pipe', 'faucet', 'tap', 'rack', 'caddy', 'brush', 'soap', 'sponge', 'mat', 'dispenser', 'paper', 'roll', 'towel')
    all_vis_boxes = [(olo, ohi) for _, (aob, _, olo, ohi) in astra_obj_boxes.items() if not aob.hide_render]
    for iid_fg, ob_fg in fg_by_id.items():
        if ob_fg.hide_render:
            continue
        pts_fg = np.array([ob_fg.matrix_world @ Vector(c) for c in ob_fg.bound_box], dtype=float)
        all_vis_boxes.append((pts_fg.min(axis=0), pts_fg.max(axis=0)))
    for fa in raw_anchors:
        flab = str(fa.get('label', '')).lower()
        if not any(k in flab for k in PRIMARY_FIXTURE_KEYS) or any(ex in flab for ex in PRIMARY_FIXTURE_EX):
            continue
        flo = np.asarray(fa['lo'], float)
        fhi = np.asarray(fa['hi'], float)
        fsz = fhi - flo
        if float(np.max(fsz)) < 0.25:
            continue
        tol = 0.08
        fvol = max(1e-6, float(np.prod(np.maximum(fsz, 0.05))))
        max_ov = 0.0
        for vlo, vhi in all_vis_boxes:
            # Skip room-wide floor/ceiling slabs
            vsz = vhi - vlo
            if vsz[0] * vsz[1] > 4.0 and vsz[2] < 0.15:
                continue
            inter = np.maximum(0.0, np.minimum(vhi + tol, fhi) - np.maximum(vlo - tol, flo))
            ov = float(np.prod(inter)) / fvol
            if ov > max_ov:
                max_ov = ov
        if max_ov < 0.08:
            encroachments.append({
                'kind': 'FIXTURE_MISSING_OR_HIDDEN',
                'fg_id': int(fa['id']),
                'fg_label': fa['label'],
                'fg_bounds': [fa['lo'], fa['hi']],
                'buried_fraction': round(1.0 - max_ov, 3),
                'encroaching_panel': 'MISSING_FIXTURE',
                'panel_bounds': [fa['lo'], fa['hi']],
                'fix_hint': f'Primary fixture id={fa["id"]} ({fa["label"]}) has almost NO visible geometry (max overlap {max_ov:.2f})! Never call hide_astra(...) on a sink/counter/workbench without rebuilding it in the same script.',
            })

    # (v) EMPTY_SHELL_VOID: guard against empty/comment-only Stage A shell scripts that cheat PSNR via flat world sky
    vis_astra_cnt = sum(1 for _, (aob, _, _, _) in astra_obj_boxes.items() if not aob.hide_render)
    if vis_astra_cnt < 2:
        encroachments.append({
            'kind': 'EMPTY_SHELL_VOID',
            'fg_id': -1,
            'fg_label': 'architectural_shell',
            'fg_bounds': [room_bounds_raw[0], room_bounds_raw[1]] if room_bounds_raw else [[0,0,0],[1,1,1]],
            'buried_fraction': 1.0,
            'encroaching_panel': 'EMPTY_SHELL',
            'panel_bounds': [[0,0,0],[0,0,0]],
            'fix_hint': f'Architectural shell has only {vis_astra_cnt} visible Astra objects! Build the complete floor, walls, ceiling, doors, and windows.',
        })

    # (vi) FURNITURE_OVERLAP: catch duplicate Astra furniture spawned on top of earlier Astra furniture
    # (e.g., Stage C spawning a second chair on top of Stage B's chair) AND Astra furniture colliding with kept in-house chairs
    FURN_KEYS = ('chair', 'stool', 'seat', 'visitor', 'guest', 'desk', 'table', 'sofa', 'couch')
    CHAIR_KEYS = ('chair', 'stool', 'seat', 'visitor', 'guest')
    vis_astra_furn = []
    for okey, (aob, ztag, olo, ohi) in astra_obj_boxes.items():
        if aob.hide_render:
            continue
        ok_l = okey.lower()
        if any(k in ok_l for k in FURN_KEYS) and not any(ex in ok_l for ex in ('wall', 'floor', 'ceiling', 'window', 'door', 'light', 'agenda', 'paper', 'remote')):
            osz = ohi - olo
            vol = float(np.prod(np.maximum(osz, 1e-3)))
            if vol >= 0.015:
                vis_astra_furn.append((okey, olo, ohi, vol, any(k in ok_l for k in CHAIR_KEYS)))
    for i_a in range(len(vis_astra_furn)):
        k1, lo1, hi1, v1, is_c1 = vis_astra_furn[i_a]
        for i_b in range(i_a + 1, len(vis_astra_furn)):
            k2, lo2, hi2, v2, is_c2 = vis_astra_furn[i_b]
            inter = np.maximum(0.0, np.minimum(hi1, hi2) - np.maximum(lo1, lo2))
            vi = float(np.prod(inter))
            iou_f = vi / max(1e-6, v1 + v2 - vi)
            cont_f = vi / max(1e-6, min(v1, v2))
            if (is_c1 and is_c2 and (iou_f >= 0.15 or cont_f >= 0.40)) or (iou_f >= 0.28 or cont_f >= 0.55):
                encroachments.append({
                    'kind': 'FURNITURE_OVERLAP',
                    'fg_id': -1,
                    'fg_label': k2,
                    'fg_bounds': [np.round(lo2, 3).tolist(), np.round(hi2, 3).tolist()],
                    'buried_fraction': round(max(iou_f, cont_f), 3),
                    'encroaching_panel': k1,
                    'panel_bounds': [np.round(lo1, 3).tolist(), np.round(hi1, 3).tolist()],
                    'fix_hint': f'Duplicate/overlapping Astra furniture: "{k2}" overlaps "{k1}" (IoU={iou_f:.2f}, cont={cont_f:.2f})! Always call hide_astra("{k1}") before replacing an earlier chair/desk.',
                })
    # Check Astra chairs spawned on top of kept in-house chairs, or Astra desks heavily intersecting kept chair seats
    for item in fg_inventory:
        iid_fg = int(item['id'])
        ob_fg = fg_by_id.get(iid_fg)
        if ob_fg is None or ob_fg.hide_render:
            continue
        flab_l = str(item.get('label', '')).lower()
        if not any(k in flab_l for k in CHAIR_KEYS):
            continue
        pts_fg = np.array([ob_fg.matrix_world @ Vector(c) for c in ob_fg.bound_box], dtype=float)
        flo, fhi = pts_fg.min(axis=0), pts_fg.max(axis=0)
        fvol = max(1e-6, float(np.prod(np.maximum(fhi - flo, 1e-3))))
        fctr = 0.5 * (flo[:2] + fhi[:2])
        for k1, lo1, hi1, v1, is_c1 in vis_astra_furn:
            inter = np.maximum(0.0, np.minimum(hi1, fhi) - np.maximum(lo1, flo))
            vi = float(np.prod(inter))
            iou_c = vi / max(1e-6, v1 + fvol - vi)
            cont_c = vi / max(1e-6, min(v1, fvol))
            cdist_xy = float(np.linalg.norm(0.5 * (lo1[:2] + hi1[:2]) - fctr))
            if is_c1 and (iou_c >= 0.12 or cont_c >= 0.35 or cdist_xy < 0.32):
                encroachments.append({
                    'kind': 'FURNITURE_OVERLAP',
                    'fg_id': iid_fg,
                    'fg_label': item['label'],
                    'fg_bounds': [np.round(flo, 3).tolist(), np.round(fhi, 3).tolist()],
                    'buried_fraction': round(max(iou_c, cont_c), 3),
                    'encroaching_panel': k1,
                    'panel_bounds': [np.round(lo1, 3).tolist(), np.round(hi1, 3).tolist()],
                    'fix_hint': f'Astra chair "{k1}" duplicates kept in-house chair id={iid_fg} ({item["label"]})! Call hide_astra("{k1}") instead of duplicating an existing chair.',
                })
            elif (not is_c1) and cont_c >= 0.42:
                encroachments.append({
                    'kind': 'FURNITURE_OVERLAP',
                    'fg_id': iid_fg,
                    'fg_label': item['label'],
                    'fg_bounds': [np.round(flo, 3).tolist(), np.round(fhi, 3).tolist()],
                    'buried_fraction': round(cont_c, 3),
                    'encroaching_panel': k1,
                    'panel_bounds': [np.round(lo1, 3).tolist(), np.round(hi1, 3).tolist()],
                    'fix_hint': f'Astra table/desk "{k1}" heavily interpenetrates kept chair id={iid_fg} ({cont_c*100:.0f}% overlap)! Shift/resize the table to match its exact top-down anchor.',
                })

(out_blend.parent / 'encroachment_audit.json').write_text(json.dumps(encroachments, indent=2))
if encroachments:
    print(f"WARNING: {len(encroachments)} encroachment / cavity / plumbing violations detected:")
    for e in encroachments[:12]:
        print(f"  - [{e.get('kind', 'SHELL_BURY_FG')}] id={e['fg_id']} ({e['fg_label']}): {e['buried_fraction']*100:.0f}% vs {e['encroaching_panel']} {e['panel_bounds']}")

# 4b. AUTOMATED GRAVITY-TILT AUDIT (flags visible upright furniture/appliances/cabinets tilted > 3.5 deg from +Z)
UPRIGHT_KEYS = ('cabinet', 'counter', 'dishwasher', 'fridge', 'refrigerator', 'microwave', 'coffee',
                'kettle', 'trash', 'bin', 'sink', 'toilet', 'locker', 'wardrobe', 'shelf', 'desk',
                'table', 'chair', 'bed', 'bottle', 'soap', 'switch', 'socket')
gravity_violations = []
for item in fg_manifest['items']:
    M_raw = item.get('matrix_world_from_canonical')
    if M_raw is None:
        continue
    iid = int(item['id'])
    ob = fg_by_id.get(iid)
    if ob is None or ob.hide_render:
        continue
    lbl = str(item.get('label', '')).lower()
    if not any(k in lbl for k in UPRIGHT_KEYS):
        continue
    # Trust verified AHA3D Lite + MARCO post-registration tilt_from_z_deg (raw GLB canonical axis can be offset from flat bottom!)
    if item.get('registration', '').startswith('AHA3D_Lite') and 'tilt_from_z_deg' in item:
        tilt_deg = float(item['tilt_from_z_deg'])
        if tilt_deg > 3.5:
            gravity_violations.append({
                'id': iid,
                'label': item.get('label', 'object'),
                'aligned_canon_axis': 'AHA3D_up',
                'tilt_from_z_deg': round(tilt_deg, 2),
            })
        continue
    M = np.asarray(M_raw, dtype=np.float64)
    R = M[:3, :3]
    det = float(np.linalg.det(R))
    if det <= 1e-12:
        continue
    Rn = R / (det ** (1.0 / 3.0))
    z_dots = np.abs(Rn[2, :])
    best_ax = int(np.argmax(z_dots))
    ax_sign = '+' if Rn[2, best_ax] >= 0 else '-'
    ax_name = ax_sign + ('X', 'Y', 'Z')[best_ax]
    tilt_deg = math.degrees(math.acos(float(np.clip(z_dots[best_ax], -1.0, 1.0))))
    if tilt_deg > 3.5:
        gravity_violations.append({
            'id': iid,
            'label': item.get('label', 'object'),
            'aligned_canon_axis': ax_name,
            'tilt_from_z_deg': round(tilt_deg, 2),
        })
(out_blend.parent / 'gravity_audit.json').write_text(json.dumps(gravity_violations, indent=2))
if gravity_violations:
    print(f"WARNING: {len(gravity_violations)} visible upright foregrounds tilted >3.5 deg from discrete +Z gravity axis:")
    for g in gravity_violations[:12]:
        print(f"  - id={g['id']} ({g['label']}): axis={g['aligned_canon_axis']} tilt={g['tilt_from_z_deg']} deg")

# 4c. AUTOMATED SCALE, SUPPORT-CONTACT & TRUNCATION AUDIT (strictly GT-3D-free!)
# Combines:
#   (1) Observation-only `obs_anchors.json` (from shared training 2D masks + GT depth) for scale/truncation checks
#   (2) Real downward Blender scene raycasts onto active reconstructed surfaces (floor/counters/desks/shelves)
#       to detect floating foregrounds with ZERO GT 3D bbox!
WALL_MOUNT_KEYS = ('switch', 'socket', 'outlet', 'mirror', 'picture', 'poster', 'paper', 'clock', 'sign',
                   'hook', 'towel', 'curtain', 'lamp', 'light', 'fan', 'vent', 'thermostat', 'pipe', 'faucet',
                   'cable', 'drawer')
scale_support_violations = []
obs_by_id = {}
if obs_audit_path.exists():
    obs_by_id = {int(a['id']): a for a in json.loads(obs_audit_path.read_text()).get('anchors', [])}

bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()

for item in fg_inventory:
    iid = int(item['id'])
    ob = fg_by_id.get(iid)
    if ob is None or ob.hide_render:
        continue
    pts_w = np.array([list(ob.matrix_world @ Vector(c)) for c in ob.bound_box], float)
    f_lo = pts_w.min(axis=0); f_hi = pts_w.max(axis=0); f_sz = f_hi - f_lo
    if float(np.max(f_sz)) < 0.06:
        continue  # skip tiny switches/sockets

    lbl_l = str(item.get('label', '')).lower()
    is_wall_or_hanging = any(k in lbl_l for k in WALL_MOUNT_KEYS)

    # (i) Real Blender downward support raycast (excluding self)
    support_gap_m = None
    support_hit_obj = None
    if not is_wall_or_hanging:
        prev_hide_vp = ob.hide_viewport
        ob.hide_viewport = True
        bpy.context.view_layer.update()
        deps_ex = bpy.context.evaluated_depsgraph_get()
        gaps = []
        hit_names = []
        cx, cy = 0.5 * (f_lo[0] + f_hi[0]), 0.5 * (f_lo[1] + f_hi[1])
        dx, dy = 0.25 * f_sz[0], 0.25 * f_sz[1]
        for sx_off, sy_off in [(0, 0), (dx, 0), (-dx, 0), (0, dy), (0, -dy)]:
            orig = Vector((cx + sx_off, cy + sy_off, f_lo[2] + 0.015))
            hit_ok, hit_loc, _, _, hit_ob, _ = sc.ray_cast(deps_ex, orig, Vector((0.0, 0.0, -1.0)), distance=1.5)
            if hit_ok and hit_ob is not None and not hit_ob.hide_render:
                gaps.append(float(f_lo[2] - hit_loc.z))
                hit_names.append(hit_ob.name)
        ob.hide_viewport = prev_hide_vp
        bpy.context.view_layer.update()
        if gaps:
            min_idx = int(np.argmin(np.abs(gaps)))
            support_gap_m = round(float(min(gaps)), 3)
            support_hit_obj = hit_names[min_idx]

    # (ii) Observation-only extent & base check (if obs_anchors.json is present)
    anc = obs_by_id.get(iid)
    ratios = None
    obs_dz0 = None
    truncated = False
    bloated_cluster = False
    underscaled = False
    obs_size_out = None
    obs_z0_out = None
    wd2 = item.get('witness_depth_f_2cm')
    if anc is not None:
        a_sz = np.asarray(anc['size'], float)
        obs_size_out = anc['size']
        obs_z0_out = anc['lo'][2]
        if float(np.max(a_sz)) >= 0.08:
            ratios = [round(float(f_sz[k] / max(a_sz[k], 1e-4)), 2) for k in range(3)]
            obs_dz0 = round(float(f_lo[2] - anc['lo'][2]), 3)
            # Detect vertical truncation or floating transparent-vessel label stubs
            truncated = bool(
                (ratios[2] < 0.78 and obs_dz0 > 0.05)
                or (
                    not is_wall_or_hanging
                    and support_gap_m is not None and support_gap_m > 0.045
                    and float(f_sz[2]) < 0.16 and float(a_sz[2]) < 0.16
                    and max(float(f_sz[0]), float(f_sz[1])) < 0.12
                )
            )
            bloated_cluster = bool(
                max(ratios) > 1.70 and (wd2 is not None and float(wd2) < 0.55)
            )
            # Healthy single-sided meshes (d2 >= 0.75) naturally extend behind the observed front face
            upper_lim = 1.65 if (wd2 is None or float(wd2) >= 0.75) else 1.40
            underscaled = bool(min(ratios) < 0.80 or (max(ratios) > upper_lim and (wd2 is None or float(wd2) < 0.75)))

    floating = bool(
        not is_wall_or_hanging and (
            (support_gap_m is not None and support_gap_m > 0.035)
            or (obs_dz0 is not None and obs_dz0 > 0.045)
        )
    )
    if truncated or bloated_cluster or underscaled or floating:
        sev = (
            (100.0 if bloated_cluster else 0.0)
            + (80.0 if truncated else 0.0)
            + (20.0 * min(float(support_gap_m or 0.0), 0.5) if floating else 0.0)
            + (10.0 * max(0.0, (max(ratios) - 1.35) if ratios else 0.0))
        )
        scale_support_violations.append({
            'id': iid,
            'label': item['label'],
            'obs_size_m': obs_size_out,
            'fg_size_m': [round(float(x), 3) for x in f_sz],
            'size_ratio_vs_obs': ratios,
            'witness_depth_f_2cm': wd2,
            'obs_z0_m': obs_z0_out,
            'fg_z0_m': round(float(f_lo[2]), 3),
            'obs_z0_gap_m': obs_dz0,
            'raycast_support_gap_m': support_gap_m,
            'raycast_support_obj': support_hit_obj,
            'flags': [k for k, v in [
                ('BLOAT_OR_CLUSTER_REPLACE', bloated_cluster),
                ('TRUNCATED_REPLACE_OR_RESEED', truncated),
                ('SCALE_MISMATCH', underscaled),
                ('FLOATING', floating),
            ] if v],
            '_sev': round(sev, 2),
        })
scale_support_violations.sort(key=lambda x: -x['_sev'])
for s in scale_support_violations:
    s.pop('_sev', None)
(out_blend.parent / 'scale_support_audit.json').write_text(json.dumps(scale_support_violations, indent=2))
if scale_support_violations:
    print(f"WARNING: {len(scale_support_violations)} visible foregrounds have scale/floating/truncation violations:")
    for s in scale_support_violations[:12]:
        print(f"  - id={s['id']} ({s['label']}): ratio={s['size_ratio_vs_obs']} ray_gap={s['raycast_support_gap_m']} obs_dz0={s['obs_z0_gap_m']} flags={s['flags']}")

# 5. Export fresh inventory.json alongside blend
inv_out = []
next_auto = 20000
visible_fg = 0
hidden_fg = 0
for o in sorted(sc.objects, key=lambda x: x.name):
    if o.name.startswith('inhouse/'):
        if o.hide_render:
            hidden_fg += 1
        else:
            visible_fg += 1
    if o.type != 'MESH' or o.hide_render:
        continue
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    lo = [round(min(v[i] for v in pts), 3) for i in range(3)]
    hi = [round(max(v[i] for v in pts), 3) for i in range(3)]
    iid = o.get('instance_id')
    if iid is None:
        iid = next_auto; next_auto += 1
        o['instance_id'] = iid
    inv_out.append({'id': int(iid), 'name': o.name, 'bounds': [lo, hi], 'polys': len(o.data.polygons)})

(out_blend.parent / 'inventory.json').write_text(json.dumps(inv_out, indent=2))
(rdir / 'fg_inventory.json').write_text(json.dumps(fg_inventory, indent=2))

# 5a. Comprehensive Astra-vs-Foreground Clipping / Interpenetration Audit (`clipping_audit.json`)
# Catches ANY visible foreground mesh (all sizes, after adjust_object) penetrating ANY visible Astra furniture/wall solid!
clipping_violations = []
_fg_world_pts_cache = {}
for item in fg_inventory:
    iid = int(item['id'])
    ob = fg_by_id.get(iid)
    if ob is None or ob.hide_render:
        continue
    raw_pts = fg_sample_verts.get(iid)
    if raw_pts is None or len(raw_pts) == 0:
        continue
    # Transform sampled vertices by current ob.matrix_world (captures adjust_object offsets!)
    mw = np.array(ob.matrix_world, dtype=np.float64)
    if np.allclose(mw, np.eye(4), atol=1e-4):
        pts_w = raw_pts
    else:
        pts_w = (raw_pts @ mw[:3, :3].T + mw[:3, 3]).astype(np.float32)
    _fg_world_pts_cache[iid] = pts_w
    flo, fhi = pts_w.min(axis=0), pts_w.max(axis=0)
    best_per_astra = {}
    for aob, ztag_a, akey, pname, plo, phi in astra_all_panels:
        if aob.hide_render:
            continue
        psize = phi - plo
        if float(np.min(psize)) < 0.015:
            continue
        # Ignore giant floor/ceiling slabs
        if psize[2] < 0.14 and (psize[0] * psize[1]) > 1.5:
            continue
        # Fast AABB overlap check with 1.5cm inset to avoid mere surface contact
        ov = np.minimum(fhi, phi) - np.maximum(flo, plo)
        if np.any(ov <= 0.015):
            continue
        inside = np.all((pts_w >= plo + 0.010) & (pts_w <= phi - 0.010), axis=1)
        frac = float(np.mean(inside))
        if frac >= 0.08:
            pen_m = float(np.min(ov))
            prev_hit = best_per_astra.get(akey)
            if prev_hit is None or frac > prev_hit['clipped_fraction']:
                best_per_astra[akey] = {
                    'kind': 'ASTRA_FG_CLIP',
                    'fg_id': iid,
                    'fg_label': item['label'],
                    'astra_object': akey,
                    'part': pname,
                    'clipped_fraction': round(frac, 3),
                    'penetration_m': round(pen_m, 3),
                    'fg_bounds': [np.round(flo, 2).tolist(), np.round(fhi, 2).tolist()],
                    'panel_bounds': [np.round(plo, 2).tolist(), np.round(phi, 2).tolist()],
                    'fix_hint': f"Trim/reposition '{akey}' via hide_astra+rebuild, OR adjust_object({iid})/hide_objects([{iid}])+rebuild cleanly.",
                }
    clipping_violations.extend(best_per_astra.values())
clipping_violations.sort(key=lambda r: -(r['clipped_fraction'] * max(r['penetration_m'], 0.02)))
(out_blend.parent / 'clipping_audit.json').write_text(json.dumps(clipping_violations, indent=2))
if clipping_violations:
    print(f"WARNING: {len(clipping_violations)} Astra-vs-FG clipping/interpenetration pairs detected:")
    for cv in clipping_violations[:8]:
        print(f"  - fg={cv['fg_id']} ({cv['fg_label']}) clips {cv['astra_object']}::{cv['part']} (frac={cv['clipped_fraction']}, pen={cv['penetration_m']}m)")

# 5b. Export full Astra scene_state.json (lights, materials, Astra objects) so repair rounds are never blind
astra_objs_out = []
for row in inv_out:
    if row['name'].startswith('inhouse/'):
        continue
    lo_b, hi_b = row['bounds']
    vol_b = max(0.0, (hi_b[0] - lo_b[0]) * (hi_b[1] - lo_b[1]) * (hi_b[2] - lo_b[2]))
    astra_objs_out.append({'name': row['name'], 'bounds': row['bounds'], 'polys': row['polys'], 'vol': round(vol_b, 4)})
astra_objs_out.sort(key=lambda r: -r['vol'])

lights_out = []
total_watts = 0.0
for o in sorted(sc.objects, key=lambda x: x.name):
    if o.type != 'LIGHT' or o.hide_render or o.data is None:
        continue
    l = o.data
    en = float(l.energy)
    if en <= 1e-4:
        continue
    if l.type in ('AREA', 'POINT', 'SPOT'):
        total_watts += en
    rec_l = {
        'name': o.name,
        'type': l.type,
        'power': round(en, 2),
        'color': [round(float(c), 2) for c in l.color[:3]],
        'p': [round(float(v), 2) for v in o.location],
    }
    if l.type == 'AREA':
        rec_l['size'] = [round(float(l.size), 2), round(float(l.size_y), 2)]
    lights_out.append(rec_l)

mats_out = []
for m in sorted(bpy.data.materials, key=lambda x: x.name):
    if m.name == 'InHouse_VertexColor' or not m.use_nodes:
        continue
    bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        continue
    bc = bsdf.inputs['Base Color'].default_value
    srgb_hex = '#' + ''.join(f'{int(round(np.clip(c, 0.0, 1.0) ** (1.0 / 2.2) * 255)):02x}' for c in bc[:3])
    em_s = float(bsdf.inputs['Emission Strength'].default_value) if 'Emission Strength' in bsdf.inputs else 0.0
    mats_out.append({
        'name': m.name,
        'hex': srgb_hex,
        'rough': round(float(bsdf.inputs['Roughness'].default_value), 2),
        'metal': round(float(bsdf.inputs['Metallic'].default_value), 2),
        'em': round(em_s, 2),
    })

scene_state_out = {
    'exposure': round(float(sc.view_settings.exposure), 3),
    'world_strength': round(float(bg.inputs[1].default_value), 3),
    'total_light_watts': round(total_watts, 1),
    'n_lights': len(lights_out),
    'lights': lights_out,
    'materials': mats_out,
    'astra_objects': astra_objs_out,
}
(out_blend.parent / 'scene_state.json').write_text(json.dumps(scene_state_out, indent=2))

bpy.context.preferences.filepaths.save_version = 0
out_blend.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
print(f"Saved from-scratch scene ({visible_fg} visible / {hidden_fg} hidden pure in-house foregrounds + {len(code_paths)} Astra modules, {len(inv_out)} visible meshes, {len(encroachments)} encroachments) -> {out_blend}")
