"""Render multiple camera JSON splits in a single Blender open (fast for large .blend files)."""
import bpy, json, sys, time
from mathutils import Matrix
from pathlib import Path

args = sys.argv[sys.argv.index('--') + 1:]
# Pairs of (cam_json, out_dir)
pairs = [(Path(args[i]), Path(args[i + 1])) for i in range(0, len(args), 2)]

s = bpy.context.scene
if not s.camera:
    cd = bpy.data.cameras.new('evaluation')
    s.camera = bpy.data.objects.new('evaluation', cd)
    s.collection.objects.link(s.camera)
s.camera.animation_data_clear()
s.camera.data.animation_data_clear()
s.render.use_persistent_data = True
s.render.engine = 'CYCLES'
s.cycles.samples = 24
s.cycles.use_denoising = True
try:
    pref = bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type = 'CUDA'
    pref.refresh_devices()
    for d in pref.devices:
        d.use = d.type == 'CUDA'
    s.cycles.device = 'GPU' if any(d.use for d in pref.devices) else 'CPU'
except (RuntimeError, TypeError):
    s.cycles.device = 'CPU'
s.render.film_transparent = False
s.render.image_settings.file_format = 'PNG'
s.render.image_settings.color_mode = 'RGB'
s.render.image_settings.color_depth = '8'

for cam_json, out in pairs:
    out.mkdir(exist_ok=True, parents=True)
    cameras = json.loads(cam_json.read_text())
    for c in cameras:
        k = c['K']; w = c['width']; h = c['height']; fx, fy = k[0][0], k[1][1]
        obj = s.camera
        obj.matrix_world = Matrix(c['c2w']) @ Matrix.Diagonal((1, -1, -1, 1))
        cd = obj.data; cd.type = 'PERSP'; cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36
        cd.lens = 36 * fx / w; cd.shift_x = (w / 2 - k[0][2]) / w; cd.shift_y = (k[1][2] - h / 2) * fx / fy / w
        cd.clip_start = 0.01; cd.clip_end = 200
        s.render.pixel_aspect_x = max(1.0, fy / fx); s.render.pixel_aspect_y = max(1.0, fx / fy)
        s.render.resolution_x = w; s.render.resolution_y = h; s.render.resolution_percentage = 100
        name = c['frame']
        s.render.filepath = str(out / (name + '.png'))
        start = time.time()
        bpy.ops.render.render(write_still=True)
        with (out / 'timing.jsonl').open('a') as f:
            f.write(json.dumps(dict(name=name, device=s.cycles.device, seconds=time.time() - start)) + '\n')
