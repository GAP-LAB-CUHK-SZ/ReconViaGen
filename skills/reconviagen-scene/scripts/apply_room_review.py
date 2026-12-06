"""Blender entry point. Apply a finite data-only patch in metric world coordinates."""
import bpy,sys,json,math
from pathlib import Path
import numpy as np
from mathutils import Vector,Matrix
sc=bpy.context.scene
patch_path,out=map(Path,sys.argv[sys.argv.index('--')+1:]);patch=json.loads(patch_path.read_text())
existing={o.get('instance_id'):o for o in sc.objects if o.type=='MESH'}
def vals(a,n,lo,hi):
    x=np.asarray(a,dtype=float)
    if x.shape!=(n,) or not np.all(np.isfinite(x)):raise ValueError('Invalid vector')
    return np.clip(x,lo,hi)
def mat(name,color,roughness=0.55,metallic=0.0,emission=0.0):
    m=bpy.data.materials.new(name);m.use_nodes=True
    c=(vals(color,3,0,255)/255)**2.2;p=m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(*c,1)
    p.inputs['Roughness'].default_value=float(np.clip(roughness,0.02,1.0))
    p.inputs['Metallic'].default_value=float(np.clip(metallic,0.0,1.0))
    p.inputs['Emission Color'].default_value=(*c,1)
    p.inputs['Emission Strength'].default_value=float(np.clip(emission,0.0,20.0))
    return m
if 'exposure_delta' in patch:
    sc.view_settings.exposure+=float(np.clip(patch['exposure_delta'],-.6,.6))
for ed in patch.get('adjust',[])[:40]:
    ob=existing.get(ed.get('id'))
    if not ob:continue
    if ed.get('hide',False):ob.hide_render=True
    delta=vals(ed.get('offset',[0,0,0]),3,-.4,.4)
    scale=vals(ed.get('scale',[1,1,1]),3,.45,1.8)
    rot_deg=vals(ed.get('rotation_delta',[0,0,0]),3,-180,180)
    center=sum((ob.matrix_world@Vector(v) for v in ob.bound_box),Vector((0,0,0)))/8
    rot_mat=Matrix.Identity(4)
    if not np.allclose(rot_deg,0):
        from mathutils import Euler
        rot_mat=Euler(np.radians(rot_deg),'XYZ').to_matrix().to_4x4()
    ob.matrix_world=(Matrix.Translation(Vector(delta)+center)@rot_mat@Matrix.Diagonal([*scale,1])@
                     Matrix.Translation(-center)@ob.matrix_world)
    gain=vals(ed.get('rgb_gain',[1,1,1]),3,.55,1.7)
    attr=ob.data.color_attributes.get('Color')
    if attr and not np.allclose(gain,1):
        a=np.empty(len(attr.data)*4,'f4');attr.data.foreach_get('color_srgb',a);a=a.reshape(-1,4)
        a[:,:3]=np.clip(a[:,:3]*gain,0,1);attr.data.foreach_set('color_srgb',a.ravel())
for med in patch.get('material_edit',[])[:30]:
    targets=[]
    if 'material' in med and med['material'] in bpy.data.materials:
        targets.append(bpy.data.materials[med['material']])
    elif 'id' in med and med['id'] in existing:
        targets.extend(m for m in existing[med['id']].data.materials if m is not None)
    for m in targets:
        if not m.use_nodes:continue
        p=m.node_tree.nodes.get('Principled BSDF')
        if not p:continue
        if 'base_color' in med:
            c=(vals(med['base_color'],3,0,255)/255)**2.2
            p.inputs['Base Color'].default_value=(*c,1)
        if 'roughness' in med:
            p.inputs['Roughness'].default_value=float(np.clip(med['roughness'],0.02,1.0))
        if 'metallic' in med:
            p.inputs['Metallic'].default_value=float(np.clip(med['metallic'],0.0,1.0))
        if 'emission_strength' in med:
            p.inputs['Emission Strength'].default_value=float(np.clip(med['emission_strength'],0.0,20.0))
        if 'alpha' in med and 'Alpha' in p.inputs:
            p.inputs['Alpha'].default_value=float(np.clip(med['alpha'],0.0,1.0))
for j,ed in enumerate(patch.get('add',[])[:70]):
    kind=ed['kind'];center=vals(ed['center'],3,-100,100);size=vals(ed['size'],3,.002,25)
    if kind=='box':bpy.ops.mesh.primitive_cube_add(size=1,location=center)
    elif kind=='ellipsoid':bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,radius=.5,location=center)
    elif kind=='cylinder':bpy.ops.mesh.primitive_cylinder_add(vertices=32,radius=.5,depth=1,location=center)
    elif kind=='ring':bpy.ops.mesh.primitive_torus_add(major_radius=.4,minor_radius=.1,location=center)
    else:raise ValueError('Unsupported primitive')
    ob=bpy.context.object;ob.dimensions=size;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    ob.rotation_euler=np.radians(vals(ed.get('rotation',[0,0,0]),3,-360,360))
    ob.name='Review '+str(ed.get('name',kind))[:48];ob['instance_id']=-1000*int(patch['round'])-j-1
    ob['method']='metered visual review '+str(patch['round'])
    ob.data.materials.append(mat(ob.name,ed['color'],ed.get('roughness',0.55),ed.get('metallic',0.0),ed.get('emission',0.0)))
    if kind=='box':
        b=ob.modifiers.new('Softened edge','BEVEL');b.width=min(.003,min(size)*.08);b.segments=2
for j,ld in enumerate(patch.get('add_light',[])[:12]):
    ltype=str(ld.get('type','AREA')).upper()
    if ltype not in ('AREA','POINT','SPOT','SUN'):continue
    ldata=bpy.data.lights.new(name=f"ReviewLight_{patch['round']}_{j}",type=ltype)
    ldata.energy=float(np.clip(ld.get('energy',50.0),0.1,5000.0))
    c=(vals(ld.get('color',[255,250,240]),3,0,255)/255)**2.2
    ldata.color=tuple(c)
    if ltype=='AREA':
        sz=vals(ld.get('size',[0.8,0.8]),2,0.05,10.0)
        ldata.shape='RECTANGLE';ldata.size=float(sz[0]);ldata.size_y=float(sz[1])
    lob=bpy.data.objects.new(name=ldata.name,object_data=ldata)
    lob.location=vals(ld['location'],3,-100,100)
    lob.rotation_euler=np.radians(vals(ld.get('rotation',[0,0,0]),3,-360,360))
    sc.collection.objects.link(lob)
g=np.asarray(patch.get('lamp_gain',1),dtype=float)
for l in bpy.data.lights:
    if g.shape==(3,):
        rgb=np.asarray(l.color)*vals(g,3,.4,2.2);power=max(float(rgb.max()),1e-6)
        l.color=rgb/power;l.energy*=power
    else:l.energy*=float(np.clip(g,.4,2.2))
sc['last_metered_round']=int(patch['round'])
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True)
