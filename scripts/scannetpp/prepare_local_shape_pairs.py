"""Fit seeded candidates, render camera-matched comparisons, and reserve audit views."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from rank_scene_photos import (PILOT, apply, content_hash, hits, orbit, ray_scene, read,
                              refine_pose, render, rigid_fit, sample_views, split_rows, write)
from fit_shapes import write_glb

TILE = 160
BACKGROUND = (32, 32, 32)


def tile(array, box, nearest=False):
    im = Image.fromarray(array).crop(box)
    return np.asarray(ImageOps.pad(im, (TILE, TILE), Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR,
                                    color=BACKGROUND if im.mode == 'RGB' else 0))


def crop(mask):
    y, x = np.where(mask)
    pad = max(4, round(.24 * max(np.ptp(x), np.ptp(y))))
    return tuple(map(int, (max(0,x.min()-pad), max(0,y.min()-pad),
                           min(mask.shape[1],x.max()+pad+1), min(mask.shape[0],y.max()+pad+1))))


def write_orbits(v, f, c, dest):
    v = v - (v.max(0) + v.min(0)) / 2
    orbit(v, f, c, dest/'orbit.png')
    v = v / max(np.linalg.norm(v, axis=1).max(), 1e-8)
    scene = ray_scene(v, f)
    y,x = np.mgrid[:128,:128]
    x = ((x+.5)/128-.5)*2.11
    y = (.5-(y+.5)/128)*2.11
    masks = []
    for i in range(8):
        a = i*np.pi/4
        eye = np.array([np.cos(a), np.sin(a), .17])
        eye /= np.linalg.norm(eye)
        right = np.cross([0,0,1], eye)
        right /= np.linalg.norm(right)
        up = np.cross(eye, right)
        rays = np.empty((128,128,6),'f4')
        rays[:,:,:3] = 3*eye+x[:,:,None]*right+y[:,:,None]*up
        rays[:,:,3:] = -eye
        _, mask = render(scene, rays, f, c)
        masks.append(mask)
    np.save(dest/'profiles.npy', np.stack(masks))


def measure_candidate(entry, fit_rows, select_rows, size, ref, dest, cached):
    dest.mkdir(exist_ok=True)
    if content_hash(entry['raw_npz']) != entry['raw_sha256']:
        raise ValueError('Candidate digest mismatch')
    if cached:
        with np.load(cached) as m:
            v,f,c = (m[k] for k in ('v','f','c'))
    else:
        with np.load(entry['raw_npz']) as m:
            mesh = (m['v'], m['f'], m['c'])
        fit = list(map(read, fit_rows))
        v,f,c = rigid_fit(mesh,fit)
        v = refine_pose(v,f,fit,size)
    np.savez_compressed(dest/'placed.npz', v=v,f=f,c=c)
    local = apply(v,ref)
    write_orbits(local, f,c,dest)
    scene = ray_scene(v,f)
    records = []
    panels = {k:[] for k in ('rgb','gray','visible','depth')}
    for row in select_rows:
        q = read(row)
        _,z,visible = hits(scene,q)
        observed = q.mask & q.owner & (q.z>.02) & np.isfinite(q.z)
        overlap = visible & q.mask
        good = observed & visible
        agreement = np.maximum(0, 1-abs(q.z[good]-z[good])/(.12*size)).sum()/max(1,observed.sum())
        iou = overlap.sum()/max(1,(visible | q.mask).sum())
        records.append(dict(frame=row['frame'],iou=float(iou),depth=float(agreement) if observed.any() else None))
        rgb,_ = render(scene,q.rr,f,c)
        gray,_ = render(scene,q.rr,f,np.full_like(c,200),-q.m[:3,2])
        box = crop(q.mask)
        for name,img in [('rgb',rgb),('gray',gray)]:
            panels[name].append(tile(np.where(visible[:,:,None],img,32).astype('u1'),box))
        panels['visible'].append(tile(visible.astype('u1'),box,True))
        panels['depth'].append(tile(np.where(visible,z,0).astype('f4'),box,True))
    np.savez_compressed(dest/'panels.npz', **{k:np.stack(v) for k,v in panels.items()})
    return dict(id=entry['id'],sha=entry['raw_sha256'],view=entry['frame'],seed=entry['seed'],
                mask=entry['condition'],metrics=records)


def prepare(args):
    manifests = [json.loads(m.read_text()) for m in args.manifest]
    first = manifests[0]
    assert all(p['tag']==first['tag'] and p['views_manifest']==first['views_manifest'] for p in manifests)
    entries = [r for p in manifests for r in p['candidates']]
    assert len({r['id'] for r in entries}) == len(entries) and all(r['status']=='complete' for r in entries)
    plan = dict(first,candidates=entries)
    fit_rows, select_rows = split_rows(plan)
    if len(select_rows) < 2:
        source_frames = {r['frame'] for r in entries}
        extra = next((r for r in reversed(fit_rows) if r['frame'] not in source_frames and read(r).mask.any()), None)
        if extra is not None:
            fit_rows = [r for r in fit_rows if r['frame'] != extra['frame']]
            select_rows.append(extra)
    fit = [read(r) for r in fit_rows]
    fit_rows = [v.q for v in fit if v.mask.any()]
    select_rows = [r for r in select_rows if read(r).mask.any()]
    views = json.loads(Path(first['views_manifest']).read_text())
    checks = [r for split in ('witness','official') for r in views[split] if read(r).mask.any()]
    assert not ({r['frame'] for r in checks} & {r['frame'] for r in fit_rows+select_rows})
    assert not ({r['frame'] for r in select_rows+checks} & {r['frame'] for r in entries})
    clouds = []
    for q in fit:
        good=q.mask & q.owner & np.isfinite(q.z) & (q.z>.02)
        rays=q.rr[good][::5]
        clouds.append(rays[:,:3]+rays[:,3:]*q.z[good][::5,None])
    points=np.concatenate(clouds)
    size=max(.01,np.ptp(np.quantile(points,[.02,.98],axis=0),axis=0).max())
    ref=np.asarray(json.loads((PILOT/plan['scene']/'evidence/reference.json').read_text())['local_from_scan'])
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    photo,mask,depth,valid,angles,areas=[],[],[],[],[],[]
    for q in map(read,select_rows):
        box=crop(q.mask)
        photo.append(tile(q.rgb,box))
        mask.append(tile(q.mask.astype('u1'),box,True))
        depth.append(tile(q.z.astype('f4'),box,True))
        valid.append(tile((q.owner & q.mask & np.isfinite(q.z) & (q.z>.02)).astype('u1'),box,True))
        direction=q.m[:3,3]-np.median(points,axis=0)
        angles.append(direction/np.linalg.norm(direction))
        areas.append(int(q.mask.sum()))
    np.savez_compressed(out/'observations.npz',photo=photo,mask=mask,depth=depth,valid=valid,angles=angles,areas=areas)
    cached={}
    if args.cache:
        previous=json.loads((args.cache/'selection.json').read_text())
        if previous.get('placement_model')=='full_seed_similarity' and previous['fit']==[r['frame'] for r in fit_rows] and previous['selection_views']==[r['frame'] for r in select_rows]:
            cached={r['mesh_sha256']:str(args.cache/r['id']/'placed.npz') for r in previous['candidates']}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(measure_candidate,r,sample_views(fit_rows,8),select_rows,size,ref,out/r['id'],
                          cached.get(r['raw_sha256'])) for r in entries]
        candidates=[j.result() for j in jobs]
    write(out/'prepared.json',dict(tag=plan['tag'],size=float(size),frames=[q['frame'] for q in select_rows],
          fit=[q['frame'] for q in fit_rows],audit_rows=checks,ref=ref.tolist(),candidates=candidates,
          manifests=[str(m.resolve()) for m in args.manifest]))
    print(plan['tag'],len(entries),'candidates, reused poses',len(cached),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',action='append',type=Path,required=True)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--output',type=Path,required=True)
    prepare(parser.parse_args())
