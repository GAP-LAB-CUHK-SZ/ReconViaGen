from pathlib import Path
import json,sys
import numpy as np,open3d as o3d
q=Path(__file__).resolve().parent
if str(q) not in sys.path: sys.path.insert(0,str(q))
from tasks import *
arms=['base','marco','off','on'];thread=4
def mesh(p):
 with np.load(p) as a:return a['v'],a['f']
def transform(v,T):return np.ascontiguousarray(v@T[:3,:3].T+T[:3,3],dtype='f4')
def surface_sample(v,f,n,seed):
 tri=v[f];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).astype('f8')*.5;total=area.sum()
 rng=np.random.default_rng(seed);ii=rng.choice(len(f),n,p=area/total);tri=tri[ii];u,w=rng.random((2,n));z=np.sqrt(u);pts=tri[:,0]*(1-z[:,None])+tri[:,1]*(z*(1-w))[:,None]+tri[:,2]*(z*w)[:,None]
 return np.ascontiguousarray(pts,dtype='f4'),float(total)
def tree(v,f):
 t=o3d.t.geometry.RaycastingScene(nthreads=thread);t.add_triangles(o3d.core.Tensor(np.ascontiguousarray(v,'f4')),o3d.core.Tensor(np.ascontiguousarray(f,'u4')));return t
def distance(t,p):
 return t.compute_distance(o3d.core.Tensor(np.ascontiguousarray(p,'f4')),nthreads=thread).numpy().copy()
def stats(p,r):
 pp,rp=float(np.mean(p<.02)),float(np.mean(r<.02));return dict(cd_mm=float((np.mean(p,dtype='f8')+np.mean(r,dtype='f8'))*500),pred_to_scan_mm=float(np.mean(p,dtype='f8')*1000),scan_to_pred_mm=float(np.mean(r,dtype='f8')*1000),precision_2cm=pp,recall_2cm=rp,f_2cm=2*pp*rp/max(1e-14,pp+rp))
def store(path,j):path.write_text(json.dumps(j,indent=1,allow_nan=False))
def scene(s,first=False,repeat=False,additive=False):
 import time
 arms=['off','on'] if repeat or additive else ['base','marco','off','on'];d=q/s;result_dir=q/'additive'/s if additive else d;gv,gf=mesh(d/'truth/room.npz');gpts,_=surface_sample(gv,gf,500000,734982+int(repeat)*1409);scene_gt=tree(gv,gf)
 rev={b:np.full(len(gpts),np.inf,dtype='f4') for b in arms}
 accum={b:[] for b in arms};out={};decl=rd(d/'plan.json')
 for i in ['fixed']+[str(o['id']) for o in decl]:
  v,f=mesh(d/'meshes'/(i+'.npz'))
  if i=='fixed':
   mats={b:np.eye(4) for b in arms};n=350000
  else:
   path=result_dir/('first-fits' if first else 'fits')/i/'result.json'
   while not path.exists():time.sleep(2)
   mats={k:np.array(t) for k,t in rd(path)['transform'].items()};n=30000
   out[i]={}
   if not repeat:
    g,faces=mesh(d/'truth'/(i+'.npz'));target=tree(g,faces);samples,_=surface_sample(g,faces,n,7355)
  unique={}
  for b in arms:unique.setdefault(mats[b].round(10).tobytes(),[]).append(b)
  for group in unique.values():
   T=mats[group[0]];posed=transform(v,T);ts=tree(posed,f);pts,area=surface_sample(posed,f,n,(5172 if i=='fixed' else int(i)+5172)+int(repeat)*1409)
   dp=distance(scene_gt,pts);mean=float(dp.mean(dtype='f8'));prec=float(np.mean(dp<.02))
   lo=posed.min(0);hi=posed.max(0);lb=np.maximum(np.maximum(lo-gpts,gpts-hi),0);lb2=np.einsum('ij,ij->i',lb,lb);bound=np.maximum.reduce([rev[b] for b in group]);idx=np.flatnonzero(lb2<=bound**2+1e-8)
   if len(idx):rr=distance(ts,gpts[idx])
   if i!='fixed' and not repeat:
    entry=stats(distance(target,pts),distance(ts,samples));entry['center_mm']=float(1000*np.linalg.norm((posed.max(0)+posed.min(0)-g.max(0)-g.min(0))/2))
   for b in group:
    if len(idx):rev[b][idx]=np.minimum(rev[b][idx],rr)
    accum[b].append((area,mean,prec))
    if i!='fixed' and not repeat:out[i][b]=entry
  if i!='fixed' and not repeat:
   store(result_dir/('first-instance3d.partial.json' if first else 'instance3d.partial.json'),out)
   if len(out)%10==0:print(s,len(out),'scored',flush=True)
 whole={}
 for b in arms:
  aa,dd,pp=np.array(accum[b]).T;pred=np.average(dd,weights=aa)*1000;p=np.average(pp,weights=aa);r=np.mean(rev[b]<.02);scan=rev[b].mean(dtype='f8')*1000
  whole[b]=dict(cd_mm=(pred+scan)/2,pred_to_scan_mm=pred,scan_to_pred_mm=scan,precision_2cm=p,recall_2cm=r,f_2cm=2*p*r/(p+r),modeled_area_m2=aa.sum())
 store(result_dir/(('first-' if first else '')+('repeat-' if repeat else '')+'scene3d.json'),dict(instances=out,whole=whole,scan_samples=len(gpts)));print(s,'WHOLE',whole,flush=True)
def historical(s):
 import trimesh
 d=src(s);vdir=V/'scenes'/s;out={};missing=0
 for rec in sorted((d/'records').glob('*.json')):
  a=rd(rec);tag=a['tag'];m=trimesh.load(d/'initial'/(tag+'.glb'),force='mesh',process=False)
  v=np.asarray(m.vertices,'f4');f=np.asarray(m.faces,'i4');z=np.load(vdir/'gt_meshes'/(tag+'.npz'));gt=z['vertices'];gf=z['faces'];target=tree(gt,gf);samples,_=surface_sample(gt,gf,30000,7355)
  t0=np.array(a['initial']['T']);mr=rd(d/'matches'/tag/'result.json')
  assert mr['status']=='complete'
  tr=np.array(mr['T']);row={}
  for k,T in [('base',t0),('marco',tr)]:
   pos=transform(v,T@np.linalg.inv(t0));pts,_=surface_sample(pos,f,30000,5172);t=tree(pos,f);row[k]=stats(distance(target,pts),distance(t,samples))
  out[tag]=dict(label=a['label'],**row)
 store(q/s/'history.json',out);print(s,len(out),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='history':historical(sys.argv[2])
 else:scene(sys.argv[2],sys.argv[1].startswith('first'),'repeat' in sys.argv[1],'additive' in sys.argv[1])
