from tasks import *
import os,time,traceback
from types import SimpleNamespace
import numpy as np,cv2,torch,trimesh,open3d as o3d
from PIL import Image
from scipy.spatial.transform import Rotation
sys.modules.pop('common',None)
_AHA_DIR = Path(__file__).resolve().parent
_MARCO_DIR = _AHA_DIR.parent / 'marco'
for _p in (_AHA_DIR, _MARCO_DIR, _MARCO_DIR / 'scripts'):
 if _p.is_dir() and str(_p) not in sys.path:
  sys.path.insert(0, str(_p))
import aha_cands as aha
import refine_pose_better_a as better
from common import write
from conghui.pipeline.input import lasa1m
from conghui.pipeline.input.object_data import ObjectData
from conghui.pipeline.matching.marco import load_marco
from conghui.pipeline.rendering.mesh import MeshRenderer
DA=aha.DA
root=OUT/'gravity'
def frame(s,i,frm,roi,witness=False):
 d=V/'scenes'/s/'store'/frm;cam=rd(d/'camera.json');C=np.array(rd(src(s)/'evidence/reference.json')['local_from_scan'])@cam['c2w'];l,t,r,b=roi
 rgb=np.array(Image.open(cam['rgb']).convert('RGB').crop(roi));mask=(np.asarray(Image.open(BASE/s/'raw-masks'/(frm+'.png')).crop(roi))==i+1 if witness else np.asarray(Image.open(BASE/s/'sam3'/f'{i}-{frm}.png'))>0)
 z=np.load(d/'depth.npy',mmap_mode='r')[t:b,l:r];rate=370/max(r-l,b-t);W,H=max(20,2*round((r-l)*rate/2)),max(20,2*round((b-t)*rate/2));K=np.array(cam['K']);K[0,2]-=l;K[1,2]-=t;K[0]*=W/(r-l);K[1]*=H/(b-t);K=K.tolist()
 dep=np.rint(1000*np.where(np.isfinite(z)&(z>0)&(z<65),z,0)).astype('u2')
 camera=dict(K=K,camera_to_world=C.tolist(),world_to_camera=np.linalg.inv(C).tolist(),height=H,width=W)
 return dict(frame_id=int(frm[3:]),rgb=cv2.resize(rgb,(W,H)),mask=cv2.resize(mask.astype('u1'),(W,H),interpolation=cv2.INTER_NEAREST)>0,raw_depth=cv2.resize(dep,(W,H),interpolation=cv2.INTER_NEAREST),depth_policy=lasa1m.DEPTH_POLICY,camera=camera,depth_nominal_size=[W,H],depth_K=K)
def up_cue(s,i,seed,V0,F):
 z=np.array([0.,0.,1.])
 if seed=='previous':return z,'Blender 重建时的支撑轴'
 job=OUT/'ours'/seed;tag=f'{s}_{i:04d}';pose=rd(job/'poses'/(tag+'.json'));W=np.array(rd(job/'cache'/(tag+'.json'))['world']);S=np.array(rd(src(s)/'evidence/reference.json')['local_from_scan'])
 M=S[:3,:3]@W[:3,:3]@np.array(pose['rotation'])@np.diag(np.ravel(pose['scale']))@np.array([[1,0,0],[0,0,-1],[0,1,0]])
 M=M/np.linalg.norm(M,axis=0);kk=np.argmax(np.abs(M[2]));axis=M[:,kk]*np.sign(M[2,kk])
 if i in (80,81) and s==SCENES[0]:return axis,'原生 canonical 轴（果体无平底）'
 tri=V0[F];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);w=np.linalg.norm(normal,axis=1);normal/=np.maximum(w,1e-14)[:,None];normal*=np.where(normal[:,2:]<0,-1.,1.)
 centers=tri.mean(1);q=np.quantile(V0[:,2],[.02,.98]);h=(centers[:,2]-q[0])/max(.001,np.ptp(q))
 # Caps and contact faces vote for the support normal; side normals do not vote for the cap.
 ok=(normal[:,2]>.68)&(w>1e-14)&((h<.35)|((i in (85,89))&(h>.73)))
 if ok.sum()<5:return axis,'原生 canonical 轴（底面证据不足）'
 N=normal[ok];weights=w[ok];rng=np.random.default_rng(815);sample=N[rng.choice(len(N),size=min(160,len(N)),p=weights/weights.sum())];best=max(sample,key=lambda n:weights[N@n>np.cos(np.deg2rad(9))].sum());good=N@best>np.cos(np.deg2rad(9));frac=weights[good].sum()/weights.sum()
 if frac<.18:return axis,'原生 canonical 轴（底面没有主方向）'
 normal=(N[good]*weights[good,None]).sum(0);return normal/np.linalg.norm(normal),'可见底面或口沿平面，按三角形面积投票'
def run(model,s,i,seed):
 d=root/s/str(i)/seed;d.mkdir(parents=True,exist_ok=True);path=(OUT/s/str(i)/'baseline.npz' if seed=='previous' else OUT/'delivery'/s/str(i)/seed/'mesh.npz');a=np.load(path);full=a['v'].astype('f8');faces=a['f'].astype('i4')
 m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(full),o3d.utility.Vector3iVector(faces));rgb=a['rgb']/255 if 'rgb' in a else np.full_like(full,.55);m.vertex_colors=o3d.utility.Vector3dVector(rgb)
 m=m.simplify_vertex_clustering(max(.00025,np.linalg.norm(np.ptp(full,axis=0))/105));v=np.asarray(m.vertices);f=np.ascontiguousarray(m.triangles,dtype='i4');colors=np.array(m.vertex_colors,'f4');up,cue=up_cue(s,i,seed,v,f)
 # Canonical metric frame with the measured support normal as +Z.
 xx=np.array([1.,0.,0.]);xx-=up*up[0];xx/=np.linalg.norm(xx);basis=np.column_stack((xx,np.cross(up,xx),up));center=(full.max(0)+full.min(0))/2
 vertices=np.ascontiguousarray((v-center)@basis,dtype='f4');init=np.eye(4);init[:3,:3]=basis;init[:3,3]=center
 views=rd(OUT/s/'views.json')[str(i)]
 fit_frames=[frame(s,i,n,roi) for n,roi in views[:2]];n,roi=views[2];wh=[frame(s,i,n,roi,True)]
 obs=lambda fs:DA.Observations([dict(x,raw_depth=x['raw_depth'][::2,::2]) for x in fs],'cuda:0')
 fit=obs(fit_frames);witness=obs(wh)
 renderer=MeshRenderer(vertices,f,colors,device='cuda:0');initial=DA.upright(init,vertices)
 assert initial[2,2]>.999999
 data=ObjectData(s,f'{i}_{seed}',vertices,f,colors,initial,fit_frames,{})
 cfg,res=better.refine(data,initial,model,renderer,d/'matches','point3d_90',gravity_lock=True)
 def angle(p):
  axis=p[:3,2];return float(np.degrees(np.arctan2(np.linalg.norm(axis[:2]),axis[2])))
 M=np.asarray(res['T']);assert angle(M)<.01 and cfg['rotation_axis_world']==[0.,0.,1.]
 fused=trimesh.load(BASE/s/'sam-points'/f'{i}.ply').vertices;geo=next(x for x in rd(BASE/s/'fusion.json') if x['id']==i);R=Rotation.from_euler('z',geo['yaw']).as_matrix();lower,upper=np.quantile(fused@R,[.025,.975],axis=0);box=dict(R=R,center=R@((upper+lower)/2),size=np.maximum(upper-lower,.007))
 def score(T,o):return DA.evaluate(renderer,T,o)
 candidates={'gravity':initial,'marco':M,**aha.box_seeds(SimpleNamespace(vertices=vertices,box=box),M)};fit_scores={n:score(T,fit) for n,T in candidates.items()};starts=['marco',min((n for n in candidates if n.startswith('seed')),key=lambda n:fit_scores[n]['score'])]
 samples=DA.mesh_samples(vertices,f,n=12000)
 for n in starts:
  T,_=DA.joint(renderer,candidates[n],fit,vertices,samples,steps=40,box=box);candidates[n+'_joint']=T;fit_scores[n+'_joint']=score(T,fit)
 assert max(map(angle,candidates.values()))<.01
 chosen=min(fit_scores,key=lambda n:fit_scores[n]['score']);final=candidates[chosen];world_fix=final@np.linalg.inv(init)
 record=dict(scene=s,id=i,seed=seed,up_native_world=up,cue=cue,proxy_faces=len(f),full_faces=len(faces),tilt_before=angle(init),tilt_after=angle(final),native=init,gravity=initial,marco=M,marco_status=res['status'],marco_updates=res['optimizer_updates'],marco_rounds=res['rounds'],marco_config=cfg,aha_selected=chosen,candidates=fit_scores,fit_native=score(init,fit),witness_native=score(init,witness),witness_final=score(final,witness),final=final,world_correction=world_fix)
 write(d/'result.json',record);print('DONE',s,i,seed,res['status'],chosen,flush=True)
if __name__ == '__main__':
 shard=int(sys.argv[1]);count=int(sys.argv[2]);cv2.setNumThreads(1);torch.set_num_threads(2);model,proof=load_marco('cuda:0');write(root/f'marco-load-{shard}.json',proof)
 alljobs=[(s,i,str(seed)) for s,i,seed in jobs]+[(s,i,'previous') for s,iset in zip(SCENES,ids) for i in iset]
 for s,i,seed in alljobs[shard::count]:
  if (root/s/str(i)/seed/'result.json').exists():continue
  try:run(model,s,i,seed)
  except Exception:print('ERROR',s,i,seed,traceback.format_exc(),flush=True)
  torch.cuda.empty_cache()
