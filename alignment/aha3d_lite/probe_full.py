"""Read-only upstream algorithm, fit/evaluation split, original-vs-refined geometry metrics."""
import os,sys,json,time,traceback,hashlib,itertools,copy,argparse
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
O=Path(__file__).resolve().parent;P=O.parent/'v23_pilot';SRC=Path('/root/csz/data_partcrafter/ReconSceneNet-data-pipeline')
sys.path.insert(0,str(SRC/'models/MARCO'));sys.path.insert(0,str(SRC/'models/MARCO/scripts'))
import torch
import depth_alignment as DA
from conghui.pipeline.input import lasa1m
from conghui.pipeline.rendering.mesh import MeshRenderer
from conghui.pipeline.rendering import previews
from refine_pose_depth import check_unversioned_legacy

def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
 if isinstance(x,np.integer):return int(x)
 return x

def save(path,x):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(clean(x),indent=2,allow_nan=False));tmp.replace(path)

def corners(lo,hi):return np.array(list(itertools.product(*zip(lo,hi))))

def volume_iou(a,b):
 # Actual 3D intersection volume of two convex boxes, not AABB or projected IoU.
 center=b.mean(0);a=a-center;b=b-center;ha,hb=ConvexHull(a),ConvexHull(b)
 equations=np.concatenate([ha.equations,hb.equations]);_,idx=np.unique(np.round(equations,7),axis=0,return_index=True);eq=equations[np.sort(idx)];pts=[]
 for ids in itertools.combinations(range(len(eq)),3):
  E=eq[list(ids)]
  if abs(np.linalg.det(E[:,:3]))<1e-9:continue
  p=np.linalg.solve(E[:,:3],-E[:,3])
  if np.max(eq[:,:3]@p+eq[:,3])<1e-7:pts.append(p)
 if len(pts)<4:return 0.
 pts=np.unique(np.round(pts,9),axis=0)
 if len(pts)<4 or np.linalg.matrix_rank(pts-pts.mean(0),tol=1e-8)<3:return 0.
 v=ConvexHull(pts).volume
 return float(np.clip(v/(ha.volume+hb.volume-v),0,1))

def box_metrics(vertices,T,gt):
 local=corners(vertices.min(0),vertices.max(0));pc=local@T[:3,:3].T+T[:3,3];gc=np.asarray(gt['corners']);world=vertices@T[:3,:3].T+T[:3,3];axis=np.asarray(gt['R']);gsize=np.ptp(gc@axis,axis=0);psize=np.ptp(world@axis,axis=0)
 return dict(bbox_iou=volume_iou(pc,gc),center_error_cm=float(np.linalg.norm(pc.mean(0)-gc.mean(0))*100),size_ratio_gt_axes=(psize/gsize).tolist(),pred_corners=pc.tolist(),gt_corners=gc.tolist())

def one(r):
 t=time.time();dst=O/'objects'/r['object_id'];dst.mkdir(parents=True,exist_ok=True)
 out=dict(uuid=r['object_id'],scene=r['scene_id'],category=r['category'],source_version=r['version'],old_filter_status=r['presets']['balanced']['status'],status='running',training_approved=False)
 save(dst/'result.json',out)
 try:
  oldpath=P/'poses'/r['version']/r['path']/'world_pose_final.npy';old=np.load(oldpath);init,deviation=lasa1m.legacy_to_object_to_world(old)
  try:admission=check_unversioned_legacy(old,O/'inputs'/r['scene_id']/'instances.json',r['object_id'])
  except ValueError as e:admission={'stage_gate':'would_reject_unversioned','reason':str(e),'probe_only':True}
  data=lasa1m.load_object(O/'inputs'/r['path'],init,scene_id=r['scene_id'],object_id=r['object_id']);data.frames=sorted(data.frames,key=lambda f:f['frame_id'])
  if len(data.frames)<2:raise ValueError('fewer than two usable frames')
  two_view=len(data.frames)==2
  fitframes=data.frames if two_view else data.frames[::2];testframes=data.frames if two_view else data.frames[1::2]
  out['evaluation_split']='in_sample_two_view_no_independent_holdout' if two_view else 'disjoint_fit_holdout'
  gt=next(g for g in json.loads((O/'world_boxes'/f"{r['scene_id']}.json").read_text()) if g['id']==r['object_id']);box=DA.union_box(gt,[])
  renderer=MeshRenderer(data.vertices,data.faces,data.colors,device='cuda:0');fit=DA.Observations(fitframes,renderer.device);test=DA.Observations(testframes,renderer.device)
  if any(len(it['cloud'])<8 for it in fit.items+test.items):raise ValueError('too few independent masked sensor points')
  out.update(fit_frames=[f['frame_id'] for f in fitframes],heldout_frames=[f['frame_id'] for f in testframes],admission=admission,rotation_projection_max_abs=deviation,camera_sources=sorted({f['camera']['intrinsic_source'] for f in data.frames}),mesh_sha256=data.manifest['mesh_sha256'],original_T=init,gt_diag_m=float(np.linalg.norm(box['size'])),initial_tilt_deg=DA.tilt_deg(init))
  save(dst/'result.json',out);print('START',r['path'],out['fit_frames'],out['heldout_frames'],flush=True)
  candidates,selected=DA.align(renderer,data.vertices,data.faces,init,fit,'auto',steps=150,allow_up_axis_change=False,box=box)
  final=candidates[selected]['T'];np.save(dst/'object_to_world.npy',final)
  metrics={};assets={};samples=DA.mesh_samples(data.vertices,data.faces)[0]
  previewdata=copy.copy(data);previewdata.frames=testframes
  for name,T in [('before',init),('after',final)]:
   metrics[name]=dict(heldout=DA.evaluate(renderer,T,test,box,samples),box=box_metrics(data.vertices,T,gt))
   assets[name]=[]  # Full run: metrics only; render review samples on demand.
  ratios=[]
  for it in test.items:
   local=(it['cloud']-box['center'])@box['R'];ratios.append(float(np.mean(np.all(np.abs(local)<=box['size']/2+.01,axis=1))))
  out.update(status='complete',metrics=metrics,assets=assets,selected=selected,final_T=final,candidates=candidates,heldout_mask_depth_in_world_box=ratios,uniform_scale_change=float(np.cbrt(np.linalg.det(final[:3,:3])/np.linalg.det(init[:3,:3]))),final_tilt_deg=DA.tilt_deg(final),up_axis_changed=DA.up_axis(init)!=DA.up_axis(final),elapsed_s=time.time()-t)
  print('DONE',r['category'],r['object_id'],'CD90 cm',metrics['before']['heldout']['cd90']*100,metrics['after']['heldout']['cd90']*100,'box',metrics['before']['box']['bbox_iou'],metrics['after']['box']['bbox_iou'],'sec',time.time()-t,flush=True)
 except Exception as e:out.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc(),elapsed_s=time.time()-t);print(out['error'],out['traceback'],flush=True)
 save(dst/'result.json',out);torch.cuda.empty_cache();return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1);ap.add_argument('--limit',type=int);a=ap.parse_args()
 rows=json.loads((O/'sample.json').read_text())[a.shard::a.shards]
 if a.limit:rows=rows[:a.limit]
 for r in rows:
  p=O/'objects'/r['object_id']/'result.json'
  if p.exists() and json.loads(p.read_text()).get('status')=='complete':print('CACHED',r['object_id'],flush=True);continue
  one(r)
if __name__=='__main__':main()
