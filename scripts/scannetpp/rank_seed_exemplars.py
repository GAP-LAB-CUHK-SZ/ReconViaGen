"""Rank new seeds of one instance against an approved multi-view mesh, before DSLR baking."""
import argparse, hashlib, json, math, os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

def write(path,data):
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def read_panels(path):
    image=np.asarray(Image.open(path).convert('RGB'))
    h,w=image.shape[:2];side=h//2
    if h!=2*side or w!=4*side:raise ValueError(f'Expected eight square tiles: {path}')
    return np.stack([image[(i//4)*side:(i//4+1)*side,(i%4)*side:(i%4+1)*side] for i in range(8)])

def features(path,model,device):
    images=torch.from_numpy(read_panels(path)).permute(0,3,1,2).to(device=device,dtype=torch.float32)
    # Render backgrounds are deterministic. Ignore empty tiles and background patch tokens.
    foreground=(images-images[:,:,0:1,0:1]).abs().amax(1,keepdim=True)>2
    pixels=F.interpolate(images/255,(224,224),mode='bicubic',align_corners=False,antialias=True).clamp(0,1)
    mean=pixels.new_tensor([.485,.456,.406])[None,:,None,None]
    std=pixels.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():
        outputs=model(pixel_values=(pixels-mean)/std).last_hidden_state.float()
    grid=224//int(model.config.patch_size)
    weights=F.interpolate(foreground.float(),(grid,grid),mode='area').flatten(1)
    return F.normalize(outputs[:,0],dim=-1),F.normalize(outputs[:,-grid**2:],dim=-1),weights

def match(a,b):
    # Compare corresponding world azimuths. Limited patch displacement tolerates small pose errors
    # but penalizes e.g. a misplaced animal head, a missing muzzle or fused legs.
    ac,ap,am=a;bc,bp,bm=b;n=round(math.sqrt(ap.shape[1]));axis=torch.arange(n,device=ac.device)
    xy=torch.stack(torch.meshgrid(axis,axis,indexing='ij'),-1).reshape(-1,2)
    nearby=(xy[:,None,:]-xy[None,:,:]).abs().amax(-1)<=2
    scores=[]
    for off in (0,-1,1):
        bp1,bm1=bp.roll(off,0),bm.roll(off,0)
        sim=ap@bp1.transpose(1,2)
        def local(s,left,right):
            best=s.masked_fill(~(nearby[None] & (right[:,None,:]>.20)),0).max(-1).values
            return (best*left).sum(1)/left.sum(1).clamp_min(1)
        dense=.5*(local(sim,am,bm1)+local(sim.transpose(1,2),bm1,am))
        global_similarity=(ac*bc.roll(off,0)).sum(-1)
        overlap=torch.minimum(am,bm1).sum(-1)/torch.maximum(am,bm1).sum(-1).clamp_min(1)
        views=.50*dense+.32*global_similarity+.18*overlap
        # Include the weakest viewing directions in the per-mesh score.
        similarity=.75*views.mean()+.25*torch.topk(views,2,largest=False).values.mean()
        scores.append((float(similarity),off,views.tolist(),float(dense.mean()),float(global_similarity.mean()),float(overlap.mean())))
    return max(scores,key=lambda a:a[0])

def shape_profile(panel):
    # Width and separated spans at equal heights retain geometry that mean image
    # embeddings lose, e.g. a horizontal animal body above separated feet.
    panels=read_panels(panel)
    masks=np.max(np.abs(panels.astype('i2')-panels[:,:1,:1].astype('i2')),axis=3)>2
    profiles=[]
    for m in masks:
        y,x=np.nonzero(m)
        base,top=np.quantile(y,[.995,.005]);height=max(1,base-top)
        rows=[]
        for position in np.linspace(.06,.94,18):
            band=m[np.abs(np.arange(len(m))-(base-position*height))<=max(1,.017*height)]
            cover=band.mean(0)>.35
            spans=np.flatnonzero(np.diff(np.r_[False,cover,False].astype('i1'))).reshape(-1,2)
            spans=spans[(spans[:,1]-spans[:,0])>=max(2,.018*height)]
            if not len(spans): rows.append([0,0,0]);continue
            widths=(spans[:,1]-spans[:,0])/height
            rows.append([(spans[-1,1]-spans[0,0])/height,widths.sum(),len(spans)])
        profiles.append(rows)
    return np.array(profiles)

def profile_similarity(reference,candidate,offset):
    b=np.roll(candidate,offset,axis=0)
    # Each third gets equal influence; unusually narrow or fused lower supports cannot
    # disappear in a large head or shoulder silhouette.
    sizes=np.exp(-np.abs(np.log((reference[:,:,:2]+.025)/(b[:,:,:2]+.025)))).mean(2)
    gaps=1/(1+np.abs(reference[:,:,2]-b[:,:,2]))
    agreement=(.75*sizes+.25*gaps).reshape(8,3,6).mean(2)
    bands=.65*agreement.mean(0)+.35*np.sort(agreement,axis=0)[:2].mean(0)
    return float(.5*bands.mean()+.5*bands.min()),bands.tolist()

def score(geometry,reference_id,model_path,output,include_frame=None):
    records=json.loads(geometry.read_text())['candidates'];ref=next(x for x in records if x['id']==reference_id)
    other=[x for x in records if x['sha256']!=ref['sha256'] and (include_frame is None or x['frame']==include_frame)]
    if not other:raise ValueError('At least one different candidate is required')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=AutoModel.from_pretrained(model_path,local_files_only=True).to(device).eval()
    reference=features(ref['panel'],model,device)
    ref_profile=shape_profile(ref['panel'])
    rows=[]
    for c in other:
        sim,offset,views,local,global_sim,overlap=match(reference,features(c['panel'],model,device))
        structure,bands=profile_similarity(ref_profile,shape_profile(c['panel']),offset)
        rows.append(dict(structure=structure,height_bands=bands,id=c['id'],seed=c['seed'],condition=c['condition'],frame=c['frame'],iou=c['iou'],depth_m=c['depth_m'],
                         similarity=sim,aligned_view_shift=offset,per_view=views,dense=local,global_cosine=global_sim,render_mask_overlap=overlap))
    # Keep candidates that also fit actual DSLR observations, then rank by similarity. The
    # reference is supplied by the user, never part of the competition or its tuning cameras.
    best_iou=max(row['iou'] for row in rows)
    closest_depth=min(row['depth_m'] for row in rows)
    for row in rows:
        row['eligible']=row['iou']>=max(.35,best_iou-.16) and row['depth_m']<=max(.025,closest_depth*2.5)
        row['score']=.42*row['similarity']+.42*row['structure']+.16*(row['iou']-2.2*row['depth_m'])
    rows.sort(key=lambda r:(not r['eligible'],-r['score'],r['id']))
    eligible=[r for r in rows if r['eligible']]
    gap=eligible[0]['score']-eligible[1]['score'] if len(eligible)>1 else None
    selected=eligible[0]['id'] if eligible else None
    out=dict(mode='reference_guided',reference=reference_id,excluded_reference_sha256=ref['sha256'],model=str(model_path),reference_was_excluded=True,
             panel_protocol='8 world azimuths; DINOv2 class and foreground patch tokens, silhouette, height-resolved widths and separate supports; matched before photo baking',
             reference_frame_filter=include_frame,geometry_sha256=hashlib.sha256(geometry.read_bytes()).hexdigest(),selected=selected,
             margin=gap,near_tie=bool(gap is not None and gap<.015),ranking=rows)
    write(output,out);print(json.dumps({k:out[k] for k in ['mode','selected','margin','near_tie']},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--reference-id',required=True)
    p.add_argument('--model',default='facebook/dinov2-large');p.add_argument('--output',type=Path,required=True);p.add_argument('--frame')
    a=p.parse_args();score(a.geometry,a.reference_id,a.model,a.output,a.frame)
