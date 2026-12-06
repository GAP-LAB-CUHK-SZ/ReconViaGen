"""Compare placed shape candidates on real photographs where their geometry differs."""
import argparse
import base64
import hashlib
import io
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from urllib import request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

PROMPT = """Compare the physical shape of two reconstructions with REAL calibrated photographs of the same object. Rows are photo, A, B. Each half shows a different camera. Within each half the first column is the full crop, second is the disputed detail enlarged, third is the same detail in gray (geometry shading for A/B). Viewpoint and crop match within each column. Check boundaries, thickness, openings, protrusions and how parts attach. Ignore background, texture beauty and differences in lighting. Prefer the shape actually supported by the visible photographs. If resolution/occlusion prevents a preference, or each matches equally, choose tie. Reply only JSON {"choice":"A" or "B" or "tie","evidence":"a short clause about a visible region"}."""


def read(path):
    return json.loads(path.read_text())


def dump(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(path)


def encode(im):
    stream=io.BytesIO()
    im.save(stream,'JPEG',quality=92)
    return stream.getvalue()


def judge(url, data, prompt=PROMPT):
    content=[dict(type='text',text=prompt),dict(type='image_url',image_url=dict(
        url='data:image/jpeg;base64,'+base64.b64encode(data).decode()))]
    body=json.dumps(dict(model='qwen3-vl-30b',messages=[dict(role='user',content=content)])).encode()
    req=request.Request(url.rstrip('/')+'/chat/completions',body,{'Content-Type':'application/json'})
    response=json.load(request.urlopen(req,timeout=1100))
    answer=response['choices'][0]['message']['content'].strip().strip('`')
    answer=json.loads(answer[answer.index('{'):answer.rindex('}')+1])
    if answer['choice'].lower() not in ('a','b','tie'):
        raise ValueError(answer)
    return dict(choice=answer['choice'].lower(),evidence=answer.get('evidence',''))


def geometry(record):
    vals=[r['iou'] if r['depth'] is None else .68*r['iou']+.32*r['depth'] for r in record['metrics']]
    return float(.75*np.mean(vals)+.25*np.quantile(vals,.25))


def profile_distance(a,b):
    return float(1-np.mean((a&b).sum((1,2))/np.maximum((a|b).sum((1,2)),1)))


def evidence(obs, a, b, size, exclude=()):
    va,vb=a['visible'].astype(bool),b['visible'].astype(bool)
    shared=va&vb
    dz=np.clip(abs(a['depth']-b['depth'])/(.12*size),0,1)
    disagreement=(va^vb).astype('f4')+dz*shared
    # Interior creases can distinguish shapes with matching outer outlines.
    disagreement+=.35*np.abs(a['gray'].mean(-1)-b['gray'].mean(-1))/128*shared
    boxes,salience=[],[]
    for i,d in enumerate(disagreement):
        # Center a detail window on the greatest area of geometrical disagreement.
        sums=cv2.boxFilter(d,-1,(61,61),normalize=False,borderType=cv2.BORDER_CONSTANT)
        y,x=np.unravel_index(sums[30:-30,30:-30].argmax(),sums[30:-30,30:-30].shape)
        boxes.append((int(x),int(y),int(x+61),int(y+61)))
        fg=np.maximum(va[i]|vb[i],obs['mask'][i]).sum()
        salience.append(float(sums[y+30,x+30]/max(1,fg)*math.sqrt(obs['areas'][i])))
    if exclude:
        # Fresh cameras; prefer a ray direction different from the first presentation.
        similarity = (obs['angles'] @ obs['angles'][list(exclude)].T).max(axis=1)
        novelty = .25 + np.minimum(1.,np.arccos(np.clip(similarity,-1,1))/.8)
        salience = list(np.asarray(salience)*novelty)
        for i in exclude:
            salience[i] = -1
    order=[int(np.argmax(salience))]
    dots=np.clip(obs['angles']@obs['angles'][order[0]],-1,1)
    other=np.asarray(salience)*(.15+np.minimum(1,np.arccos(dots)/.9))
    other[list(exclude)+[order[0]]]=-2
    order.append(int(np.argmax(other)))

    def local(p):
        scores=[]
        for i in order:
            x,y,X,Y=boxes[i]
            reg=np.s_[i,y:Y,x:X]
            m=obs['mask'][reg].astype(bool)
            v=p['visible'][reg].astype(bool)
            valid=obs['valid'][reg].astype(bool)
            iou=(v&m).sum()/max(1,(v|m).sum())
            good=v&valid
            depth=np.clip(1-np.abs(p['depth'][reg][good]-obs['depth'][reg][good])/(.12*size),0,1)
            scores.append(.65*iou+.35*depth.sum()/valid.sum() if valid.any() else iou)
        return float(np.mean(scores))
    return order,[boxes[i] for i in order],local(a),local(b)


def board(obs,a,b,indices,boxes):
    cell=114
    im=Image.new('RGB',(42+cell*6,22+3*cell),(27,30,34))
    draw=ImageDraw.Draw(im)
    for j,label in enumerate(('PHOTO','A','B')):
        draw.text((3,22+j*cell+cell//2),label,fill='white')
    for g,(i,box) in enumerate(zip(indices,boxes)):
        for k,label in enumerate(('full','detail','gray detail')):
            draw.text((45+(3*g+k)*cell,4),label,fill='white')
        for j,item in enumerate((None,a,b)):
            full=Image.fromarray(obs['photo'][i] if item is None else item['rgb'][i])
            detail=full.crop(box)
            gray=ImageOps.grayscale(detail).convert('RGB') if item is None else Image.fromarray(item['gray'][i]).crop(box)
            annotated=full.copy()
            ImageDraw.Draw(annotated).rectangle(box,outline='#aee0db',width=1)
            for k,tile in enumerate((annotated,detail,gray)):
                im.paste(tile.resize((cell,cell),Image.Resampling.LANCZOS),(42+(3*g+k)*cell,22+j*cell))
    return im


class Trial:
    def __init__(self,root,url):
        self.root,self.url=root,url
        self.spec=read(root/'prepared.json')
        self.rows={r['id']:r for r in self.spec['candidates']}
        self.obs=dict(np.load(root/'observations.npz'))
        self.panels={k:dict(np.load(root/k/'panels.npz')) for k in self.rows}
        self.geom={k:geometry(r) for k,r in self.rows.items()}
        self.profiles={k:np.load(root/k/'profiles.npy') for k in self.rows}
        self.duels=root/'duels-retry'
        self.duels.mkdir(exist_ok=True)

    def duel(self,pair):
        left,right=sorted(pair)
        p=[self.panels[left],self.panels[right]]
        idx,boxes,la,lb=evidence(self.obs,*p,self.spec['size'])
        boards=[encode(board(self.obs,*order,idx,boxes)) for order in (p,p[::-1])]
        key=hashlib.sha256(PROMPT.encode()+b''.join(boards)).hexdigest()[:20]
        path=self.duels/(key+'.json')
        if path.is_file():
            return read(path)
        for i,data in enumerate(boards):
            (self.duels/(key+f'-{i}.jpg')).write_bytes(data)
        with ThreadPoolExecutor(2) as pool:
            answers=list(pool.map(lambda data:judge(self.url,data),boards))
        votes=[order[('a','b').index(ans['choice'])] if ans['choice'] in ('a','b') else None
               for ans,order in zip(answers,((left,right),(right,left)))]
        initial_votes=list(votes)
        followup=None
        if not (votes[0] and votes[0]==votes[1]) and len(self.spec['frames'])>=4:
            idx2,boxes2,la2,lb2=evidence(self.obs,*p,self.spec['size'],exclude=idx)
            second_prompt=('The upper panel contains only real photographs from two additional cameras, each with a full photo and an enlarged detail. Below it, the LEFT column is candidate A and RIGHT column is candidate B. In each column, the first row is a matching reconstruction from each camera (color and gray geometry); the second row shows enlarged details; the last two rows show unposed orbit thumbnails for inspecting the three-dimensional structure. Using real photos as the reference, which candidate has more faithful proportions, parts, attachments and openings? Ignore background and color differences. If unclear, tie. Reply only JSON with choice A, B or tie and a short evidence string.')
            def second_panel(order):
                im=Image.new('RGB',(640,460),(30,32,36))
                draw=ImageDraw.Draw(im)
                def put(img,x,y,size):
                    im.paste(img.resize(size,Image.Resampling.LANCZOS),(x,y))
                draw.text((6,2),'REAL PHOTOGRAPHS',fill='white')
                for j,(i,box) in enumerate(zip(idx2,boxes2)):
                    orig=Image.fromarray(self.obs['photo'][i])
                    put(orig,320*j+38,16,(110,110))
                    put(orig.crop(box),320*j+150,16,(110,110))
                for col,cid in enumerate(order):
                    x=320*col
                    draw.text((x+4,130),'Candidate '+('A','B')[col],fill='white')
                    for j,(i,box) in enumerate(zip(idx2,boxes2)):
                        for k,kind in enumerate(('rgb','gray')):
                            orig=Image.fromarray(self.panels[cid][kind][i])
                            put(orig,x+(2*j+k)*80,146,(80,80))
                            put(orig.crop(box),x+(2*j+k)*80,226,(80,80))
                    with Image.open(self.root/cid/'orbit.png') as picture:
                        put(picture,x+10,308,(300,150))
                return encode(im)
            orderings=((left,right),(right,left))
            retry_boards=[second_panel(order) for order in orderings]
            for i,data in enumerate(retry_boards):
                (self.duels/(key+f'-extra-{i}.jpg')).write_bytes(data)
            with ThreadPoolExecutor(2) as pool:
                retry_answers=list(pool.map(lambda data:judge(self.url,data,second_prompt),retry_boards))
            votes=[order[('a','b').index(ans['choice'])] if ans['choice'] in ('a','b') else None
                   for ans,order in zip(retry_answers,orderings)]
            followup=dict(answers=retry_answers,votes=votes,frames=[self.spec['frames'][i] for i in idx2],
                          boxes=boxes2,board=key+'-extra-0.jpg')
            la,lb=(la+la2)/2,(lb+lb2)/2
        combined={left:.55*la+.45*self.geom[left],right:.55*lb+.45*self.geom[right]}
        if votes[0] and votes[0]==votes[1]:
            winner=votes[0]
            other=right if left==winner else left
            if self.geom[winner]+.16<self.geom[other]:
                winner=other
                reason='global_geometry_guard'
            else:
                reason='both_orders_extra' if followup else 'both_orders'
        else:
            winner=max(pair,key=lambda k:(combined[k],self.geom[k],k))
            reason='local_geometry_fallback'
        result=dict(a=left,b=right,winner=winner,reason=reason,answers=answers,votes=votes,initial_votes=initial_votes,followup=followup,
                    frames=[self.spec['frames'][i] for i in idx],boxes=boxes,local={left:la,right:lb},
                    geometry=self.geom[left]-self.geom[right],board=key+'-0.jpg')
        dump(path,result)
        return result

    def run(self):
        # All candidates enter. Geometry seeds the knockout bracket and resolves exact standings ties.
        seeds=sorted(self.rows,key=lambda k:(-self.geom[k],self.rows[k]['sha']))
        remaining=seeds.copy()
        matches=[]
        with ThreadPoolExecutor(4) as pool:
            while len(remaining)>4:
                slots=max(4,2**(math.ceil(math.log2(len(remaining)))-1))
                count=len(remaining)-slots
                play=remaining[len(remaining)-2*count:]
                games=list(pool.map(self.duel,zip(play[:count],reversed(play[count:]))))
                matches+=games
                keep=set(remaining[:len(remaining)-2*count])|{g['winner'] for g in games}
                remaining=[k for k in seeds if k in keep]
            finals=list(pool.map(self.duel,combinations(remaining,2)))
        wins=Counter(g['winner'] for g in finals)
        direct=Counter(g['winner'] for g in finals if g['reason'].startswith('both_orders'))
        podium=sorted(remaining,key=lambda k:(-wins[k],-direct[k],-self.geom[k],self.rows[k]['sha']))
        winner=podium[0]
        compatible=[k for k in self.rows if self.rows[k]['view']==self.rows[winner]['view']
                    and self.rows[k]['mask']==self.rows[winner]['mask'] and self.rows[k]['seed']!=self.rows[winner]['seed']]
        different=max(compatible,key=lambda k:profile_distance(self.profiles[winner],self.profiles[k])) if compatible else None
        pairs=[(profile_distance(self.profiles[l],self.profiles[r]),l,r) for l,r in combinations(self.rows,2)
               if self.rows[l]['view']==self.rows[r]['view'] and self.rows[l]['mask']==self.rows[r]['mask']
               and self.rows[l]['seed']!=self.rows[r]['seed']]
        dist,l,r=max(pairs)
        output=dict(tag=self.spec['tag'],winner=winner,runner=podium[1],finalists=podium,
                    final_wins=dict(wins),final_direct=dict(direct),baseline=seeds[0],
                    different=different,different_distance=profile_distance(self.profiles[winner],self.profiles[different]) if different else None,
                    maximum_same_input_distance=dist,most_different_pair=[l,r],
                    geometry=self.geom,knockout=matches,finals=finals)
        dump(self.root/'result.json',output)
        print(self.spec['tag'],winner,'runner',podium[1],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--url',default='http://127.0.0.1:29879/v1')
    args=parser.parse_args()
    Trial(args.root.resolve(),args.url).run()
