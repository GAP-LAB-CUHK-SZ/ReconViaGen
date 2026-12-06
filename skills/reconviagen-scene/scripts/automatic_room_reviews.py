"""Quality-gated budgeted same-camera reviews. Continues until visual convergence or API budget limit."""
import argparse,fcntl,hashlib,json,os
from decimal import Decimal
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from room_budget import RoomBudget,write
from metered_room_review import review

def read(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def compare(room,directory,split):
    rows=[]
    for c in read(room/(split+'.json')):
        f=c['frame'];a=np.array(Image.open(room/'evidence'/(f+'.jpg')).convert('RGB'),dtype=float)
        b=np.array(Image.open(directory/split/(f+'.png')).convert('RGB'),dtype=float)
        mask=room/'evidence'/(f+'-privacy.png')
        valid=np.asarray(Image.open(mask))>0
        err=((a-b)**2).mean(2);mse=np.mean(err[valid]);tiles=[]
        for y in range(0,a.shape[0]-63,64):
            for x in range(0,a.shape[1]-63,64):
                ok=valid[y:y+64,x:x+64]
                if ok.mean()>.8:tiles.append(np.mean(err[y:y+64,x:x+64][ok]))
        rows.append([10*np.log10(65025/max(mse,.00001)),10*np.log10(65025/max(np.percentile(tiles,90) if tiles else mse,.00001))])
    scores=np.mean(rows,axis=0)
    return dict(mean_psnr_db=float(scores[0]),difficult_tile_psnr_db=float(scores[1]),selection_score=float(.65*scores[0]+.35*scores[1]))
def _render_board_rows(room, folder, entries, out):
    """Render a list of (split_name, cam_dict, optional_psnr) entries as a crisp DSLR|Render|Zoomed-Diff board."""
    canvas = Image.new('RGB', (990, max(1, len(entries)) * 220), '#222529')
    draw = ImageDraw.Draw(canvas)
    for i, item in enumerate(entries):
        split_name, c, psnr_v = item
        f = c['frame']
        a = Image.open(room / 'evidence' / (f + '.jpg')).convert('RGB')
        b = Image.open(folder / split_name / (f + '.png')).convert('RGB')
        privacy = np.asarray(Image.open(room / 'evidence' / (f + '-privacy.png'))) > 0
        err = np.mean((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) ** 2, -1)
        tiles = []
        H_im, W_im = privacy.shape[:2]
        tw, th = min(105, max(32, W_im // 4)), min(95, max(32, H_im // 4))
        for y in range(0, max(1, H_im - th + 1), max(24, th // 2)):
            for x in range(0, max(1, W_im - tw + 1), max(24, tw // 2)):
                sl = np.s_[y:y + th, x:x + tw]
                m = privacy[sl]
                if m.size and m.mean() > .90:
                    tiles.append((err[sl][m].mean(), x, y))
        _, x, y = max(tiles, default=(0, max(0, (W_im - tw) // 2), max(0, (H_im - th) // 2)))
        rect = (x, y, min(W_im, x + tw), min(H_im, y + th))
        for j, im in enumerate([a, b]):
            canvas.paste(im.resize((303, 202)), (j * 310, i * 220))
            canvas.paste(im.crop(rect).resize((175, 158)), (624 + j * 181, i * 220 + 20))
        psnr_str = f'  [{psnr_v:.2f}dB]' if psnr_v is not None else ''
        draw.text((4, i * 220 + 202), f + psnr_str + '   DSLR  /  native render     detail ' + str(rect), fill='white')
    canvas.save(out, quality=89)


def board(room, folder, split, out):
    rows = read(room / (split + '.json'))
    _render_board_rows(room, folder, [(split, c, None) for c in rows], out)


def boards(room, folder, split, out_prefix, max_per_board=6):
    """Paginate a split into crisp boards of at most `max_per_board` rows each."""
    rows = read(room / (split + '.json'))
    out_paths = []
    out_prefix = Path(out_prefix)
    for pi in range(0, len(rows), max_per_board):
        chunk = rows[pi:pi + max_per_board]
        p = out_prefix.parent / f"{out_prefix.name}.jpg" if pi == 0 and len(rows) <= max_per_board else out_prefix.parent / f"{out_prefix.name}_p{pi // max_per_board + 1}.jpg"
        _render_board_rows(room, folder, [(split, c, None) for c in chunk], p)
        out_paths.append(p)
    # Also keep single legacy alias at out_prefix.jpg for first page when paginated
    if out_paths and out_paths[0].name != f"{out_prefix.name}.jpg":
        import shutil as _shutil
        _shutil.copy2(out_paths[0], out_prefix.parent / f"{out_prefix.name}.jpg")
    return out_paths


def worst_board(room, folder, splits, out, top_k=6):
    """Rank ALL views across `splits` by lowest PSNR and render the top-K worst views into one focused repair board."""
    scored = []
    for sp in splits:
        sp_p = room / (sp + '.json')
        if not sp_p.exists():
            continue
        for c in read(sp_p):
            f = c['frame']
            ren_p = folder / sp / (f + '.png')
            if not ren_p.exists():
                continue
            a = np.array(Image.open(room / 'evidence' / (f + '.jpg')).convert('RGB'), dtype=float)
            b = np.array(Image.open(ren_p).convert('RGB'), dtype=float)
            valid = np.asarray(Image.open(room / 'evidence' / (f + '-privacy.png'))) > 0
            err = ((a - b) ** 2).mean(2)
            mse = float(np.mean(err[valid])) if valid.any() else float(np.mean(err))
            psnr = float(10.0 * np.log10(65025.0 / max(mse, 1e-5)))
            scored.append((psnr, sp, c))
    scored.sort(key=lambda t: t[0])
    top = [(sp, c, psnr) for psnr, sp, c in scored[:top_k]]
    if top:
        _render_board_rows(room, folder, top, out)
    return [(c['frame'], round(psnr, 2)) for psnr, _, c in scored[:top_k]]


def zone_boards(room, folder, splits, frame_subset, out_prefix, max_per_board=6):
    """Render paginated DSLR|Render|Diff boards restricted to a specific spatial sub-zone's cameras."""
    fset = set(frame_subset)
    entries = []
    for sp in splits:
        sp_p = room / (sp + '.json')
        if not sp_p.exists():
            continue
        for c in read(sp_p):
            if c['frame'] in fset and (folder / sp / (c['frame'] + '.png')).exists():
                entries.append((sp, c, None))
    out_paths = []
    out_prefix = Path(out_prefix)
    for pi in range(0, len(entries), max_per_board):
        p = out_prefix.parent / f"{out_prefix.name}_p{pi // max_per_board + 1}.jpg"
        _render_board_rows(room, folder, entries[pi:pi + max_per_board], p)
        out_paths.append(p)
    return out_paths

def run(room,renderer,blender,gpu,rounds=None,min_remaining=None,max_round_usd=None,effort=None):
    script=Path(__file__).resolve().parent;budget=RoomBudget(room);env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
    limit_f=float(budget.limit)
    if rounds is None:
        rounds=max(3,min(15,int(round(limit_f*5))))
    if min_remaining is None:
        min_remaining=min(0.15,max(0.03,round(limit_f*0.05,3)))
    if max_round_usd is None:
        max_round_usd=min(0.60,max(0.15,round(limit_f*0.25,3)))
    inventory=read(room/'inventory.json');current=room/'base';file=room/'base.blend';history=[];stop_reason='max_rounds'
    for n in range(1,rounds+1):
        od=room/('round-'+str(n));od.mkdir(exist_ok=True)
        if (od/'decision.json').exists():
            old=read(od/'decision.json')
            if old['input_sha256']!=digest(file):raise RuntimeError('Review input changed')
            if old['accepted']:
                if old['candidate_sha256']!=digest(od/'scene.blend'):raise RuntimeError('Review output changed')
                current=od;file=od/'scene.blend'
            history.append(old);continue
        split='review' if n%2 else 'detail'
        def render(f,folder,label):
            output=folder/label;output.mkdir(exist_ok=True)
            if all((output/(c['frame']+'.png')).exists() for c in read(room/(label+'.json'))):return
            budget.command(f'round-{n}-render-{folder.name}-{label}',[blender,'-b','-t','3','--disable-autoexec',f,'--python-exit-code','1','-P',renderer,'--',room/(label+'.json'),output],gpu=True,seconds=300,log=output/'render.log',env=env)
        render(file,current,split);board(room,current,split,od/'before.jpg')
        cams={c['frame']:np.round(c['c2w'],3).tolist() for c in read(room/(split+'.json'))}
        prompt="""Review this editable indoor reconstruction. Each row has a calibrated DSLR, the same-camera Blender render and matched enlarged crops. The current room is editable; its input provenance is provided below. Identify missing or duplicated physical items, floating or upside-down foregrounds, missing desks/wardrobes/shelves/fixtures, opaque sheets across openings, flat/untextured floor or wall shaders, weak lighting/window daylight, and misaligned objects. Use the most important correctable errors in these actual photos. Do not stop with a timid exposure-only tweak when concrete geometry, orientation, material, or directional lighting edits are needed. Produce only one JSON object with keys findings (list of short strings referring to frame and object), unresolved (list), escalate_to_code_authoring (list of major missing structures/shaders requiring full Blender-Python rebuild rather than primitive patches), adjust (list), material_edit (list), add (list), add_light (list), exposure_delta and lamp_gain. adjust item: id (integer), optional offset xyz meters, scale xyz around own center, rotation_delta xyz Euler degrees, rgb_gain per-channel sRGB factors, hide bool. material_edit item: id (int) or material (str), optional base_color 0-255 RGB, roughness 0-1, metallic 0-1, emission_strength, alpha. add item: name, kind from box/cylinder/ellipsoid/ring, center xyz meters, size xyz FULL diameters, rotation xyz Euler degrees, color 0-255 RGB, optional roughness (default 0.55), metallic (default 0), emission (default 0). add_light item: type (AREA/POINT/SPOT/SUN), location xyz, rotation xyz Euler degrees, energy, color 0-255 RGB, optional size [w,h] for AREA. Coordinates use the supplied room coordinate system, +Z up. No new element across a visibly open window, cabinet or sink. Use actual mesh dimensions below. Empty arrays permitted ONLY when the render is already a close visual match. Order of images: current state then, if present, previous proposed state. Camera-to-world matrices are CV with +Z forward, +Y down."""
        prompt+='\nGeometry source: '+str(budget.profile.get('geometry_source','see room provenance'))
        inv_ranked=sorted(inventory,key=lambda r:-(abs(r['bounds'][1][0]-r['bounds'][0][0])*abs(r['bounds'][1][1]-r['bounds'][0][1])*abs(r['bounds'][1][2]-r['bounds'][0][2])))[:100]
        prompt+='\nInventory [id,name,low,high] '+json.dumps([[r['id'],r['name'],*r['bounds']] for r in inv_ranked],separators=(',',':'))+'\nCameras '+json.dumps(cams,separators=(',',':'))+'\nPrevious decisions '+json.dumps([dict(round=x['round'],accepted=x['accepted'],findings=x['findings'],changes=x.get('patch')) for x in history],separators=(',',':'))[-5500:]
        patchpath=od/'patch.json';boards=[od/'before.jpg']
        if history:boards.append(room/('round-'+str(n-1))/'after.jpg')
        if not patchpath.exists():
            margin=budget.profile.get('review_remaining_reserve',{'final':0.0,'intermediate':min_remaining})
            reserve=margin['final' if n==rounds else 'intermediate']
            if budget.remaining()<=Decimal(str(reserve))+Decimal('0.04'):
                stop_reason='budget_exhausted';break
            try:
                patch=review(budget,'review-'+str(n),prompt,boards,max_round_usd,reserve,reasoning_effort=effort)
            except ValueError as exc:
                if 'Insufficient budget' in str(exc) and history:
                    stop_reason='budget_exhausted';break
                raise
            patch['round']=n;write(patchpath,patch)
        patch=read(patchpath);rev=od/'scene.blend'
        raw=(room/f'review-{n}-response.txt').read_text()
        authorized=json.loads(raw[raw.index('{'):raw.rindex('}')+1]);authorized['round']=n
        if patch!=authorized:raise RuntimeError('Patch differs from the metered model response')
        if not rev.exists():budget.command('round-'+str(n)+'-apply',[blender,'-b','-t','3','--disable-autoexec',file,'--python-exit-code','1','-P',script/'apply_room_review.py','--',patchpath,rev],seconds=300,env=env,log=od/'apply.log')
        render(rev,od,split);render(rev,od,'select');board(room,od,split,od/'after.jpg')
        before=compare(room,current,'select');after=compare(room,od,'select');accept=after['selection_score']>before['selection_score']+.002
        decision=dict(round=n,accepted=bool(accept),input_sha256=digest(file),candidate_sha256=digest(rev),
                      patch=patch,findings=patch.get('findings',[]),unresolved=patch.get('unresolved',[]),
                      escalate_to_code_authoring=patch.get('escalate_to_code_authoring',[]),before=before,after=after)
        write(od/'decision.json',decision);history.append(decision)
        if accept:file=rev;current=od
        no_edits=not any(patch.get(k) for k in ('adjust','material_edit','add','add_light')) and abs(float(patch.get('exposure_delta',0)))<1e-3 and abs(float(patch.get('lamp_gain',1))-1)<1e-3
        if no_edits and not patch.get('findings') and not patch.get('unresolved') and not patch.get('escalate_to_code_authoring'):
            stop_reason='converged';break
    write(room/'review-result.json',dict(winner=str(file.relative_to(room)),sha256=digest(file),
                                         stop_reason=stop_reason,remaining_api_usd=str(budget.remaining()),rounds=history))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('room',type=Path);ap.add_argument('--renderer',type=Path,required=True);ap.add_argument('--blender',type=Path,required=True);ap.add_argument('--gpu',default='0');ap.add_argument('--rounds',type=int,default=None,help='Max review rounds (default: scaled from billing.json limit_usd)');ap.add_argument('--min-remaining',type=float,default=None,help='Reserved API buffer (default: scaled from limit_usd)');ap.add_argument('--max-round-usd',type=float,default=None,help='Per-round API cap (default: scaled from limit_usd)');ap.add_argument('--effort',choices=('low','medium','high'),default=None,help='Reasoning effort (default: scaled from limit_usd)');args=ap.parse_args()
    if args.rounds is not None and (args.rounds<1 or args.rounds>25):ap.error('--rounds must be between 1 and 25')
    with (args.room/'review.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        with RoomBudget(args.room.resolve()).controller('review-controller'):
            run(args.room.resolve(),args.renderer.resolve(),args.blender,args.gpu,args.rounds,args.min_remaining,args.max_round_usd,args.effort)
