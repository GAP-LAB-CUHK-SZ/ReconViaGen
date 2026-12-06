"""AHA3D-lite, numeric half (no API): candidate poses for one mesh source, scored on FIT frames, plus the review sheet.

Sources (--src): marco = published ANNOTATE mesh with the legacy MARCO pose as Init (its DA.align candidates are the
v23 result's, common.baseline); recgen / mvsam3d = meshes/<src>/<uuid>/mesh.npz (vertices, faces, T = native mesh->world pose).
Candidates:
  * DA.align from the Init (init / refined / flipped / upright* / box / box_flipped / global): the current v23 pipeline;
  * AHA3D annotation-box seeds: the Init's up axis kept, mesh axes turned onto the CA-1M world box axes at 4 yaws
    (0/90/180/270 deg), uniform (median ratio) or per-axis scale (each axis within 2.5x of the median), placed in the
    box; each raw and DA.joint-refined (150 steps, box term) -> 16.
Every candidate gets fit-frame metrics (selection) and the v23 gate on held-out frames (never shown to the reviewer).
Up to 4 distinct candidates by fit score go on review/<src>/<uuid>.jpg; review/<src>/<uuid>.json maps letters.
usage: CUDA_VISIBLE_DEVICES=4 python aha_cands.py --src marco --ids ...   (batch: worker_light.py)"""
import argparse, os, time, traceback
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import cv2
import torch
from common import RUN, DA, Context, legacy_init, read, write, anisotropy, baseline, claim
from rules import depth_on_rgb
from frame_quality import select_frames, POLICY

ANISO_CLIP = 2.5
BOX_OK = .55  # selection margin above the v23 gate's 0.5
VERSION = 3  # cached results of other versions are recomputed


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def box_seeds(ctx, init):
    """Annotation-box seeds keeping the Init's up axis: {yaw k*90} x {uniform, per-axis}."""
    V = ctx.vertices.astype(np.float64)
    up = DA.up_axis(DA.upright(init, V))
    U = next(R for R in DA.up_rotations()
             if DA.up_axis(np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])) == up)
    Rb, c, size = np.asarray(ctx.box['R']), np.asarray(ctx.box['center']), np.asarray(ctx.box['size'])
    vert = int(np.argmax(np.abs(Rb[2])))
    h = [k for k in range(3) if k != vert][0]
    phi = np.arctan2(Rb[1, h], Rb[0, h])
    seeds = {}
    for j in range(4):
        Rw = rz(phi + j * np.pi / 2) @ U
        L = (V @ Rw.T) @ Rb
        lo, hi = L.min(0), L.max(0)
        s_axis = size / np.maximum(hi - lo, 1e-6)
        med = float(np.median(s_axis))
        for kind, s in (('u', np.full(3, med)), ('a', np.clip(s_axis, med / ANISO_CLIP, med * ANISO_CLIP))):
            T = np.eye(4)
            T[:3, :3] = Rb @ np.diag(s) @ Rb.T @ Rw
            T[:3, 3] = c - Rb @ (s * (lo + hi) / 2)
            seeds[f'seed_y{90 * j}_{kind}'] = T
    return seeds


def native(src, uuid):
    """(vertices, faces, colors, Init) of a mesh source; marco keeps the ANNOTATE mesh (vertices=None)."""
    if src == 'marco':
        return None, None, None, legacy_init(uuid)
    z = np.load(RUN / 'meshes' / src / uuid / 'mesh.npz')
    return z['vertices'], z['faces'], (z['colors'] if 'colors' in z.files else None), z['T']


def heading(T, V):
    """World yaw (deg) of the posed mesh's first horizontal local axis, and world bbox centre."""
    R = np.asarray(T)[:3, :3]
    up = int(np.argmax(np.abs(R[2] / np.linalg.norm(R, axis=0))))
    a = R[:, [k for k in range(3) if k != up][0]]
    return float(np.degrees(np.arctan2(a[1], a[0]))), DA.world_center(V, T)


def joint_tight(ctx, T):
    """DA.joint with the box term tightened (no growth, 1 cm margin, weight 5): plain refinement lets small objects
    drift out of their annotation box while chasing depth (0824be4b: box IoU 1.0 -> 0.29)."""
    keep = DA.BOX_GROW, DA.BOX_MARGIN, DA.BOX_WEIGHT
    DA.BOX_GROW, DA.BOX_MARGIN, DA.BOX_WEIGHT = 0., .01, 5.
    try:
        return DA.joint(ctx.renderer, T, ctx.fit, ctx.vertices, ctx.samples, steps=150, box=ctx.box)[0]
    finally:
        DA.BOX_GROW, DA.BOX_MARGIN, DA.BOX_WEIGHT = keep


def rank(cands):
    """Annotation-box-consistent candidates first (box IoU >= BOX_OK; uses the annotation only, no held-out data),
    then the v23 fit-frame score."""
    return sorted(cands, key=lambda n: (cands[n]['bbox_iou'] < BOX_OK, cands[n]['fit']['score']))


def pick_review(ctx, cands, k=4):
    order = rank(cands)
    diag = float(np.linalg.norm(ctx.box['size']))
    picked = []
    for n in order:
        yaw, cen = heading(cands[n]['T'], ctx.vertices)
        an = cands[n]['anisotropy']
        distinct = True
        for m in picked:
            y2, c2 = heading(cands[m]['T'], ctx.vertices)
            dy = abs((yaw - y2 + 180) % 360 - 180)
            if dy < 30 and np.linalg.norm(cen - c2) < max(.1, .2 * diag) and abs(an - cands[m]['anisotropy']) < .2:
                distinct = False; break
        if distinct: picked.append(n)
        if len(picked) == k: break
    return picked


# ---------- review sheet ----------
def overlay(ctx, frame, T):
    cam = frame['camera']
    width, H = cam['width'] // 2, cam['height'] // 2
    with torch.no_grad():
        r = ctx.renderer.render(torch.as_tensor(np.asarray(T), dtype=torch.float32, device=ctx.renderer.device), cam, width=width)
    rd = r['depth'].cpu().numpy(); hit = r['valid'].cpu().numpy()
    rgb = cv2.resize(frame['rgb'], (width, H), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(frame['mask'].astype(np.uint8), (width, H), interpolation=cv2.INTER_NEAREST) > 0
    Krgb = np.asarray(r['K'].cpu().numpy(), dtype=np.float64)
    sensor = depth_on_rgb(frame['raw_depth'], DA.depth_camera(frame)['K'], Krgb, width, H)
    occ = hit & (sensor > 0) & ~mask & (rd > sensor + .05)
    vis = hit & ~occ
    im = rgb.copy(); ov = im.copy(); ov[vis] = (255, 50, 50); ov[occ] = (60, 120, 255)
    im = cv2.addWeighted(im, .55, ov, .45, 0)
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, cs, -1, (40, 255, 80), 2)
    ys, xs = np.nonzero(mask | vis)
    if len(xs):
        pad = max(.45 * max(np.ptp(xs), np.ptp(ys)), 40)
        im = im[int(max(ys.min() - pad, 0)):int(min(ys.max() + pad, H)), int(max(xs.min() - pad, 0)):int(min(xs.max() + pad, width))]
    s = 300 / max(im.shape[:2])
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = np.zeros((300, 300, 3), np.uint8); out[:im.shape[0], :im.shape[1]] = im
    return out


def ortho(ctx, T, view, size=300):
    """view 'top': world X/Y; 'side': box horizontal axis / world Z. Green = masked sensor points (fit frames),
    orange = posed mesh surface, yellow = annotation box."""
    Rb, c, sz = np.asarray(ctx.box['R']), np.asarray(ctx.box['center']), np.asarray(ctx.box['size'])
    vert = int(np.argmax(np.abs(Rb[2]))); h = [k for k in range(3) if k != vert]
    corners = np.asarray(ctx.gt['corners'])
    cloud = np.concatenate([it['cloud'][::max(1, len(it['cloud']) // 1500)] for it in ctx.fit.items])
    P = ctx.samples[0][::10]; P = P @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]
    if view == 'top':
        proj = lambda X: X[:, :2]
    else:
        ax = Rb[:, h[0]] if sz[h[0]] >= sz[h[1]] else Rb[:, h[1]]
        proj = lambda X: np.column_stack([X @ ax, X[:, 2]])
    ctr = proj(c[None])[0]
    spread = np.concatenate([np.abs(proj(corners) - ctr).max(0), np.abs(proj(P) - ctr).max(0),
                             np.quantile(np.abs(proj(cloud) - ctr), .95, axis=0)])  # stray sensor points do not set the zoom
    half = max(spread.max() * 1.15, .1)
    pix = lambda X: np.column_stack([(proj(X)[:, 0] - ctr[0]) / half * (size / 2 - 6) + size / 2,
                                     size / 2 - (proj(X)[:, 1] - ctr[1]) / half * (size / 2 - 6)]).astype(int)
    im = np.full((size, size, 3), 25, np.uint8)
    for X, col in ((P, (255, 150, 40)), (cloud, (60, 230, 90))):
        q = pix(X); ok = (q >= 0).all(1) & (q < size).all(1); im[q[ok, 1], q[ok, 0]] = col
    q = pix(corners)
    if view == 'top':
        q = q[np.argsort(corners[:, 2])][:4]; hull = cv2.convexHull(q.astype(np.int32))
        cv2.polylines(im, [hull], True, (255, 230, 0), 1)
        for it in ctx.fit.items:
            cpt = pix(np.asarray(it['center'])[None])[0]
            if (0 <= cpt).all() and (cpt < size).all(): cv2.circle(im, tuple(int(v) for v in cpt), 4, (255, 255, 255), -1)
    else:
        cv2.rectangle(im, tuple(int(v) for v in q.min(0)), tuple(int(v) for v in q.max(0)), (255, 230, 0), 1)
    cv2.putText(im, view, (4, 14), 0, .45, (200, 200, 200), 1)
    return im


def sheet(ctx, cands, picked, path):
    frames, quality = select_frames(ctx.fit_frames)
    frames = frames[:2]
    rows = []
    for i, n in enumerate(picked):
        T = cands[n]['T']
        tiles = [overlay(ctx, f, T) for f in frames] + [ortho(ctx, T, 'top'), ortho(ctx, T, 'side')]
        row = np.concatenate([np.pad(t, ((0, 0), (0, 4), (0, 0))) for t in tiles], 1)
        lab = np.zeros((26, row.shape[1], 3), np.uint8)
        cv2.putText(lab, f'Candidate {"ABCD"[i]}', (6, 19), 0, .65, (255, 255, 255), 2)
        rows.append(np.concatenate([lab, row], 0))
    im = np.concatenate(rows, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    write(path.with_suffix('.frames.json'), dict(policy=POLICY,
          selected_frame_ids=[f['frame_id'] for f in frames],
          frames=[dict(frame_id=f['frame_id'], **s) for f, s in zip(ctx.fit_frames, quality)]))


def done(src, uuid):
    dst = RUN / 'cands' / src / f'{uuid}.json'
    return dst.exists() and read(dst).get('version') == VERSION and read(dst)['status'] == 'complete'


def one(src, uuid):
    dst = RUN / 'cands' / src / f'{uuid}.json'
    if done(src, uuid): return read(dst)
    if not claim(dst.with_suffix('.claim')): return None
    t0 = time.time()
    try:
        V, F, C, init = native(src, uuid)
        ctx = Context(uuid, V, F, C, init=init)
        if src == 'marco':
            base = baseline(uuid)
            if base['status'] != 'complete': raise RuntimeError('baseline failed: ' + base.get('error', ''))
            aligned = {k: np.asarray(c['T']) for k, c in base['candidates'].items()}
        else:
            al, _ = DA.align(ctx.renderer, ctx.vertices, ctx.faces, init, ctx.fit, 'auto', steps=150,
                             allow_up_axis_change=False, box=ctx.box)
            aligned = {k: c['T'] for k, c in al.items()}
        poses = {f'v23_{k}': T for k, T in aligned.items()}
        seeds = box_seeds(ctx, init)
        for name, T in seeds.items():
            poses[name + '_raw'] = T
            poses[name] = DA.joint(ctx.renderer, T, ctx.fit, ctx.vertices, ctx.samples, steps=150, box=ctx.box)[0]
        cands = {n: dict(T=T, fit=ctx.fit_metrics(T)) for n, T in poses.items()}
        for name in sorted(seeds, key=lambda s: cands[s + '_raw']['fit']['score'])[:2]:
            T = joint_tight(ctx, seeds[name]); cands[name + '_tight'] = dict(T=T, fit=ctx.fit_metrics(T))
        for c in cands.values():
            c.update(gate=ctx.gate(c['T']), anisotropy=anisotropy(c['T']), up_axis=DA.up_axis(c['T']))
            c['bbox_iou'] = c['gate']['bbox_iou']
        picked = pick_review(ctx, cands)
        sheet(ctx, cands, picked, RUN / 'review' / src / f'{uuid}.jpg')
        out = dict(uuid=uuid, src=src, version=VERSION, category=ctx.category, status='complete', two_view=ctx.two_view,
                   review_frame_quality_policy=POLICY,
                   box_size=ctx.box['size'], review=dict(zip('ABCD', picked)),
                   numeric_best=rank(cands)[0], candidates=cands, elapsed_s=time.time() - t0)
    except Exception as e:
        out = dict(uuid=uuid, src=src, status='failed', error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
    write(dst, out); torch.cuda.empty_cache()
    print(src, uuid[:8], out['status'], out.get('category'), out.get('numeric_best'), out.get('error', ''),
          round(time.time() - t0, 1), flush=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True); ap.add_argument('--ids', nargs='+', required=True)
    a = ap.parse_args()
    for u in a.ids: one(a.src, u)
    print('CANDS_DONE', a.src, flush=True)
