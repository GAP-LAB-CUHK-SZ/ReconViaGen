"""Depth + silhouette alignment of a fixed mesh to LASA1M observations.

The pose is a gravity-locked similarity relative to an Init T0 (column vectors,
mesh.glb -> CA-1M world metres):

    T = Tr(c + t) @ Rz(yaw) @ exp(log_s) @ Tr(-c) @ T0,    c = world bbox centre at T0

so an upright Init stays upright. Every frame is rendered on its own depth grid
(the FARO depth K scaled to the stored depth PNG), so rendered and sensor depth
compare pixel for pixel; the RGB mask is looked up through the RGB K.

Per Init: ray scaling (scale about the mean camera centre by the median
sensor/render depth ratio: silhouettes in near-coincident views are kept while
the scale<->depth ambiguity of silhouette-only poses is removed), then Adam on

    (1 - soft IoU) + 0.3 * depth (Geman-McClure, 2 cm dead zone, 5 cm scale)
                   + 1.0 * visible chamfer (mesh samples on faces seen in some
                     frame <-> masked sensor points, Geman-McClure, 1 cm dead zone, 2 cm scale)

With an amodal box (the CA-1M world.gt box, or union_box of the per-frame
boxes, each clipped to its frame's view, when no world box is given) the objective also carries a one-sided
containment term: mesh surface samples outside the box grown by 15% of its
size plus 3 cm (a mesh whose yaw differs from the box's still fits; Geman-McClure,
5 cm scale), weight 1.0. Only the excess counts, so a mesh
that is smaller than its box (generated from partial views) is not stretched,
while growth where no view can see it (off-screen, behind walls) is stopped.

Candidates: the Init, Init->refined, Init rotated 180 deg about world Z ->
refined, for a tilted Init (e.g. a native model pose) the same two after
snapping its nearest-vertical mesh axis to world up, with a box the Init
re-placed into it (fit_box) and its flip -> refined, and (when the best is
still poor, or always on request) a global yaw search that keeps the Init's
up axis (all six mesh axes only with allow_up_axis_change). The selected
candidate minimizes (1 - IoU) + CD90 / 5 cm (+ the containment term) on the
depth grid.
"""
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

RGB_FROM_DEPTH_K = np.diag([2., 2., 1.])  # fallback when a frame carries no depth_K
DEPTH_SIGMA, DEPTH_DEADZONE, DEPTH_WEIGHT = 0.05, 0.02, 0.3
CHAMFER_SIGMA, CHAMFER_WEIGHT, CHAMFER_DEADZONE = 0.02, 1.0, 0.01
STEPS, LR = 150, 0.01
YAW_BOUND = np.radians(30.)
LOG_SCALE_BOUND = np.log(2.)
SCORE_CD = 0.05
GLOBAL_TRIGGER = dict(cd90=0.03, iou=0.5, iou_loss=0.05)  # any one -> global search under 'auto'
BOX_GROW, BOX_MARGIN, BOX_SIGMA, BOX_WEIGHT = 0.15, 0.03, 0.05, 1.0


def score(metrics):
    """Selection score: one IoU point costs as much as 0.5 mm of trimmed chamfer or 0.01 of the containment term."""
    cd = metrics['cd90'] if np.isfinite(metrics['cd90']) else 1.
    return (1 - metrics['iou']) + cd / SCORE_CD + BOX_WEIGHT * metrics.get('box_cost', 0.)


def union_box(instance, frames):
    """Amodal box: the instance box and every frame's camera-frame CA-1M box (info.json corners, mapped by
    gt_RT) merged in the instance's box frame. CA-1M clips a frame's box to that frame's view and
    instances.json keeps one frame's, so for a large object it can be a fraction of the object."""
    R, c = np.asarray(instance['R'], dtype=np.float64), np.asarray(instance['position'], dtype=np.float64)
    own = (np.asarray(instance['corners'], dtype=np.float64) - c) @ R
    if np.abs(np.abs(own - (own.min(0) + own.max(0)) / 2) - np.ptp(own, 0) / 2).max() > 1e-3:
        raise ValueError(f"box corners of {instance.get('id')} are not a box in its R frame")
    pts, used = [np.asarray(instance['corners'], dtype=np.float64)], 0
    for f in frames:
        C = np.asarray(f.get('corners') or [], dtype=np.float64)
        if C.shape == (8, 3):
            T = np.asarray(f['gt_RT'], dtype=np.float64)
            pts.append(C @ T[:3, :3].T + T[:3, 3])
            used += 1
    L = (np.concatenate(pts) - c) @ R
    lo, hi = L.min(0), L.max(0)
    return dict(R=R, center=c + R @ ((lo + hi) / 2), size=hi - lo, frames=used)


def box_half(box):
    """Half extents of the box grown by BOX_GROW of its size plus BOX_MARGIN."""
    return np.asarray(box['size']) / 2 * (1 + BOX_GROW) + BOX_MARGIN


def box_excess(points, box):
    """Distance (m) of each point (torch, world) outside the grown box; 0 inside."""
    R, c = points.new_tensor(box['R']), points.new_tensor(box['center'])
    return ((points - c) @ R).abs().sub(points.new_tensor(box_half(box))).clamp_min(0).norm(dim=1)


def fit_box(T, vertices, box):
    """T scaled and moved so the mesh's extent in the box frame is centred in the box, scaled by the
    median per-axis size ratio (one axis that the generated mesh gets wrong does not decide it)."""
    T = np.asarray(T, dtype=np.float64)
    L = (vertices @ T[:3, :3].T + T[:3, 3] - box['center']) @ box['R']
    lo, hi = L.min(0), L.max(0)
    k = float(np.median(np.asarray(box['size']) / np.maximum(hi - lo, 1e-6)))
    S = np.eye(4)
    S[:3, :3] *= k
    S[:3, 3] = box['center'] - k * (box['center'] + box['R'] @ ((lo + hi) / 2))
    return S @ T


def depth_camera(frame):
    """Camera dict for the stored depth PNG grid (direct scaling of the nominal depth K)."""
    camera = frame['camera']
    height, width = frame['raw_depth'].shape
    depth_K = np.asarray(frame.get('depth_K', np.linalg.inv(RGB_FROM_DEPTH_K) @ np.asarray(camera['K'])), dtype=np.float64)
    nominal = frame.get('depth_nominal_size') or [camera['width'] / 2, camera['height'] / 2]
    K = np.diag([width / nominal[0], height / nominal[1], 1.]) @ depth_K
    return dict(K=K.tolist(), width=int(width), height=int(height), camera_to_world=camera['camera_to_world'])


def mask_on_depth_grid(frame, depth_cam):
    """Nearest RGB mask pixel on each depth pixel's ray."""
    v, u = np.mgrid[0:depth_cam['height'], 0:depth_cam['width']]
    rays = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3) @ np.linalg.inv(depth_cam['K']).T
    xy = rays @ np.asarray(frame['camera']['K']).T
    xy = np.floor(xy[:, :2] / xy[:, 2:3] + .5).astype(np.int64)
    mask = frame['mask']
    inside = (xy >= 0).all(1) & (xy[:, 0] < mask.shape[1]) & (xy[:, 1] < mask.shape[0])
    out = np.zeros(len(xy), bool)
    out[inside] = mask[xy[inside, 1], xy[inside, 0]]
    return out.reshape(depth_cam['height'], depth_cam['width'])


class Observations:
    """Per-frame depth-grid camera, mask, sensor depth (m, 0 = missing) and masked world cloud."""

    def __init__(self, frames, device):
        self.items = []
        for frame in frames:
            cam = depth_camera(frame)
            mask = mask_on_depth_grid(frame, cam)
            depth = frame['raw_depth'].astype(np.float64) / 1000
            c2w = np.asarray(cam['camera_to_world'], dtype=np.float64)
            v, u = np.nonzero(mask & (depth > 0))
            ray = np.column_stack([u, v, np.ones(len(u))]) @ np.linalg.inv(cam['K']).T * depth[v, u, None]
            self.items.append(dict(camera=cam, frame_id=int(frame['frame_id']), mask_np=mask, depth_np=depth,
                                   cloud=ray @ c2w[:3, :3].T + c2w[:3, 3], center=c2w[:3, 3],
                                   mask=torch.as_tensor(mask, device=device),
                                   depth=torch.as_tensor(depth, dtype=torch.float32, device=device)))

    def subset(self, count):
        out = Observations.__new__(Observations)
        out.items = self.items[::max(1, len(self.items) // count)][:count]
        return out


def rz(theta):
    c, s = torch.cos(theta), torch.sin(theta)
    z, o = torch.zeros_like(theta), torch.ones_like(theta)
    return torch.stack([torch.stack([c, -s, z]), torch.stack([s, c, z]), torch.stack([z, z, o])])


def compose(T0, center, yaw, log_s, t):
    """Torch float64 4x4 of the module parameterization."""
    T0 = torch.as_tensor(T0, dtype=torch.float64, device=yaw.device)
    c = torch.as_tensor(center, dtype=torch.float64, device=yaw.device)
    A = torch.exp(log_s) * rz(yaw)
    top = torch.cat([A, (c + t - A @ c)[:, None]], 1)
    return torch.cat([top, top.new_tensor([[0., 0., 0., 1.]])], 0) @ T0


def world_center(vertices, T):
    w = vertices @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]
    return (w.min(0) + w.max(0)) / 2


def flip180(T, vertices):
    """Rotate 180 deg about the world vertical through the bbox centre."""
    c = world_center(vertices, T)
    F = np.eye(4)
    F[:2, :2] = -np.eye(2)
    F[:2, 3] = 2 * c[:2]
    return F @ np.asarray(T)


def tilt_deg(T):
    """Angle between world +Z and the mesh axis T sends closest to it."""
    R = np.asarray(T)[:3, :3]
    return float(np.degrees(np.arccos(min(1., np.abs(R[2] / np.linalg.norm(R, axis=0)).max()))))


def upright(T, vertices):
    """Minimal rotation about the bbox centre taking the mesh axis nearest world up onto +Z."""
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3] / np.linalg.norm(T[:3, :3], axis=0)
    k = int(np.argmax(np.abs(R[2])))
    a = R[:, k] * np.sign(R[2, k])
    v, c = np.cross(a, [0., 0., 1.]), a[2]
    V = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    Q = np.eye(3) + V + V @ V / (1 + c)
    centre = world_center(vertices, T)
    S = np.eye(4)
    S[:3, :3] = Q
    S[:3, 3] = centre - Q @ centre
    return S @ T


def chamfer(rendered, observed, per_frame=4000, seed=0):
    """Visible-surface symmetric chamfer (m): mean NN distance each way, halved; and 90% trimmed."""
    rng = np.random.default_rng(seed)

    def sample(parts):
        parts = [p[rng.choice(len(p), min(per_frame, len(p)), replace=False)] for p in parts if len(p)]
        return np.concatenate(parts) if parts else np.zeros((0, 3))
    M, S = sample(rendered), sample(observed)
    if not len(M) or not len(S):
        return dict(cd=np.nan, cd90=np.nan, acc=np.nan, comp=np.nan)
    d_ms, d_sm = cKDTree(S).query(M)[0], cKDTree(M).query(S)[0]
    trim = lambda d: d[d <= np.quantile(d, .9)].mean()
    return dict(cd=float((d_ms.mean() + d_sm.mean()) / 2), cd90=float((trim(d_ms) + trim(d_sm)) / 2),
                acc=float(d_ms.mean()), comp=float(d_sm.mean()))


def evaluate(renderer, T, obs, box=None, points=None):
    """Depth-grid IoU (alpha > .5), median |depth residual| inside mask & render, chamfer; with a box,
    the containment term and the fraction of the mesh surface samples `points` (mesh frame) outside the grown box."""
    Tt = torch.as_tensor(np.asarray(T), dtype=torch.float32, device=renderer.device)
    ious, residuals, rendered = [], [], []
    with torch.no_grad():
        for it in obs.items:
            r = renderer.render(Tt, it['camera'])
            pred = r['alpha'].cpu().numpy() > .5
            rd = r['depth'].cpu().numpy()
            ious.append((pred & it['mask_np']).sum() / max(1, (pred | it['mask_np']).sum()))
            both = pred & it['mask_np'] & (it['depth_np'] > 0) & (rd > 0)
            residuals.append(np.median(np.abs(it['depth_np'][both] - rd[both])) if both.any() else np.nan)
            v, u = np.nonzero(r['valid'].cpu().numpy())
            c2w = np.asarray(it['camera']['camera_to_world'], dtype=np.float64)
            cam = np.column_stack([u, v, np.ones(len(u))]) @ np.linalg.inv(it['camera']['K']).T * rd[v, u, None]
            rendered.append(cam @ c2w[:3, :3].T + c2w[:3, 3])
    out = dict(iou=float(np.mean(ious)), per_frame_iou={str(it['frame_id']): float(x) for it, x in zip(obs.items, ious)},
               depth_abs_median_m=float(np.nanmean(residuals)) if np.isfinite(residuals).any() else np.nan,
               **chamfer(rendered, [it['cloud'] for it in obs.items]))
    if box is not None:
        W = torch.as_tensor(points @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3], dtype=torch.float64)
        excess = box_excess(W, box)
        out['box_cost'] = float(_gm(excess / BOX_SIGMA))
        out['box_outside'] = float((excess > 0).double().mean())
    out['score'] = float(score(out))
    return out


def ray_scale(renderer, T0, obs):
    """Scale about the mean camera centre so the median rendered depth matches the sensor."""
    ratios = []
    Tt = torch.as_tensor(np.asarray(T0), dtype=torch.float32, device=renderer.device)
    with torch.no_grad():
        for it in obs.items:
            rd = renderer.render(Tt, it['camera'])['depth'].cpu().numpy()
            both = it['mask_np'] & (rd > 0) & (it['depth_np'] > 0)
            if both.sum() > 20:
                ratios.append(np.median(it['depth_np'][both] / rd[both]))
    if not ratios:
        return np.asarray(T0, dtype=np.float64), 1.
    k = float(np.median(ratios))
    C = np.mean([it['center'] for it in obs.items], 0)
    S = np.eye(4)
    S[:3, :3] *= k
    S[:3, 3] = C - k * C
    return S @ np.asarray(T0, dtype=np.float64), k


def mesh_samples(vertices, faces, n=40000, seed=0):
    pts, fid = trimesh.sample.sample_surface(trimesh.Trimesh(vertices, faces, process=False), n, seed=seed)
    return np.asarray(pts, dtype=np.float64), np.asarray(fid)


def visible_faces(renderer, T, obs):
    seen = set()
    Tt = torch.as_tensor(np.asarray(T), dtype=torch.float32, device=renderer.device)
    with torch.no_grad():
        for it in obs.items:
            tri = renderer.render(Tt, it['camera'], return_raster_info=True)['triangle_id']
            seen.update(torch.unique(tri[tri >= 0]).tolist())
    return np.fromiter(seen, dtype=np.int64)


def sensor_cloud(obs, per_frame=3000, seed=0):
    rng = np.random.default_rng(seed)
    parts = [it['cloud'][rng.choice(len(it['cloud']), min(per_frame, len(it['cloud'])), replace=False)]
             for it in obs.items if len(it['cloud'])]
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def _gm(x):
    return (x * x / (1 + x * x)).mean()


def joint(renderer, T0, obs, vertices, samples, steps=STEPS, lr=LR, depth_weight=DEPTH_WEIGHT,
          chamfer_weight=CHAMFER_WEIGHT, box=None):
    """Adam on the module objective from T0; returns (best T, best loss)."""
    dev = renderer.device
    center = world_center(vertices, T0)
    size = float(np.linalg.norm(np.ptp(vertices @ np.asarray(T0)[:3, :3].T, 0)))
    yaw = torch.zeros((), dtype=torch.float64, device=dev, requires_grad=True)
    log_s = torch.zeros((), dtype=torch.float64, device=dev, requires_grad=True)
    t = torch.zeros(3, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.Adam([{'params': [yaw], 'lr': lr}, {'params': [log_s], 'lr': lr},
                            {'params': [t], 'lr': lr * size}])
    pts, fid = samples
    cloud = sensor_cloud(obs)
    use_chamfer = chamfer_weight > 0 and len(cloud) > 0
    if use_chamfer:
        cloud_t = torch.as_tensor(cloud, dtype=torch.float64, device=dev)
        cloud_tree = cKDTree(cloud)
    if box is not None:  # all surface samples: the parts no frame sees are the ones the box must hold
        box_pts = torch.as_tensor(pts[::max(1, len(pts) // 4000)], dtype=torch.float64, device=dev)
    best = (np.inf, np.asarray(T0, dtype=np.float64))
    for step in range(steps + 1):
        T = compose(T0, center, yaw, log_s, t)
        Tf = T.to(torch.float32)
        sil, dep = [], []
        for it in obs.items:
            r = renderer.render(Tf, it['camera'])
            alpha, rd, valid = r['alpha'], r['depth'], r['valid']
            m = it['mask'].to(torch.float32)
            sil.append(1 - (alpha * m).sum() / (alpha + m - alpha * m).sum().clamp_min(1))
            both = it['mask'] & valid & (it['depth'] > 0)
            if both.any():
                dep.append(_gm(((rd[both] - it['depth'][both]).abs() - DEPTH_DEADZONE).clamp_min(0) / DEPTH_SIGMA))
        loss = torch.stack(sil).mean() + depth_weight * (torch.stack(dep).mean() if dep else 0)
        if use_chamfer:
            if step % 25 == 0:
                vis = np.isin(fid, visible_faces(renderer, T.detach().cpu().numpy(), obs))
                model = torch.as_tensor(pts[vis] if vis.sum() > 100 else pts, dtype=torch.float64, device=dev)
            Mw = model @ T[:3, :3].T + T[:3, 3]
            if step % 5 == 0:
                Mn = Mw.detach().cpu().numpy()
                i_ms = torch.as_tensor(cloud_tree.query(Mn)[1], device=dev)
                i_sm = torch.as_tensor(cKDTree(Mn).query(cloud)[1], device=dev)
            dz = lambda d: (d - CHAMFER_DEADZONE).clamp_min(0) / CHAMFER_SIGMA
            loss = loss + chamfer_weight * 0.5 * (_gm(dz((Mw - cloud_t[i_ms]).norm(dim=1)))
                                                  + _gm(dz((cloud_t - Mw[i_sm]).norm(dim=1))))
        if box is not None:
            loss = loss + BOX_WEIGHT * _gm(box_excess(box_pts @ T[:3, :3].T + T[:3, 3], box) / BOX_SIGMA)
        if loss.item() < best[0]:
            best = (loss.item(), T.detach().cpu().numpy())
        if step == steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            yaw.clamp_(-YAW_BOUND, YAW_BOUND)
            log_s.clamp_(-LOG_SCALE_BOUND, LOG_SCALE_BOUND)
    return best[1], best[0]


def objective(renderer, T, obs):
    """Silhouette + depth part of the objective without gradients (global-search screening)."""
    Tt = torch.as_tensor(np.asarray(T), dtype=torch.float32, device=renderer.device)
    sil, dep = [], []
    with torch.no_grad():
        for it in obs.items:
            r = renderer.render(Tt, it['camera'])
            a, m = r['alpha'], it['mask'].to(torch.float32)
            sil.append(1 - (a * m).sum() / (a + m - a * m).sum().clamp_min(1))
            both = it['mask'] & r['valid'] & (it['depth'] > 0)
            if both.any():
                dep.append(_gm(((r['depth'][both] - it['depth'][both]).abs() - DEPTH_DEADZONE).clamp_min(0) / DEPTH_SIGMA))
    return float(torch.stack(sil).mean() + DEPTH_WEIGHT * (torch.stack(dep).mean() if dep else 0))


def up_rotations():
    """Six proper rotations, one per mesh axis (+/-X, Y, Z) sent to world +Z."""
    out = []
    for axis in range(3):
        for sign in (1., -1.):
            up = np.zeros(3)
            up[axis] = sign
            a = np.zeros(3)
            a[(axis + 1) % 3] = 1.
            out.append(np.stack([a, np.cross(up, a), up]))  # rows: mesh axes -> world x, y, z
    return out


def global_candidates(vertices, obs, scale, yaw_steps=12, up_axes=None):
    """Similarities for each up axis (all six, or the given names such as '+Y') x yaw,
    centred behind the masked sensor surface."""
    cloud = np.concatenate([it['cloud'] for it in obs.items if len(it['cloud'])])
    centre = np.median(cloud, 0)
    view = centre - np.mean([it['center'] for it in obs.items], 0)
    view /= np.linalg.norm(view)
    mesh_c = (vertices.min(0) + vertices.max(0)) / 2
    out = []
    for U in up_rotations():
        if up_axes is not None and up_axis(np.block([[U, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])) not in up_axes:
            continue
        for k in range(yaw_steps):
            th = 2 * np.pi * k / yaw_steps
            R = np.array([[np.cos(th), -np.sin(th), 0.], [np.sin(th), np.cos(th), 0.], [0., 0., 1.]]) @ U
            depth_extent = np.abs((vertices - mesh_c) @ (R.T @ view)).max() * scale
            T = np.eye(4)
            T[:3, :3] = scale * R
            T[:3, 3] = centre + view * depth_extent - scale * R @ mesh_c
            out.append(T)
    return out


def up_axis(T):
    """Signed mesh axis (e.g. '+Y') that T sends closest to world +Z."""
    R = np.asarray(T)[:3, :3]
    z = R[2] / np.linalg.norm(R, axis=0)
    k = int(np.argmax(np.abs(z)))
    return ('+' if z[k] > 0 else '-') + 'XYZ'[k]


def align(renderer, vertices, faces, init, obs, global_search='auto', steps=STEPS, allow_up_axis_change=False,
          box=None):
    """All candidates with metrics, and the selected name (min score).

    The global search keeps the Init's up axis (yaw only) unless allow_up_axis_change: the keypoint
    orientation stays authoritative, since a fragmented mask can make a lying pose fit better.
    box (union_box) adds the containment term, the box starts and the outside fraction to the score.
    """
    samples = mesh_samples(vertices, faces)
    candidates = {'init': dict(T=np.asarray(init, dtype=np.float64), loss=None)}
    starts = [('refined', init), ('flipped', flip180(init, vertices))]
    base = init
    if tilt_deg(init) > .5:  # e.g. a native model pose: the gravity-locked update can never remove its tilt
        base = upright(init, vertices)
        starts += [('upright', base), ('upright_flipped', flip180(base, vertices))]
    if box is not None:  # already metric and in place: no ray scaling
        placed = fit_box(base, vertices, box)
        starts += [('box', placed), ('box_flipped', flip180(placed, vertices))]
    for name, start in starts:
        T_start, ratio = (start, None) if name.startswith('box') else ray_scale(renderer, start, obs)
        T, loss = joint(renderer, T_start, obs, vertices, samples, steps=steps, box=box)
        candidates[name] = dict(T=T, loss=loss, ray_scale=ratio)
    for c in candidates.values():
        c['metrics'] = evaluate(renderer, c['T'], obs, box, samples[0])
    best = min(candidates, key=lambda k: candidates[k]['metrics']['score'])
    m = candidates[best]['metrics']
    poor = (m['cd90'] > GLOBAL_TRIGGER['cd90'] or m['iou'] < GLOBAL_TRIGGER['iou'] or not np.isfinite(m['cd90'])
            or m['iou'] < candidates['init']['metrics']['iou'] - GLOBAL_TRIGGER['iou_loss'])
    if global_search == 'always' or (global_search == 'auto' and poor):
        scale = float(np.cbrt(np.linalg.det(candidates['refined']['T'][:3, :3])))
        few = obs.subset(6)
        keep = None if allow_up_axis_change else [up_axis(upright(init, vertices))]
        pool = [T for s in (scale * .8, scale * 1.25) for T in global_candidates(vertices, few, s, up_axes=keep)]
        top = sorted(range(len(pool)), key=lambda i: objective(renderer, pool[i], few))[:3]
        T, loss = min((joint(renderer, pool[i], obs, vertices, samples, steps=steps, box=box) for i in top),
                      key=lambda x: x[1])
        candidates['global'] = dict(T=T, loss=loss, metrics=evaluate(renderer, T, obs, box, samples[0]))
    selected = min(candidates, key=lambda k: candidates[k]['metrics']['score'])
    for c in candidates.values():
        c['up_axis'] = up_axis(c['T'])
    return candidates, selected
