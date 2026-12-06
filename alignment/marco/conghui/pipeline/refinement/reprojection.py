"""Frozen MARCO canonical-to-image correspondences; only direct Z weight differs.

T maps original GLB canonical coordinates into capture world metres. All sparse
calculations are float64 on CPU. The existing verified renderer is evaluation only.
"""
import math
import numpy as np
import torch
from conghui.pipeline.refinement.dense import _decompose, _compose, _project_parameters, _bounds

CONFIG = dict(steps=120, lr=.01, sigma_uv_px=8., sigma_z_m=.02,
              direct_depth_weight=1., prior_weight=.02,
              max_rotation_deg=45., max_translation_m=.30,
              min_scale_ratio=.70, max_scale_ratio=1.40,
              prior_translation_m=.15, prior_rotation_deg=20., prior_log_scale=.20,
              gradient_clip=10., near_z_m=.01, cheirality_weight=10.)
MODES = ('initial', 'reprojection', 'reprojection_depth')


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64, device='cpu')


def prepare(points, frames, frame_ids):
    """Use every saved pre-RANSAC point; no optimizer-dependent filtering."""
    cameras = {int(f['frame_id']): f['camera'] for f in frames}
    groups = []
    for fid in frame_ids:
        pp = [p for p in points if int(p['frame_id']) == int(fid)]
        if not pp:
            raise ValueError(f'No saved correspondences in frame {fid}')
        g = dict(frame_id=int(fid), xyz=tensor([p['canonical_xyz'] for p in pp]),
                 uv=tensor([p['capture_xy'] for p in pp]),
                 z=tensor([p['sensor_depth_m'] for p in pp]),
                 weight=tensor([p['weight'] for p in pp]),
                 K=tensor(cameras[fid]['K']),
                 w2c=tensor(cameras[fid]['world_to_camera']))
        for key in ('xyz', 'uv', 'z', 'weight', 'K', 'w2c'):
            if not bool(torch.isfinite(g[key]).all()):
                raise ValueError(f'Nonfinite {key} in {fid}')
        if bool((g['z'] <= 0).any()) or bool((g['weight'] <= 0).any()):
            raise ValueError('Saved points must have positive depth and cycle weights')
        g['weight'] = g['weight'] / g['weight'].sum()
        groups.append(g)
    return groups


def project(T, g, near=.01):
    world = g['xyz'] @ T[:3,:3].T + T[:3,3]
    camera = world @ g['w2c'][:3,:3].T + g['w2c'][:3,3]
    h = camera @ g['K'].T
    return h[:,:2] / camera[:,2:3].clamp_min(near), camera[:,2]


def objective(T, groups, reference, cfg, depth_weight):
    uv_losses, z_losses, barriers = [], [], []
    for g in groups:
        uv, z = project(T, g, cfg['near_z_m'])
        # Robustify each cue separately, keeping UV influence identical in A/B.
        uv_r2 = ((uv-g['uv'])/cfg['sigma_uv_px']).square().sum(-1)
        z_r2 = ((z-g['z'])/cfg['sigma_z_m']).square()
        uv_losses.append(((torch.sqrt(1+uv_r2)-1)*g['weight']).sum())
        z_losses.append(((torch.sqrt(1+z_r2)-1)*g['weight']).sum())
        barriers.append((((cfg['near_z_m']-z)/cfg['near_z_m']).clamp_min(0).square()*g['weight']).sum())
    uv_loss, z_loss = torch.stack(uv_losses).mean(), torch.stack(z_losses).mean()
    barrier = torch.stack(barriers).mean()
    s, s0 = torch.linalg.vector_norm(T[:3,0]), torch.linalg.vector_norm(reference[:3,0])
    rotation_prior = (T[:3,:3]/s-reference[:3,:3]/s0).square().sum()/(2*math.radians(cfg['prior_rotation_deg'])**2)
    translation_prior = ((T[:3,3]-reference[:3,3])/cfg['prior_translation_m']).square().sum()
    scale_prior = (torch.log(s/s0)/cfg['prior_log_scale']).square()
    prior = rotation_prior + translation_prior + scale_prior
    total = uv_loss + depth_weight*z_loss + cfg['prior_weight']*prior + cfg['cheirality_weight']*barrier
    return total, dict(uv_loss=uv_loss, z_loss=z_loss, prior=prior, cheirality=barrier)


def fit(initial, groups, cfg, depth_weight, reference=None, objective_fn=None):
    """Fit from ``initial`` while optionally keeping priors/bounds at ``reference``.

    The optional reference is used by rematched block experiments: the pose
    starts at the previous block output, but the historical A constraints stay
    anchored to the original branch initialization.
    """
    evaluate = objective if objective_fn is None else objective_fn
    initial_parts = _decompose(initial)
    reference = initial if reference is None else reference
    reference_parts = _decompose(reference)
    _, rr, tt, ss = initial_parts
    params = [torch.zeros(3,dtype=torch.float64,requires_grad=True),
              torch.zeros(3,dtype=torch.float64,requires_grad=True),
              torch.zeros((),dtype=torch.float64,requires_grad=True)]
    reference_tensor = tensor(reference)
    optimizer = torch.optim.Adam(params, lr=cfg['lr'])
    trace, best = [], None
    for step in range(cfg['steps']+1):
        optimizer.zero_grad(set_to_none=True)
        T = _compose(*params, tensor(rr), tensor(tt), ss)
        loss, terms = evaluate(T, groups, reference_tensor, cfg, depth_weight)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f'Nonfinite objective at iteration {step}')
        matrix = T.detach().numpy().copy()
        b = _bounds(matrix, reference, cfg)
        front = all(bool((project(T,g,cfg['near_z_m'])[1] > cfg['near_z_m']).all()) for g in groups)
        row = dict(step=step, objective=float(loss.detach()),
                   **{k:float(v.detach()) for k,v in terms.items()}, all_points_in_front=front)
        trace.append(row)
        if b['within_bounds'] and front and (best is None or row['objective'] < best['objective']):
            best = dict(T=matrix.tolist(), objective=row['objective'], selected_step=step, bounds=b,
                        components={k:row[k] for k in terms})
        if step == cfg['steps']:
            break
        loss.backward()
        if not all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params):
            raise RuntimeError('Nonfinite optimizer gradient')
        torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'])
        optimizer.step()
        _project_parameters(params, initial_parts, reference_parts, cfg)
    if best is None:
        raise RuntimeError('No valid candidate, including initial pose')
    check, _ = evaluate(tensor(best['T']), groups, reference_tensor, cfg, depth_weight)
    if abs(float(check)-best['objective']) > 1e-10:
        raise RuntimeError('Selected transform/objective mismatch')
    return dict(**best, initial_objective=trace[0]['objective'], trace=trace,
                depth_weight=depth_weight, reference_transform=np.asarray(reference).tolist(),
                training_frame_ids=[g['frame_id'] for g in groups],
                training_point_count=sum(len(g['z']) for g in groups),
                selection=f'lowest own training objective among step 0..{cfg["steps"]}; no held-out or rendered metric used')


def sparse_metrics(T, groups):
    result = {}
    with torch.no_grad():
        for g in groups:
            uv,z = project(tensor(T),g)
            e = torch.linalg.vector_norm(uv-g['uv'],dim=1).numpy()
            d = (z-g['z']).abs().numpy()
            result[g['frame_id']] = dict(count=len(e), uv_median_px=float(np.median(e)),
                uv_mean_px=float(np.mean(e)), z_median_m=float(np.median(d)), z_mean_m=float(np.mean(d)),
                points_behind_camera=int((z<=0).sum()))
    return result
