"""World-space matched-point loss, with the existing Sim(3) bounds and priors.

No UV data term is added. K uses integer pixel centers, depth is camera Z,
and each view contributes equally irrespective of its correspondence count.
"""
import torch
from . import reprojection


def prepare(points, frames, frame_ids):
    groups = reprojection.prepare(points, frames, frame_ids)
    for g in groups:
        homogeneous = torch.cat([g['uv'], torch.ones_like(g['z'])[:, None]], dim=1)
        rays = homogeneous @ torch.linalg.inv(g['K']).T
        camera = rays / rays[:, 2:3] * g['z'][:, None]
        c2w = torch.linalg.inv(g['w2c'])
        g['target_world'] = camera @ c2w[:3, :3].T + c2w[:3, 3]
        saved = [p['world_xyz'] for p in points if int(p['frame_id']) == g['frame_id']]
        if not torch.allclose(g['target_world'], reprojection.tensor(saved), atol=2e-5, rtol=1e-5):
            raise ValueError(f'Backprojected and saved world points disagree: frame {g["frame_id"]}')
    return groups


def objective(T, groups, reference, cfg, depth_weight=0.):
    if cfg['sigma_3d_m'] <= 0:
        raise ValueError('sigma_3d_m must be positive')
    # Reuse exactly the same prior and cheirality definitions. UV/Z are diagnostics only.
    _, terms = reprojection.objective(T, groups, reference, cfg, 0.)
    per_view = []
    for g in groups:
        world = g['xyz'] @ T[:3, :3].T + T[:3, 3]
        r2 = ((world - g['target_world']) / cfg['sigma_3d_m']).square().sum(-1)
        per_view.append(((torch.sqrt(1 + r2) - 1) * g['weight']).sum())
    loss = torch.stack(per_view).mean()
    terms['point3d_loss'] = loss
    return loss + cfg['prior_weight'] * terms['prior'] + cfg['cheirality_weight'] * terms['cheirality'], terms


def fit_block(start, reference, groups, cfg):
    result = reprojection.fit(start, groups, cfg, 0., reference, objective_fn=objective)
    result.update(status='complete', updates=cfg['steps'], loss_mode='point3d', uv_data_weight=0.)
    return result
