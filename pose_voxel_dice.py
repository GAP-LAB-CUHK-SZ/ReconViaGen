"""Pose-only soft Dice using symmetric native-domain volume quadrature.

Volumes index [B,1,X,Y,Z]; poses map q to (q*scale)@R.T+t. Shape and GT
are constants. Each native grid integrates the overlap by sampling the other
posed field, then the two integrals are averaged. Denominator uses the complete
native occupied masses with pose Jacobians. This avoids missing thin surfaces
in a coarse, expanded union grid. It approximates continuous surface-voxel
field overlap; it is not filled-mesh solid-volume IoU.
"""
import torch
import torch.nn.functional as F

_GRIDS = {}


def _native_grid(shape, device, dtype):
    key = (tuple(shape), device, dtype)
    if key not in _GRIDS:
        axes = [(torch.arange(n, device=device, dtype=dtype)+.5)/n-.5 for n in shape]
        _GRIDS[key] = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(1,-1,3)
    return _GRIDS[key]


def posed_voxel_dice(pred_voxel, gt_voxel, pred_pose, gt_pose, *, resolution=64,
                     layout=None, return_layout=False, epsilon=1.):
    """One loss per object, with no gradients to either canonical shape.

    resolution records the expected native field resolution. Both fields are
    always integrated over ALL their own native cells; layout is a legacy
    audit argument and is unused because quadrature sites are no longer adaptive.
    """
    if resolution < 4 or epsilon <= 0:
        raise ValueError('Invalid Dice resolution or epsilon')
    if (pred_voxel.ndim != 5 or gt_voxel.ndim != 5 or
            pred_voxel.shape[:2] != gt_voxel.shape[:2] or pred_voxel.shape[1] != 1):
        raise ValueError('Expected [B,1,X,Y,Z] volumes with matching batches')
    dtype = torch.float64 if pred_pose[0].dtype == torch.float64 else torch.float32
    r,s,t = (x.to(dtype) for x in pred_pose)
    rg,sg,tg = (x.detach().to(dtype) for x in gt_pose)
    pv,gv = pred_voxel.detach().to(dtype),gt_voxel.detach().to(dtype)
    if not bool((gv.flatten(1).sum(1)>0).all()):
        raise ValueError('Dice requires nonempty GT occupancy for every object')
    if not bool((s>0).all() and (sg>0).all()):
        raise ValueError('Pose scales must be positive')
    b=len(r)
    qp=_native_grid(pv.shape[2:],r.device,dtype).expand(b,-1,-1)
    qg=_native_grid(gv.shape[2:],r.device,dtype).expand(b,-1,-1)
    wp=(qp*s[:,None])@r.transpose(-1,-2)+t[:,None]
    wg=(qg*sg[:,None])@rg.transpose(-1,-2)+tg[:,None]
    in_gt=((wp-tg[:,None])@rg)/sg[:,None]
    in_pred=((wg-t[:,None])@r)/s[:,None]

    def sample(volume,coordinates):
        # grid_sample expects W,H,D: reverse SS's X,Y,Z coordinate order.
        grid=(coordinates[...,[2,1,0]]*2).reshape(b,1,1,-1,3)
        return F.grid_sample(volume,grid,mode='bilinear',padding_mode='zeros',
                             align_corners=False).reshape(b,-1)

    fp,fg=pv.flatten(1),gv.flatten(1)
    # Normalize physical masses to one GT voxel's volume for stable FP32 sums.
    ratio=(s.prod(-1)/sg.prod(-1))*(fg.shape[1]/fp.shape[1])
    mass_p=fp.sum(1)*ratio
    mass_g=fg.sum(1)
    intersection_p=(fp*sample(gv,in_gt)).sum(1)*ratio
    intersection_g=(fg*sample(pv,in_pred)).sum(1)
    # Native quadrature can overestimate intersection for sub-cell thin surfaces
    # with very different physical thicknesses. A real intersection cannot be
    # larger than EITHER object's occupied mass. Enforce that physical bound.
    intersection=torch.minimum((intersection_p+intersection_g)*.5,
                               torch.minimum(mass_p,mass_g))
    loss=1-(2*intersection+epsilon)/(mass_p+mass_g+epsilon)
    if not bool(torch.isfinite(loss).all()):
        raise FloatingPointError('Nonfinite posed voxel Dice')
    return (loss,None) if return_layout else loss
