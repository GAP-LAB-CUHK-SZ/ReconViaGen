import torch
import torch.nn.functional as F

def _crop_resize(imgs, masks, pointmaps, res, no_background=True):
    """复刻 dataset._prepare_batch 的 mask-bbox 方crop + resize（affine_grid）。"""
    B, C, H, W = imgs.shape
    if no_background:
        imgs = imgs * masks
    inf = torch.tensor(1e5)
    mb = (masks[:, 0] > 0.5)
    ys = torch.arange(H).view(1, H, 1).expand(B, H, W)
    xs = torch.arange(W).view(1, 1, W).expand(B, H, W)
    y0 = torch.where(mb, ys, inf).flatten(1).min(1)[0].clamp(max=H-1).float()
    x0 = torch.where(mb, xs, inf).flatten(1).min(1)[0].clamp(max=W-1).float()
    y1 = torch.where(mb, ys, torch.zeros_like(ys)-inf).flatten(1).max(1)[0].clamp(min=0).float()
    x1 = torch.where(mb, xs, torch.zeros_like(xs)-inf).flatten(1).max(1)[0].clamp(min=0).float()
    cy, cx = (y0+y1)*0.5, (x0+x1)*0.5
    side = torch.max(y1-y0, x1-x0)*1.2
    y0n=(cy-side/2).clamp(0,H-1); y1n=(cy+side/2).clamp(0,H-1)
    x0n=(cx-side/2).clamp(0,W-1); x1n=(cx+side/2).clamp(0,W-1)
    A = torch.zeros(B,2,3,dtype=imgs.dtype)
    A[:,0,0]=(x1n-x0n)/(W-1); A[:,1,1]=(y1n-y0n)/(H-1)
    A[:,0,2]=(x0n+x1n-(W-1))/(W-1); A[:,1,2]=(y0n+y1n-(H-1))/(H-1)
    grid = F.affine_grid(A,[B,3,res,res],align_corners=False)
    io = F.grid_sample(imgs,grid,mode='bilinear',align_corners=False,padding_mode='zeros')
    mo = F.grid_sample(masks,grid,mode='nearest',align_corners=False,padding_mode='zeros')
    po = F.grid_sample(pointmaps,grid,mode='nearest',align_corners=False,padding_mode='border')
    return io, mo, po
