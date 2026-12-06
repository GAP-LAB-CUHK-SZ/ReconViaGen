"""
============================================================================
lasa_infer.py — in-the-wild inference on LASA1M_ANNOTATE chairs.
----------------------------------------------------------------------------
LASA 数据没有 pointmap，需从 depth(mm) + gt_depth_K 反投影，再转到 view-0 的
PyTorch3D 相机系（与训练一致）。本脚本：
  1. 选帧（frame_selection_metadata 质量）→ 读 depth/K/RT(c2w, 已验证)。
  2. 反投影 depth→cam_i → world(gt_RT_i) → cam_0(inv gt_RT_0) → P3D(diag(-1,-1,1))。
  3. crop+full 两路构造 batch（与 HypersimMVSingleObjectDataset 同格式；global_ss/w2c
     用 dummy，仅 gt_latent 用到、推理忽略）。
  4. 载入 pipeline+LoRA+ckpt → get_input → ss_generator → 解码 shape。
  5. 出 voxel PLY + 官方 Stage-2 watertight mesh；pred mesh @ pred pose 投到各视角。

用法见 run_lasa_infer.sh。
============================================================================
"""
import argparse, json, os, sys
import numpy as np
import torch
import trimesh
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

_PROJECT_ROOT = '/root/csz/yingbo/reconviagen-scene'
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, 'notebook'))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, 'scripts/hypersim_so'))

import torch.nn.functional as F
from infer_and_visualize import (                                            # noqa: E402
    occ_to_mesh, write_ply_points, compute_norm_T_from_pointmap,
    load_slat_stage, real_decode_watertight_mesh,
)
from training import load_model_part                                          # noqa: E402
from train_mv_sam3d_ss_lora_overfit import build_lora_target_modules          # noqa: E402
from sam3d_objects.data.dataset.tdfy.img_processing import pad_to_square_centered  # noqa: E402

# rotation 6D un-normalization constants (= training_pipeline_pointmap)
_R6D_MEAN = torch.tensor([-0.06366084883674913, 0.008438224692279752, 0.00017084786438302483,
                          0.0007126610473540038, -0.0030916726538816417, 0.5166093753457688])
_R6D_STD = torch.tensor([0.6656971967514863, 0.6787012271867754, 0.30345010594844524,
                         0.4394504420678794, 0.39817973931717104, 0.6176286868761914])
# z-up(voxel canonical) → y-up 显示帧旋转 (= SAM3D to_glb postprocessing_utils:666)。
# 导出的 canonical .glb 必须用它转帧,才能与 GT/official/MVSAM3D 及 HyperSim ours 同朝向。
_R_YUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# LASA batch construction
# ---------------------------------------------------------------------------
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


def _backproject(depth_m, K):
    """depth_m: (H,W) meters, K: 3x3 (for this res). -> (H,W,3) OpenCV cam coords."""
    H, W = depth_m.shape
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    X = (uu - K[0, 2]) / K[0, 0] * depth_m
    Y = (vv - K[1, 2]) / K[1, 1] * depth_m
    Z = depth_m
    return np.stack([X, Y, Z], -1).astype(np.float32)


def select_lasa_frames(obj_dir, num_views, min_mask_ratio=0.02):
    """按 frame_selection_metadata 质量挑帧：mask_ratio>=阈值里取 frame_quality 最高的 N，
    并在合格帧里均匀取以保证视角多样性。返回 saved-frame 索引列表。"""
    fsm = json.load(open(os.path.join(obj_dir, 'frame_selection_metadata.json')))
    cand = [(e['index'], e.get('frame_quality', 0), e.get('mask_ratio', 0)) for e in fsm
            if e.get('mask_ratio', 0) >= min_mask_ratio]
    if len(cand) < num_views:
        cand = [(e['index'], e.get('frame_quality', 0), e.get('mask_ratio', 0)) for e in fsm]
    cand.sort(key=lambda t: -t[1])                       # 先按质量
    keep = sorted([c[0] for c in cand[:max(num_views*2, num_views)]])
    if len(keep) > num_views:                             # 均匀抽 num_views 个
        idx = np.linspace(0, len(keep)-1, num_views).round().astype(int)
        keep = sorted({keep[i] for i in idx})
        k = 0
        while len(keep) < num_views and k < len(cand):
            if cand[k][0] not in keep: keep.append(cand[k][0])
            k += 1
        keep = sorted(keep)[:num_views]
    return keep


def build_lasa_batch(obj_dir, frame_indices, res=518, cropped_invalid_nan=False):
    """返回 (batch_dict, proj_list)。proj_list[i] = {K_img(3x3 for 1024x768), c2w(4x4 opencv)}。
    pointmap 在 view-0 PyTorch3D 相机系（米）。
    cropped_invalid_nan [2026-10-08]：裁剪路 mask 内的无效深度保持 NaN（→ invalid_xyz_token，与训练侧
    camera_pointmap_from_nocs 一致）；False = 旧行为，NaN 置 0 变成相机原点的假点（只影响 marco171 这类
    深度有洞的评测集；242/ADT146 mask 内无效深度为 0）。"""
    info = json.load(open(os.path.join(obj_dir, 'info.json')))
    fsm = json.load(open(os.path.join(obj_dir, 'frame_selection_metadata.json')))
    ts2i = {e['timestamp']: i for i, e in enumerate(info)}

    def cam_of(k):
        e = info[ts2i[fsm[k]['timestamp']]]
        return np.array(e['gt_depth_K'], np.float64), np.array(e['gt_RT'], np.float64)  # K(384x512), RT=c2w

    K0, c2w0 = cam_of(frame_indices[0])
    w2c0 = np.linalg.inv(c2w0)
    P3D = np.diag([-1.0, -1.0, 1.0]).astype(np.float64)

    imgs, masks, pms = [], [], []
    proj = []
    obs_per_frame = []        # 每帧的干净观测点 (cam-0 P3D, 物体 mask ∩ 有效深度)
    Himg, Wimg = None, None
    for k in frame_indices:
        K, c2w = cam_of(k)
        dep = np.array(Image.open(os.path.join(obj_dir, 'depth', f'{k}.png'))).astype(np.float32) / 1000.0  # m, 384x512
        img = np.array(Image.open(os.path.join(obj_dir, 'images', f'{k}.png')))[..., :3]                      # 768x1024
        msk = np.array(Image.open(os.path.join(obj_dir, 'masks', f'{k}.png')))
        if msk.ndim == 3: msk = msk[..., 0]
        msk = (msk > 0).astype(np.float32)
        Himg, Wimg = img.shape[:2]
        # backproject at depth res (opencv cam_i)
        pc = _backproject(dep, K)                         # (384,512,3)
        Hd, Wd = dep.shape
        flat = pc.reshape(-1, 3)
        h = np.concatenate([flat, np.ones((len(flat), 1))], 1)
        world = (c2w @ h.T).T[:, :3]                       # cam_i -> world (c2w)
        cam0 = (w2c0 @ np.concatenate([world, np.ones((len(world), 1))], 1).T).T[:, :3]   # world -> cam_0 (opencv)
        cam0_p3d = (P3D @ cam0.T).T                        # opencv -> pytorch3d
        pm = cam0_p3d.reshape(Hd, Wd, 3).astype(np.float32)
        invalid = (dep <= 1e-6)
        pm[invalid] = np.nan
        # 累积干净观测点 (depth-res mask ∩ 有效深度)，给配准用（排除近空帧）
        mk_d = np.array(Image.fromarray((msk*255).astype(np.uint8)).resize((Wd, Hd), Image.NEAREST)) > 0
        valid = mk_d & (~invalid)
        obs_per_frame.append(pm[valid])
        # upsample pointmap depth-res -> image-res (nearest), align with image/mask
        pm_t = torch.from_numpy(pm).permute(2, 0, 1)[None]               # 1,3,Hd,Wd
        pm_t = F.interpolate(pm_t, size=(Himg, Wimg), mode='nearest')[0] # 3,Himg,Wimg
        imgs.append(torch.from_numpy(img).float().permute(2, 0, 1) / 255.0)
        masks.append(torch.from_numpy(msk).float()[None])
        pms.append(pm_t)
        # projection intrinsics scaled depth-res -> image-res
        sx, sy = Wimg / Wd, Himg / Hd
        K_img = K.copy(); K_img[0, :] *= sx; K_img[1, :] *= sy
        proj.append({'K_img': K_img, 'c2w': c2w})

    imgs = torch.stack(imgs); masks = torch.stack(masks); pms = torch.stack(pms)  # V,*,Himg,Wimg
    V = imgs.shape[0]
    # cropped 三路 (no_background); pointmap NaN->0 in cropped (get_input 再按 mask 掩)
    pms_crop_in = pms if cropped_invalid_nan else torch.nan_to_num(pms, nan=0.0)
    img_c, msk_c, pm_c = _crop_resize(imgs, masks, pms_crop_in, res, no_background=True)
    # full 三路: pad+resize；rgb_pointmap 保留 NaN
    img_f = F.interpolate(pad_to_square_centered(imgs, value=0.0), size=(res, res),
                          mode='bilinear', align_corners=False, antialias=True)
    msk_f = F.interpolate(pad_to_square_centered(masks, value=0.0), size=(res, res), mode='nearest')
    pm_f = F.interpolate(pad_to_square_centered(pms, value=float('nan')), size=(res, res), mode='nearest')

    batch = dict(
        image=img_c[None], mask=msk_c[None], point_map=pm_c[None],
        rgb_image=img_f[None], rgb_image_mask=msk_f[None], rgb_pointmap=pm_f[None],
        occ_mask=torch.zeros(1, V, 1, res, res),
        global_ss=torch.zeros(1, 1, 64, 64, 64),          # dummy (仅 gt_latent 用, 推理忽略)
        w2c=torch.eye(4)[None],                           # dummy
    )
    # 干净观测点云 (cam-0 P3D)：只保留点数足够的帧（排除近空/严重遮挡帧如坏帧）
    cnt = [len(o) for o in obs_per_frame]
    thr = 0.15 * max(cnt) if cnt else 0
    obs_cloud = np.concatenate([o for o, c in zip(obs_per_frame, cnt) if c >= thr], 0) if cnt else np.zeros((0, 3))
    return batch, proj, obs_cloud


# ---------------------------------------------------------------------------
# [2026-07-06] depth registration（register_to_depth_gravity 及 _rot_a_to_b/_rotz 助手）
# 已按要求整体删除——评测与可视化只看纯 pose-head 输出。
# ---------------------------------------------------------------------------
def render_overlay(ax, img_rgb, verts_cam, faces, K, alpha=0.7, cmap='inferno', solid_color=None):
    """solid_color=None → 深度着色(旧); 给 (r,g,b) → 实心法线着色(与三方对比统一)。"""
    ax.imshow(img_rgb)
    Z = verts_cam[:, 2]; inf = Z > 1e-4
    uv = np.full((len(verts_cam), 2), np.nan)
    uv[inf, 0] = K[0, 0]*verts_cam[inf, 0]/Z[inf] + K[0, 2]
    uv[inf, 1] = K[1, 1]*verts_cam[inf, 1]/Z[inf] + K[1, 2]
    ff = inf[faces].all(1); gf = faces[ff]
    if len(gf) == 0: ax.axis('off'); return
    tri = uv[gf]; fz = Z[gf].mean(1); order = np.argsort(-fz)
    if solid_color is not None:
        t3 = verts_cam[gf]
        nrm = np.cross(t3[:, 1]-t3[:, 0], t3[:, 2]-t3[:, 0]); nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True)+1e-9)
        light = np.array([0.3, 0.4, -1.0]); light /= np.linalg.norm(light)
        shade = np.clip(np.abs(nrm @ light), 0, 1)*0.6 + 0.4
        cols = np.clip(np.array(solid_color)[None]*shade[:, None], 0, 1)[order]
    else:
        zn = (fz[order]-fz.min())/max(fz.max()-fz.min(), 1e-6); cols = matplotlib.colormaps[cmap](1.0-zn)
    pc = PolyCollection(tri[order], facecolors=cols, edgecolors='none', alpha=alpha)
    ax.add_collection(pc); ax.set_xlim(0, img_rgb.shape[1]); ax.set_ylim(img_rgb.shape[0], 0); ax.axis('off')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--obj-dir', required=True, help='LASA object dir (.../<scene>/<uuid>)')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--pretrained-only', action='store_true',
                    help='DISABLED. Official SAM3D baselines must use cmp3way_official_pose_ext.py.')
    ap.add_argument('--lora', action='store_true'); ap.add_argument('--lora-r', type=int, default=256)
    ap.add_argument('--lora-alpha', type=int, default=256)
    ap.add_argument('--norm-recipe', default='qbox_legacy', choices=['ssi_shared', 'qbox_legacy'])
    ap.add_argument('--mv-fuse', default='avg', choices=['concat', 'avg'])
    ap.add_argument('--view-weight-0', type=float, default=0.0,
                    help='avg 加权融合: view-0 权重, 其余平分 (1-w0); 须与训练一致 (w065 ckpt=0.65); 0=等权。')
    ap.add_argument('--num-views', type=int, default=4)
    ap.add_argument('--frames', default=None, help='逗号分隔显式帧；缺省按质量自动选')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--overlay-color', default=None, help='per-frame 纯pose-head实心overlay基色 "r,g,b"(0-1)')
    ap.add_argument('--config', default='checkpoints/hf-download/checkpoints/pipeline.yaml')
    # [2026-09-08] --pose-regression / --pose-regression-modalities / --pose-regression-read（须与训练 ckpt 一致）
    from pose_regression import add_pose_regression_args
    add_pose_regression_args(ap)
    args = ap.parse_args()
    if args.pretrained_only or args.ckpt is None:
        raise SystemExit(
            '[lasa_infer] --pretrained-only / missing --ckpt is disabled. '
            'This script is the reconviagen multiview wrapper and must not be used as '
            'an "official SAM3D" baseline. Use scripts/hypersim_so/cmp3way_official_pose_ext.py '
            'for pristine official SAM3D single-view inference.'
        )
    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda'

    # frames
    if args.frames:
        frames = [int(x) for x in args.frames.split(',')]
    else:
        frames = select_lasa_frames(args.obj_dir, args.num_views)
    print(f'[lasa] obj={args.obj_dir}\n[lasa] frames={frames}')
    batch, proj, obs_cloud = build_lasa_batch(args.obj_dir, frames, res=518)
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

    # pipeline + LoRA + ckpt
    pipeline = load_model_part(args.config)
    if args.lora:
        from peft import LoraConfig, get_peft_model
        for p in pipeline.parameters(): p.requires_grad = False
        ssg = pipeline.models['ss_generator']
        tm = build_lora_target_modules(ssg)
        pipeline.models['ss_generator'] = get_peft_model(
            ssg, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                            target_modules=tm, bias='none'))
    pipeline.models['ss_condition_embedder'].module_list[2].input_size = 296
    sd = torch.load(args.ckpt, map_location='cpu'); sd = sd.get('state_dict', sd)
    miss, unexp = pipeline.load_state_dict(sd, strict=False)
    print(f'[lasa] ckpt loaded missing={len(miss)} unexpected={len(unexp)}')
    pipeline._pointmap_norm_recipe = args.norm_recipe
    pipeline._mv_fuse = args.mv_fuse
    if args.view_weight_0 and args.view_weight_0 > 0:
        nw = 0
        for blk in pipeline.models['ss_generator'].reverse_fn.backbone.blocks:
            blk._view_weight_0 = args.view_weight_0; nw += 1
        print(f'[lasa] view-weight-0={args.view_weight_0} set on {nw} blocks')
    # [2026-09-08] pose 单步回归（须与训练 ckpt 一致）；写到底层 generator/CFG 上，未开启时不做任何事
    from pose_regression import apply_from_args as _apply_pose_regression
    _apply_pose_regression(pipeline.models['ss_generator'], args)
    pipeline.eval(); pipeline.to(device)

    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        torch.manual_seed(args.seed)
        ssg = pipeline.models['ss_generator']
        ssg.no_shortcut = True
        ssg.reverse_fn.strength = pipeline.ss_cfg_strength
        ssg.reverse_fn.strength_pm = pipeline.ss_cfg_strength_pm
        cond_args, cond_kwargs, _gt = pipeline.get_input(batch)
        lat_shape = {k: (1,)+(v.pos_emb.shape[0], v.input_layer.in_features)
                     for k, v in ssg.reverse_fn.backbone.latent_mapping.items()}
        ret = ssg(lat_shape, device, *cond_args, **cond_kwargs)
        shape_lat = ret['shape'].float()
        occ = pipeline.models['ss_decoder'](shape_lat.permute(0, 2, 1).contiguous().view(1, 8, 16, 16, 16))
    occ_np = (occ[0, 0] > 0).float().cpu().numpy()
    print(f'[lasa] pred occ voxels = {int((occ_np>0.5).sum())}')

    # voxel PLY (canonical)
    pv = (np.argwhere(occ_np > 0.5)+0.5)/64.0
    write_ply_points(os.path.join(args.out_dir, 'pred_voxel_canon.ply'), [(pv, (220, 40, 40))])
    pred_mesh = occ_to_mesh(occ_np)
    if pred_mesh is not None:
        # 导出副本转 y-up (与 watertight 同帧); pred_mesh 本身保持 NOCS 供投影兜底(is_wt=False 时)
        m = pred_mesh.copy(); m.vertices = (m.vertices/64.0 - 0.5) @ _R_YUP
        m.export(os.path.join(args.out_dir, 'pred_mesh_nocs.glb'))

    # real Stage-2 watertight mesh for projection
    pred_mesh_wt, is_wt = None, False
    if pred_mesh is not None:
        try:
            sp = load_slat_stage(args.config, device)
            # slat 条件用参考帧的 RGBA
            ref = frames[0]
            img0 = np.array(Image.open(os.path.join(args.obj_dir, 'images', f'{ref}.png')))[..., :3]
            m0 = np.array(Image.open(os.path.join(args.obj_dir, 'masks', f'{ref}.png')))
            if m0.ndim == 3: m0 = m0[..., 0]
            rgba = np.concatenate([img0.astype(np.uint8), ((m0 > 0).astype(np.uint8)*255)[..., None]], -1)
            sdict = sp.preprocess_image(rgba, sp.slat_preprocessor)
            from infer_and_visualize import (
                _coords_from_occ, _decode_mesh_from_coords,
                _restore_downsampled_slat_vertices,
            )
            coord_pack = _coords_from_occ(occ_np, device)
            coords = coord_pack[0]
            downsample_meta = coord_pack[2] if len(coord_pack) > 2 else None
            if coords is not None:
                mh = _decode_mesh_from_coords(sp, sdict, coords)
                if mh is not None and mh.vertices.shape[0] > 0:
                    verts_id = _restore_downsampled_slat_vertices(
                        mh.vertices.float().cpu().numpy(), downsample_meta
                    )                                                       # [-0.5, 0.5]
                    faces_np = mh.faces.cpu().numpy()
                    # 投影帧 mesh: NOCS_05 [0,1] (Z-up voxel canonical, 与 pose-head 训练帧一致)——投影用
                    pred_mesh_wt = trimesh.Trimesh(vertices=verts_id + 0.5, faces=faces_np, process=False)
                    # 导出的 canonical .glb 必须转到 y-up (R_YUP = SAM3D to_glb 约定, infer_and_visualize:438)，
                    # 与 GT/official/MVSAM3D 同帧；否则 gallery canonical 列会侧翻 90°(评估帧不一致)。
                    trimesh.Trimesh(vertices=verts_id @ _R_YUP, faces=faces_np, process=False).export(
                        os.path.join(args.out_dir, 'pred_mesh_watertight.glb'))
                    is_wt = True
            del sp; torch.cuda.empty_cache()
        except Exception as e:
            import traceback; print(f'[lasa] slat decode failed: {e}'); traceback.print_exc()

    mesh = pred_mesh_wt if is_wt else pred_mesh
    if mesh is None:
        print('[lasa] empty mesh, no projection'); return
    verts_nocs = np.asarray(mesh.vertices) if is_wt else np.asarray(mesh.vertices)/64.0
    faces = np.asarray(mesh.faces)

    # pose head -> final_T_pred
    from pytorch3d.transforms import rotation_6d_to_matrix
    r6 = ret['6drotation_normalized'][0, 0].float().cpu()*_R6D_STD + _R6D_MEAN
    R = rotation_6d_to_matrix(r6[None])[0].numpy()
    s = torch.exp(ret['scale'][0, 0].float().cpu()).numpy()
    t = ret['translation'][0, 0].float().cpu().numpy()
    final_T = np.eye(4); final_T[:3, :3] = R*s[None, :]; final_T[:3, 3] = t
    print(f'[lasa] pose head: scale={s.round(3)}, t={t.round(3)}')

    norm_T = compute_norm_T_from_pointmap(batch['point_map'], batch['mask'],
                                          rgb_pointmaps=batch.get('rgb_pointmap'),
                                          rgb_masks=batch.get('rgb_image_mask'), recipe=args.norm_recipe)[0]
    inv_norm_T = np.linalg.inv(norm_T)
    P3D = np.diag([-1.0, -1.0, 1.0, 1.0])
    c2w0 = proj[0]['c2w']

    # NOCS -> doubly-norm cam0 -> true cam0 (P3D meters)
    vh = np.concatenate([verts_nocs, np.ones((len(verts_nocs), 1))], 1)
    v_dn = (final_T @ vh.T).T
    v_cam0_p3d = (inv_norm_T @ v_dn.T).T[:, :3]

    def to_view(vi):
        K_img = proj[vi]['K_img']; w2c_i = np.linalg.inv(proj[vi]['c2w'])
        vh = np.concatenate([v_cam0_p3d, np.ones((len(v_cam0_p3d), 1))], 1)
        v_cv0 = (P3D @ vh.T).T                                # P3D cam0 -> opencv cam0
        v_world = (c2w0 @ v_cv0.T).T[:, :3]                   # cam0 -> world
        v_ci = (w2c_i @ np.concatenate([v_world, np.ones((len(v_world), 1))], 1).T).T[:, :3]
        return v_ci, K_img

    def to_view_pts(v_cam0):
        vh = np.concatenate([v_cam0, np.ones((len(v_cam0), 1))], 1)
        v_cv0 = (P3D @ vh.T).T
        v_world = (c2w0 @ v_cv0.T).T[:, :3]
        return v_world

    # [2026-07-06] 导出世界系 posed mesh（Replica/LASA 指标评测用）：纯 pose-head 摆位，
    # 与 official(posed_world_f*.glb)/MVSAM3D(mv_posed_world.glb) 对齐。
    # [2026-07-06] 深度配准(register_to_depth_gravity)已按要求整体移除——评测只看 pose-head。
    try:
        _vw_ph = to_view_pts(v_cam0_p3d)
        trimesh.Trimesh(vertices=_vw_ph, faces=faces, process=False).export(
            os.path.join(args.out_dir, 'posed_world_posehead.glb'))
    except Exception as _e:
        print(f'[lasa] posed world glb export failed: {_e}')

    V = len(frames)
    fig, axes = plt.subplots(2, V, figsize=(5*V, 8))
    if V == 1: axes = axes[:, None]
    for pos, k in enumerate(frames):
        raw = np.array(Image.open(os.path.join(args.obj_dir, 'images', f'{k}.png')))[..., :3]
        v_ci, K_img = to_view(pos)
        axes[0, pos].imshow(raw); axes[0, pos].set_title(f'frame {k} RGB'); axes[0, pos].axis('off')
        render_overlay(axes[1, pos], raw, v_ci, faces, K_img)
        axes[1, pos].set_title(f'frame {k} + PRED @ pose_head')
    plt.tight_layout()
    out = os.path.join(args.out_dir, 'all_views_pred_overlay.png')
    plt.savefig(out, dpi=110, bbox_inches='tight'); plt.close()
    print(f'[lasa] saved {out}')

    # per-frame 干净实心 纯pose-head overlay（三方对比图底栏用；与 HyperSim 同风格）
    _oc = tuple(float(x) for x in args.overlay_color.split(',')) if args.overlay_color else (0.62, 0.69, 0.86)
    for pos, k in enumerate(frames):
        raw = np.array(Image.open(os.path.join(args.obj_dir, 'images', f'{k}.png')))[..., :3]
        v_ci, K_img = to_view(pos)
        figf, axf = plt.subplots(1, 1, figsize=(6, 6*raw.shape[0]/raw.shape[1]))
        render_overlay(axf, raw, v_ci, faces, K_img, alpha=0.85, solid_color=_oc)
        outf = os.path.join(args.out_dir, f'scene_overlay_f{k}.png')
        figf.savefig(outf, dpi=130, bbox_inches='tight', pad_inches=0); plt.close(figf)
        print(f'[lasa] saved {outf}')
    print('[lasa] done.')


if __name__ == '__main__':
    main()
