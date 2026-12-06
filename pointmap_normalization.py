import torch


def compute_object_centric_ssi_stats(
    pointmaps: torch.Tensor,
    masks: torch.Tensor,
    full_pointmaps: torch.Tensor | None = None,
    full_masks: torch.Tensor | None = None,
    first_view_only: bool = False,
    scale_mode: str = 'scene',
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the ObjectCentricSSI frame before any object crop.

    Inputs use (B, N, C, H, W). When full-frame inputs are available, object
    shift comes from their masked finite points and scene scale comes from all
    their finite points. Cropped inputs are only a compatibility fallback.

    scale_mode:
      'scene'  (default, 与所有既有 ckpt 兼容) —— scale = 全图含背景 finite 点相对 shift 的
               Chebyshev 距离中位数。缺点：与物体本身无关，同一物体换一对帧实测可差 0.6x~5x
               （见 docs/ssi_scale_pose_bias_analysis_20260830.md §5），给 translation 回归
               喂了尺度不一致的目标；且网络在归一化空间学到的常量 bias 会被 scale 线性放大，
               跨域大场景处退化最重（Full-FT 大/小 scale 组误差增量比 5.9x）。
      'object' —— scale 只用物体前景点算，跨域跨帧稳定。**改变 pose target 定义**，与既有 ckpt
               全部不兼容，必须从 base 重训；且 scale 变小会放大 translation target 量级，
               上线前须先跑量级体检（旧 fork-SSI 就因量级爆导致 loss 恒被 clamp 而学不动）。
    """
    if scale_mode not in ('scene', 'object'):
        raise ValueError(f"scale_mode must be 'scene' or 'object', got {scale_mode!r}")
    if (full_pointmaps is None) != (full_masks is None):
        raise ValueError("full_pointmaps and full_masks must be provided together")
    use_full = full_pointmaps is not None
    stats_pointmaps = full_pointmaps if use_full else pointmaps
    stats_masks = full_masks if use_full else masks

    if first_view_only:
        stats_pointmaps = stats_pointmaps[:, :1]
        stats_masks = stats_masks[:, :1]

    batch = stats_pointmaps.shape[0]
    points = stats_pointmaps.permute(0, 1, 3, 4, 2).reshape(batch, -1, 3).float()
    object_valid = (stats_masks > 0.5).reshape(batch, -1)
    object_valid &= torch.isfinite(points).all(dim=-1)

    object_points = points.clone()
    object_points[~object_valid] = float("nan")
    shift = torch.nanmedian(object_points, dim=1).values

    if scale_mode == 'object':
        # Object-level scale: 只用前景点，与背景范围无关 → 跨帧/跨域稳定。
        scene_points = object_points
    elif use_full:
        scene_points = points
    else:
        # Cropped pointmaps do not contain valid scene background geometry.
        scene_points = object_points
    chebyshev_distance = (scene_points - shift.unsqueeze(1)).abs().max(dim=-1).values
    scale = torch.nanmedian(chebyshev_distance, dim=1).values.clamp(min=1e-6)
    return shift, scale


def compute_visible_extent(
    pointmaps: torch.Tensor,
    masks: torch.Tensor,
    q_lo: float = 0.02,
    q_hi: float = 0.98,
    min_points: int = 64,
    max_points: int = 65536,
) -> torch.Tensor:
    """前景可见点云的外接尺寸（三轴取最大边），单位与传入 pointmap 相同。

    用于 --scale-norm visible：把 scale target 从「物体尺寸 / 场景 ssi_scale」改成
    「物体尺寸 / 可见外接」。

    动机与 --translation-norm object 完全对称（docs/pose_translation_target_design_flaw_20260830.md）：
      现 target = 物体尺寸/ssi_scale，分子是物体属性、分母是**场景**统计，两者不相干 →
      finetune 学到的是训练域的场景统计，换域即错。实测每个 finetune 过的 ckpt 在未见域上
      都把物体预测大：F 在 marco171 上 posed 外接 = 1.35×GT、I s12000 1.92×、PC(MARCO 单源)
      在 ADT 上 2.30×，而 base 两边都只有 1.13×。推理期把 posed mesh 夹到 [0.85,1.25]×可见外接：
      ADT 上 α0.85 s12000 0.2157→0.2288(+6%, zero-IoU 仍 0%)、I s16000 +10%、PC +55%。
      新 target 跨域一致（p2/p98 口径实测中位）：HyperSim 1.02 / LASA 0.95 / MARCO 0.96 /
      ADT146 1.09 / marco171 1.14，>2× 的离群只占 0~3%。

    形参与 compute_object_centric_ssi_stats 一致：(B, N, C, H, W)。
    无效点判定同样是 mask>0.5 且 isfinite。前景点不足 min_points 的样本返回 1.0
    （等价于该样本不做归一化），避免退化样本污染 target。
    """
    with torch.no_grad():
        batch = pointmaps.shape[0]
        points = pointmaps.permute(0, 1, 3, 4, 2).reshape(batch, -1, 3).float()
        valid = (masks > 0.5).reshape(batch, -1) & torch.isfinite(points).all(dim=-1)
        out = points.new_ones(batch)
        for b in range(batch):
            # ⚠️ 必须先取前景再下采样。早期版本按**像素网格**跨步（points[:, ::stride]）
            #    会把小物体采没：ADT 的书本类前景仅 363 像素，stride=8 后剩 44 点 < min_points
            #    → 静默回退成 1.0，target 被写错。前景点通常远少于全图，逐样本 gather 更省。
            pts = points[b][valid[b]]
            if pts.shape[0] < min_points:
                continue
            if pts.shape[0] > max_points:
                pts = pts[:: (pts.shape[0] // max_points + 1)]
            lo = torch.quantile(pts, q_lo, dim=0)
            hi = torch.quantile(pts, q_hi, dim=0)
            extent = (hi - lo).max()
            if torch.isfinite(extent) and extent > 1e-6:
                out[b] = extent
        return out


def compute_norm_T_from_pointmap(pointmaps, masks, rgb_pointmaps=None,
                                 rgb_masks=None, recipe='ssi_shared'):
    """Re-derive the per-batch norm_T that get_input computes inside.

    pointmaps: (B, N, 3, H, W), masks: (B, N, 1, H, W),
    rgb_pointmaps/rgb_masks: crop 前的整帧 pointmap/object mask；必须成对提供。
    recipe: 'ssi_shared'（2026-06-10 起的新 ckpt）或 'qbox_legacy'（旧 ckpt）。
    Returns norm_T: (B, 4, 4) numpy.
    """
    # 与 get_input 一致：先在 full frame 上算 ObjectCentricSSI，再应用到 crop。
    # 两端必须同公式，否则位姿解码错位。无整帧 rgb_pointmap 时退化为前景点算 scale。
    _B, _N, _, _H, _W = pointmaps.shape
    pts = pointmaps.permute(0, 1, 3, 4, 2).reshape(_B, _N * _H * _W, 3)
    valid = (masks > 0.5).reshape(_B, _N * _H * _W)
    pts_nan = pts.float().clone()
    pts_nan[~valid] = float('nan')
    if recipe == 'qbox_legacy':
        lo = torch.nanquantile(pts_nan, 0.02, dim=1)
        hi = torch.nanquantile(pts_nan, 0.98, dim=1)
        ssi_shift = lo
        ssi_scale = (hi - lo).max(dim=-1).values.clamp(min=1e-6)             # (B,)
    else:
        ssi_shift, ssi_scale = compute_object_centric_ssi_stats(
            pointmaps,
            masks,
            full_pointmaps=rgb_pointmaps,
            full_masks=rgb_masks,
            first_view_only=(recipe == 'ssi_first'),
        )
    r_inv = (1.0 / ssi_scale).unsqueeze(-1)
    norm_T = torch.zeros(_B, 4, 4, device=pointmaps.device, dtype=torch.float32)
    norm_T[:, 0, 0] = r_inv[:, 0]
    norm_T[:, 1, 1] = r_inv[:, 0]
    norm_T[:, 2, 2] = r_inv[:, 0]
    norm_T[:, 3, 3] = 1.0
    norm_T[:, :3, 3] = -ssi_shift * r_inv
    return norm_T.cpu().numpy()



def cropped_pointmap_valid(pointmaps: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """裁剪路 pointmap 的逐像素有效性 (B, N*H*W)：在物体 mask 内 **且** 三个坐标都有限。

    [2026-10-08] 之前只看 mask：dataset 对 mask 内无效深度像素写的 -1 哨兵被换回米制后成了
    物体盒外一个固定的假 3D 点（有限值，PointPatchEmbed 的 isfinite 判不出来），MARCO 训练输入里
    mask 内像素均值 9.6%、一半物体 >5% 都是这种假点。dataset 现在把这类像素置 NaN（见
    camera_pointmap_from_nocs），这里把它们从统计和条件里一并剔除 → 归一化后仍为 NaN → invalid_xyz_token，
    与整帧路、与推理侧（--cropped-invalid-nan）一致。
    """
    batch = pointmaps.shape[0]
    points = pointmaps.permute(0, 1, 3, 4, 2).reshape(batch, -1, 3)
    valid = (masks > 0.5).reshape(batch, -1)
    return valid & torch.isfinite(points).all(dim=-1)
