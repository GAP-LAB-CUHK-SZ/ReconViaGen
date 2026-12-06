"""Differentiable pose-space supervision; matrices act on column vectors.

Symmetries are explicitly annotated rotations of the *scaled*, centered object.
No category heuristics or nearest-neighbour matching silently discard orientation.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

ROTATION_6D_MEAN = torch.tensor([
    -0.06366084883674913, 0.008438224692279752, 0.00017084786438302483,
    0.0007126610473540038, -0.0030916726538816417, 0.5166093753457688])
ROTATION_6D_STD = torch.tensor([
    0.6656971967514863, 0.6787012271867754, 0.30345010594844524,
    0.4394504420678794, 0.39817973931717104, 0.6176286868761914])


@dataclass(frozen=True)
class PoseTaskConfig:
    dice_only: bool = False
    geometry_objective: str = 'chamfer'
    dice_resolution: int = 64
    geometry_weight: float = 1.0
    rotation_weight: float = 0.1
    latent_weight: float = 0.1
    regularity_weight: float = 0.001
    huber_delta: float = 0.1
    points: int = 128
    translation_norm: str = 'object'
    scale_norm: str = 'scene'
    symmetry_sha256: str = ''
    geometry_kernel: str = 'huber'          # 'huber' | 'saturating'
    geometry_sigma: float = 0.5             # saturating width, in diameters
    geometry_huber_mix: float = 0.0         # residual Huber pull kept alongside the saturating kernel
    geometry_split: bool = False            # supervise centered geometry and the center separately
    geometry_center_weight: float = 1.0     # weight of the center term when split
    rotation_metric: str = 'chordal'        # 'chordal' | 'geodesic'
    symmetry_argmin: str = 'score'          # 'score' | 'geometry'
    scale_latent_weight: float | None = None  # final raw log-scale MSE coefficient; None preserves legacy
    # [2026-09-17] 旋转监督开关。实测（docs/pose_canonical_frame_mismatch_20260917.md）：
    # 固定 S/T 为 GT 只换旋转，base 0.2969 > GT 标签 0.2638 > 微调后 0.2556 —— 标签比模型
    # 自带的更差，训练在做负功。
    #   'on'            现状：显式旋转项 + 旋转 latent + 几何项经 r 的梯度
    #   'geometry_only' 关掉前两者，保留几何项对 r 的梯度（形状加权、比抽象 6D MSE 更可信的那一路）
    #   'off'           三路全关；regularity 也一并关（否则它会成为旋转头唯一的梯度来源）
    rotation_supervision: str = 'on'
    # [2026-09-18] C 方案：几何项的**预测侧**用哪套点。
    #   'gt'        现状：两侧都用 GT 占据点 p，(p*s)@r.T vs (p*sg)@equivalent。
    #               生成形状全程没参与 → 它实质是换了度量的旋转/尺度损失，仍绑标注约定，
    #               所以撞的是同一个天花板（500 例实测标签旋转中位偏 93.8°）。
    #   'generated' 预测侧换成**冻结 shape 分支真正生成的那块几何**的点，两侧点集不同 → 改对称 Chamfer。
    #               语义变成「把你产出的这块几何摆到 GT 的位置上」：不需要离线拟合标签、
    #               没有 ICP 可失败、且任何能摆对的位姿都是低损失（自带多解处理）。
    geometry_source: str = 'gt'             # 'gt' | 'generated'
    # [2026-09-21] 旋转不变的尺度项。242 逐物体拆解（scratchpad/world_volume_ratio.py）显示
    # 单步族与 base 的差距**全部**在逐物体尺度上：把每个预测绕自身质心缩放到最优倍数后，
    # CB2 0.1731 → 0.2113 反超 base 0.1785 → 0.2059，而对齐质量（∩/pred）六条 run 都在
    # 0.30~0.35。CB2 的尺度误差还与物体真实尺寸显著负相关（ρ=−0.34：小物体 ×1.46、大物体
    # ×0.87），base 没有这个模式 —— 典型的"回归到均值"。
    # 现有信号为什么弱：几何 Chamfer 的尺度梯度与旋转纠缠，而 70% 的样本旋转是错的
    # （沿 slerp 走向正确解 65% 的错例要先上坡），saturating 核又把大残差压平。
    # 这一项用**回转半径**（去中心点云到质心距离的均方根）在 log 空间匹配：
    #   · 旋转不变 ⇒ 错误的旋转既不污染它、它也不反过来拽旋转（梯度恰为 0）
    #   · log 空间 ⇒ 大小物体等权，正对"小物体膨胀、大物体缩水"
    #   · 每样本自身几何量，不含任何常数或类别先验
    #   · 只约束各向同性那 1 个自由度，与 GT scale 标签的自由度数一致（三分量极差 9e-08）
    # 默认 0 = 关闭，开启前后行为逐位相同。
    scale_geometry_weight: float = 0.
    # [2026-09-24] 盒角项：Boxer（arXiv, DeTone et al.）式 (3) 的 L_chamfer 口径 ——
    # 直接对**预测框与 GT 框的 8 个角点**做 Chamfer，而不是对点云主体。
    # 依据（CB3 s16000 vs Boxer，HyperSim 89 = 对 Boxer 完全跨域、唯一干净的子集）：
    #   bbox IoU 0.3387 vs 0.4226；中心误差/GT 尺寸 0.118 vs 0.084；
    #   逐物体总尺寸噪声 std(log) 0.378 vs 0.284。
    #   oracle：中心换 GT +0.081、总尺寸换 GT +0.064 —— 是 0.084 差距的主要来源。
    # 与现有几何项不重复：那一项是 512 个采样点的对称 Chamfer，权重在点云**主体**上；
    # 盒角项的权重在**极值**上，而 bbox IoU 度量的正是极值。
    # ⚠️ 范围：build_pose_context 带 @torch.no_grad() 且 generated_points 是离线常量表，
    #    所以梯度只到 r/s/t，**到不了形状分支**。它能改中心与总尺寸，改不了形状自带的
    #    长宽比（canonical 按标量 max_extent 归一化 ⇒ 长宽比由形状携带，见 dataset.py:1563）。
    # 每样本自身几何量，不含任何常数或类别先验。默认 0 = 关闭，开启前后行为逐位相同。
    box_corner_weight: float = 0.
    # [2026-10-04] 可微世界系 AABB GIoU 项（1 − GIoU）。bbox 评估口径就是这个 IoU；
    # 盒角 Chamfer 只是它的代理。enclosing-box 惩罚让两框不相交时仍有梯度（IoU 在那里恒 0）。
    # 梯度与盒角项一样只经极值点到 r/s/t，到不了形状分支。0=关闭，开启前后其余项逐位相同。
    box_iou_weight: float = 0.
    # [2026-10-08] 盒角 / GIoU 项在哪个坐标系取 AABB。'camera' = view-0 相机系（旧行为，逐位不变）；
    # 'world' = 先用 w2c_0 的旋转块把两团点云转到重力对齐的世界轴再取 AABB —— 评估 bbox IoU 正是
    # 世界系 mesh AABB（pose_bbox_metrics:25-46）。AABB 对相似变换不变但对旋转不不变：LR4 s40k 实测
    # 相机系 IoU 比世界系系统性高 0.08、逐物体 Spearman 只有 0.73，相机系盒项优化的是另一个框。
    # 需要 context['world_rotation']（dataset 的 w2c_world_rot）。
    box_frame: str = 'camera'
    # [2026-10-10] 盒角项的组合方式。'coupled' = 旧行为（一个盒角 Chamfer，梯度同时到 t/s/r）；
    # 'disentangled' = MonoDIS / Cube R-CNN 式分组：中心组（GT 尺度 + 预测旋转 detach，只给平移 latent 梯度，
    # 切断 tnorm object 下 t = t_lat·mean(s) 把中心误差灌进尺度的通路 —— CW3 判负的机制）、尺寸组（各自外框
    # 中心对齐，预测旋转 detach，只给 s）、旋转组（中心对齐 + GT 尺度，只给 r），三组取平均。旋转不能换 GT：
    # 标签 yaw 与生成形状 canonical 差 ~90°，所以尺寸组看的是 detach 的预测旋转。
    box_corner_mode: str = 'coupled'
    # [2026-10-08] 中心项的核函数。'same' = 与点云项同一个核（饱和核 d²/(d²+σ²)，σ=0.5 直径；验证集 0.05~0.09
    # 的主体残差落在它的二次区，梯度 ≈ 2r/σ² ≈ 0.4~0.6，只有尾部 r≈0.3 处 1.3 的一半）。
    # 'pseudo_huber' = gain·δ·(√(1+(r/δ)²) − 1)：δ 以内二次、以外斜率恒为 gain，主体残差拿到满额梯度；
    # gain 默认 2 = 1/σ，让它在 r=σ 处与饱和核等值。只改中心项，点云 Chamfer / 盒角 / 旋转项不变。
    center_kernel: str = 'same'
    center_delta: float = 0.02
    center_gain: float = 2.0
    # [2026-09-27] confidence/质量头：为了和 Boxer 比 mAP，检测必须给每个预测一个可排序的
    # 置信度。这里在 pose 输出后挂一个线性读出头，监督目标是**该样本自己**的 world AABB
    # IoU（评估口径的那个 bbox IoU，逐样本现算，不是常数也不是先验），BCE。
    # 头的输入全部 detach ⇒ 梯度不回流到 pose/shape，主线损失逐位不变；
    # 0 = 关闭，开启前后位姿行为逐位相同。
    quality_weight: float = 0.
    # [2026-09-29] Tilt: angle between the predicted and target canonical +Z in the camera
    # frame (smooth-L1, 5 deg knee). Every training label is gravity-aligned (canonical +Z
    # == world +Z to 0.00 deg on all three sources), so this supervises exactly the two
    # tilt DOFs and is blind to yaw, whose labels disagree with the shape branch.
    tilt_weight: float = 0.
    # [2026-10-02] 臂 B（重力约束）：以此概率把预测旋转的 canonical +Z 贴到重力方向（只留 yaw），
    # 之后几何/盒角/bbox 全用贴好的旋转。训练侧重力 = 标签旋转第 2 列（四个训练源标签均重力对齐）。
    # <1 时其余样本走原始路径，保证"不给重力"的原预测模式仍被训练。0 = 关闭，行为逐位不变。
    gravity_snap_prob: float = 0.
    # [2026-10-02 晚] 臂 B'：只贴预测倾斜（预测 canonical +Z 与重力夹角）< 此角度的样本，>= 的保持原旋转。
    # 依据：推理期按贴前倾斜 45° 门控后 ADT 大件 +0.06~0.08、小件不再掉；不门控时小件 −0.04（扁平小件的
    # 有意转动被抹掉）。训练端用同一门槛，训练/推理一致。180 = 不门控（臂 B 原行为，逐位不变）。
    gravity_snap_max_tilt_deg: float = 180.
    # [2026-10-02] 臂 A（三轴盒拟合尺度）：对 log 尺度加 MSE，目标 = 按预测旋转相对标签的最近轴置换，
    # 让生成形状在 GT canonical 系里的外框与 GT 外框逐边相等的三轴尺度（逐轴比例限幅 [1/c, c]，
    # 不做整体归一化）。对应关系只在每根生成轴与其 GT 轴夹角 < aniso_scale_align_deg 时成立，否则该样本
    # 不加这一项。需要 context['generated_bounds']。
    aniso_scale_weight: float = 0.
    aniso_scale_clamp: float = 2.
    aniso_scale_align_deg: float = 25.
    # [2026-10-02 晚] 'full' = 三轴 log 尺度整体对目标；'proportion' = 只对三轴比例（log 残差去三轴均值），
    # 对整体尺寸零梯度、尺寸仍只由几何/盒角项决定。依据：full 版 s4000 的作用几乎全落在整体尺寸上
    # （体积 +7%、ADT −0.014），逐轴比例几乎没学（预测比例散布 0.038 vs 目标 0.26）。
    aniso_scale_mode: str = 'full'
    # [2026-10-15] 旋转老师项（yaw 精度）。依据（memory muka-shape-vs-pose-diagnosis-20261015）：
    # 域内 ADT/242 上 CB3 的 yaw 明显差于官方 SAM3D 的多步 flow（242 <10° 占比 0.45 vs 0.67，大件模 90°
    # 中位 11° vs 4°），且误差主要是连续偏差、在形状不对称的物体上反而更伤 F@2；训练步数/位姿 LR 只缓慢改善。
    # 机制：geometry_only 下旋转只经饱和核 Chamfer 拿梯度，10~20° 残差落在核的平坦二次区，梯度很弱。
    # 老师 = 重标缓存（缓存生成几何 ICP 拟到 GT，与几何项的最优解同一个目标）里**无歧义**的物体，
    # 用 smooth-L1(测地角, β) 给恒定斜率的旋转梯度；有歧义的物体不加（防 relabel A 的模式平均）。
    # 0=关闭，关闭时其余项逐位不变。
    rotation_teacher_weight: float = 0.
    rotation_teacher_beta_deg: float = 5.

    def __post_init__(self):
        if self.box_corner_mode not in ('coupled', 'disentangled'):
            raise ValueError(f"box_corner_mode must be 'coupled' or 'disentangled', got {self.box_corner_mode!r}")
        if self.box_frame not in ('camera', 'world'):
            raise ValueError(f"box_frame must be 'camera' or 'world', got {self.box_frame!r}")
        if self.center_kernel not in ('same', 'pseudo_huber'):
            raise ValueError(f"center_kernel must be 'same' or 'pseudo_huber', got {self.center_kernel!r}")
        if not (math.isfinite(self.center_delta) and self.center_delta > 0):
            raise ValueError('center_delta must be finite and positive')
        if not (math.isfinite(self.center_gain) and self.center_gain >= 0):
            raise ValueError('center_gain must be finite and nonnegative')
        if self.scale_latent_weight is not None and (
                not math.isfinite(self.scale_latent_weight) or self.scale_latent_weight < 0):
            raise ValueError('scale_latent_weight must be finite and nonnegative, or None')
        for name in ('geometry_weight', 'rotation_weight', 'latent_weight', 'regularity_weight',
                     'scale_geometry_weight', 'box_corner_weight', 'box_iou_weight', 'quality_weight', 'tilt_weight',
                     'aniso_scale_weight'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not 0. <= self.gravity_snap_prob <= 1.:
            raise ValueError('gravity_snap_prob must be in [0, 1]')
        if not 0. < self.gravity_snap_max_tilt_deg <= 180.:
            raise ValueError('gravity_snap_max_tilt_deg must be in (0, 180]')
        if not (math.isfinite(self.aniso_scale_clamp) and self.aniso_scale_clamp >= 1.):
            raise ValueError('aniso_scale_clamp must be finite and >= 1')
        if not 0. < self.aniso_scale_align_deg <= 45.:
            raise ValueError('aniso_scale_align_deg must be in (0, 45]')
        if self.aniso_scale_mode not in ('full', 'proportion'):
            raise ValueError("aniso_scale_mode must be 'full' or 'proportion'")
        if not math.isfinite(self.huber_delta) or self.huber_delta <= 0 or self.points < 8:
            raise ValueError('positive Huber delta and at least 8 points required')
        if self.translation_norm not in ('scene', 'object') or self.scale_norm not in ('scene', 'visible'):
            raise ValueError('invalid pose target normalization')
        if self.geometry_kernel not in ('huber', 'saturating'):
            raise ValueError("geometry kernel must be 'huber' or 'saturating'")
        if self.rotation_metric not in ('chordal', 'geodesic'):
            raise ValueError("rotation metric must be 'chordal' or 'geodesic'")
        if self.symmetry_argmin not in ('score', 'geometry'):
            raise ValueError("symmetry argmin must be 'score' or 'geometry'")
        if self.dice_only and self.geometry_objective != 'soft_dice':
            raise ValueError('dice_only requires soft_dice geometry')
        if self.geometry_objective not in ('chamfer', 'soft_dice'):
            raise ValueError('Unknown geometry objective')
        if not 8 <= self.dice_resolution <= 128:
            raise ValueError('dice_resolution must be in [8,128]')
        if self.geometry_source not in ('gt', 'generated'):
            raise ValueError("geometry source must be 'gt' or 'generated'")
        if self.rotation_supervision not in ('on', 'geometry_only', 'off'):
            raise ValueError("rotation supervision must be 'on', 'geometry_only' or 'off'")
        if not math.isfinite(self.geometry_sigma) or self.geometry_sigma <= 0:
            raise ValueError('geometry sigma must be positive and finite')
        for name in ('geometry_huber_mix', 'geometry_center_weight'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')


def add_pose_task_args(ap):
    ap.add_argument('--pose-dice-only', action='store_true')
    ap.add_argument('--pose-geometry-objective', choices=('chamfer', 'soft_dice'), default='chamfer')
    ap.add_argument('--pose-dice-resolution', type=int, default=64)
    ap.add_argument('--pose-task-loss', action='store_true', help='Decoded geometry + symmetry-aware rotation loss; retain auxiliary latent MSE.')
    ap.add_argument('--pose-geometry-weight', type=float, default=1.)
    ap.add_argument('--pose-rotation-weight', type=float, default=.1)
    ap.add_argument('--pose-latent-weight', type=float, default=.1)
    ap.add_argument('--pose-scale-latent-weight', type=float, default=None,
                    help='Final coefficient of raw log-scale MSE, replacing its inherited latent coefficient. '
                         'Default preserves latent_weight * generator scale loss weight; 0.1 means 0.1 total, not an extra 0.1.')
    ap.add_argument('--pose-regularity-weight', type=float, default=.001)
    ap.add_argument('--pose-box-corner-weight', type=float, default=0.,
                    help='盒角项权重（Boxer 式 (3) 的 L_chamfer：预测框与 GT 框 8 个角点的 '
                         'Chamfer）。0=关闭，开启前后行为逐位相同。对症的是 bbox 口径下'
                         '与 Boxer 的差距：HyperSim 89 上 bbox IoU 0.3387 vs 0.4226，'
                         '中心误差 0.118 vs 0.084、逐物体总尺寸噪声 std(log) 0.378 vs 0.284；'
                         'oracle 拆解中心 +0.081、总尺寸 +0.064。与几何项不重复：几何项的权重'
                         '在点云主体上，盒角项在极值上，而 bbox IoU 度量的正是极值。'
                         '注意梯度只到 r/s/t，到不了形状分支（生成点是离线常量表），'
                         '所以它改中心与总尺寸，不改形状自带的长宽比。')
    ap.add_argument('--pose-box-iou-weight', type=float, default=0.,
                    help='[2026-10-04] 可微世界系 AABB GIoU 项权重（loss = 1 − GIoU，范围 [0, 2]）。'
                         '直接优化 bbox 评估口径里的那个 IoU；盒角 Chamfer 是它的代理。'
                         'GIoU 的 enclosing-box 惩罚在两框不相交时仍给梯度（纯 IoU 在那里为 0 且平）。'
                         '梯度只经极值点到 r/s/t（生成点是离线常量表），改中心与总尺寸，不改长宽比。'
                         '0=关闭，开启前后其余项逐位相同。量级参考：盒角项 0.30 在 LR4 上加权约 0.018，'
                         '本项 raw≈1−0.58≈0.42、每单位相对误差的梯度约为盒角项 2 倍，0.1 与盒角项份额相当。')
    ap.add_argument('--pose-box-frame', choices=('camera', 'world'), default='camera',
                    help='[2026-10-08] 盒角/GIoU 项取 AABB 的坐标系。camera=view-0 相机系（旧行为）；'
                         'world=按 w2c_0 旋转块转到重力对齐世界轴后取 AABB，与评估 bbox IoU（世界系 mesh AABB）'
                         '同一口径。LR4 s40k 实测相机系 AABB IoU 比世界系高 0.08、逐物体 Spearman 0.73。'
                         '只影响盒角/GIoU/训练侧 pose_bbox_iou 诊断，几何/中心/旋转项不变。')
    ap.add_argument('--pose-box-corner-mode', choices=('coupled', 'disentangled'), default='coupled',
                    help='[2026-10-10] 盒角项组合方式。coupled=旧行为；disentangled=MonoDIS/Cube R-CNN 式分组'
                         '（中心组只给平移、尺寸组只给尺度、旋转组只给旋转，三组平均），切断 tnorm object 下'
                         '中心误差经 t=t_lat·mean(s) 灌进尺度的通路。')
    ap.add_argument('--pose-center-kernel', choices=('same', 'pseudo_huber'), default='same',
                    help='[2026-10-08] 中心项核函数。same=与点云项同一个饱和核（旧行为）；pseudo_huber='
                         'gain·δ·(√(1+(r/δ)²)−1)，δ 以内二次、以外斜率恒为 gain，让 5~10%% 直径的主体中心残差'
                         '拿到满额梯度（饱和核在那里是二次区，梯度只有尾部的一半）。只改中心项。')
    ap.add_argument('--pose-center-delta', type=float, default=0.02,
                    help='pseudo_huber 的二次区半宽（单位：GT 直径）。')
    ap.add_argument('--pose-center-gain', type=float, default=2.0,
                    help='pseudo_huber 线性段斜率；默认 2=1/σ，在 r=σ 处与饱和核等值。')
    ap.add_argument('--pose-scale-geometry-weight', type=float, default=0.,
                    help='旋转不变的尺度项权重（回转半径在 log 空间的 Huber）。0=关闭。'
                         '对症 242 上"逐物体尺度误差"这个唯一剩下的差距：把预测缩放到逐物体'
                         '最优倍数后 CB2 0.1731→0.2113 反超 base 0.1785→0.2059，而对齐质量'
                         '六条 run 都一样。log 空间让大小物体等权，正对"小物体膨胀、大物体缩水"'
                         '（CB2 的尺度误差与物体尺寸 ρ=−0.34，base 无此模式）。'
                         '它对旋转的梯度恰为 0，不与 70% 错误的旋转纠缠。建议 1.0 起步。')
    ap.add_argument('--pose-geometry-huber-delta', type=float, default=.1)
    ap.add_argument('--pose-geometry-points', type=int, default=128)
    ap.add_argument('--pose-symmetry-json', help='JSON keyed by absolute object directory; explicit scaled-local rotation matrices and optional category.')
    ap.add_argument('--pose-geometry-kernel', choices=('huber', 'saturating'), default='huber',
                    help="'saturating' matches the voxel-IoU profile: steep near alignment, flat once the object is already disjoint.")
    ap.add_argument('--pose-geometry-sigma', type=float, default=.5,
                    help='Saturating half-cost radius, in object diameters. The kernel is steepest at '
                         'sigma/sqrt(3), so 0.5 puts peak gradient near the ~0.3-diameter residual a '
                         '47-degree rotation error produces, and leaves it flat past one diameter, '
                         'where the voxel IoU is already zero.')
    ap.add_argument('--pose-geometry-huber-mix', type=float, default=0.,
                    help='Keep this much Huber alongside the saturating kernel so hopeless objects still get a global pull.')
    ap.add_argument('--pose-geometry-split', action='store_true',
                    help='Score centered geometry and the center offset as separate terms so translation stops absorbing the rotation gradient.')
    ap.add_argument('--pose-geometry-center-weight', type=float, default=1.,
                    help='Weight of the center term under --pose-geometry-split.')
    ap.add_argument('--pose-rotation-metric', choices=('chordal', 'geodesic'), default='chordal',
                    help="'geodesic' is (theta/pi)^2; chordal sin^2(theta/2) is stationary at 180 deg, starving the worst objects.")
    ap.add_argument('--pose-rotation-supervision', choices=('on', 'geometry_only', 'off'), default='on',
                    help="'off' 关掉全部旋转监督（显式项 + 旋转 latent + 几何项对 r 的梯度 + regularity）；"
                         "'geometry_only' 只保留几何项那一路。默认 'on' 与既有行为逐位相同。")
    ap.add_argument('--pose-symmetry-argmin', choices=('score', 'geometry'), default='score',
                    help="'geometry' keeps the chosen equivalent target independent of the loss weights.")
    # [2026-09-18] A 实验：离线重标位姿标签。与 --pose-task-loss 无关，可单独使用。
    ap.add_argument('--pose-geometry-source', choices=('gt', 'generated'), default='gt',
                    help="几何项预测侧用哪套点。'generated' = C 方案：用冻结 shape 分支真正生成的"
                         "那块几何，两侧点集不同改对称 Chamfer，语义变成「把你产出的几何摆对」。"
                         "需配 --pose-generated-points。默认 'gt' 与既有行为逐位相同。")
    ap.add_argument('--pose-generated-points', type=str, default=None,
                    help='export_generated_points_20260918.py 产出的 points.pt（每物体的生成几何采样点）。')
    # [2026-09-19] B 方案：pose 分支的 shape 条件换成"冻结分支真正生成的那个 latent"。
    ap.add_argument('--pose-shape-condition', choices=('gt', 'generated'), default='gt',
                    help="pose 分支在训练时看到的 shape 条件。'generated' = B 方案：换成缓存的"
                         "生成 shape latent。动机是修**训练/推理分布错配**：terminal_prob=1.0 时"
                         "训练输入是干净 GT latent，而推理时 pose 读的是冻结分支生成的 latent，"
                         "09-17 实测两者差 18%（0.2274 vs 0.1933）。A 和 C 都只改目标、没动输入分布。"
                         "需配 --pose-generated-latent。默认 'gt' 与既有行为逐位相同。")
    ap.add_argument('--pose-generated-latent', type=str, default=None,
                    help='build_relabel_cache_20260918.py 落盘的 genlatent_*.pt（每物体一个 '
                         '(4096,8) fp16 生成 shape latent，与 gt_latent["shape"] 同空间）。')
    ap.add_argument('--pose-confidence', action='store_true',
                    help='给几何项加逐样本 aleatoric 权重 L = geom*exp(-logvar)+logvar，'
                         '用于给"目标不可靠"的样本降权（重标/生成几何都存在目标随机性）。')
    ap.add_argument('--pose-confidence-clamp', type=float, default=3.0,
                    help='logvar 的对称截断范围，防止数值跑飞。')
    ap.add_argument('--pose-confidence-lr', type=float, default=1e-3,
                    help='confidence head 自己的 LR（独立 param group）。默认 1e-3 而非主 LR 1e-5：'
                         '这是个从零初始化的 6k 参数小头，其余 72M 是在微调预训练权重。'
                         '实测 1e-5 下 20 步只走 6e-4、16000 步累计 0.16，学不出有意义的样本间差异。')
    ap.add_argument('--pose-confidence-uncentered', action='store_true',
                    help='改用教科书形式（不做批内中心化）。默认中心化 u_i = logvar_i - mean(logvar)：'
                         '否则 logvar 会整体收敛到 log(geom)≈-1.77，exp(-logvar)≈5.9 把几何项权重'
                         '悄悄放大 6 倍，对照就不再是单变量。中心化后权重几何均值恒为 1，'
                         '只留相对加权；最优解 u_i = log g_i - mean(log g)，不塌缩。')
    ap.add_argument('--pose-tilt-weight', type=float, default=0.,
                    help='[2026-09-29] 倾斜项权重：预测与目标的 canonical +Z 在相机系里的夹角（smooth-L1，5° 拐点）。'
                         '训练标签全部重力对齐（三源 canonical +Z 与世界 +Z 夹角均为 0.00°），'
                         '所以它只监督俯仰/横滚两个自由度、对 yaw 完全不敏感（标签 yaw 与 shape 分支不一致的那个坑碰不到）。'
                         '0=关闭。')
    ap.add_argument('--pose-gravity-snap-prob', type=float, default=0.,
                    help='[2026-10-02] 臂 B：以此概率把预测旋转的 canonical +Z 贴到重力方向（只保留 yaw），'
                         '几何/盒角/bbox 都用贴好的旋转；训练侧重力 = 标签旋转第 2 列。<1 时其余样本走原路径，'
                         '保留不给重力时的原预测模式。推理侧对应 infer 脚本的 --gravity-snap。0=关闭。')
    ap.add_argument('--pose-gravity-snap-max-tilt-deg', type=float, default=180.,
                    help="[2026-10-02 晚] 臂 B'：只贴预测倾斜 < 此角度的样本（推理侧 --gravity-snap-max-tilt-deg 同义）。180=不门控。")
    ap.add_argument('--pose-aniso-scale-weight', type=float, default=0.,
                    help='[2026-10-02] 臂 A：log 尺度 MSE 的权重，目标 = 按预测相对标签的最近轴置换、'
                         '让生成形状外框与 GT 外框逐边相等的三轴尺度（不做整体归一化）。'
                         '需要 --pose-generated-bounds。0=关闭。')
    ap.add_argument('--pose-aniso-scale-clamp', type=float, default=2.,
                    help='各向异性尺度目标对标签的逐轴比例限幅 [1/c, c]。')
    ap.add_argument('--pose-aniso-scale-align-deg', type=float, default=25.,
                    help='三轴盒拟合目标的对应关系门槛：每根生成轴与对应 GT 轴夹角都小于它才加这一项。')
    ap.add_argument('--pose-aniso-scale-mode', choices=('full', 'proportion'), default='full',
                    help="full=三轴 log 尺度整体对目标；proportion=只对三轴比例（去三轴均值），不碰整体尺寸。")
    ap.add_argument('--pose-generated-bounds', type=str, default=None,
                    help='生成形状逐轴精确外框缓存（export_generated_bounds_20261002.py 产物）。')
    ap.add_argument('--pose-quality-weight', type=float, default=0.,
                    help='confidence 头的 BCE 权重。0=关闭（开启前后位姿行为逐位相同）。'
                         '启用 backbone 里已有的 nn.Linear(model_channels,1)（commit 6b55e07a60），'
                         'sigmoid 后就是该预测框的置信度，'
                         '用于和 Boxer 比 mAP（mAP 需要可排序的分数，我们此前没有）。'
                         '监督目标 = 该样本自己的 world AABB IoU（评估口径），逐样本现算。'
                         '头 tap 在 pose token 隐状态上，但默认 detach（见 --pose-quality-train-pose）'
                         '⇒ 纯读出，不改位姿结果。1.0 起步。')
    ap.add_argument('--pose-quality-pool', choices=('concat', 'mean'), default='concat',
                    help="confidence 头怎么合并四个 pose token。'concat'（默认）= 每个 token "
                         "自己的权重；'mean' = backbone 提交时的行为，四个 token 共用一个权重向量，"
                         "表达力严格更弱：mean 是 concat 在 w1=w2=w3=w4 上的特例，"
                         "连逐模态不同权重的线性读出都复现不了。")
    ap.add_argument('--pose-quality-train-pose', action='store_true',
                    help='让 confidence 的 BCE 也回传到 pose 分支（默认 detach，纯读出）。'
                         '打开后这条 run 与不带头的对照**不再是单变量**。')
    ap.add_argument('--pose-quality-head', action='store_true',
                    help='推理侧显式构建 confidence 头（训练侧由 --pose-quality-weight 自动开）。'
                         '必须与训练时的 --pose-quality-hidden/--pose-quality-no-shape 一致，'
                         '否则 ckpt 里的头权重会被当成 unexpected key 丢掉。')
    ap.add_argument('--pose-quality-lr', type=float, default=1e-3,
                    help='质量头自己的 LR（独立 param group），同 --pose-confidence-lr 的理由：'
                         '从零初始化的小头，跟着主 LR 1e-5 学不动。需要 --pose-lr-mult != 1 才生效。')
    ap.add_argument('--pose-relabel', type=str, default=None,
                    help='重标位姿标签缓存（**delta 格式**，由 convert_relabel_to_delta_20260921.py '
                         '从 build_relabel_cache_20260918.py 的 labels.pt 转出）：把位姿目标从'
                         '数据集 canonical 约定换成"生成几何 ICP 拟到 GT"的标签。'
                         '存的是 canonical 帧内的修正，训练时与当前样本自己的 GT 位姿复合，'
                         '因此与 view-0 是哪一帧无关；旧的绝对 latent 缓存会被拒绝（参考系 bug）。'
                         '未命中的物体保留原标签。')
    ap.add_argument('--pose-relabel-min-fscore', type=float, default=0.0,
                    help='丢弃留出点 fscore 低于该阈值的重标标签（回落到原标签）。0 = 不过滤。')
    ap.add_argument('--pose-rotation-teacher', type=str, default=None,
                    help='[2026-10-15] 旋转老师缓存（与 --pose-relabel 同一 delta 格式，如 '
                         'outputs/relabel_cache_20260918/labels_delta_merged.pt）。只取**无歧义**且 fscore 达标的'
                         '物体，只用 delta 的旋转部分，与当前样本自己的 GT 位姿复合成该帧的老师旋转；'
                         '不改任何其它目标（几何/尺度/平移仍用原 GT）。需配 --pose-rotation-teacher-weight > 0。')
    ap.add_argument('--pose-rotation-teacher-weight', type=float, default=0.,
                    help='旋转老师项权重：smooth-L1(预测与老师的测地角[rad], β)，只对命中老师的样本计，'
                         '按全部有效样本数归一（与其它项同口径）。0=关闭。')
    ap.add_argument('--pose-rotation-teacher-beta-deg', type=float, default=5.,
                    help='smooth-L1 的拐点（度）：β 以内二次、以外斜率恒定，让 10~20° 的 yaw 残差拿满额梯度。')
    ap.add_argument('--pose-rotation-teacher-min-fscore', type=float, default=0.8,
                    help='老师标签的最低 ICP fscore（生成几何拟 GT 的质量）。')
    ap.add_argument('--pose-relabel-drop-ambiguous', action='store_true',
                    help='丢弃存在"分数接近但朝向差>30°"的另一解的重标标签（500 例实测占 83.6%，'
                         '但其增益与无歧义组相当，默认不丢）。')


def load_symmetries(path):
    if not path:
        return {}, ''
    data = Path(path).read_bytes()
    records = json.loads(data)
    if not isinstance(records, dict):
        raise ValueError('symmetry JSON must map absolute object directories to records')
    for key, record in records.items():
        if not Path(key).is_absolute() or not isinstance(record, dict):
            raise ValueError('symmetry keys must be absolute object directories')
        matrices = torch.tensor(record.get('rotations', []), dtype=torch.float32)
        if matrices.ndim != 3 or matrices.shape[1:] != (3, 3) or len(matrices) == 0:
            raise ValueError(f'{key}: rotations must be a nonempty Kx3x3 array')
        eye = torch.eye(3)
        if (not torch.isfinite(matrices).all() or
                not torch.allclose(matrices.transpose(-1, -2) @ matrices, eye.expand_as(matrices), atol=1e-4) or
                not torch.allclose(torch.linalg.det(matrices), torch.ones(len(matrices)), atol=1e-4)):
            raise ValueError(f'{key}: symmetries must be proper rotations')
        if not ((matrices - eye).abs().amax(dim=(-2, -1)) < 1e-4).any():
            raise ValueError(f'{key}: include identity in the symmetry set')
    return records, hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- relabel delta
# [2026-09-21] 位姿目标定义在 **view-0 相机系**：`final_T = norm_T @ w2c_0_nocs @ T_ln`。
# 旧的重标缓存把 ICP 拟出的绝对 (R, S, T) 直接存成 latent、训练侧原样替换，可训练用的是
# 随机配对，view-0 与建缓存时的确定性配对多数不是同一帧（300 个训练物体枚举：
# P(训练 view0 == 缓存 view0) 均值 0.13、中位 0.05、72% 的物体 <0.1）——于是约 87% 的样本
# 拿到的旋转/平移标签在**错的相机系**里。A / A-iso / AB 三条 run 都栽在这里。
#
# 两个 view-0 归一化相机系之间只差一个**相似变换** G（norm_T 是均匀缩放+平移、w2c 是刚体），
# 而 ICP 的解在相似变换下协变（Fit₂ = G ∘ Fit₁，GT₂ = G ∘ GT₁）。所以
#     delta = GT⁻¹ ∘ Fit
# 是 canonical 帧内的量，**与 view-0 是哪一帧无关**：G 在复合里恰好约掉。训练时把它与当前
# 样本自己的 GT 位姿复合即可，顺带也免疫 ssi_scale 随配对/随机裁剪的变化。
#
# 闭式分解的前提是 GT scale 各向同性（实测三分量极差 8.9e-08），此时
#     GT: y = R_g (s_g x) + T_g      Fit: y = R (S ⊙ x) + T
#     delta_R = R_gᵀ R      delta_S = S / s_g      delta_T = R_gᵀ (T − T_g) / s_g
# 复合回去：R' = R_g' delta_R、S' = s_g' delta_S、T' = T_g' + s_g' R_g' delta_T。
# 各向异性的拟合尺度也精确（delta_S 逐轴），因为 s_g 是标量、不破坏 R diag(S) 的形状。


def _isotropic_scale(scale, tolerance=1e-3):
    """取各向同性 GT scale 的标量值；不各向同性就报错，不做静默近似。"""
    scale = scale.double()
    low = scale.amin(-1)
    high = scale.amax(-1)
    if not torch.all(high - low <= tolerance * high.clamp_min(1e-12)):
        worst = (high - low) / high.clamp_min(1e-12)
        raise ValueError(
            'relabel delta requires an isotropic GT scale (the dataset labels are, to 9e-08); '
            f'worst relative spread {float(worst.amax()):.3e}')
    return scale.mean(-1)


def relabel_delta_from_absolute(rotation_gt, scale_gt, translation_gt,
                                rotation, scale, translation):
    """把某一 view-0 帧下的绝对拟合位姿换算成 canonical 帧内的帧无关修正。

    输入与输出都是列向量约定（y = R (S ⊙ x) + T），支持前导 batch 维。
    """
    scalar = _isotropic_scale(scale_gt)[..., None]
    delta_rotation = rotation_gt.double().transpose(-1, -2) @ rotation.double()
    delta_scale = scale.double() / scalar
    delta_translation = torch.einsum(
        '...ji,...j->...i', rotation_gt.double(),
        (translation.double() - translation_gt.double())) / scalar
    return (delta_rotation.to(rotation.dtype), delta_scale.to(scale.dtype),
            delta_translation.to(translation.dtype))


def apply_relabel_delta(rotation_gt, scale_gt, translation_gt,
                        delta_rotation, delta_scale, delta_translation):
    """在当前样本自己的 view-0 帧里复合重标修正，返回该帧下的绝对 (R, S, T)。"""
    scalar = _isotropic_scale(scale_gt)[..., None]
    rotation = rotation_gt.double() @ delta_rotation.double()
    scale = scalar * delta_scale.double()
    translation = translation_gt.double() + scalar * torch.einsum(
        '...ij,...j->...i', rotation_gt.double(), delta_translation.double())
    return (rotation.to(rotation_gt.dtype), scale.to(scale_gt.dtype),
            translation.to(translation_gt.dtype))


def load_pose_relabel(path, min_fscore=0.0, drop_ambiguous=False,
                      translation_norm='object', scale_norm='scene'):
    """读重标标签缓存，返回 {'index': {key: row}, 'tensors': {modality: (N, D)}}。

    缓存必须是 **delta 格式**（每条记录带 'delta': {'R','S','T'}，canonical 帧内的修正）。
    旧的绝对 latent 格式被硬拒：它把 ICP 结果绑在建缓存那次配对的 view-0 相机系上，
    训练随机配对下约 87% 的样本会拿到错帧的旋转/平移（见本文件 relabel delta 段）。
    用 convert_relabel_to_delta_20260921.py 转换后再用。

    translation_norm / scale_norm 不再受限：delta 作用在**归一化之前**的物理量上
    （decompose_transform 的输出），两种基准都会在其后照常施加。
    """
    table = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(table, dict) or not table:
        raise ValueError(f'{path}: 期望非空的 {{object_dir: record}} 字典')
    if not any('delta' in record for record in table.values() if isinstance(record, dict)):
        raise ValueError(
            f'{path}: 这是旧的**绝对位姿** latent 缓存，它把标签绑在建缓存时那次配对的 '
            f'view-0 相机系上；训练用随机配对，实测只有 ~13% 的样本帧一致，其余拿到的是错帧标签。'
            f'请先用 scripts/hypersim_so/convert_relabel_to_delta_20260921.py 转成 delta 格式。')
    index, rotations, scales, translations = {}, [], [], []
    dropped = {'fscore': 0, 'ambiguous': 0, 'no_delta': 0}
    for key, record in table.items():
        if not Path(key).is_absolute():
            raise ValueError(f'重标标签的键必须是物体目录绝对路径：{key}')
        delta = record.get('delta') if isinstance(record, dict) else None
        if delta is None:
            dropped['no_delta'] += 1
            continue
        if float(record.get('fscore', 0.)) < min_fscore:
            dropped['fscore'] += 1
            continue
        if drop_ambiguous and record.get('ambiguity_deg'):
            dropped['ambiguous'] += 1
            continue
        index[key] = len(rotations)
        rotations.append(torch.as_tensor(delta['R'], dtype=torch.float32).reshape(3, 3))
        scales.append(torch.as_tensor(delta['S'], dtype=torch.float32).reshape(3))
        translations.append(torch.as_tensor(delta['T'], dtype=torch.float32).reshape(3))
    if not index:
        raise ValueError(f'{path}: 过滤后没有可用标签（min_fscore={min_fscore}）')
    delta = {'R': torch.stack(rotations), 'S': torch.stack(scales), 'T': torch.stack(translations)}
    eye = torch.eye(3)
    orthonormal = delta['R'].transpose(-1, -2) @ delta['R']
    if not torch.allclose(orthonormal, eye.expand_as(orthonormal), atol=1e-3):
        raise ValueError(f'{path}: delta 的旋转必须是正交阵')
    if not torch.isfinite(delta['S']).all() or (delta['S'] <= 0).any():
        raise ValueError(f'{path}: delta 的尺度必须是有限正数')
    return {'index': index, 'delta': delta, 'dropped': dropped, 'source': str(path)}


def _generated_cache_data(path):
    """Open the two published caches with mmap and select the exact replay keys."""
    if Path(path).suffix != '.json':
        return torch.load(path, map_location='cpu', weights_only=False)
    import json
    spec = json.loads(Path(path).read_text())
    original = torch.load(spec['old'], map_location='cpu', weights_only=False, mmap=True)
    replacement = torch.load(spec['replacement'], map_location='cpu', weights_only=False, mmap=True)
    table = {key: value for key, value in original.items() if not key.startswith(spec['remove_prefix'])}
    keys = dict.fromkeys(str(Path(spec['root']) / row) for filename in spec['lists']
                         for row in Path(filename).read_text().splitlines() if row)
    overlap = set(keys) & table.keys()
    if overlap:
        raise ValueError(f'Replay cache keys overlap: {len(overlap)}')
    table.update((key, replacement[key]) for key in keys)
    return table


def load_generated_points(path, points=None):
    """读生成几何点缓存，返回 {'index': {key: row}, 'points': (N, M, 3)}。"""
    table = _generated_cache_data(path)
    rows, index = [], {}
    for key, value in table.items():
        if not Path(key).is_absolute():
            raise ValueError(f'生成点缓存的键必须是物体目录绝对路径：{key}')
        tensor = torch.as_tensor(value, dtype=torch.float32)
        if tensor.ndim != 2 or tensor.shape[-1] != 3 or len(tensor) < 8:
            raise ValueError(f'{key}: 期望 (M,3) 且 M>=8 的点集，得到 {tuple(tensor.shape)}')
        index[key] = len(rows)
        rows.append(tensor)
    if not rows:
        raise ValueError(f'{path}: 空的生成点缓存')
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise ValueError(f'{path}: 各物体点数不一致 {sorted(widths)[:5]}，无法堆叠')
    stacked = torch.stack(rows)
    if points is not None and stacked.shape[1] != points:
        # 取等距子集而不是随机，保证跨 rank / 跨重启一致。
        select = torch.linspace(0, stacked.shape[1] - 1, points).long()
        stacked = stacked[:, select]
    return {'index': index, 'points': stacked, 'source': str(path)}


def configure_pose_generated_points(pipeline, args):
    if getattr(args, 'pose_geometry_source', 'gt') != 'generated':
        pipeline._pose_generated_points = None
        return
    path = getattr(args, 'pose_generated_points', None)
    if not path:
        raise ValueError("--pose-geometry-source generated 需要 --pose-generated-points")
    table = load_generated_points(path, getattr(args, 'pose_geometry_points', None))
    pipeline._pose_generated_points = table
    print(f'[pose-geometry-source] generated: {path}，物体 {len(table["index"])}，'
          f'每物体 {table["points"].shape[1]} 点', flush=True)


def configure_pose_generated_latent(pipeline, args):
    """B 方案：加载缓存的生成 shape latent，供 FlowMatching.loss 替换 x_t['shape']。

    为什么这是对的而不是"多喂点信息"：terminal_prob=1.0 时 `flow_matching/model.py`
    把 t 强制为 1，于是 x_t['shape'] 就是**干净的 GT latent**；而推理时没有 GT，
    pose 分支读的是冻结 shape 分支真正生成的 latent。这是一个**训练/推理分布错配**，
    09-17 直接测过代价：条件=生成 latent 得 world_voxel_iou 0.2274，条件=GT latent 只有
    0.1933（差 18%，且随训练拉大）。A（改标签）和 C（改几何目标）都没动这个输入分布，
    两者都封顶在 ~0.16，这是它们共同的未修项。

    缓存来自 build_relabel_cache_20260918.py 的 `latents[k] = generated['shape'].half()`，
    generated 是冻结 generator 的完整采样输出，与 gt_latent['shape'] 同空间同形状 (4096, 8)。
    局限：只有 gen_seed 42 这**一次**生成，覆盖不了"生成结果会翻"的那 11.4%；
    完整版需缓存 K 个 seed 成对采样。
    """
    if getattr(args, 'pose_shape_condition', 'gt') != 'generated':
        pipeline._pose_generated_latent = None
        return
    path = getattr(args, 'pose_generated_latent', None)
    if not path:
        raise ValueError("--pose-shape-condition generated 需要 --pose-generated-latent")
    raw = _generated_cache_data(path)
    keys = list(raw)
    if not keys:
        raise ValueError(f'生成 latent 缓存为空: {path}')
    shape = raw[keys[0]].shape
    bad = [k for k in keys[:512] if raw[k].shape != shape]
    if bad:
        raise ValueError(f'生成 latent 形状不一致，例如 {bad[0]}: {raw[bad[0]].shape} != {shape}')
    table = {'index': {k: i for i, k in enumerate(keys)},
             'latents': torch.stack([raw[k] for k in keys])}   # 保持 fp16，1.5GB
    pipeline._pose_generated_latent = table
    print(f'[pose-shape-condition] generated: {path}，物体 {len(keys)}，'
          f'每物体 latent {tuple(shape)} {table["latents"].dtype}', flush=True)


def load_generated_bounds(path):
    """读生成形状逐轴精确外框缓存，返回 {'index': {key: row}, 'bounds': (N, 3)}。"""
    raw = torch.load(path, map_location='cpu', weights_only=False)
    keys = list(raw)
    if not keys:
        raise ValueError(f'{path}: 空的生成外框缓存')
    bad = [k for k in keys if not Path(k).is_absolute()]
    if bad:
        raise ValueError(f'生成外框缓存的键必须是物体目录绝对路径：{bad[0]}')
    bounds = torch.stack([torch.as_tensor(raw[k], dtype=torch.float32) for k in keys])
    if bounds.shape[1:] != (3,) or not torch.isfinite(bounds).all() or (bounds <= 0).any():
        raise ValueError(f'{path}: 外框必须是 (N,3) 的正有限数')
    return {'index': {k: i for i, k in enumerate(keys)}, 'bounds': bounds, 'source': str(path)}


def configure_pose_generated_bounds(pipeline, args):
    if float(getattr(args, 'pose_aniso_scale_weight', 0.)) <= 0:
        pipeline._pose_generated_bounds = None
        return
    path = getattr(args, 'pose_generated_bounds', None)
    if not path:
        raise ValueError('--pose-aniso-scale-weight > 0 需要 --pose-generated-bounds')
    if getattr(args, 'pose_geometry_source', 'gt') != 'generated':
        raise ValueError('各向异性尺度目标按生成形状外框拟合，要求 --pose-geometry-source generated')
    table = load_generated_bounds(path)
    pipeline._pose_generated_bounds = table
    print(f'[pose-aniso-scale] generated bounds: {path}，物体 {len(table["index"])}', flush=True)


def snap_rotation_to_up(rotation, up):
    """把旋转的 canonical +Z（第 2 列）贴到 up，保留绕 up 的朝向（yaw）。

    列语义与本文件一致：点按 p @ R^T 映射，第 i 列 = canonical 第 i 轴在相机系里的方向。
    做法 = 固定 z 的 Gram-Schmidt：x' = x 在 up 垂直面上的投影（归一化），y' = z' × x'；
    x 几乎与 up 平行（侧放 90° 的预测）时改用 y 的投影，x' = y' × z'。可导，无 acos。
    """
    z = F.normalize(up.to(rotation.dtype), dim=-1, eps=1e-8)
    x, y = rotation[..., :, 0], rotation[..., :, 1]
    x_p = x - (x * z).sum(-1, keepdim=True) * z
    y_p = y - (y * z).sum(-1, keepdim=True) * z
    from_x = F.normalize(x_p, dim=-1, eps=1e-8)
    from_y = F.normalize(torch.cross(y_p, z, dim=-1), dim=-1, eps=1e-8)
    use_y = (x_p.norm(dim=-1) < 0.3)[..., None]
    x_new = torch.where(use_y, from_y, from_x)
    y_new = torch.cross(z, x_new, dim=-1)
    return torch.stack((x_new, y_new, z), dim=-1)


_AXIS_PERMUTATIONS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


@torch.no_grad()
def aniso_scale_target(rotation, rotation_gt, scale_gt, gt_bounds, generated_bounds, clamp=2., align_deg=25.):
    """臂 A 的三轴盒拟合尺度目标（不回传梯度）。返回 (s_star (B,3), valid (B,) float)。

    relative = R_gtᵀR 的第 i 列 = 生成 canonical 第 i 轴在 GT canonical 系里的方向。取让对角对齐
    最大的轴置换 π（生成轴 i ↔ GT 轴 π(i)），s*_i = s_g · GT外框[π(i)] / 生成外框[i]：按预测旋转摆好后，
    生成形状在 GT canonical 系里的外框与 GT 外框逐边相等。模型选哪个旋转档位（含 90° yaw 和
    侧放的轴置换），目标就按那个档位定，与"标签 yaw 和 shape 分支差 91°"自洽。
    不做整体归一化（10-02 起训前检验：按三轴均值归一化会把另外两边一起拉偏）。
    valid：每根生成轴与它对应的 GT 轴夹角都 < align_deg 才成立，否则（例如 yaw 偏 45°）对应关系含糊、不加这一项。
    """
    relative = (rotation_gt.transpose(-1, -2) @ rotation).abs()          # (B, 3, 3)
    perms = torch.tensor(_AXIS_PERMUTATIONS, device=rotation.device)    # (6, 3)
    cols = torch.arange(3, device=rotation.device)
    best = relative[:, perms, cols].sum(-1).argmax(-1)                   # (B,)
    pi = perms[best]                                                     # (B, 3)
    align = relative.gather(1, pi[:, None, :]).squeeze(1)                # |cos| 生成轴 i 与 GT 轴 π(i)
    mapped = gt_bounds.gather(1, pi)
    ratio = (mapped / generated_bounds.clamp_min(1e-6)).clamp(1. / clamp, clamp)
    valid = (align.amin(-1) > math.cos(math.radians(align_deg))).float()
    return scale_gt * ratio, valid


_GRAVITY_SNAP_GENERATOR = None


def _gravity_snap_mask(count, probability, device):
    """独立的 CPU 随机源：不消耗全局 RNG，不改变数据/噪声采样的随机流。"""
    global _GRAVITY_SNAP_GENERATOR
    if probability >= 1.:
        return torch.ones(count, dtype=torch.bool, device=device)
    if _GRAVITY_SNAP_GENERATOR is None:
        _GRAVITY_SNAP_GENERATOR = torch.Generator().manual_seed(0)
    return (torch.rand(count, generator=_GRAVITY_SNAP_GENERATOR) < probability).to(device)


class PoseConfidenceHead(torch.nn.Module):
    """逐样本的 aleatoric log 方差，用来给几何项加权。

    动机（2026-09-19 实测）：重标把位姿目标从「**确定但错**」换成了「**随机但部分正确**」。
    原 GT 标签虽偏中位 94°，但给定物体是确定的；重标标签是对某一次生成拟的，而生成结果
    随视角变（11.4% 离散翻转）、随 seed 变（9.6%）。terminal_prob=1.0 下 pose 分支看到的是
    GT shape latent，**观测不到是哪一次生成** —— 同样的输入对应一个会跳变的目标。
    MSE 对随机目标只能回归到条件均值，而旋转双峰分布取均值就落在中间那个错位置上。
    A（各向异性重标）s10000 见顶 0.1653 后回落、全程不及对照 0.1750，与此吻合。

    这个头学的是「这个样本的目标有多不可靠」，对不可靠的样本降权：
        L = geom * exp(-logvar) + logvar
    第二项防止塌缩（否则一律推高 logvar 把损失归零）；最优解是 logvar = log(geom)，
    所以它等价于让每个样本按自身残差自适应加权，而不是给一个全局常数。

    输入只用训练期已有的量，**不改 DiT 结构**：预测的位姿 latent（13 维，模型对该样本
    位姿的表述，实测不确定时范数会缩水）+ 池化后的 shape latent（16 维，标识物体）。
    """

    def __init__(self, pose_dim=13, shape_dim=8, hidden=64, clamp=3.0, center=True):
        super().__init__()
        self.clamp = float(clamp)
        # 批内中心化（默认开）：只保留样本间的相对可靠度，去掉会整体缩放几何项权重的全局偏置。
        self.center = bool(center)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(pose_dim + 2 * shape_dim, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, 1))
        # 末层零初始化 → 开局 logvar≡0、exp(-logvar)≡1，与不加权逐位相同，不扰动已有配方。
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, prediction, shape_latent):
        pose = torch.cat([prediction[k].float().flatten(1) for k in
                          ('6drotation_normalized', 'scale', 'translation', 'translation_scale')], -1)
        z = shape_latent.float()
        feat = torch.cat([pose, z.mean(1), z.std(1)], -1)
        return self.net(feat).squeeze(-1).clamp(-self.clamp, self.clamp)


def configure_pose_quality(pipeline, args):
    """启用 backbone 里**已有**的 confidence 头（commit 6b55e07a60，带 tests/test_pose_confidence_head.py）。

    为什么用它而不是在 13 维 pose latent 上另挂一层：它 tap 在 pose token 的隐状态上
    （model_channels 维，本模型 768），信息量比输出的 13 维高两个数量级。
    2026-09-27 实测：13 维读出头训到 s2000 的 Spearman 只有 +0.064，而同样特征直接在
    242 上交叉验证拟合的上界也才 +0.226 —— 13 维这条路天花板本身就低。

    结构是 `nn.Linear(model_channels, 1)`，作用在 layer_norm 后 mean-pool 的 pose token 上
    （project_output 里已实现）。yaml 用 predict_confidence=False 建的模型这里补挂上去。
    """
    if (float(getattr(args, 'pose_quality_weight', 0.)) <= 0
            and not bool(getattr(args, 'pose_quality_head', False))):
        return
    from pose_regression import find_core_generator
    core = find_core_generator(pipeline.models['ss_generator'])
    backbone = core.reverse_fn.backbone
    if backbone.confidence_head is not None:
        raise ValueError('backbone 已经带 confidence_head，重复启用会覆盖已训练权重')
    if not backbone.confidence_pose_names:
        raise ValueError('confidence 头需要 Pose 输出 token')
    pool = str(getattr(args, 'pose_quality_pool', 'concat'))
    # 每个 pose 模态 1 个 token；concat 下输入维度 = token 数 × model_channels。
    n_tokens = sum(backbone.latent_mapping[n].pos_emb.shape[0]
                   for n in backbone.confidence_pose_names)
    backbone.confidence_pool = pool
    head = torch.nn.Linear(backbone.model_channels * (n_tokens if pool == 'concat' else 1), 1)
    # 零初始化 → 开局 logit≡0、置信度≡0.5，对所有样本同分，不给 mAP 任何假排序。
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    backbone.confidence_head = head.to(next(core.parameters()).device)
    backbone.confidence_head.requires_grad_(True)
    # 纯读出：梯度不回流到 pose 分支，开启它不改位姿结果 ⇒ 与不带头的 run 保持单变量。
    backbone.confidence_detach = not bool(getattr(args, 'pose_quality_train_pose', False))
    core.pose_quality_enabled = True
    n = sum(p.numel() for p in backbone.confidence_head.parameters())
    print(f'[pose-quality] confidence 头已启用：Linear({head.in_features}, 1)，{n:,} 参数，'
          f'pool={pool}，tap 在 {backbone.confidence_pose_names} 的 '
          f'{n_tokens} 个 pose token 上，零初始化（开局置信度恒 0.5）', flush=True)


def configure_pose_confidence(pipeline, args):
    if not getattr(args, 'pose_confidence', False):
        return
    from pose_regression import find_core_generator
    core = find_core_generator(pipeline.models['ss_generator'])
    # shape latent 形状固定为 (B, 4096, 8)，见 get_input 里 ss_encoder 的 reshape。
    head = PoseConfidenceHead(shape_dim=8,
                              clamp=float(getattr(args, 'pose_confidence_clamp', 3.0)))
    head.center = not bool(getattr(args, 'pose_confidence_uncentered', False))
    head = head.to(next(core.parameters()).device)
    head.requires_grad_(True)
    # 注册成 ss_generator 的子模块 → configure_optimizers 的
    # [p for p in ss_generator.parameters() if p.requires_grad] 会自动收进去。
    # 命名不含 '6drotation_normalized' 也不含 'latent_mapping.<pose_mod>.'，
    # 所以落在 --pose-lr-mult 的 rest 组、用基础 LR（新头从零学，不该被 0.25 压住）。
    pipeline.models['ss_generator'].add_module('pose_confidence_head', head)
    core.pose_confidence_head = head
    n = sum(p.numel() for p in head.parameters())
    print(f'[pose-confidence] 已启用，{n:,} 参数，clamp=±{head.clamp:g}，'
          f'{"批内中心化" if head.center else "教科书形式(未中心化)"}，'
          f'末层零初始化（step 0 与不加权逐位相同）', flush=True)


def configure_pose_relabel(pipeline, args):
    path = getattr(args, 'pose_relabel', None)
    if not path:
        pipeline._pose_relabel = None
        return
    table = load_pose_relabel(
        path, float(getattr(args, 'pose_relabel_min_fscore', 0.)),
        bool(getattr(args, 'pose_relabel_drop_ambiguous', False)))
    pipeline._pose_relabel = table
    pipeline._pose_relabel_hits = 0
    pipeline._pose_relabel_total = 0
    print(f'[pose-relabel] {path}: 可用 delta {len(table["index"])}，'
          f'丢弃 {table["dropped"]}（未命中的物体保留原 GT 标签）；'
          f'canonical 帧内修正，与 view-0 是哪一帧无关', flush=True)


def configure_pose_rotation_teacher(pipeline, args):
    path = getattr(args, 'pose_rotation_teacher', None)
    weight = float(getattr(args, 'pose_rotation_teacher_weight', 0.))
    if not path or weight <= 0:
        if path or weight > 0:
            raise ValueError('--pose-rotation-teacher 与 --pose-rotation-teacher-weight > 0 必须同时给')
        pipeline._pose_rotation_teacher = None
        return
    if getattr(args, 'pose_relabel', None):
        raise ValueError('旋转老师与 --pose-relabel 不能同时用：老师复合在原 GT 位姿上')
    table = load_pose_relabel(path, float(getattr(args, 'pose_rotation_teacher_min_fscore', 0.8)), drop_ambiguous=True)
    pipeline._pose_rotation_teacher = table
    print(f'[pose-rotation-teacher] {path}: 无歧义且 fscore≥{getattr(args, "pose_rotation_teacher_min_fscore", 0.8)} '
          f'的老师 {len(table["index"])} 个，丢弃 {table["dropped"]}；weight={weight} '
          f'beta={getattr(args, "pose_rotation_teacher_beta_deg", 5.)}°', flush=True)


def rotation_teacher_6d(table, keys, rotation, scale, translation):
    """当前样本 view-0 帧下的老师旋转（行向量约定 → 与 gt_rot_6d 同构的 6D）与命中掩码。

    rotation/scale/translation = decompose_transform 的原始物理位姿（行向量约定），与
    _apply_pose_relabel 的输入完全相同；复合方式也相同，只是只取旋转。"""
    index = table['index']
    rows = [index.get(k, -1) for k in keys]
    valid = torch.tensor([r >= 0 for r in rows], device=rotation.device)
    safe = torch.tensor([max(r, 0) for r in rows], dtype=torch.long)
    delta = {k: v[safe].to(device=rotation.device, dtype=scale.dtype) for k, v in table['delta'].items()}
    new_rotation, _, _ = apply_relabel_delta(rotation.transpose(-1, -2), scale, translation,
                                             delta['R'], delta['S'], delta['T'])
    row = new_rotation.transpose(-1, -2)
    return torch.cat([row[..., :, 0], row[..., :, 1]], dim=-1), valid


def configure_pose_task(pipeline, args):
    if not getattr(args, 'pose_task_loss', False):
        return
    from pose_regression import POSE_MODALITIES, find_core_generator
    core = find_core_generator(pipeline.models['ss_generator'])
    if getattr(args, 'pose_regression', False):
        if (set(core.regression_modalities) != set(POSE_MODALITIES) or
                not core.regression_conditional_only or not args.pose_regression_freeze_shape):
            raise ValueError('pose-task-loss requires all pose regression modalities, conditional-only and strict shape freeze')
    else:
        # [2026-09-20] 多步（非回归）路径：pose 留在 flow 上，网络输出的是速度。
        # FlowMatching.loss 靠 pose_loss_modalities 认出该把哪些键从速度反解成 x1_hat，
        # 靠 pose_loss_min_t 挡掉低 t 样本（t→0 时 x1_hat 是从近乎纯噪声的点外推，
        # 几何项没有意义）。apply_pose_regression 在未启用时把这两个都清成空，必须补回来，
        # 否则反解分支永不触发、几何项会**静默地**作用在速度上。
        core.pose_loss_modalities = frozenset(POSE_MODALITIES)
        core.pose_loss_min_t = float(args.pose_regression_min_t)
    if args.pose_convention != 'official':
        raise ValueError('pose-task-loss currently requires centered official pose convention')
    records, digest = load_symmetries(args.pose_symmetry_json)
    core.pose_task_config = PoseTaskConfig(
        dice_only=getattr(args, 'pose_dice_only', False),
        geometry_objective=getattr(args, 'pose_geometry_objective', 'chamfer'),
        dice_resolution=getattr(args, 'pose_dice_resolution', 64),
        geometry_weight=args.pose_geometry_weight, rotation_weight=args.pose_rotation_weight,
        latent_weight=args.pose_latent_weight, regularity_weight=args.pose_regularity_weight,
        huber_delta=args.pose_geometry_huber_delta, points=args.pose_geometry_points,
        translation_norm=args.translation_norm, scale_norm=args.scale_norm, symmetry_sha256=digest,
        geometry_kernel=args.pose_geometry_kernel, geometry_sigma=args.pose_geometry_sigma,
        geometry_huber_mix=args.pose_geometry_huber_mix, geometry_split=args.pose_geometry_split,
        geometry_center_weight=args.pose_geometry_center_weight,
        rotation_metric=args.pose_rotation_metric, symmetry_argmin=args.pose_symmetry_argmin,
        scale_latent_weight=getattr(args, 'pose_scale_latent_weight', None),
        rotation_supervision=getattr(args, 'pose_rotation_supervision', 'on'),
        geometry_source=getattr(args, 'pose_geometry_source', 'gt'),
        scale_geometry_weight=getattr(args, 'pose_scale_geometry_weight', 0.),
        box_corner_weight=getattr(args, 'pose_box_corner_weight', 0.),
        box_iou_weight=getattr(args, 'pose_box_iou_weight', 0.),
        box_frame=getattr(args, 'pose_box_frame', 'camera'),
        box_corner_mode=getattr(args, 'pose_box_corner_mode', 'coupled'),
        center_kernel=getattr(args, 'pose_center_kernel', 'same'),
        center_delta=getattr(args, 'pose_center_delta', 0.02),
        center_gain=getattr(args, 'pose_center_gain', 2.0),
        quality_weight=getattr(args, 'pose_quality_weight', 0.),
        tilt_weight=getattr(args, 'pose_tilt_weight', 0.),
        gravity_snap_prob=getattr(args, 'pose_gravity_snap_prob', 0.),
        gravity_snap_max_tilt_deg=getattr(args, 'pose_gravity_snap_max_tilt_deg', 180.),
        aniso_scale_weight=getattr(args, 'pose_aniso_scale_weight', 0.),
        aniso_scale_clamp=getattr(args, 'pose_aniso_scale_clamp', 2.),
        aniso_scale_align_deg=getattr(args, 'pose_aniso_scale_align_deg', 25.),
        aniso_scale_mode=getattr(args, 'pose_aniso_scale_mode', 'full'),
        rotation_teacher_weight=getattr(args, 'pose_rotation_teacher_weight', 0.),
        rotation_teacher_beta_deg=getattr(args, 'pose_rotation_teacher_beta_deg', 5.))
    pipeline._pose_task_config = core.pose_task_config
    pipeline._pose_symmetries = records
    pipeline._pose_task_diagnostics_dir = str(Path(args.save_dir) / 'pose_diagnostics')
    print(f'[pose-task-loss] {asdict(core.pose_task_config)}; annotated objects={len(records)}', flush=True)


def rotation_from_6d(value):
    """Match pytorch3d.rotation_6d_to_matrix, including row stacking."""
    a, b = value[..., :3], value[..., 3:]
    u = F.normalize(a, dim=-1, eps=1e-6)
    v = F.normalize(b - (u * b).sum(-1, keepdim=True) * u, dim=-1, eps=1e-6)
    return torch.stack((u, v, torch.cross(u, v, dim=-1)), dim=-2)


def decode_pose(latents, config, visible_extent=None):
    r6 = latents['6drotation_normalized'].float().squeeze(1)
    r6 = r6 * ROTATION_6D_STD.to(r6) + ROTATION_6D_MEAN.to(r6)
    rotation = rotation_from_6d(r6)
    scale = latents['scale'].float().squeeze(1).exp()
    translation = latents['translation'].float().squeeze(1)
    if config.scale_norm == 'visible':
        if visible_extent is None:
            raise ValueError('visible scale targets require visible extent')
        scale = scale * visible_extent[:, None].float()
    if config.translation_norm == 'object':
        translation = translation * scale.mean(-1, keepdim=True)
    if not all(torch.isfinite(v).all() for v in (r6, rotation, scale, translation)):
        raise FloatingPointError('nonfinite decoded pose (including exp(scale))')
    return rotation, scale, translation, r6


@torch.no_grad()
def build_pose_context(occupancy, config, object_keys=None, records=None, visible_extent=None,
                       generated=None, generated_latent=None, generated_bounds=None,
                       world_rotation=None):
    """Deterministic occupied voxel centers and exact occupied bounds, no RNG use.

    world_rotation: (B, 3, 3) w2c_0 的旋转块（world → view-0 PyTorch3D 相机，列向量约定），
    只在 config.box_frame == 'world' 时需要；相机系盒项忽略它（旧 run 逐位不变）。
    """
    points, bounds = [], []
    for grid in occupancy[:, 0]:
        indices = torch.nonzero(grid > .5)
        if len(indices) == 0:
            raise ValueError('pose geometry supervision requires nonempty GT occupancy')
        size = torch.tensor(grid.shape, device=grid.device)
        select = torch.linspace(0, len(indices) - 1, config.points, device=grid.device).long()
        points.append((indices[select].float() + .5) / size - .5)
        bounds.append((indices.amax(0) - indices.amin(0) + 1).float() / size)
    count = len(points)
    records = records or {}
    if records and object_keys is None:
        raise ValueError('annotated symmetry supervision requires pose_object_key metadata')
    if object_keys is not None and len(object_keys) != count:
        raise ValueError('pose_object_key batch size mismatch')
    entries = [records.get(key, {}) for key in (object_keys or [''] * count)]
    groups = [torch.tensor(e.get('rotations', [torch.eye(3).tolist()]), device=occupancy.device,
                           dtype=torch.float32) for e in entries]
    k = max(map(len, groups))
    sym = torch.eye(3, device=occupancy.device).expand(count, k, 3, 3).clone()
    valid = torch.zeros(count, k, device=occupancy.device, dtype=torch.bool)
    for i, group in enumerate(groups):
        sym[i, :len(group)], valid[i, :len(group)] = group, True
    context = dict(points=torch.stack(points), bounds=torch.stack(bounds), symmetries=sym,
                   symmetry_valid=valid, visible_extent=visible_extent)
    if config.geometry_objective == 'soft_dice':
        context['gt_voxel'] = occupancy.detach().float()
    if config.geometry_source == 'generated':
        if generated is None or object_keys is None:
            raise ValueError("geometry_source='generated' 需要 --pose-generated-points 与 pose_object_key")
        table, rows = generated['index'], generated['points']
        missing = [k for k in object_keys if k not in table]
        if missing:
            # 静默回落到 GT 点会让"预测侧用的是哪套几何"随物体而变，那就不是单变量了。
            raise ValueError(f'{len(missing)} 个物体没有生成点缓存，例如 {missing[0]}；'
                             f'请用同一份物体清单重建缓存')
        select = torch.tensor([table[k] for k in object_keys], dtype=torch.long)
        context['generated_points'] = rows[select].to(occupancy.device)
    if generated_latent is not None:
        # B 方案：把生成的 shape latent 取出来，交给 FlowMatching.loss 替换 x_t['shape']。
        if object_keys is None:
            raise ValueError("--pose-shape-condition generated 需要 pose_object_key")
        table, rows = generated_latent['index'], generated_latent['latents']
        missing = [k for k in object_keys if k not in table]
        if missing:
            # 与生成点同理：静默回落会让"条件用的是哪套 latent"随物体而变，就不是单变量了。
            raise ValueError(f'{len(missing)} 个物体没有生成 latent 缓存，例如 {missing[0]}；'
                             f'请用同一份物体清单重建缓存')
        select = torch.tensor([table[k] for k in object_keys], dtype=torch.long)
        context['generated_shape'] = rows[select].to(occupancy.device)
    if config.aniso_scale_weight > 0:
        if generated_bounds is None or object_keys is None:
            raise ValueError('--pose-aniso-scale-weight > 0 需要 --pose-generated-bounds 与 pose_object_key')
        table, rows = generated_bounds['index'], generated_bounds['bounds']
        missing = [k for k in object_keys if k not in table]
        if missing:
            raise ValueError(f'{len(missing)} 个物体没有生成外框缓存，例如 {missing[0]}')
        select = torch.tensor([table[k] for k in object_keys], dtype=torch.long)
        context['generated_bounds'] = rows[select].to(occupancy.device)
    if config.box_frame == 'world':
        if world_rotation is None:
            raise ValueError("box_frame='world' 需要 batch['w2c_world_rot']（dataset 导出的 w2c_0 旋转块）")
        world_rotation = torch.as_tensor(world_rotation, dtype=torch.float32, device=occupancy.device)
        if world_rotation.shape != (count, 3, 3):
            raise ValueError(f'w2c_world_rot 形状应为 ({count}, 3, 3)，得到 {tuple(world_rotation.shape)}')
        context['world_rotation'] = world_rotation
    return context


def _box_corners(cloud):
    """点云世界系 AABB 的 8 个角点，(..., N, 3) → (..., 8, 3)。

    amin/amax 对每个轴只把梯度给到取到极值的那个点，这正是我们要的：盒角项只
    通过"撑出这个框"的点回传，不去动内部的点。
    """
    lo, hi = cloud.amin(-2), cloud.amax(-2)
    pick = torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)],
                        device=cloud.device)
    corners = torch.where(pick.bool(), hi[..., None, :], lo[..., None, :])
    return corners


def _point_cost(residual, config):
    """Per-point cost from a (..., 3) residual already divided by the object diameter.

    Huber is the original objective. The saturating kernel exists because the
    metric we report is a voxel IoU: it drops steeply over the first fraction of a
    diameter and is then pinned at 0 no matter how much further the object sits.
    Huber does the opposite - quadratic (weakest gradient) exactly where IoU is
    steepest, and a constant gradient out at distances the metric no longer scores.
    d^2 / (d^2 + sigma^2) inverts that: steepest near alignment, flat once disjoint.
    """
    if config.geometry_kernel == 'saturating':
        squared = residual.square().sum(-1)
        cost = squared / (squared + config.geometry_sigma ** 2)
        if config.geometry_huber_mix > 0:
            cost = cost + config.geometry_huber_mix * F.huber_loss(
                residual, torch.zeros_like(residual), delta=config.huber_delta,
                reduction='none').sum(-1)
        return cost
    return F.huber_loss(residual, torch.zeros_like(residual), delta=config.huber_delta,
                        reduction='none').sum(-1)


def _center_cost(residual, config):
    """Center-term kernel on a (..., 3) residual in diameters. 'same' = the point kernel;
    'pseudo_huber' = gain·δ·(√(1+|r|²/δ²) − 1): quadratic below δ, constant slope `gain` above it,
    so the bulk of 5~10%% center errors keeps a full-size gradient instead of the saturating
    kernel's 2r/σ² (its quadratic regime). Smooth at r=0 without any clamp."""
    if config.center_kernel == 'pseudo_huber':
        q = residual.square().sum(-1) / (config.center_delta ** 2)
        return config.center_gain * config.center_delta * ((1. + q).sqrt() - 1.)
    return _point_cost(residual, config)


def _disentangled_box_corner(prediction, r, s, sg, tg, source, gt_centered, span, context, config):
    """MonoDIS / Cube R-CNN style grouping of the box-corner Chamfer, (B, K).

    center group   : GT scale, detached predicted rotation, translation decoded with the GT scale
                     -> gradient reaches only the translation latent (no s <- t leak under tnorm object).
    size group     : both boxes re-centered on their own AABB midpoint, detached predicted rotation
                     -> gradient reaches only s.
    rotation group : both re-centered, GT scale -> gradient reaches only r.
    Rotation cannot be swapped for GT (label yaw vs generated canonical ~90 deg), so the size group is
    scored under the detached predicted rotation.
    """
    t_latent = prediction['translation'].float().squeeze(1)
    t_center = t_latent * sg.mean(-1, keepdim=True) if config.translation_norm == 'object' else t_latent
    r_fixed = r.detach()
    world = context.get('world_rotation') if config.box_frame == 'world' else None

    def frame(cloud, gt):
        if world is None:
            return cloud
        Rw = world.to(cloud.dtype)
        return torch.einsum('bkni,bij->bknj' if gt else 'bmi,bij->bmj', cloud, Rw)

    def corner(pred_cloud, gt_cloud, centered):
        pc = _box_corners(frame(pred_cloud, False))[:, None]                # (B, 1, 8, 3)
        gc = _box_corners(frame(gt_cloud, True))                            # (B, K, 8, 3)
        if centered:
            pc = pc - .5 * (pc.amin(-2, keepdim=True) + pc.amax(-2, keepdim=True))
            gc = gc - .5 * (gc.amin(-2, keepdim=True) + gc.amax(-2, keepdim=True))
        cost = _point_cost((pc[:, :, :, None, :] - gc[:, :, None, :, :]) / span[..., None], config)
        return .5 * (cost.amin(-1).mean(-1) + cost.amin(-2).mean(-1))

    gt_cloud = gt_centered + tg[:, None, None]
    center = corner((source * sg[:, None]) @ r_fixed.transpose(-1, -2) + t_center[:, None], gt_cloud, False)
    size = corner((source * s[:, None]) @ r_fixed.transpose(-1, -2), gt_centered, True)
    rotation = corner((source * sg[:, None]) @ r.transpose(-1, -2), gt_centered, True)
    return (center + size + rotation) / 3.


def pose_task_terms(prediction, target, context, config, rotation_latent_weight):
    """Per-object losses; choose ONE equivalent target for all rotation objectives.

    All work is FP32 even under mixed precision. No decoder/scale detach: geometry
    supervises rotation, scale, and the scale-dependent translation jointly.
    """
    with torch.autocast(device_type=prediction['scale'].device.type, enabled=False):
        r, s, t, r6 = decode_pose(prediction, config, context['visible_extent'])
        rg, sg, tg, _ = decode_pose(target, config, context['visible_extent'])
        if config.gravity_snap_prob > 0:
            # 臂 B：训练标签全部重力对齐 ⇒ 标签 canonical +Z（第 2 列）就是相机系里的重力上方向。
            up = rg[..., :, 2].detach()
            snap = _gravity_snap_mask(len(r), config.gravity_snap_prob, r.device)
            if config.gravity_snap_max_tilt_deg < 180.:
                # 门控在随机掩码之后：随机流与不门控时逐位相同，只是去掉预测倾斜过大的样本。
                snap = snap & ((r[..., :, 2].detach() * up).sum(-1) > math.cos(math.radians(config.gravity_snap_max_tilt_deg)))
            gravity_snapped = snap.float()
            r = torch.where(snap[:, None, None], snap_rotation_to_up(r, up), r)
        if config.gravity_snap_prob <= 0:
            gravity_snapped = torch.zeros_like(s[:, 0])
        aniso_scale = torch.zeros_like(s[:, 0])
        aniso_valid, prop_spread, prop_target_spread = (torch.zeros_like(aniso_scale) for _ in range(3))
        if config.aniso_scale_weight > 0:
            s_star, aniso_valid = aniso_scale_target(r, rg, sg, context['bounds'], context['generated_bounds'],
                                                     config.aniso_scale_clamp, config.aniso_scale_align_deg)
            residual = s.clamp_min(1e-8).log() - s_star.log()
            if config.aniso_scale_mode == 'proportion':
                residual = residual - residual.mean(-1, keepdim=True)
            aniso_scale = residual.square().mean(-1) * aniso_valid
            # 诊断：预测/目标的三轴比例散布（去三轴均值的 log rms）。目标散布按门控记，均值要除以 aniso_valid 的均值。
            centered = lambda x: (x - x.mean(-1, keepdim=True)).square().mean(-1).sqrt()
            prop_spread = centered(s.detach().clamp_min(1e-8).log())
            prop_target_spread = centered(s_star.log()) * aniso_valid
        equivalent = rg[:, None] @ context['symmetries']
        p = context['points'].float()
        diameter = (context['bounds'] * sg).norm(dim=-1).clamp_min(1e-6)
        span = diameter[:, None, None, None]
        # 'off' 下几何项只监督 scale 与 translation：r 参与前向但不回传梯度。
        r_geo = r.detach() if config.rotation_supervision == 'off' else r
        # Tilt: canonical +Z in the camera frame is column 2 (points map as p @ R^T).
        # atan2(|u x v|, u.v) keeps a usable gradient near 0 deg, unlike acos.
        up = r_geo[..., :, 2][:, None]                                   # (B, 1, 3)
        up_target = equivalent[..., :, 2]                                # (B, K, 3)
        tilt_angle = torch.atan2(
            (torch.cross(up.expand_as(up_target), up_target, dim=-1).square().sum(-1) + 1e-12).sqrt(),
            (up * up_target).sum(-1))                                    # (B, K) radians
        tilt = F.smooth_l1_loss(tilt_angle, torch.zeros_like(tilt_angle),
                                beta=math.radians(5.), reduction='none')
        gt_centered = torch.einsum('bni,bkji->bknj', p * sg[:, None], equivalent)
        if config.geometry_source == 'generated':
            # 预测侧 = 冻结 shape 分支真正生成的那块几何。两侧点集不同（也可以点数不同），
            # 所以用对称 Chamfer：每个生成点到最近 GT 点 + 每个 GT 点到最近生成点。
            # 平移用**两团点云各自的世界质心之差**来打分，而不是 t−tg —— 两边 canonical 系
            # 不同，t 和 tg 本来就不该直接比。
            q = context['generated_points'].float()                     # (B, M, 3)
            pred_cloud = (q * s[:, None]) @ r_geo.transpose(-1, -2)     # (B, M, 3)
            pred_mid = pred_cloud.mean(1, keepdim=True)                 # (B, 1, 3)
            gt_mid = gt_centered.mean(2, keepdim=True)                  # (B, K, 1, 3)
            diff = ((pred_cloud - pred_mid)[:, None, :, None, :]
                    - (gt_centered - gt_mid)[:, :, None, :, :]) / span[..., None]
            cost = _point_cost(diff, config)                            # (B, K, M, N)
            geometry = .5 * (cost.amin(-1).mean(-1) + cost.amin(-2).mean(-1))
            center = _center_cost(
                ((t[:, None] + pred_mid[:, 0][:, None]) - (tg[:, None] + gt_mid[:, :, 0])) / span[:, :, 0],
                config)
            geometry = geometry + config.geometry_center_weight * center
        elif config.geometry_split:
            pred_centered = (p * s[:, None]) @ r_geo.transpose(-1, -2)
            # One ADD couples the two: d(residual)/d(t) is the same direction for every
            # sampled point, so the translation gradient adds coherently, while
            # d(residual)/d(R) carries the point offset and largely cancels across the
            # cloud. Scoring the center separately makes that ratio an explicit weight.
            geometry = _point_cost((pred_centered[:, None] - gt_centered) / span, config).mean(-1)
            center = _center_cost(((t - tg)[:, None, None]) / span, config)[:, 0]
            geometry = geometry + config.geometry_center_weight * center
        else:
            pred_centered = (p * s[:, None]) @ r_geo.transpose(-1, -2)
            residual = (pred_centered[:, None] + t[:, None, None]
                        - gt_centered - tg[:, None, None]) / span
            geometry = _point_cost(residual, config).mean(-1)
        # Rotation-invariant size term: match the radius of gyration in log space.
        # The prediction side uses whatever geometry the prediction is made of (the
        # generated shape under geometry_source='generated'), the target side the GT
        # occupancy, each around its own centroid, so the two clouds never need to
        # correspond point to point. ‖R x‖ = ‖x‖ makes it exactly invariant to r, so
        # this carries no rotation gradient and is immune to the wrong orientations.
        source = (context['generated_points'].float() if config.geometry_source == 'generated'
                  else p)
        gyration = lambda cloud: (cloud - cloud.mean(-2, keepdim=True)).square().sum(-1).mean(-1).clamp_min(1e-12).sqrt()
        scale_geometry = F.huber_loss(
            gyration(source * s[:, None]).log(), gyration(p * sg[:, None]).log().detach(),
            delta=config.huber_delta, reduction='none')
        # Box-corner term (Boxer eq. 3): Chamfer between the 8 corners of the predicted
        # and target world boxes. The point Chamfer above weights the bulk of the cloud;
        # bbox IoU is decided by the extremes, so this scores the extremes directly.
        # Per symmetry candidate k, so the existing argmin picks one consistent target.
        pred_box_cloud = (source * s[:, None]) @ r_geo.transpose(-1, -2) + t[:, None]
        gt_box_cloud = gt_centered + tg[:, None, None]
        if config.box_frame == 'world':
            # [2026-10-08] 盒项改在重力对齐的世界轴上取 AABB：评估 bbox IoU 就是世界系 mesh AABB。
            # world_rotation = w2c_0 旋转块 R（p_cam = R p_world，列向量），行向量点云 X_world = X_cam @ R。
            # norm_T 是各向同性缩放 + 平移，与旋转可交换，AABB IoU 不变；平移对 IoU 无影响，这里不减。
            Rw = context['world_rotation'].to(pred_box_cloud.dtype)
            pred_box_cloud = torch.einsum('bmi,bij->bmj', pred_box_cloud, Rw)
            gt_box_cloud = torch.einsum('bkni,bij->bknj', gt_box_cloud, Rw)
        pred_corners = _box_corners(pred_box_cloud)[:, None]                 # (B, 1, 8, 3)
        gt_corners = _box_corners(gt_box_cloud)                              # (B, K, 8, 3)
        corner_diff = (pred_corners[:, :, :, None, :] - gt_corners[:, :, None, :, :]) / span[..., None]
        corner_cost = _point_cost(corner_diff, config)                       # (B, K, 8, 8)
        box_corner = .5 * (corner_cost.amin(-1).mean(-1) + corner_cost.amin(-2).mean(-1))
        if config.box_corner_mode == 'disentangled':
            box_corner = _disentangled_box_corner(prediction, r_geo, s, sg, tg, source, gt_centered,
                                                  span, context, config)
        # Differentiable world-AABB GIoU: the bbox metric itself, plus the enclosing-box
        # penalty that keeps a gradient once the boxes are disjoint (IoU is flat there).
        # amin/amax route the gradient through the extremal points only, like the corner term.
        # AABB IoU is invariant to the shared similarity norm_T, so this equals the eval-side value.
        pred_lo_g, pred_hi_g = pred_box_cloud.amin(-2)[:, None], pred_box_cloud.amax(-2)[:, None]  # (B, 1, 3)
        gt_lo_g, gt_hi_g = gt_box_cloud.amin(-2), gt_box_cloud.amax(-2)                            # (B, K, 3)
        inter_g = (torch.minimum(pred_hi_g, gt_hi_g) - torch.maximum(pred_lo_g, gt_lo_g)).clamp_min(0).prod(-1)
        union_g = (pred_hi_g - pred_lo_g).prod(-1) + (gt_hi_g - gt_lo_g).prod(-1) - inter_g
        enclosing_g = (torch.maximum(pred_hi_g, gt_hi_g) - torch.minimum(pred_lo_g, gt_lo_g)).prod(-1)
        giou = inter_g / union_g.clamp_min(1e-12) - (enclosing_g - union_g) / enclosing_g.clamp_min(1e-12)
        box_iou = 1. - giou                                                  # (B, K) in [0, 2]
        with torch.no_grad():
            # 逐样本 world AABB IoU —— 就是评估侧 pose_bbox_metrics 报的那个 bbox IoU。
            # 两侧点云在同一个归一化世界系里，而 AABB IoU 对共同的相似变换（各向同性缩放
            # + 平移）不变，norm_T 实测恰好各向同性，所以这里算出来与评估口径同值。
            # 纯诊断 + confidence 头的目标，不参与任何位姿梯度。
            pred_lo, pred_hi = pred_box_cloud.amin(-2)[:, None], pred_box_cloud.amax(-2)[:, None]
            gt_lo, gt_hi = gt_box_cloud.amin(-2), gt_box_cloud.amax(-2)      # (B, K, 3)
            overlap = (torch.minimum(pred_hi, gt_hi) - torch.maximum(pred_lo, gt_lo)).clamp_min(0).prod(-1)
            union = (pred_hi - pred_lo).prod(-1) + (gt_hi - gt_lo).prod(-1) - overlap
            bbox_iou = (overlap / union.clamp_min(1e-12)).clamp(0, 1)        # (B, K)
        if config.rotation_metric == 'geodesic':
            # sin²(theta/2) has derivative ½·sin(theta): zero at 180°, so a flipped
            # object sits at a stationary point of the loss. (theta/pi)² keeps a
            # gradient there and shares the chordal form's [0, 1] range, so the
            # existing rotation_weight stays comparable.
            trace = (r[:, None].transpose(-1, -2) @ equivalent).diagonal(dim1=-2, dim2=-1).sum(-1)
            theta = ((trace - 1) / 2).clamp(-1 + 1e-4, 1 - 1e-4).acos()
            rotation = (theta / math.pi).square()
        else:
            rotation = (r[:, None] - equivalent).square().sum((-2, -1)) / 8  # sin²(theta/2)
        eq6 = equivalent[..., :2, :].reshape(len(r), -1, 6)
        eq6 = (eq6 - ROTATION_6D_MEAN.to(eq6)) / ROTATION_6D_STD.to(eq6)
        latent_rot = (prediction['6drotation_normalized'].float() - eq6).square().mean(-1)
        score = (geometry if config.symmetry_argmin == 'geometry' else
                 config.geometry_weight * geometry + config.rotation_weight * rotation
                 + config.latent_weight * rotation_latent_weight * latent_rot)
        score = score.masked_fill(~context['symmetry_valid'], float('inf'))
        chosen = score.argmin(-1)
        take = lambda x: x.gather(1, chosen[:, None]).squeeze(1)
        a, b = r6[:, :3], r6[:, 3:]
        na, nb = a.norm(dim=-1), b.norm(dim=-1)
        regularity = (na - 1).square() + (nb - 1).square() + (a * b).sum(-1).square()
        with torch.no_grad():
            relative = r[:, None].transpose(-1, -2) @ equivalent
            cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
            angle = cosine.acos() * (180 / math.pi)
            best_angle = angle.masked_fill(~context['symmetry_valid'], float('inf')).amin(-1)
            raw_cosine = (((r.transpose(-1, -2) @ rg).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
        if context.get('rotation_teacher') is not None:
            # 老师旋转与 GT 用同一条 decode_pose 解码（同一套 6D/约定），只换旋转 latent。
            rt = decode_pose({**target, '6drotation_normalized': context['rotation_teacher']}, config,
                             context['visible_extent'])[0].detach()
            rel = r_geo.transpose(-1, -2) @ rt
            # atan2(sin, cos)：0° 附近仍有可用梯度（acos 在那里导数发散）。
            cos_t = (rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
            skew = torch.stack((rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0],
                                rel[..., 1, 0] - rel[..., 0, 1]), dim=-1)
            theta_t = torch.atan2((skew.square().sum(-1) + 1e-12).sqrt() / 2, cos_t)
            teacher_valid = context['rotation_teacher_valid'].float()
            rotation_teacher = F.smooth_l1_loss(theta_t, torch.zeros_like(theta_t),
                                                beta=math.radians(config.rotation_teacher_beta_deg),
                                                reduction='none') * teacher_valid
            rotation_teacher_deg = theta_t.detach() * (180 / math.pi) * teacher_valid
        else:
            teacher_valid = rotation_teacher = rotation_teacher_deg = torch.zeros_like(s[:, 0])
        return dict(pose_geometry=take(geometry), pose_rotation=take(rotation),
                    pose_rotation_teacher=rotation_teacher, pose_rotation_teacher_deg=rotation_teacher_deg,
                    pose_rotation_teacher_valid=teacher_valid,
                    pose_scale_geometry=scale_geometry, pose_box_corner=take(box_corner),
                    pose_box_iou=take(box_iou),
                    pose_bbox_iou=take(bbox_iou),
                    pose_tilt=take(tilt), pose_tilt_deg=take(tilt_angle).detach() * (180 / math.pi),
                    pose_aniso_scale=aniso_scale, pose_aniso_valid=aniso_valid, pose_gravity_snapped=gravity_snapped,
                    pose_scale_prop_spread=prop_spread, pose_aniso_target_spread=prop_target_spread,
                    pose_rotation_latent=take(latent_rot), pose_regularity=regularity,
                    pose_rotation_deg=best_angle, pose_rotation_deg_raw=raw_cosine.acos() * (180 / math.pi),
                    pose_rot6d_norm_a=na.detach(), pose_rot6d_norm_b=nb.detach(),
                    pose_rot6d_degenerate=((na < 1e-3) | (nb < 1e-3) |
                        (torch.cross(a, b, dim=-1).norm(dim=-1) < 1e-3)).float().detach(),
                    pose_center_relative=(t - tg).norm(dim=-1).detach() / diameter,
                    # Scale is the other quantity coupled to depth, and the alpha sweeps
                    # say depth is what the 2D projection metrics cannot see.
                    pose_scale_log_error=(s.log() - sg.log()).abs().mean(-1).detach(),
                    pose_symmetry_fraction=(context['symmetry_valid'].sum(-1) > 1).float())


def prepare_pose_dice_voxel(context, config, decoder):
    """Select the prediction-side canonical field, without changing pose semantics."""
    if config.geometry_source == 'gt':
        return context['gt_voxel'].detach().float()
    if 'generated_shape' not in context:
        raise ValueError('Generated Dice requires the generated shape latent cache')
    with torch.no_grad():
        latent = context['generated_shape'].float().permute(0, 2, 1).contiguous()
        latent = latent.reshape(len(latent), 8, 16, 16, 16)
        return (decoder(latent) > 0).float()


def _only_pose_voxel_dice(prediction, target, context, config, active, normalizer, details):
    """The returned scalar has exactly ONE objective and no old-loss graph edges."""
    from pose_voxel_dice import posed_voxel_dice
    with torch.autocast(device_type=prediction['scale'].device.type, enabled=False):
        if active.any():
            visible = context.get('visible_extent')
            visible = visible[active] if visible is not None else None
            r, s, t, _ = decode_pose({k: v[active] for k, v in prediction.items()}, config, visible)
            rg, sg, tg, _ = decode_pose({k: v[active] for k, v in target.items()}, config, visible)
            equivalent = rg[:, None] @ context['symmetries'][active]
            candidates = torch.stack([
                posed_voxel_dice(context['gt_voxel' if config.geometry_source == 'gt' else 'generated_voxel'][active], context['gt_voxel'][active],
                                 (r, s, t), (equivalent[:, k], sg, tg),
                                 resolution=config.dice_resolution)
                for k in range(equivalent.shape[1])], dim=1)
            per_object = candidates.masked_fill(~context['symmetry_valid'][active], float('inf')).amin(1)
            loss = per_object.sum() / normalizer
        else:
            loss = sum(prediction[k][active].float().sum()
                       for k in ('6drotation_normalized', 'scale', 'translation'))
            per_object = prediction['scale'][active].reshape(0)
    diagnostics = {k: v.detach() for k, v in details.items()
                   if k in ('pose_active_fraction', 'pose_terminal_fraction', 'pose_shape_cond_delta')}
    diagnostics.update(pose_voxel_dice=loss, pose_task_loss=loss, pose_regression_loss=loss,
                       pose_dice_only=loss.new_tensor(1.), loss_component_count=loss.new_tensor(1.),
                       _pose_per_object={'pose_voxel_dice': per_object.detach()})
    # Validation monitoring is detached and never enters the optimized scalar.
    if not torch.is_grad_enabled() and active.any():
        monitor = pose_task_terms(
            {k: v[active] for k, v in prediction.items()},
            {k: v[active] for k, v in target.items()},
            {k: v[active] if v is not None else None for k, v in context.items()},
            config, 0.)
        for name in ('pose_bbox_iou', 'pose_center_relative', 'pose_scale_log_error',
                     'pose_rotation_deg', 'pose_geometry', 'pose_box_corner'):
            values = monitor[name].detach()
            diagnostics[name] = values.sum() / normalizer
            diagnostics['_pose_per_object'][name] = values
    return loss, diagnostics


def combine_pose_task_loss(core, total, details, prediction, target, context,
                           active=None, normalizer=None, confidence_logits=None):
    config = getattr(core, 'pose_task_config', None)
    if config is None:
        return total, details
    if context is None:
        raise ValueError('pose-task-loss requires canonical geometry context')
    n = prediction['scale'].shape[0]
    if active is None:
        active = torch.ones(n, device=prediction['scale'].device, dtype=torch.bool)
    if normalizer is None:
        normalizer = active.sum().clamp_min(1)
    if config.dice_only:
        return _only_pose_voxel_dice(prediction, target, context, config, active, normalizer, details)
    weights = core._regression_loss_weights(target, core._active_regression(target))
    rw = weights['6drotation_normalized'] if isinstance(weights, dict) else weights
    keys = ('pose_geometry', 'pose_rotation', 'pose_scale_geometry', 'pose_box_corner',
            'pose_box_iou', 'pose_bbox_iou', 'pose_tilt', 'pose_tilt_deg', 'pose_aniso_scale', 'pose_aniso_valid', 'pose_gravity_snapped',
            'pose_scale_prop_spread', 'pose_aniso_target_spread', 'pose_rotation_latent',
            'pose_regularity',
            'pose_rotation_deg', 'pose_rotation_deg_raw', 'pose_rot6d_norm_a',
            'pose_rot6d_norm_b', 'pose_rot6d_degenerate', 'pose_center_relative',
            'pose_scale_log_error', 'pose_symmetry_fraction',
            'pose_rotation_teacher', 'pose_rotation_teacher_deg', 'pose_rotation_teacher_valid')
    if active.any():
        terms = pose_task_terms({k: v[active] for k, v in prediction.items()},
                               {k: v[active] for k, v in target.items()},
                               {k: v[active] if v is not None else None for k, v in context.items()},
                               config, rw)
        reduced = {k: v.sum() / normalizer for k, v in terms.items()}
        head = getattr(core, 'pose_confidence_head', None)
        if head is not None:
            # 逐样本 aleatoric 加权：L = geom*exp(-logvar) + logvar。必须在 reduce 之前作用，
            # 否则拿不到逐样本残差。全程 fp32，与 pose_task_terms 一致。
            with torch.autocast(device_type=prediction['scale'].device.type, enabled=False):
                logvar = head({k: v[active] for k, v in prediction.items()},
                              target['shape'][active])
                # 中心化后 Σu_i = 0 → `+ lv` 项对损失与梯度的贡献都恰好为 0，留着只为与
                # 教科书形式逐字对齐；防塌缩改由 Σu=0 这个约束本身保证（最优解是内点
                # u_i = log g_i - mean log g，不存在"一味推高 logvar 把损失归零"的方向）。
                lv = logvar - logvar.mean() if getattr(head, 'center', True) else logvar
                weight = torch.exp(-lv)
                weighted = terms['pose_geometry'] * weight + lv
            confidence_diagnostics = {
                'pose_geometry_raw': reduced['pose_geometry'].detach(),
                # 中心化时 logvar_mean 的梯度恒为 0 → 这一项会一直贴着 0，**这是预期行为**，
                # 不要和"头没进 optimizer"那个 bug 混淆（后者由 configure_optimizers 里的
                # 断言硬拦，且那时 logvar_std 也会是 0）。判读头有没有在学只看 logvar_std。
                'pose_logvar_mean': logvar.mean().detach(),
                'pose_logvar_std': (logvar.std().detach() if logvar.numel() > 1
                                    else torch.zeros_like(logvar.mean())),
                # 权重的算术均值：中心化保证几何均值=1，算术均值由 AM-GM 略≥1。
                # 它量的就是"几何项被整体放大了多少倍"，明显偏离 1 说明对照被污染了。
                'pose_conf_weight_mean': weight.mean().detach(),
                'pose_conf_weight_max': weight.max().detach(),
            }
            reduced['pose_geometry'] = weighted.sum() / normalizer
        else:
            confidence_diagnostics = {}
        if confidence_logits is not None:
            with torch.autocast(device_type=prediction['scale'].device.type, enabled=False):
                logit = confidence_logits[active].float().reshape(-1)
                iou_target = terms['pose_bbox_iou'].detach().float()
                bce = F.binary_cross_entropy_with_logits(logit, iou_target, reduction='none')
            reduced['pose_quality_bce'] = bce.sum() / normalizer
            with torch.no_grad():
                confidence = torch.sigmoid(logit)
                confidence_diagnostics = {
                    **confidence_diagnostics,
                    'pose_quality_conf_mean': confidence.mean(),
                    # 开局恒 0.5 ⇒ std 恒 0。std 起来了才说明头学出了样本间差异，
                    # 这是判读"能不能拿去算 mAP"的唯一指标（同分数 = 无排序信息）。
                    'pose_quality_conf_std': (confidence.std() if confidence.numel() > 1
                                              else torch.zeros_like(confidence.mean())),
                    'pose_quality_target_mean': iou_target.mean(),
                    'pose_quality_abs_error': (confidence - iou_target).abs().mean(),
                }
    else:
        # Empty slice avoids propagating NaNs from excluded objects, still connected
        # to every pose output so DDP and the existing empty-window callback agree.
        zero = sum(prediction[k][active].sum() for k in core.pose_loss_modalities)
        head = getattr(core, 'pose_confidence_head', None)
        if head is not None:
            # 本 rank 这一步没有被监督的样本时，head 仍须参与 backward，否则 DDP 报
            # "参数未参与"。乘 0 保留计算图、不改数值。
            zero = zero + 0.0 * sum(p.sum() for p in head.parameters())
        if confidence_logits is not None:
            # 同理：本 rank 这一步无有效样本时也得让 confidence 头参与 backward，否则 DDP 报
            # "参数未参与"。乘 0 保留计算图、不改数值。
            zero = zero + 0.0 * confidence_logits.float().sum()
        confidence_diagnostics = {}
        reduced = {k: zero for k in keys}
        if confidence_logits is not None:
            reduced['pose_quality_bce'] = zero
    # [2026-09-20] 用 pose_loss_modalities 而非 regression_modalities：多步（非回归）路径下
    # 后者是空集合，pose 的速度 flow loss 会绕过 latent_weight 原样留在 total 里，同时又被
    # 减去一个旋转项 —— 记账错位。回归路径下两者恒等（configure_pose_task 强制
    # regression_modalities == POSE_MODALITIES，而 pose_loss_modalities 启用时也是它），
    # 所以这次替换对既有配置是 no-op。
    latent_original = sum(details[k] for k in core.pose_loss_modalities)
    supervise_rotation = config.rotation_supervision == 'on'
    if supervise_rotation:
        latent = latent_original - details['6drotation_normalized'] + rw * reduced['pose_rotation_latent']
    else:
        # 旋转 latent 整项移除（不是换成对称版），显式旋转项与 regularity 一并置零。
        # 仍乘 0 保留计算图：DDP 要求每个 pose 输出都参与 backward。
        latent = latent_original - details['6drotation_normalized'] + 0.0 * reduced['pose_rotation_latent']
    geometry = config.geometry_weight * reduced['pose_geometry']
    scale_geometry = config.scale_geometry_weight * reduced['pose_scale_geometry']
    box_corner = config.box_corner_weight * reduced['pose_box_corner']
    box_iou = config.box_iou_weight * reduced['pose_box_iou']
    rotation = (config.rotation_weight if supervise_rotation else 0.0) * reduced['pose_rotation']
    regularity = (config.regularity_weight if config.rotation_supervision != 'off' else 0.0) * reduced['pose_regularity']
    latent_weighted = config.latent_weight * latent
    scale_diagnostics = {}
    if config.scale_latent_weight is not None:
        # Reduce exactly like the gated latent loss (including DDP global normalizer).
        # An empty active slice stays connected and never reads excluded NaN targets.
        scale_residual = prediction['scale'][active].float() - target['scale'][active].float()
        scale_mse = scale_residual.square().mean(dim=tuple(range(1, scale_residual.ndim))).sum() / normalizer
        scale_weighted = config.scale_latent_weight * scale_mse
        latent_weighted = latent_weighted - config.latent_weight * details['scale'] + scale_weighted
        scale_diagnostics = {'pose_scale_latent_mse': scale_mse,
                             'pose_scale_latent_weighted': scale_weighted}
    quality = config.quality_weight * reduced.get('pose_quality_bce', 0.0 * geometry)
    tilt = config.tilt_weight * reduced['pose_tilt']
    aniso = config.aniso_scale_weight * reduced['pose_aniso_scale']
    rotation_teacher = config.rotation_teacher_weight * reduced['pose_rotation_teacher']
    task = (latent_weighted + geometry + scale_geometry + box_corner + box_iou + rotation + regularity
            + quality + tilt + aniso + rotation_teacher)
    total = total - latent_original + task
    details = {**details, **reduced, **scale_diagnostics, **confidence_diagnostics,
               'pose_latent_loss': latent,
               'pose_latent_weighted': latent_weighted,
               'pose_geometry_weighted': geometry, 'pose_rotation_weighted': rotation,
               'pose_scale_geometry_weighted': scale_geometry,
               'pose_box_corner_weighted': box_corner, 'pose_box_iou_weighted': box_iou,
               'pose_quality_weighted': quality,
               'pose_tilt_weighted': tilt, 'pose_aniso_scale_weighted': aniso,
               'pose_rotation_teacher_weighted': rotation_teacher,
               'pose_regularity_weighted': regularity, 'pose_task_loss': task,
               'pose_regression_loss': task}
    if 'flow_matching_loss' in details:
        details['flow_matching_loss'] = total
    if active.any():
        details['_pose_per_object'] = {k: v.detach() for k, v in terms.items()}
    return total, details


def write_pose_diagnostics(pipeline, batch, details, dataset_name):
    """Validation-only records for category/symmetry audits, one file per rank/step."""
    values = details.get('_pose_per_object')
    if values is None:
        return
    root = Path(pipeline._pose_task_diagnostics_dir)
    root.mkdir(parents=True, exist_ok=True)
    filename = root / f'step{pipeline.global_step:07d}_rank{pipeline.global_rank}_{dataset_name}.jsonl'
    columns = {k: v.float().cpu().tolist() for k, v in values.items()}
    count = len(next(iter(columns.values())))
    keys = batch.get('pose_object_key', ['unknown'] * count)
    records = getattr(pipeline, '_pose_symmetries', {})
    with filename.open('a') as stream:
        for i, key in enumerate(keys):
            row = {'object': key, 'category': records.get(key, {}).get('category', 'unannotated'),
                   'step': int(pipeline.global_step), 'dataset': dataset_name,
                   **{k: v[i] for k, v in columns.items()}}
            stream.write(json.dumps(row, allow_nan=False) + '\n')
