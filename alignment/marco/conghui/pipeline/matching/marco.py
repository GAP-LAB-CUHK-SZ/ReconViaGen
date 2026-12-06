"""MARCO correspondence adapter; original network, explicit Galbot geometry.

Ports the forward/backward matching idea from the upstream
models/MARCO/scripts/match_render_capture.py. No upstream launcher/GT pose,
normalized uint16 render depth, hard-coded capture resize or mesh scale is used.
"""

from conghui.pipeline.paths import resolve_path
from dataclasses import asdict, dataclass
from pathlib import Path
from conghui.pipeline.resources import resource
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F
from conghui.pipeline.input.object_data import resize_xy, sample_sensor, sha256

MARCO_ROOT = resource('marco_root')
HUB_ROOT = resource('torch_hub')
CHECKPOINT = resource('marco_checkpoint')


@dataclass
class MatchingConfig:
    scales: tuple = (560, 840, 1120)
    render_width: int = 960
    roi_padding: float = .25
    sample_target: int = 512
    topk: int = 256
    cycle_ratio: float = .05
    source_boundary_margin: float = 2.
    prediction_chunk: int = 64


def load_marco(device):
    """Load existing local backbone and release weights without any download."""
    from omegaconf import OmegaConf
    sys.path.insert(0, str(MARCO_ROOT))
    from models.marco import MARCO
    from models.adapters import inject_adapters
    cfg = OmegaConf.load(MARCO_ROOT / 'configs/model/marco.yaml')
    backbone_path = HUB_ROOT / 'checkpoints/dinov2_vitl14_reg4_pretrain.pth'
    for path in [CHECKPOINT, backbone_path, HUB_ROOT / 'facebookresearch_dinov2_main/hubconf.py']:
        if not path.is_file():
            raise FileNotFoundError(path)
    dino = torch.hub.load(str(HUB_ROOT / 'facebookresearch_dinov2_main'),
                          'dinov2_vitl14_reg', source='local', pretrained=False)
    dino.load_state_dict(torch.load(backbone_path, map_location='cpu', weights_only=True), strict=True)
    inject_adapters(dino, range(*cfg.adaptformer_stages), dino.embed_dim, cfg.channel_factor)
    model = MARCO(dino, dino.embed_dim, cfg)
    ck = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    model.load_state_dict(ck['model'] if isinstance(ck, dict) and 'model' in ck else ck, strict=True)
    model.eval().requires_grad_(False).to(device)
    provenance = dict(root=str(MARCO_ROOT), checkpoint=str(CHECKPOINT), checkpoint_sha256=sha256(CHECKPOINT),
                      backbone_checkpoint=str(backbone_path), backbone_sha256=sha256(backbone_path),
                      network='unmodified upstream MARCO; cached DINOv2 ViT-L/14 reg4; local offline loading',
                      network_sources={str(p.relative_to(MARCO_ROOT)): sha256(p) for p in
                                       [MARCO_ROOT/'models/marco.py', MARCO_ROOT/'util/geometry.py',
                                        MARCO_ROOT/'models/adapters.py', MARCO_ROOT/'configs/model/marco.yaml']})
    return model, provenance


def roi_bounds(mask, padding):
    y, x = np.where(mask)
    if not len(x):
        raise ValueError('Empty foreground; cannot create object ROI')
    x1, x2, y1, y2 = x.min(), x.max()+1, y.min(), y.max()+1
    pad = padding * max(x2-x1, y2-y1)
    h, w = mask.shape
    # Persist these exact integer bounds; never restore with the pre-rounded offset.
    return [max(0, int(np.floor(x1-pad))), max(0, int(np.floor(y1-pad))),
            min(w, int(np.ceil(x2+pad))), min(h, int(np.ceil(y2+pad)))]


def foreground_image(rgb, mask):
    if mask.shape != rgb.shape[:2] or not mask.any():
        raise ValueError('Foreground RGB/mask must have matching dimensions and nonempty mask')
    out = rgb.copy()
    out[~mask] = np.round(out[mask].mean(0)).astype(np.uint8)
    return Image.fromarray(out)


def preprocess(image, size, device):
    w, h = image.size
    s = size / max(w, h)
    wh = (max(1, round(w*s)), max(1, round(h*s)))
    arr = np.array(image.resize(wh, Image.Resampling.BILINEAR)).astype(np.float32) / 255
    t = torch.from_numpy(arr).permute(2, 0, 1)
    t = (t - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
    return F.pad(t, (0, size-wh[0], 0, size-wh[1])).to(device), wh


def sample_source(mask, target, margin):
    if target <= 0 or margin < 0:
        raise ValueError('Need positive sample target and nonnegative margin')
    inside = mask & (distance_transform_edt(mask) >= margin)
    y, x = np.where(inside)
    if len(x) == 0:
        return np.empty((0, 2), dtype=np.int64)
    step = max(1, int(np.sqrt(len(x) / target)))
    keep = (x % step == step//2) & (y % step == step//2)
    pts = np.c_[x[keep], y[keep]]
    # Raster grid spans all regions; deterministic thinning keeps memory bounded.
    if len(pts) > target:
        pts = pts[np.linspace(0, len(pts)-1, target).astype(int)]
    return pts


@torch.inference_mode()
def match_pair(model, source, target, source_xy, config, target_valid_fn=None):
    device = next(model.parameters()).device
    by_source, scale_meta = {}, []
    for resolution in config.scales:
        a, awh = preprocess(source, resolution, device)
        b, bwh = preprocess(target, resolution, device)
        samples = torch.stack([a, b])[None]
        fmaps = model.forward_backbone(samples)
        source_pad = resize_xy(source_xy, source.size, awh).astype(np.float32)
        predictions, backwards = [], []
        for start in range(0, len(source_xy), config.prediction_chunk):
            points = torch.as_tensor(source_pad[start:start+config.prediction_chunk], device=device)[None]
            logits = model.sample_descriptors_w_sim(fmaps, points, (resolution, resolution))
            prediction = model.predict_from_logits(logits, (resolution, resolution))
            reverse_logits = model.sample_descriptors_w_sim(fmaps.flip(1), prediction, (resolution, resolution))
            backward = model.predict_from_logits(reverse_logits, (resolution, resolution))
            predictions.append(prediction[0].cpu().numpy()); backwards.append(backward[0].cpu().numpy())
        pred, back = np.concatenate(predictions), np.concatenate(backwards)
        error = np.linalg.norm(back-source_pad, axis=1)
        normalized = error / resolution
        valid = np.isfinite(pred).all(1) & np.isfinite(back).all(1) & (normalized < config.cycle_ratio)
        valid &= (pred >= 0).all(1) & (pred <= np.asarray(bwh)-1).all(1)
        valid &= (back >= 0).all(1) & (back <= np.asarray(awh)-1).all(1)
        target_xy = resize_xy(pred, bwh, target.size)
        cycle_padding_count = int(valid.sum())
        if target_valid_fn is not None:
            valid &= target_valid_fn(target_xy)
        for index in np.flatnonzero(valid):
            item = dict(source_index=int(index), target_xy=target_xy[index].tolist(),
                        scale=int(resolution), cycle_error_pixels=float(error[index]),
                        cycle_error_normalized=float(normalized[index]))
            if index not in by_source or normalized[index] < by_source[index]['cycle_error_normalized']:
                by_source[index] = item
        scale_meta.append(dict(scale=resolution, sampled=len(source_xy), cycle_and_padding_kept=cycle_padding_count,
                               after_capture_validity_kept=int(valid.sum()),
                               source_resized_size=list(awh), target_resized_size=list(bwh)))
        del fmaps, samples, logits, reverse_logits
    return sorted(by_source.values(), key=lambda r: r['cycle_error_normalized']), scale_meta


def surface_query_pixels(canonical_points, transform, camera, render_size):
    """Project raster-interpolated surface points for geometrically matched 2-D queries.

    Coverage of extremely small triangles may select a pixel whose interpolated
    point is slightly displaced from its exact centre. Preserve that point and
    query MARCO at its true floating projection, keeping sample indices separate.
    """
    points = np.asarray(canonical_points, dtype=np.float64)
    object_to_camera = np.linalg.inv(np.asarray(camera['camera_to_world'])) @ transform
    camera_points = points @ object_to_camera[:3, :3].T + object_to_camera[:3, 3]
    if not np.isfinite(camera_points).all() or (camera_points[:,2] <= 0).any():
        raise ValueError('Source surface points must be finite and in front of capture camera')
    uvw = camera_points @ np.asarray(camera['K']).T
    native = uvw[:,:2]/uvw[:,2:3]
    return resize_xy(native, [camera['width'],camera['height']], render_size)


@torch.inference_mode()
def object_correspondences(model, renderer, data, output, config=None):
    config = config or MatchingConfig()
    if not config.scales or any(s <= 0 or s % 14 for s in config.scales):
        raise ValueError('MARCO scales must be positive multiples of patch size 14')
    output = resolve_path(output); output.mkdir(parents=True, exist_ok=True)
    all_points, views = [], []
    for frame in data.frames:
        fid = frame['frame_id']
        result = renderer.render(data.initial_transform, frame['camera'], width=config.render_width)
        rendered = {k: result[k].detach().cpu().numpy() for k in ['rgb', 'alpha', 'valid', 'canonical_xyz']}
        fg = rendered['valid'] & (rendered['alpha'] > .99)
        xy = sample_source(fg, config.sample_target, config.source_boundary_margin)
        view = dict(frame_id=fid, source_samples=len(xy), status='no_source_points', points=0)
        if not len(xy):
            views.append(view); continue
        render_rgb = np.uint8(np.clip(rendered['rgb']*255, 0, 255))
        src_roi = roi_bounds(fg, config.roi_padding)
        dst_roi = roi_bounds(frame['mask'], config.roi_padding)
        source = foreground_image(render_rgb, fg).crop(src_roi)
        target = foreground_image(frame['rgb'], frame['mask']).crop(dst_roi)
        source.save(output / f'{fid:06d}_render_roi.png')
        target.save(output / f'{fid:06d}_capture_roi.png')
        source_surface = surface_query_pixels(rendered['canonical_xyz'][xy[:,1],xy[:,0]],
            data.initial_transform, frame['camera'], [fg.shape[1],fg.shape[0]])
        def valid_capture_crop(points):
            full = np.asarray(points)+dst_roi[:2]
            sensor = sample_sensor(frame, full)
            safe = np.floor(np.nan_to_num(full, nan=0., posinf=0., neginf=0.)+.5).astype(int)
            safe = np.clip(safe, [0,0], [frame['camera']['width']-1, frame['camera']['height']-1])
            return sensor['valid'] & frame['mask'][safe[:,1], safe[:,0]]
        matches, scales = match_pair(model, source, target, source_surface-np.array(src_roi[:2]), config,
                                     target_valid_fn=valid_capture_crop)
        view.update(source_roi=src_roi, capture_roi=dst_roi, scales=scales, after_multiscale_validity=len(matches),
                    render_width=config.render_width, status='no_valid_depth_matches')
        if matches:
            capture_xy = np.asarray([m['target_xy'] for m in matches]) + dst_roi[:2]
            sensor = sample_sensor(frame, capture_xy)
            capture_ij = np.floor(capture_xy+.5).astype(int)
            height, width = frame['mask'].shape
            inside = (capture_ij >= 0).all(1) & (capture_ij < [width, height]).all(1)
            safe = np.clip(capture_ij, [0, 0], [width-1, height-1])
            inside &= frame['mask'][safe[:, 1], safe[:, 0]] & sensor['valid']
            mask_distance = distance_transform_edt(frame['mask'])
            seen_native, kept = set(), []
            for i in np.flatnonzero(inside):
                # Avoid counting repeated upsampled measurements as independent sensor samples.
                native_key = tuple(sensor['native_xy'][i])
                if native_key in seen_native:
                    continue
                seen_native.add(native_key)
                m = matches[i]; u, v = xy[m['source_index']]
                point = dict(frame_id=fid, source_xy=source_surface[m['source_index']].tolist(),
                             source_sample_xy=[int(u), int(v)],
                             source_raster_correction_px=float(np.linalg.norm(source_surface[m['source_index']]-[u,v])),
                             capture_xy=capture_xy[i].tolist(),
                             canonical_xyz=rendered['canonical_xyz'][v, u].tolist(), world_xyz=sensor['world'][i].tolist(),
                             sensor_depth_m=float(sensor['depth'][i]), sensor_confidence=int(sensor['confidence'][i]),
                             sensor_native_xy=list(map(int, native_key)),
                             capture_mask_distance_px=float(mask_distance[safe[i, 1], safe[i, 0]]),
                             weight=float(np.exp(-m['cycle_error_normalized']/config.cycle_ratio)), **m)
                kept.append(point)
                if len(kept) >= config.topk:
                    break
            all_points.extend(kept)
            view.update(after_mask_and_valid_depth=int(inside.sum()), points=len(kept),
                        status='ok' if len(kept) >= 3 else 'insufficient_correspondences')
            draw_matches(source, target, kept, src_roi, dst_roi, output / f'{fid:06d}_matches.jpg')
        views.append(view)
        print(f'MARCO frame {fid}: {view["status"]}, {view["points"]} unique native depth samples', flush=True)
    return dict(config=asdict(config), points=all_points, views=views,
                status='ok' if len(all_points) >= 3 else 'insufficient_correspondences',
                quality='cycle consistency is a heuristic match weight, not calibrated confidence; sensor confidence is diagnostic only',
                canonical_source='perspective-correct raster interpolation of unchanged GLB vertices at source integer pixel centres',
                world_target='native uint16 sensor Z/1000, floating RGB ray via capture K, then capture camera_to_world')


def draw_matches(source, target, points, src_roi, dst_roi, path):
    # Display crops at their native sizes; exact crop origins also live in JSON.
    image = Image.new('RGB', (source.width+target.width, max(source.height, target.height)), '#16191f')
    image.paste(source, (0, 0)); image.paste(target, (source.width, 0))
    draw = ImageDraw.Draw(image)
    for index in np.linspace(0, max(0, len(points)-1), min(60, len(points))).astype(int):
        point = points[index]
        a = np.asarray(point['source_xy'])-src_roi[:2]
        b = np.asarray(point['capture_xy'])-dst_roi[:2]+[source.width, 0]
        color = (80+int(index*73)%176, 80+int(index*37)%176, 80+int(index*19)%176)
        draw.line([tuple(a), tuple(b)], fill=color, width=1)
        for p in [a, b]:
            draw.ellipse((p[0]-2, p[1]-2, p[0]+2, p[1]+2), fill=color)
    image.save(path, quality=92)
