"""Independent MARCO adapter with capture-mask clipping on the render grid.

Only the source foreground eligibility changes.  The native capture ROI,
sensor eligibility, source sampling, MARCO network and cycle filters are the
same as marco_refine_v1.matching.  Preview compression never enters matching.
"""

from conghui.pipeline.paths import resolve_path
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch

from conghui.pipeline.input.object_data import sample_sensor
from conghui.pipeline.matching.marco import (
    MatchingConfig, foreground_image, match_pair, roi_bounds, sample_source,
    surface_query_pixels,
)


MODES = ('none', 'strict', 'dilated')


def source_masks(foreground, capture_mask, mode):
    """Return eligible source, resized capture mask and fixed dilation radius.

    The original capture mask is resized with PIL nearest to the *whole*
    render image before either endpoint is cropped.  Dilation is Euclidean
    and depends only on the resized capture mask, never the current pose.
    """
    if mode not in MODES:
        raise ValueError(f'Unknown source-mask policy: {mode!r}')
    foreground = np.asarray(foreground, dtype=bool)
    capture_mask = np.asarray(capture_mask, dtype=bool)
    if foreground.ndim != 2 or capture_mask.ndim != 2:
        raise ValueError('Foreground and capture mask must be two-dimensional')
    height, width = foreground.shape
    resized = np.asarray(Image.fromarray(capture_mask).resize(
        (width, height), Image.Resampling.NEAREST), dtype=bool)
    radius = 0
    if mode == 'none':
        used = foreground.copy()
    elif mode == 'strict':
        used = foreground & resized
    else:
        yy, xx = np.where(resized)
        if len(xx):
            radius = max(2, int(np.ceil(.02 * max(
                int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)))))
            allowed = distance_transform_edt(~resized) <= radius
        else:
            # scipy's EDT of an entirely true image must not invent dilation.
            radius = 2
            allowed = np.zeros_like(resized)
        used = foreground & allowed
    return used, resized, radius


def _preview(output, fid, render_rgb, full_fg, used_fg, capture_mask,
             source_roi, capture_roi, radius, mode):
    render_path = (output / f'{fid:06d}_full_render.webp').resolve()
    atlas_path = (output / f'{fid:06d}_mask_atlas.png').resolve()
    Image.fromarray(render_rgb).save(render_path, format='WEBP', quality=80, method=6)
    atlas = np.stack([full_fg, used_fg, capture_mask], axis=-1).astype(np.uint8) * 255
    Image.fromarray(atlas).save(atlas_path, optimize=True)
    background = (np.round(render_rgb[used_fg].mean(0)).astype(np.uint8).tolist()
                  if used_fg.any() else None)
    height, width = used_fg.shape
    return dict(render=str(render_path), mask_atlas=str(atlas_path), width=width,
                height=height, source_background_rgb=background,
                source_roi=source_roi, capture_roi=capture_roi,
                original_source_pixels=int(full_fg.sum()), used_source_pixels=int(used_fg.sum()),
                excluded_source_pixels=int((full_fg & ~used_fg).sum()),
                radius_px=radius, mode=mode,
                atlas_channels=dict(R='full_render_foreground', G='eligible_render_foreground',
                                    B='capture_mask_nearest_resized_to_render'),
                render_encoding='WEBP quality 80 diagnostic only; uncompressed RGB used by MARCO')


@torch.inference_mode()
def object_correspondences(model, renderer, data, output, config=None, mode='strict'):
    config = config or MatchingConfig()
    if mode not in MODES:
        raise ValueError(f'Unknown source-mask policy: {mode!r}')
    if not config.scales or any(s <= 0 or s % 14 for s in config.scales):
        raise ValueError('MARCO scales must be positive multiples of patch size 14')
    output = resolve_path(output)
    output.mkdir(parents=True, exist_ok=True)
    all_points, views = [], []
    for frame in data.frames:
        fid = frame['frame_id']
        result = renderer.render(data.initial_transform, frame['camera'], width=config.render_width)
        rendered = {k: result[k].detach().cpu().numpy()
                    for k in ['rgb', 'alpha', 'valid', 'canonical_xyz']}
        full_fg = rendered['valid'] & (rendered['alpha'] > .99)
        fg, resized_capture, radius = source_masks(full_fg, frame['mask'], mode)
        xy = sample_source(fg, config.sample_target, config.source_boundary_margin)
        render_rgb = np.uint8(np.clip(rendered['rgb'] * 255, 0, 255))
        src_roi = roi_bounds(fg, config.roi_padding) if fg.any() else None
        dst_roi = roi_bounds(frame['mask'], config.roi_padding) if frame['mask'].any() else None
        preview = _preview(output, fid, render_rgb, full_fg, fg, resized_capture,
                           src_roi, dst_roi, radius, mode)
        view = dict(frame_id=fid, source_samples=len(xy), status='no_source_points', points=0,
                    preview=preview, source_roi=src_roi, capture_roi=dst_roi,
                    render_width=config.render_width)
        if not len(xy) or dst_roi is None:
            if dst_roi is None:
                view['status'] = 'no_capture_foreground'
            views.append(view)
            print(f'MARCO frame {fid}: {view["status"]}, 0 unique native depth samples', flush=True)
            continue
        source = foreground_image(render_rgb, fg).crop(src_roi)
        target = foreground_image(frame['rgb'], frame['mask']).crop(dst_roi)
        source_surface = surface_query_pixels(rendered['canonical_xyz'][xy[:, 1], xy[:, 0]],
            data.initial_transform, frame['camera'], [fg.shape[1], fg.shape[0]])

        def valid_capture_crop(points):
            full = np.asarray(points) + dst_roi[:2]
            sensor = sample_sensor(frame, full)
            safe = np.floor(np.nan_to_num(full, nan=0., posinf=0., neginf=0.) + .5).astype(int)
            safe = np.clip(safe, [0, 0], [frame['camera']['width'] - 1, frame['camera']['height'] - 1])
            return sensor['valid'] & frame['mask'][safe[:, 1], safe[:, 0]]

        matches, scales = match_pair(model, source, target,
            source_surface - np.array(src_roi[:2]), config,
            target_valid_fn=valid_capture_crop)
        view.update(scales=scales, after_multiscale_validity=len(matches),
                    status='no_valid_depth_matches')
        if matches:
            capture_xy = np.asarray([m['target_xy'] for m in matches]) + dst_roi[:2]
            sensor = sample_sensor(frame, capture_xy)
            capture_ij = np.floor(capture_xy + .5).astype(int)
            height, width = frame['mask'].shape
            inside = (capture_ij >= 0).all(1) & (capture_ij < [width, height]).all(1)
            safe = np.clip(capture_ij, [0, 0], [width - 1, height - 1])
            inside &= frame['mask'][safe[:, 1], safe[:, 0]] & sensor['valid']
            mask_distance = distance_transform_edt(frame['mask'])
            seen_native, kept = set(), []
            for i in np.flatnonzero(inside):
                native_key = tuple(sensor['native_xy'][i])
                if native_key in seen_native:
                    continue
                seen_native.add(native_key)
                m = matches[i]
                u, v = xy[m['source_index']]
                point = dict(frame_id=fid, source_xy=source_surface[m['source_index']].tolist(),
                    source_sample_xy=[int(u), int(v)],
                    source_raster_correction_px=float(np.linalg.norm(source_surface[m['source_index']] - [u, v])),
                    capture_xy=capture_xy[i].tolist(),
                    canonical_xyz=rendered['canonical_xyz'][v, u].tolist(),
                    world_xyz=sensor['world'][i].tolist(),
                    sensor_depth_m=float(sensor['depth'][i]), sensor_confidence=int(sensor['confidence'][i]),
                    sensor_native_xy=list(map(int, native_key)),
                    capture_mask_distance_px=float(mask_distance[safe[i, 1], safe[i, 0]]),
                    weight=float(np.exp(-m['cycle_error_normalized'] / config.cycle_ratio)), **m)
                kept.append(point)
                if len(kept) >= config.topk:
                    break
            all_points.extend(kept)
            view.update(after_mask_and_valid_depth=int(inside.sum()), points=len(kept),
                        status='ok' if len(kept) >= 3 else 'insufficient_correspondences')
        views.append(view)
        print(f'MARCO frame {fid}: {view["status"]}, {view["points"]} unique native depth samples', flush=True)
    return dict(config=asdict(config), points=all_points, views=views,
        status='ok' if len(all_points) >= 3 else 'insufficient_correspondences',
        mask_policy=dict(mode=mode, resize='PIL nearest on whole render grid before independent ROIs',
            source_foreground='render valid & alpha > .99, intersect policy mask unless none',
            dilation='Euclidean distance <= max(2, ceil(.02 * max(resized capture bbox width,height)))',
            dilation_pose_independent=True, target_foreground='original native capture mask',
            source_boundary_margin=config.source_boundary_margin,
            matched_rgb='uncompressed uint8 render with eligible-foreground mean background fill',
            full_shape_evaluation=True),
        quality='cycle consistency is a heuristic match weight, not calibrated confidence; sensor confidence is diagnostic only',
        canonical_source='perspective-correct raster interpolation of unchanged GLB vertices at source integer pixel centres',
        world_target='native uint16 sensor Z/1000, floating RGB ray via capture K, then capture camera_to_world')
