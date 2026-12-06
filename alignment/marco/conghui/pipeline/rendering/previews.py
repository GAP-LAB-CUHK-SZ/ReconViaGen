"""Existing capture/render/overlay WebP previews and raw silhouette IoU.

No data paths or dataset dispatch. The caller owns renderer, frames and output.
"""
import numpy as np
from PIL import Image


def render_width_for_frame(frame):
    """Choose an aspect-preserving half-resolution grid for one capture frame."""
    width, height = int(frame['camera']['width']), int(frame['camera']['height'])
    candidate = max(1, width // 2)
    if candidate * height % width:
        candidates = sorted(range(max(1, candidate - 32), candidate + 33),
                            key=lambda value: (abs(value - candidate), value))
        candidate = next((value for value in candidates if value * height % width == 0), None)
    if candidate is None:
        raise ValueError(f'Cannot derive integer aspect-preserving render size from {width}x{height}')
    return candidate


def render_assets(renderer, data, transform, output, width=1024):
    import cv2
    output.mkdir(parents=True, exist_ok=True)
    assets = []
    for frame in data.frames:
        fid = int(frame['frame_id'])
        rendered = renderer.render(transform, frame['camera'], width=width)
        render_rgb = np.uint8(np.clip(rendered['rgb'].detach().cpu().numpy() * 255, 0, 255))
        alpha = np.clip(rendered['alpha'].detach().cpu().numpy(), 0, 1)
        native_rgb = frame['rgb']
        native_mask = frame['mask']
        capture_rgb = np.asarray(Image.fromarray(native_rgb).resize((width, rendered['rgb'].shape[0]), Image.Resampling.BILINEAR))
        capture_mask = np.asarray(Image.fromarray(np.uint8(native_mask) * 255).resize((width, rendered['rgb'].shape[0]), Image.Resampling.NEAREST)) > 0
        predicted = alpha > .5
        intersection = int((predicted & capture_mask).sum())
        union = int((predicted | capture_mask).sum())
        overlay = np.uint8(np.clip(capture_rgb * .42 + render_rgb * alpha[..., None] * .58, 0, 255))
        contours, _ = cv2.findContours(capture_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (35, 220, 90), 1)
        contours, _ = cv2.findContours(predicted.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (245, 65, 55), 1)
        names = {'capture': f'{fid:06d}_capture.webp', 'render': f'{fid:06d}_refined_render.webp',
                 'overlay': f'{fid:06d}_overlay.webp'}
        Image.fromarray(capture_rgb).save(output / names['capture'], format='WEBP', quality=82, method=6)
        Image.fromarray(render_rgb).save(output / names['render'], format='WEBP', quality=82, method=6)
        Image.fromarray(overlay).save(output / names['overlay'], format='WEBP', quality=86, method=6)
        assets.append(dict(frame_id=fid, native_size=[int(frame['camera']['width']), int(frame['camera']['height'])],
                           render_size=[int(width), int(rendered['rgb'].shape[0])], **names,
                           raw_iou=float(intersection / max(1, union)),
                           predicted_pixels=int(predicted.sum()), capture_mask_pixels=int(capture_mask.sum())))
    return assets


def render_assets_all_sizes(renderer, data, transform, output):
    """Render each frame at its own aspect-preserving half resolution."""
    from copy import copy
    assets = []
    for frame in data.frames:
        one = copy(data)
        one.frames = [frame]
        assets.extend(render_assets(renderer, one, transform, output,
                                                width=render_width_for_frame(frame)))
    return assets
