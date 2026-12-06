"""CPU-only object-local focus gate. Does not move frames across the fit/test split.

Low focus is a quality warning, not proof of optical blur: textureless objects
can also fail. Never fill missing views with rejected images.
"""
import cv2
import numpy as np

VERSION = 1
POLICY = dict(version=VERSION, min_mask_pixels=64, min_box_side=16,
              min_laplacian_variance=25.0, min_relative_focus=0.15)


def measure(rgb, mask):
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    area = int(mask.sum())
    if not area:
        return dict(area=0, laplacian_variance=0., usable=False, reason='empty_mask')
    h, w = int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1
    # Erode the mask: background texture and the segmentation outline must not
    # make an otherwise blurred object appear sharp.
    y0, y1 = max(0, int(ys.min())-2), min(mask.shape[0], int(ys.max())+3)
    x0, x1 = max(0, int(xs.min())-2), min(mask.shape[1], int(xs.max())+3)
    gray = cv2.cvtColor(np.asarray(rgb)[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    inner = cv2.erode(mask[y0:y1, x0:x1].astype(np.uint8), np.ones((3, 3), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    focus = float(cv2.Laplacian(gray, cv2.CV_32F)[inner].var()) if inner.any() else 0.
    reason = ('object_too_small' if area < POLICY['min_mask_pixels'] or min(h, w) < POLICY['min_box_side']
              else 'insufficient_interior' if int(inner.sum()) < 16
              else 'low_focus_or_texture' if focus < POLICY['min_laplacian_variance'] else '')
    return dict(area=area, box_width=w, box_height=h, laplacian_variance=focus,
                usable=not reason, reason=reason)


def choose(rgbs, masks):
    stats = [measure(rgb, mask) for rgb, mask in zip(rgbs, masks)]
    best = max((s['laplacian_variance'] for s in stats if s['usable']), default=0.)
    for s in stats:
        s['relative_focus'] = s['laplacian_variance'] / best if best else 0.
        if s['usable'] and s['relative_focus'] < POLICY['min_relative_focus']:
            s.update(usable=False, reason='blurred_relative_to_other_views')
    # Focus first; mask area breaks ties. No blurry-area winner can be anchor.
    indices = sorted((i for i, s in enumerate(stats) if s['usable']),
                     key=lambda i: (-stats[i]['laplacian_variance'], -stats[i]['area']))
    return indices, stats


def select_frames(frames, minimum=2):
    indices, stats = choose([f['rgb'] for f in frames], [f['mask'] for f in frames])
    if len(indices) < minimum:
        raise ValueError(f'needs_clear_frames: {len(indices)}/{len(frames)} pass focus policy v{VERSION}; need {minimum}')
    return [frames[i] for i in indices], stats
