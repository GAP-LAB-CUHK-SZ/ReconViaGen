"""Matched photographic crops for the existing room-review agent call."""
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def review_boards(inventory, cameras, photo_path, render_path, directory):
    """Inventory bounds and OpenCV camera poses must share the room coordinate system."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    views = [c for c in cameras if photo_path(c['frame']).is_file() and render_path(c['frame']).is_file()]
    categories = {'desk', 'table', 'dining table', 'coffee table', 'cabinet', 'storage cabinet',
                  'wardrobe', 'bookshelf', 'shelf', 'chair', 'office chair', 'sofa', 'monitor', 'printer'}
    rows, coverage = [], {}
    for tag, label, center, extent in inventory:
        if label not in categories and max(extent) < .75:
            continue
        points = np.asarray(center) + np.asarray(list(product([-.5, .5], repeat=3))) * extent
        candidates = []
        for c in views:
            frame, width, height = c['frame'], c['width'], c['height']
            pose = np.asarray(c['c2w'])
            points_cam = (points - pose[:3, 3]) @ pose[:3, :3]
            if points_cam[:, 2].min() <= .05:
                continue
            uvw = points_cam @ np.asarray(c['K']).T
            xy = uvw[:, :2] / uvw[:, 2:]
            lo, hi = xy.min(0), xy.max(0)
            span = hi - lo
            clip = np.maximum(0, np.minimum(hi, [width, height]) - np.maximum(lo, 0))
            area = float(clip.prod())
            if area < 36:
                continue
            padding = .18 * span + 3
            crop = np.r_[np.maximum(lo - padding, 0), np.minimum(hi + padding, [width, height])].astype(int)
            quality = np.sqrt(area) * area / max(1, span.prod())
            direction = np.asarray(center) - pose[:3, 3]
            candidates.append((quality, direction / np.linalg.norm(direction), tuple(crop), c))
        selected = []
        if candidates:
            best = max(candidates, key=lambda r: r[0])
            selected.append(best)
            other = [r for r in candidates if r[3]['frame'] != best[3]['frame']]
            if other:
                def score(record):
                    separation = np.arccos(np.clip(record[1] @ best[1], -1, 1))
                    return record[0] * min(1, separation / .65)
                selected.append(max(other, key=score))
        coverage[tag] = [r[3]['frame'] for r in selected]
        rows.append((tag, label, selected))
    rows.sort(key=lambda r: (r[1] not in {'table', 'desk', 'dining table', 'coffee table'}, r[0]))
    paths = []
    for start in range(0, len(rows), 7):
        group = rows[start:start + 7]
        board = Image.new('RGB', (760, 138 * len(group)), '#181c20')
        draw = ImageDraw.Draw(board)
        for j, (tag, label, selected) in enumerate(group):
            top = j * 138
            draw.text((3, top), f'{tag} {label}', fill='white')
            for i, (_, _, crop, cam) in enumerate(selected):
                frame = cam['frame']
                for k, path in enumerate((photo_path(frame), render_path(frame))):
                    with Image.open(path) as im:
                        tile = im.convert('RGB').resize((cam['width'], cam['height'])).crop(crop)
                        tile.thumbnail((184, 102))
                        x = (2*i+k)*190
                        board.paste(tile, (x, top+17))
                        draw.text((x, top+120), f'{frame} '+('DSLR' if k == 0 else 'scene'), fill='white')
        path = directory / f'large-review-{start//7}.jpg'
        board.save(path, quality=84)
        paths.append(path)
    return paths, coverage
