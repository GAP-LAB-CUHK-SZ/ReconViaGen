"""Shared inverse of translation/scale targets; no model loading required."""
import numpy as np
import torch

from pointmap_normalization import compute_visible_extent


def normalized_visible_extent(batch, normalization):
    """Extent in the SSI frame, including the training-time 1.0 fallback."""
    pm = batch.get("rgb_pointmap")
    mask = batch.get("rgb_image_mask")
    if pm is None or mask is None:
        pm, mask = batch["point_map"], batch["mask"]
    factor = torch.as_tensor(normalization[:, 0, 0], device=pm.device,
                             dtype=pm.dtype).reshape(-1, 1, 1, 1, 1)
    # Scale before computing extent: its low-point-count fallback lives in SSI.
    return compute_visible_extent(pm * factor, mask).float().cpu().numpy()


def restore_scale_translation(scale, translation, *, translation_norm="scene",
                              scale_norm="scene", visible_extent=None):
    """Restore linear scale and translation to the scene-normalized frame.

    Inputs have shape (..., 3); visible_extent has matching leading dimensions.
    Training divides translation by the original scale BEFORE normalizing scale.
    Decoding must therefore restore scale first, then restore translation.
    """
    if translation_norm not in ("scene", "object") or scale_norm not in ("scene", "visible"):
        raise ValueError("Unknown pose target normalization")
    scale = np.array(scale, copy=True)
    translation = np.array(translation, copy=True)
    if scale_norm == "visible":
        if visible_extent is None:
            raise ValueError("visible scale normalization requires visible_extent")
        extent = np.asarray(visible_extent)
        if not np.all(np.isfinite(extent) & (extent > 0)):
            raise ValueError("visible_extent must be finite and positive")
        scale = scale * np.expand_dims(extent, -1)
    if translation_norm == "object":
        translation = translation * scale.mean(axis=-1, keepdims=True)
    return scale, translation
