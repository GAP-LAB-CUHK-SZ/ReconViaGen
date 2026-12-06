"""Differentiable, opaque vertex-color rendering in capture camera coordinates.

Coordinate provenance
---------------------
``vertices`` are the ORIGINAL ``canonical.glb`` vertices.  No normalization,
factor of two, export rotation, or object-centering transform is applied here.
``object_to_world`` is a column-vector transform, e.g. ``object_to_world`` in
``runs/sensor_depth_generation_v1/<scene>/<object>/pose_verified_v2/pose_projection.json``.
That saved transform already includes the GLB export and model-pose conventions.
``camera`` is a camera dict copied from the baseline ``input.json``: its K and
camera_to_world come from Step3/capture odometry, in OpenCV x-right/y-down/z-forward.
The only composition here is ``inverse(camera_to_world) @ object_to_world``.

OpenCV integer coordinates denote pixel CENTERS.  nvdiffrast raster coordinates
have the origin at the bottom left and centers at half integers.  Consequently
clip projection includes a half-pixel offset, and raster outputs are flipped
vertically exactly once.  Standard image resize (PIL/OpenCV or torch with
align_corners=False) uses K' = S @ K with S's translation (scale - 1) / 2.
This differs intentionally from Capture.intrinsic's direct scaling for its
depth-ray sampling policy; use scale_camera with conventionally resized RGB.

RGB is unlit vertex color, composited over black by default.  Textures,
transparent materials, lighting, and lens distortion are not supported.
Depth is camera Z in the world transform's units (capture metres), not ray
length or NDC depth.  canonical_xyz and depth use perspective-correct sample
centers, without edge antialiasing; valid marks those samples.  Background
depth/XYZ are zero.  Alpha and RGB ARE antialiased and differentiable through
silhouette motion, including fractional coverage outside valid sample centers.

Projection helpers work on CPU.  nvdiffrast is imported and its CUDA context
created only on the first render(), so importing this module does not use GPU.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def _floating(value: Any, *, device=None, dtype=None) -> torch.Tensor:
    # Pass dtype at construction so a Python list requested as float64 never
    # takes an intermediate float32 rounding step. Tensor gradients are kept.
    value = torch.as_tensor(value, device=device, dtype=dtype)
    if dtype is not None:
        return value
    return value if value.is_floating_point() else value.to(torch.float32)


def scale_camera(camera: Mapping[str, Any], width: int | None = None,
                 *, device=None, dtype=None) -> dict[str, Any]:
    """Return camera metadata with K for a standard, aspect-preserving resize.

    Integer pixel centers map as u' = s * (u + 0.5) - 0.5.  Requested width
    must produce an integer height at exactly the original aspect ratio; for
    a 1920x1440 capture this means a width divisible by four.  Camera extrinsics
    and all other metadata are unchanged.  K is a tensor and retains gradients.
    """
    old_w, old_h = int(camera['width']), int(camera['height'])
    if old_w <= 0 or old_h <= 0:
        raise ValueError('Camera dimensions must be positive')
    if width is None:
        width = old_w
    if isinstance(width, bool) or int(width) != width or width <= 0:
        raise ValueError('Render width must be a positive integer')
    width = int(width)
    if width * old_h % old_w:
        raise ValueError('Render width must preserve aspect ratio with an integer height')
    height = width * old_h // old_w
    K = _floating(camera['K'], device=device, dtype=dtype)
    if K.shape != (3, 3):
        raise ValueError('Camera K must have shape (3, 3)')
    s = width / old_w
    S = K.new_tensor([[s, 0, (s - 1) / 2], [0, s, (s - 1) / 2], [0, 0, 1]])
    return {**camera, 'K': S @ K, 'width': width, 'height': height}


def opencv_to_clip(K: Any, width: int, height: int,
                   near: float = 0.01, far: float = 1000.0) -> torch.Tensor:
    """Column-vector OpenCV camera -> nvdiffrast homogeneous clip matrix.

    clip.w = Z > 0, near/far map to NDC z=-1/+1.  After the output vertical
    flip, a projection at OpenCV (u,v) lands at output index (v,u).  Supports
    skew in the first two K rows; K's homogeneous last row must be [0,0,1].
    """
    if width <= 0 or height <= 0 or not 0 < near < far:
        raise ValueError('Need positive dimensions and 0 < near < far')
    K = _floating(K)
    if K.shape != (3, 3):
        raise ValueError('Camera K must have shape (3, 3)')
    if not torch.allclose(K[2], K.new_tensor([0., 0., 1.])):
        raise ValueError('Camera K must have homogeneous last row [0, 0, 1]')
    # stack rather than torch.tensor([...]) preserves derivatives of K.
    zero, one = K.new_zeros(()), K.new_ones(())
    return torch.stack([
        torch.stack([2 * K[0, 0] / width, 2 * K[0, 1] / width,
                     2 * (K[0, 2] + 0.5) / width - 1, zero]),
        torch.stack([-2 * K[1, 0] / height, -2 * K[1, 1] / height,
                     1 - 2 * (K[1, 2] + 0.5) / height, zero]),
        torch.stack([zero, zero, one * ((far + near) / (far - near)),
                     one * (-2 * far * near / (far - near))]),
        torch.stack([zero, zero, one, zero]),
    ])


def homogeneous(points: torch.Tensor) -> torch.Tensor:
    """Append a homogeneous one without changing point coordinates."""
    return torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)


def project_camera_points(points: Any, K: Any) -> torch.Tensor:
    """Project camera XYZ to integer-center OpenCV pixels, without clipping."""
    points = _floating(points)
    K = _floating(K, device=points.device, dtype=points.dtype)
    image = points @ K.T
    return image[..., :2] / image[..., 2:3]


def unproject_pixels(pixels: Any, depth: Any, K: Any) -> torch.Tensor:
    """OpenCV pixels and camera-Z depth -> camera XYZ (no half-pixel addition)."""
    pixels = _floating(pixels)
    K = _floating(K, device=pixels.device, dtype=pixels.dtype)
    depth = _floating(depth, device=pixels.device, dtype=pixels.dtype)
    rays = homogeneous(pixels) @ torch.linalg.inv(K).T
    return rays / rays[..., 2:3] * depth[..., None]


class MeshRenderer:
    """Reusable nvdiffrast CUDA renderer for one fixed triangle mesh.

    Construction with device='cpu' is permitted for geometry validation; actual
    rendering requires CUDA.  Floating colors must lie in [0,1], or supply uint8
    colors in [0,255].  An optional fourth channel must be completely opaque.
    """

    def __init__(self, vertices: Any, faces: Any, colors: Any = None,
                 device: str | torch.device = 'cuda', *, near: float = 0.01,
                 far: float = 1000.0, background=(0., 0., 0.)):
        self.device = torch.device(device)
        self.vertices = _floating(vertices, device=self.device, dtype=torch.float32).contiguous()
        # Resolve an unindexed 'cuda' now, so a later current-device change does
        # not place camera tensors or the raster context on a different GPU.
        self.device = self.vertices.device
        faces_input = torch.as_tensor(faces, device=self.device)
        if faces_input.is_floating_point() or faces_input.is_complex() or faces_input.dtype == torch.bool:
            raise ValueError('Triangle indices must be integers')
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or not len(self.vertices):
            raise ValueError('Vertices must have nonempty shape (N, 3)')
        if faces_input.ndim != 2 or faces_input.shape[1] != 3 or not len(faces_input):
            raise ValueError('Faces must have nonempty shape (F, 3)')
        if not torch.isfinite(self.vertices).all():
            raise ValueError('Vertices must be finite')
        if faces_input.min() < 0 or faces_input.max() >= len(self.vertices):
            raise ValueError('Triangle index is outside the vertex array')
        self.faces = faces_input.to(torch.int32).contiguous()
        if not 0 < near < far:
            raise ValueError('Need 0 < near < far')
        self.near, self.far = float(near), float(far)
        if colors is None:
            self.colors = torch.full_like(self.vertices, 0.7)
        else:
            color_input = torch.as_tensor(colors, device=self.device)
            if color_input.ndim != 2 or color_input.shape[0] != len(self.vertices) or color_input.shape[1] not in (3, 4):
                raise ValueError('Colors must have shape (N, 3) or (N, 4)')
            color = color_input.to(torch.float32)
            if color_input.dtype == torch.uint8:
                color = color / 255
            if not torch.isfinite(color).all() or (color < 0).any() or (color > 1).any():
                raise ValueError('Use float colors in [0,1] or uint8 colors in [0,255]')
            if color.shape[1] == 4 and not torch.all(color[:, 3] == 1):
                raise ValueError('Transparent vertex colors are not supported')
            self.colors = color[:, :3].contiguous()
        self.background = _floating(background, device=self.device, dtype=torch.float32)
        if self.background.shape != (3,) or not torch.isfinite(self.background).all():
            raise ValueError('Background must be a finite RGB triple')
        self._dr = self._context = self._topology_hash = None

    def render(self, object_to_world: Any, camera: Mapping[str, Any],
               width: int | None = None, *, return_raster_info: bool = False) -> dict[str, torch.Tensor]:
        """Return top-left-origin rgb/alpha/depth/canonical_xyz/valid tensors.

        Returned K, world_to_camera, and clip_from_camera are the exact matrices
        used, available for provenance records.  The renderer does not compute
        a pose from model quaternions and never modifies the input transform.
        return_raster_info adds zero-based triangle_id (background -1) and
        perspective-correct barycentric weights in faces[:,0:3] vertex order.
        These expose the actual CUDA raster result for dense-mesh diagnostics.
        """
        if self.device.type != 'cuda':
            raise RuntimeError('MeshRenderer.render requires a CUDA device')
        if self._context is None:
            import nvdiffrast.torch as dr
            self._dr = dr
            self._context = dr.RasterizeCudaContext(device=self.device)
            self._topology_hash = dr.antialias_construct_topology_hash(self.faces)
        dr = self._dr
        scaled = scale_camera(camera, width, device=self.device, dtype=torch.float32)
        K, width, height = scaled['K'], scaled['width'], scaled['height']
        c2w = _floating(camera['camera_to_world'], device=self.device, dtype=torch.float32)
        transform = _floating(object_to_world, device=self.device, dtype=torch.float32)
        if c2w.shape != (4, 4) or transform.shape != (4, 4):
            raise ValueError('Camera and object transforms must have shape (4, 4)')
        w2c = torch.linalg.inv(c2w)
        camera_vertices = homogeneous(self.vertices) @ (w2c @ transform).T
        projection = opencv_to_clip(K, width, height, self.near, self.far)
        clip = (camera_vertices @ projection.T)[None].contiguous()
        rast, _ = dr.rasterize(self._context, clip, self.faces,
                               resolution=(height, width), grad_db=False)
        attrs = torch.cat([self.colors, self.vertices, camera_vertices[:, 2:3]], dim=-1)
        interpolated, _ = dr.interpolate(attrs[None].contiguous(), rast, self.faces)
        foreground = rast[..., 3:4] > 0
        rgba = torch.cat([interpolated[..., :3], foreground.to(torch.float32)], dim=-1)
        rgba = dr.antialias(rgba.contiguous(), rast, clip, self.faces,
                            topology_hash=self._topology_hash)
        # nvdiffrast's row zero is bottom; public tensors' row zero is top.
        rgba = rgba[0].flip(0)
        interpolated = interpolated[0].flip(0)
        valid = foreground[0, ..., 0].flip(0)
        depth = interpolated[..., 6]
        valid = valid & torch.isfinite(depth) & (depth > 0)
        alpha = rgba[..., 3]
        result = {
            'rgb': rgba[..., :3] + (1 - alpha[..., None]) * self.background,
            'alpha': alpha,
            'depth': torch.where(valid, depth, torch.zeros_like(depth)),
            'canonical_xyz': torch.where(valid[..., None], interpolated[..., 3:6],
                                         torch.zeros_like(interpolated[..., 3:6])),
            'valid': valid,
            'K': K,
            'world_to_camera': w2c,
            'clip_from_camera': projection,
        }
        if return_raster_info:
            top_rast = rast[0].flip(0)
            triangle_id = top_rast[..., 3].to(torch.int64) - 1
            barycentric = torch.cat([top_rast[..., :2], 1 - top_rast[..., :2].sum(-1, keepdim=True)], dim=-1)
            result['triangle_id'] = torch.where(valid, triangle_id, torch.full_like(triangle_id, -1))
            result['barycentric'] = torch.where(valid[..., None], barycentric, torch.zeros_like(barycentric))
        return result
