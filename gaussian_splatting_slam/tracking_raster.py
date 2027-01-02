"""Fused RGB and metric-depth compositing for camera tracking and joint mapping."""

import math
import os
from functools import lru_cache

import torch
from gsplat.utils import compute_cumulative_intersects, map_gaussian_to_intersects

from .view_cache import cached_view_value


def _read_pinhole(fx, fy, cx, cy, height, width):
    fields = torch.stack([x.double().view(()) for x in (fx, fy, cx, cy)])
    size = torch.stack([x.view(()) for x in (height, width)])
    return (*fields.tolist(), *map(int, size.tolist()))


def pinhole(view):
    """Read calibration again after a resize, replacement or in-place update."""
    inputs = (view.fx, view.fy, view.cx, view.cy, view.height, view.width)
    return cached_view_value(vars(view), "_pinhole", inputs, _read_pinhole)


@lru_cache(maxsize=16)
def constants(values, device):
    """Keep small constant tensors on the device instead of sending them for every view."""
    return torch.tensor(values, dtype=torch.float32, device=device)


@lru_cache(maxsize=16)
def projection(fx, fy, height, width, device):
    from nerfstudio.models.splatfacto import projection_matrix

    fov = 2 * math.atan(width / (2 * fx)), 2 * math.atan(height / (2 * fy))
    return projection_matrix(0.001, 1000, *fov, device)


def _filter_tiles():
    return "tiles" in os.getenv("SPLAT_EXPERIMENTS", "").split(",")


def _raster_backend():
    """Select warp filtering independently of pre-sort tile filtering."""
    import _splatslam_rgbd as cuda

    return cuda.subtiles if "subtiles" in os.getenv("SPLAT_EXPERIMENTS", "").split(",") else cuda


def _bins(xy, sort_depth, radii, hits, height, width, conics=None, opacity=None):
    nx, ny = (width + 15) // 16, (height + 15) // 16
    if opacity is not None and _filter_tiles():
        import _splatslam_rgbd as cuda

        keys, ids = cuda.filtered_intersections(
            height, width, xy, sort_depth, radii, hits, conics, opacity
        )
        if not keys.numel():
            return None, None
    else:
        count, offsets = compute_cumulative_intersects(hits) if len(hits) else (0, None)
        if not count:
            return None, None
        keys, ids = map_gaussian_to_intersects(
            len(xy), count, xy, sort_depth, radii, offsets, (nx, ny, 1)
        )
    keys, permutation = torch.sort(keys.view(-1), stable=True)
    ids = ids.view(-1).gather(0, permutation)
    # Index ALL image tiles, including empty tiles and a singleton at
    # the end. The high 32 bits of each key contain the tile index.
    edges = torch.arange(nx * ny + 1, device=xy.device, dtype=torch.int64) << 32
    bounds = torch.searchsorted(keys, edges, out_int32=True)
    bins = torch.stack((bounds[:-1], bounds[1:]), dim=1)
    return ids, bins


def _project_tiles(model, camera, near_plane):
    from gsplat.project_gaussians import project_gaussians

    xyz = model.means
    c2w = camera.camera_to_worlds[0, :3]
    fx, fy, cx, cy, h, w = pinhole(camera)
    view = torch.eye(4, device=xyz.device)
    view[:3, :3] = (c2w[:, :3] * constants((1, -1, -1), xyz.device)).T
    view[:3, 3] = -view[:3, :3] @ c2w[:, 3]
    xy, z, radii, conics, hits, _ = project_gaussians(
        xyz,
        model.scales.exp(),
        1,
        torch.nn.functional.normalize(model.quats),
        view[:3],
        projection(fx, fy, h, w, xyz.device) @ view,
        fx,
        fy,
        cx,
        cy,
        h,
        w,
        ((w + 15) // 16, (h + 15) // 16, 1),
        clip_thresh=near_plane,
    )
    opacity = model.opacities.sigmoid() if _filter_tiles() else None
    ids, bins = _bins(xy, z, radii, hits, h, w, conics, opacity)
    return h, w, ids, bins, xy, z, conics


def mapping_rgb(model, center):
    """Use the same radiance for joint refinement and residual-guided insertion."""
    modes = os.getenv("SPLAT_EXPERIMENTS", "").split(",")
    if "selective-sh" in modes or "quadratic-sh" in modes or "adaptive-sh" in modes:
        from .color_solve import directional_rgb

        return directional_rgb(
            model, center, quadratic="quadratic-sh" in modes, adaptive="adaptive-sh" in modes
        )
    return (model.features_dc * 0.28209479177387814 + 0.5).clamp_min(0)


@torch.no_grad()
def raster_evidence(model, camera, near_plane, *, rgb=False):
    """Return keyframe alpha, normalized axial depth and per-Gaussian visible mass."""
    h, w, ids, bins, xy, z, conics = _project_tiles(model, camera, near_plane)
    if ids is None:
        empty = xy.new_zeros(h, w), xy.new_zeros(h, w), xy.new_zeros(len(xy))
        return (*empty, xy.new_zeros(h, w, 3), xy, z) if rgb else empty
    features = xy.new_zeros(len(xy), 4)
    if rgb:
        features[:, :3] = mapping_rgb(model, camera.camera_to_worlds[0, :3, 3])
    features[:, 3] = z.view(-1)
    image, trans, mass = _raster_backend().evidence(
        h, w, ids, bins, xy, conics, features, model.opacities.sigmoid()
    )
    alpha = 1 - trans
    evidence = alpha, image[..., 3] / alpha.clamp_min(1e-5), mass
    return (*evidence, image[..., :3], xy, z) if rgb else evidence


@torch.no_grad()
def raster_features(model, camera, near_plane, depth, grid, *, labels=None, confidence=False):
    """Accumulate features and optionally a sparse histogram of visible patch groups."""
    import _splatslam_rgbd as cuda

    xyz = model.means
    if len(xyz):
        h, w, ids, bins, xy, z, conics = _project_tiles(model, camera, near_plane)
        if ids is not None:
            args = h, w, ids, bins, xy, z, conics, model.opacities.sigmoid(), depth, grid
            if labels is None and not confidence:
                return tuple(cuda.features(*args))
            groups = (
                labels.to(torch.int32).contiguous()
                if labels is not None
                else xyz.new_empty(0, dtype=torch.int32)
            )
            return tuple(cuda.feature_evidence(*args, groups, confidence))
    empty = xyz.new_zeros(len(xyz), 64), xyz.new_zeros(len(xyz))
    if labels is None:
        return empty
    return (*empty, xyz.new_empty((len(xyz), 0), dtype=torch.int32), xyz.new_empty((len(xyz), 0)))


@torch.no_grad()
def raster_visibility(model, camera, near_plane):
    """Boolean contribution per splat before the pixel becomes half opaque."""
    xyz = model.means
    h, w, ids, bins, xy, _, conics = _project_tiles(model, camera, near_plane)
    if ids is None:
        return xyz.new_zeros(len(xyz), dtype=torch.bool)
    return (
        _raster_backend()
        .visibility(
            h, w, ids, bins, xy, conics, xyz.new_zeros(len(xyz), 4), model.opacities.sigmoid()
        )
        .bool()
    )


class _TrackingRaster(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, xy, sort_depth, radii, conics, hits, features, opacity, height, width, mapping
    ):
        ctx.mapping = mapping
        ctx.detail = getattr(xy, "_absgrad", None) if mapping else None
        ctx.backend = _raster_backend()

        ids, bins = _bins(xy, sort_depth, radii, hits, height, width, conics, opacity)
        if ids is not None:
            image, transmittance, last = ctx.backend.forward(
                height, width, ids, bins, xy, conics, features, opacity
            )
            ctx.save_for_backward(ids, bins, xy, conics, features, opacity, transmittance, last)
            return image, 1 - transmittance
        ctx.save_for_backward(xy, conics, features, opacity)
        return xy.new_zeros(height, width, 4), xy.new_zeros(height, width)

    @staticmethod
    def backward(ctx, grad_image, grad_alpha):
        cuda = ctx.backend

        tensors = ctx.saved_tensors
        grad_opacity = None
        if len(tensors) == 4:
            grad_xy, grad_conics, grad_features, grad_opacity = map(torch.zeros_like, tensors)
        elif ctx.detail is not None:
            grad_xy, grad_conics, grad_features, grad_opacity, magnitude = (
                cuda.mapping_abs_backward(*tensors, grad_image, grad_alpha)
            )
            ctx.detail.add_(magnitude)
        elif ctx.mapping:
            grad_xy, grad_conics, grad_features, grad_opacity = cuda.mapping_backward(
                *tensors, grad_image, grad_alpha
            )
        else:
            grad_xy, grad_conics, grad_features = cuda.backward(*tensors, grad_image, grad_alpha)
        return grad_xy, None, None, grad_conics, None, grad_features, grad_opacity, None, None, None


def rasterize(xy, sort_depth, radii, conics, hits, features, opacity, height, width):
    """Only the fourth feature (axial Z) is trainable. RGB and opacity are frozen."""
    return _TrackingRaster.apply(
        xy.contiguous(),
        sort_depth.contiguous(),
        radii.contiguous(),
        conics.contiguous(),
        hits.contiguous(),
        features.contiguous(),
        opacity.contiguous(),
        height,
        width,
        False,
    )


def rasterize_map(xy, sort_depth, radii, conics, hits, features, opacity, height, width):
    """Use full feature and opacity gradients in the joint RGB-D mapper."""
    return _TrackingRaster.apply(
        xy.contiguous(),
        sort_depth.contiguous(),
        radii.contiguous(),
        conics.contiguous(),
        hits.contiguous(),
        features.contiguous(),
        opacity.contiguous(),
        height,
        width,
        True,
    )


class _SurfaceRaster(torch.autograd.Function):
    """Composite inverse-depth planes and optional second moments in one traversal."""

    @staticmethod
    def forward(ctx, xy, conics, features, opacity, slopes, ids, bins, h, w, moments):
        ctx.backend = _raster_backend()
        ctx.detail = getattr(xy, "_absgrad", None)

        if ids is None:
            ctx.save_for_backward(xy, conics, features, opacity, slopes)
            return xy.new_zeros(h, w, 4), xy.new_zeros(h, w), xy.new_zeros(h, w)
        image, trans, last, second = ctx.backend.surface_forward(
            h, w, ids, bins, xy, conics, features, opacity, slopes, moments
        )
        ctx.save_for_backward(ids, bins, xy, conics, features, opacity, trans, last, slopes)
        return image, 1 - trans, second

    @staticmethod
    def backward(ctx, grad_image, grad_alpha, grad_second):
        cuda = ctx.backend

        tensors = ctx.saved_tensors
        if len(tensors) == 5:
            gradients = tuple(map(torch.zeros_like, tensors))
        elif ctx.detail is not None:
            *gradients, magnitude = cuda.surface_abs_backward(
                *tensors[:-1], grad_image, grad_alpha, tensors[-1], grad_second
            )
            ctx.detail.add_(magnitude)
        else:
            gradients = cuda.surface_backward(
                *tensors[:-1], grad_image, grad_alpha, tensors[-1], grad_second
            )
        return *gradients, None, None, None, None, None


def render_channels(
    xy,
    sort_depth,
    radii,
    conics,
    hits,
    features,
    opacity,
    height,
    width,
    *,
    mapping,
    geometry=None,
    slopes=None,
    moments=False,
):
    """Keep appearance and geometry in one pass unless opacity is learned separately."""
    if mapping and xy.requires_grad and "absgrad" in os.getenv("SPLAT_EXPERIMENTS", "").split(","):
        # One buffer per projection, shared by appearance and depth when
        # they use separate compositing passes. Leave signed gradients intact.
        detail = xy.new_zeros(len(xy))
        xy._absgrad = detail
        xy = xy.contiguous()
        xy._absgrad = detail
    base = rasterize_map if mapping else rasterize
    args = xy, sort_depth, radii, conics, hits, features
    depth_opacity = opacity if geometry is None else geometry
    if slopes is not None or moments:
        ids, bins = _bins(xy, sort_depth, radii, hits, height, width, conics, depth_opacity)
        image, alpha, second = _SurfaceRaster.apply(
            xy.contiguous(),
            conics.contiguous(),
            features.contiguous(),
            depth_opacity.contiguous(),
            torch.zeros_like(xy) if slopes is None else slopes.contiguous(),
            ids,
            bins,
            height,
            width,
            moments,
        )
    else:
        image, alpha = base(*args, depth_opacity, height, width)
        second = None
    color_alpha = alpha
    if geometry is not None:
        appearance, color_alpha = base(*args, opacity, height, width)
        image = torch.cat((appearance[..., :3], image[..., 3:]), dim=-1)
    return image, alpha, second, color_alpha
