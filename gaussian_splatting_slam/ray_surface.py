"""View-dependent depths for 3D ellipsoids and local RGB-D surface penalties."""

import torch
import torch.nn.functional as F
from gsplat._torch_impl import quat_to_rotmat

from .tracking_raster import constants, pinhole


def ray_slopes(xy, quats, scales, world_to_camera, intrinsics, rotation=None):
    """First-order inverse depth at the maximum of a Gaussian along each ray.

    With precision P and mean z*r, the peak along ray d is z*(d'Pr)/(d'Pd).
    Its tangent plane at d=r has normal P*r. Differentiate the orientation
    directly and the center ray through the usual projection adjoint.
    """
    fx, fy, cx, cy = intrinsics
    offsets = xy - constants((cx - 0.5, cy - 0.5), xy.device)
    focal = constants((fx, fy), xy.device)
    ray = F.pad(offsets / focal, (0, 1), value=1.0)
    if rotation is not None:
        # A left camera-frame twist rotates all the covariance axes.
        turn = F.normalize(torch.cat((rotation.new_ones(1), rotation * 0.5)), dim=0)
        world_to_camera = quat_to_rotmat(turn[None])[0] @ world_to_camera
    axes = world_to_camera @ quat_to_rotmat(quats)
    local_ray = torch.bmm(ray[:, None], axes).squeeze(1)
    weighted = local_ray / scales.clamp_min(1e-5).square()
    normal = torch.bmm(axes, weighted[..., None]).squeeze(2)
    denom = (local_ray * weighted).sum(1, keepdim=True)
    return normal[:, :2] / denom.clamp_min(1e-8) / focal


def _normal(z, rays):
    points = rays * z[..., None]
    dx = points[1:-1, 2:] - points[1:-1, :-2]
    dy = points[2:, 1:-1] - points[:-2, 1:-1]
    return F.normalize(torch.linalg.cross(dx, dy), dim=-1, eps=1e-8)


def surface_loss(image, alpha, second, sample, view):
    """Penalize depth dispersion along rays and normal disagreement within surfaces."""
    fx, fy, cx, cy, h, w = pinhole(view)
    # Use sparse stencils to suppress one-pixel prediction noise and limit work.
    stride = 4
    ix = (slice(2, None, stride),) * 2
    a = alpha[ix]
    target = sample["depth_image"][..., 0][ix]
    valid = (a > 0.85) & torch.isfinite(target) & (target > 0.01)
    target = torch.where(valid, target, 0.0)
    z = image[..., 3][ix] / a.clamp_min(0.85)
    variance = (second[ix] / a.clamp_min(0.85) - z.square()).clamp_min(0)
    spread = torch.sqrt(variance + 1e-4) - 0.01
    distortion = torch.where(valid, spread.clamp_max(0.25), 0).mean()
    if min(z.shape) < 3:
        return 0.015 * distortion
    u = torch.arange(2, w, stride, device=z.device, dtype=z.dtype)
    v = torch.arange(2, h, stride, device=z.device, dtype=z.dtype)
    y, x = torch.meshgrid((v + 0.5 - cy) / fy, (u + 0.5 - cx) / fx, indexing="ij")
    rays = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    # No normal supervision across holes or real depth discontinuities.
    high = F.max_pool2d(target[None], 3, stride=1)[0]
    low = -F.max_pool2d(-target[None], 3, stride=1)[0]
    interior = (low > 0) & (high - low < 0.05 * low + 0.02)
    cosine = (_normal(z, rays) * _normal(target, rays)).sum(-1)
    mismatch = torch.where(interior, (1 - cosine).clamp_min(0), 0).mean()
    return 0.015 * distortion + 0.002 * mismatch
