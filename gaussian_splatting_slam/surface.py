"""Opt-in local plane initialization for the existing 3D covariance renderer."""

import math

import torch
from torch.nn.functional import normalize


@torch.no_grad()
def _depth_normals(camera, batch, points):
    """Estimate world normals at projected centers with consistent opposite slopes."""
    depth = batch["depth_image"][..., 0]
    h, w = depth.shape
    pose = camera.camera_to_worlds[0, :3].to(points)
    # Map the newly backprojected rows back to their pixel centers. This also
    # works when coverage sampling has reordered or thinned the candidates.
    axes = pose[:, :3] * points.new_tensor([1, -1, -1])
    local = (points - pose[:, 3]) @ axes
    focal = torch.stack((camera.fx.reshape(()), camera.fy.reshape(()))).to(points)
    center = torch.stack((camera.cx.reshape(()), camera.cy.reshape(()))).to(points)
    pixels = (local[:, :2] / local[:, 2:] * focal + center).round().long()
    offsets = pixels.new_tensor([[0, 0], [-3, 0], [3, 0], [0, -3], [0, 3]])
    uv = pixels[:, None] + offsets
    x, y = uv.unbind(-1)
    z = depth[y.clamp(0, h - 1), x.clamp(0, w - 1)]
    valid = ((x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0) & z.isfinite()).all(1)
    # Reject discontinuities and inconsistent normals on the two half stencils.
    valid &= ((z - z[:, :1]).abs() < 0.03 * z[:, :1]).all(1)
    xyz = torch.cat(((uv - center) / focal * z[..., None], z[..., None]), dim=-1)
    p, left, right, up, down = xyz.unbind(1)
    a = normalize(torch.linalg.cross(p - left, p - up), dim=-1)
    b = normalize(torch.linalg.cross(right - p, down - p), dim=-1)
    valid &= (a * b).sum(-1) > 0.95
    normal = normalize(a + b, dim=-1)
    valid &= (normalize(p, dim=-1) * normal).sum(-1).abs() > 0.35
    return normal @ axes.T, valid, z[:, 0], local[:, 2]


@torch.no_grad()
def tangent_children(means, parents, window):
    """Remove out-of-plane motion only for pairs supported by recent views."""
    views = {s["frame_index"]: (c, s) for c, s in window}
    if len(views) < 2:
        return 0
    votes = torch.zeros_like(parents)
    support = parents.new_zeros(len(parents), 1)
    for camera, batch in list(views.values())[-4:]:
        normal, valid, depth, z = _depth_normals(camera, batch, parents)
        valid &= (z > 0) & ((depth - z).abs() <= 0.02 + 0.04 * depth)
        # Sign-align normals to the first observation at each parent.
        flip = (normal * votes).sum(1, True) < 0
        votes += torch.where(valid[:, None], torch.where(flip, -normal, normal), 0)
        support += valid[:, None]
    agree = (support >= 2) & (votes.norm(dim=1, keepdim=True) >= 0.97 * support)
    normal = normalize(votes, dim=-1)
    n = len(parents)
    shift = (means[:n] - means[n : 2 * n]) * 0.5
    tangent = shift - (shift * normal).sum(1, True) * normal
    # An almost normal split would collapse onto a duplicate. Use a tangent
    # in the same plane with bounded displacement in that case.
    radius = shift.norm(dim=1, keepdim=True)
    basis = torch.zeros_like(normal).scatter_(1, normal.abs().argmin(1, True), 1)
    fallback = normalize(torch.linalg.cross(normal, basis), dim=-1)
    tangent = torch.where(
        tangent.norm(dim=1, keepdim=True) < 0.25 * radius, 0.5 * radius * fallback, tangent
    )
    means[:n] = torch.where(agree, parents + tangent, means[:n])
    means[n : 2 * n] = torch.where(agree, parents - tangent, means[n : 2 * n])
    return int(agree.sum())


@torch.no_grad()
def orient_seeds(camera, batch, points, scales):
    """Align local Z with a depth normal only where opposite slopes agree."""
    normal, valid, _, _ = _depth_normals(camera, batch, points)
    # Both normal signs define the same ellipsoid. Choose the shorter rotation
    # from +Z so that the WXYZ quaternion is well-conditioned near -Z.
    normal = torch.where(normal[:, 2:] < 0, -normal, normal)
    nx, ny, nz = normal.unbind(-1)
    quat = normalize(torch.stack((1 + nz, -ny, nx, torch.zeros_like(nx)), -1), dim=-1)
    quat = torch.where(valid[:, None], quat, points.new_tensor([1, 0, 0, 0]))
    result = scales.clone()
    result[:, 2] -= valid * math.log(3.0)
    return result, quat


def shape_penalty(scales):
    """Keep tangents round and prevent collapse of reliably flattened seeds."""
    isotropic = (scales - scales.mean(1, keepdim=True)).abs().mean(1)
    x, y, z = scales.unbind(1)
    tangent = 0.5 * (x + y)
    disk = (x - y).abs() / 3 + (0.2 * tangent - z).relu()
    # New uncertain samples begin isotropic. Blend over the transition instead
    # of snapping the loss as mapping moves an axis across a threshold.
    weight = ((0.7 - z / tangent.clamp_min(1e-8)) * 4).clamp(0, 1).detach()
    return 10 * torch.lerp(isotropic, disk, weight).mean()
