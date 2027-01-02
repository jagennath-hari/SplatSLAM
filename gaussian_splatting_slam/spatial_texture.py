"""Bake local RGB texture gradients into a split pair's constant colors.

The texture lives only during densification. The result is ordinary 3DGS
data, shared by tracking, rendering, semantic fusion and map export.
"""

import torch
import torch.nn.functional as F

_DC = 0.28209479177387814


def _view_texture(points, stencil, camera, sample):
    """Fit a local affine RGB patch and evaluate its slope between child centers."""
    image = sample["image"]
    h, w = image.shape[:2]
    pose = camera.camera_to_worlds[0, :3]
    x, y, neg_z = ((points - pose[:, 3]) @ pose[:, :3]).unbind(-1)
    z = -neg_z
    u = camera.fx.squeeze() * x / z.clamp_min(0.01) + camera.cx.squeeze()
    v = camera.cy.squeeze() - camera.fy.squeeze() * y / z.clamp_min(0.01)
    center, left, right = torch.stack((u, v), -1).unbind(1)
    offset = (right - left) * 0.5
    radius = offset.norm(dim=-1, keepdim=True)
    # Do not extrapolate across subpixel pairs or large, nonlocal patches.
    valid = (radius >= 0.5) & (radius <= 5) & (z > 0.2).all(1, keepdim=True)
    radius = radius.clamp(1, 5)
    # A pair samples the centers directly. The larger stencil instead
    # estimates two texture slopes over the projected parent footprint.
    xy = (
        torch.stack((center, left, right), 1)
        if stencil is None
        else center[:, None] + stencil * radius[:, None]
    )
    extent = xy.new_tensor((w, h))
    valid &= ((xy >= 0) & (xy <= extent - 1)).flatten(1).all(1, keepdim=True)
    grid = (xy + 0.5) * (2 / extent) - 1
    rgbd = torch.cat((image.float() / 255, sample["depth_image"]), dim=-1)
    patch = F.grid_sample(rgbd.permute(2, 0, 1)[None], grid[None], align_corners=False)[0].permute(
        1, 2, 0
    )
    depth = patch[..., 3]
    expected = z[:, :1]
    # Require the entire footprint and both children on the same surface.
    valid &= ((depth > 0) & ((depth - expected).abs() < 0.03 + 0.06 * expected)).all(
        1, keepdim=True
    )
    valid &= (depth.amax(1, True) - depth.amin(1, True)) < 0.02 + 0.04 * expected
    valid &= ((z - expected).abs() < 0.03 + 0.06 * expected).all(1, keepdim=True)
    rgb = patch[..., :3]
    if sample.get("exposure") is not None:
        gain, bias = torch.as_tensor(sample["exposure"], device=rgb.device).unbind()
        rgb = (rgb - bias) * (-gain).exp()
    # On a centered 3x3 stencil, the two slopes are orthogonal to each
    # other and to the intercept. Both coordinate columns have norm² 6.
    if stencil is None:
        delta = (rgb[:, 2] - rgb[:, 1]) * 0.5
    else:
        slopes = (stencil.T @ rgb) / 6
        delta = ((offset / radius)[..., None] * slopes).sum(1)
    valid &= torch.isfinite(delta).all(1, keepdim=True)
    return torch.where(valid, delta, 0), valid


@torch.no_grad()
def bake_texture(extra, split, model, views, *, direct=False):
    """Update only depth-supported pairs with consistent contrast in distinct frames."""
    n = len(split)
    unique = {s["frame_index"]: (c, s) for c, s in views}
    if not n or len(unique) < 2:
        return 0
    points = torch.stack((model.means[split], extra["means"][:n], extra["means"][n : 2 * n]), 1)
    stencil = None
    if not direct:
        axis = torch.arange(-1, 2, dtype=points.dtype, device=points.device)
        stencil = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(9, 2)
    fits = [_view_texture(points, stencil, c, s) for c, s in unique.values()]
    deltas, valid = map(torch.stack, zip(*fits))
    support = valid.sum(0)
    delta = deltas.sum(0) / support.clamp_min(1)
    # Reject inconsistent sign or amplitude across views, including edges
    # caused by misregistration. Leave the incoming colors untouched there.
    power = deltas.square().sum(-1, keepdim=True).sum(0)
    stable = delta.square().sum(-1, keepdim=True) * support >= 0.8 * power
    accept = (support >= 2) & stable & (delta.abs().amax(1, True) >= 0.012)
    parent = model.features_dc[split]
    # Equal and opposite offsets keep the mean color and SH coefficients.
    margin = (0.5 - (parent * _DC).abs()).clamp(0, 0.08)
    contrast = delta.clamp(-margin, margin) / _DC
    dc = extra["features_dc"]
    dc[:n] = torch.where(accept, parent - contrast, dc[:n])
    dc[n : 2 * n] = torch.where(accept, parent + contrast, dc[n : 2 * n])
    return int(accept.sum())
