"""One regularized RGB least-squares step on a frozen RGB-D keyframe window."""

import torch
import torch.nn.functional as F

from .adaptive_sh import angular_step, fit_views
from .sh2 import basis2
from .sh3 import basis3
from .tracking_raster import _project_tiles, _raster_backend

DC = 0.28209479177387814
L1 = 0.4886025119029199


def _basis(means, center, quadratic=False, adaptive=False):
    # Match gsplat's first-order real SH convention. Treat directions as
    # constants during joint refinement, as in the frozen-map pose tracker.
    direction = F.normalize((means - center).detach(), dim=-1)
    x, y, z = direction.unbind(-1)
    first = L1 * torch.stack((-y, z, -x), dim=-1)
    if adaptive:
        return torch.cat((first, basis2(direction), basis3(direction)), dim=-1)
    return torch.cat((first, basis2(direction)), dim=-1) if quadratic else first


def _colors(dc, sh, basis):
    rgb = dc * DC + 0.5
    if basis is not None:
        rgb = rgb + (basis[..., None] * sh).sum(dim=1)
    return rgb.clamp_min(0)


def directional_rgb(model, center, *, quadratic=False, adaptive=False):
    basis = _basis(model.means, center, quadratic, adaptive)
    return _colors(model.features_dc, model.features_rest[:, : basis.shape[1]], basis)


def _step(rows, bases, rest, *, adaptive=False):
    # Each row holds W^T residual and a conservative diagonal curvature.
    # Require support from distinct views and damp poorly observed rows.
    rhs, weight = torch.stack(rows).split((3, 1), dim=-1)
    total = weight.sum(0)
    supported = (weight >= 0.1).sum(0) >= 2
    offset = rhs.sum(0) / (total + 0.25)
    offset = torch.where(supported, offset.clamp(-0.025, 0.025), 0.0)
    if not bases or len(bases) < 3:
        return offset / DC, rest
    if adaptive:
        compensation, proposal = angular_step(rows, bases, rest)
        return (offset - compensation) / DC, proposal

    # Three fit cameras cannot reliably constrain every slope plus DC.
    # Fit one regularized direction in the selected SH basis per update.
    # Center the basis to keep the slope orthogonal to the mean color change.
    axis = bases[-1] - bases[0]
    span = axis.norm(dim=1, keepdim=True)
    axis = F.normalize(axis, dim=1)
    directions = torch.stack(bases)
    x = (directions * axis).sum(-1, keepdim=True)
    mean_basis = (weight * directions).sum(0) / total.clamp_min(1e-6)
    mean = (mean_basis * axis).sum(-1, keepdim=True)
    x = x - mean
    variance = (weight * x.square()).sum(0)
    slope = (rhs * x).sum(0) / (variance + 0.0025 * total + 0.001)
    # Skip nearly coincident viewpoints and low-signal angular changes.
    eligible = (weight.amin(0) >= 0.1) & (span > 0.05) & (slope.abs().amax(1, True) > 0.01)
    change = axis[..., None] * slope.clamp(-0.04, 0.04)[:, None, :]
    proposal = rest + change
    # Bound extrapolation to 0.06 RGB/channel, including degree two.
    radius = 0.075 if rest.shape[1] == 8 else 0.12
    proposal = proposal / (proposal.norm(dim=1, keepdim=True) / radius).clamp_min(1)
    proposal = torch.where(eligible[..., None], proposal, rest)
    offset = offset - (mean_basis[..., None] * (proposal - rest)).sum(1)
    return offset / DC, proposal


def _render(projection, opacity, rgb):
    h, w, ids, bins, xy, z, conics = projection
    features = torch.cat((rgb, z[:, None]), dim=1)
    args = h, w, ids, bins, xy, conics, features, opacity
    image, trans, _ = _raster_backend().forward(*args)
    return args, image, 1 - trans


@torch.no_grad()
def refine(model, window, near_plane, *, directional=False, quadratic=False, adaptive=False):
    """Fit observed RGB on reliable depth support and veto on another view."""
    import _splatslam_rgbd as cuda

    stats = dict(color_ls_attempted=0, color_ls_accepted=0, sh_updated=0)
    if len(window) < 3:
        return stats
    stats["color_ls_attempted"] = 1
    directional = directional or quadratic or adaptive
    terms = 15 if adaptive else 8 if quadratic else 3
    dc, rest = model.features_dc, model.features_rest[:, :terms]
    opacity = model.opacities.sigmoid()
    rows, bases, checks = [], [], []
    # Hold back the penultimate keyframe. Check that the newest keyframe,
    # which will overlap the next tracking input, also benefits.
    fit = [window[0], window[-3], window[-1]] if len(window) >= 4 else [window[0], window[-1]]
    if adaptive:
        fit = fit_views(window)
    for i, (camera, sample) in enumerate([*fit, window[-2]]):
        projection = _project_tiles(model, camera, near_plane)
        if projection[2] is None:
            return stats
        basis = (
            _basis(model.means, camera.camera_to_worlds[0, :3, 3], quadratic, adaptive)
            if directional
            else None
        )
        args, image, alpha = _render(projection, opacity, _colors(dc, rest, basis))
        target = sample["image"].float() / 255
        depth = sample["depth_image"][..., 0]
        rendered = image[..., 3] / alpha.clamp_min(0.5)
        valid = (alpha >= 0.5) & (depth > 0) & torch.isfinite(depth)
        valid &= (rendered - depth).abs() < 0.05 + 0.1 * depth
        error = target - image[..., :3].clamp_max(1)
        if i < len(fit):
            obs = torch.cat((error, torch.where(valid, depth, 0.0)[..., None]), dim=-1)
            rows.append(cuda.color_equations(*args, obs, alpha))
            if directional:
                bases.append(basis)
        if i >= len(fit) - 1:
            checks.append((projection, basis, target, valid, error.square().sum(-1)))

    change, proposal = _step(rows, bases, rest, adaptive=adaptive)
    new_dc = dc + change
    accept = torch.isfinite(change).all()
    for projection, basis, target, valid, initial in checks:
        _, trial, _ = _render(projection, opacity, _colors(new_dc, proposal, basis))
        delta = (target - trial[..., :3].clamp_max(1)).square().sum(-1) - initial
        # Reject a gain on reliable pixels that harms the full raw image.
        accept &= (delta * valid).sum() < 0
        accept &= delta.sum() < 0
    if directional:
        accept &= torch.isfinite(proposal).all()
    if bool(accept):
        dc.copy_(new_dc)
        if directional:
            stats["sh_updated"] = int((proposal != rest).flatten(1).any(dim=1).sum())
            if quadratic or adaptive:
                stats["sh2_updated"] = int(
                    (proposal[:, 3:8] != rest[:, 3:8]).flatten(1).any(1).sum()
                )
            if adaptive:
                stats["sh3_updated"] = int((proposal[:, 8:] != rest[:, 8:]).flatten(1).any(1).sum())
            rest.copy_(proposal)
        stats["color_ls_accepted"] = 1
    return stats
