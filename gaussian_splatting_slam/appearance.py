"""Exposure-aware color updates on a fixed RGB-D keyframe window."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .tracking_loss import apply_exposure


def inverse_seed_colors(rgb, exposure):
    """Undo the camera affine transform before quantizing map colors."""
    if exposure is not None:
        log_gain, bias = torch.as_tensor(exposure, dtype=rgb.dtype, device=rgb.device).unbind()
        inverse = (-log_gain).exp()
        corrected = (rgb - bias) * inverse
        # A clipped sensor channel only supplies a bound. Keep the original
        # sample there and let subsequent unsaturated views refine it.
        usable = (rgb > 0) & (rgb < 1) & (inverse > 0) & torch.isfinite(corrected)
        rgb = torch.where(usable, corrected, rgb)
    return (255 * rgb.clamp(0, 1)).round().byte()


def _score(trial, keyframe, near_plane, render):
    view, sample = keyframe
    image, alpha = render(trial, view, None, near_plane, packed=True)
    target = sample["image"].float() / 255
    depth = sample["depth_image"][..., 0]
    z = image[..., 3].detach() / alpha.detach().clamp_min(0.5)
    # Avoid explaining an occlusion, a hole or a depth discontinuity with color.
    valid = (alpha >= 0.5) & torch.isfinite(depth) & (depth > 0)
    valid &= (z - depth).abs() <= 0.05 + 0.1 * depth
    mask = valid[..., None] & (target > 0) & (target < 1)
    rgb = apply_exposure(image[..., :3], sample.get("exposure"))
    loss = F.smooth_l1_loss(rgb, target, beta=0.05, reduction="none")
    return torch.where(mask, loss, 0).mean()


@torch.no_grad()
def refine_colors(model, window, near_plane, render):
    """Try one bounded DC update, keeping the middle view out of the fit."""
    # The renderer writes projection scratch fields. Keep these, its gradients
    # and the proposed DC tensor separate from the mapper and its Adam state.
    trial = SimpleNamespace(
        means=model.means.detach(),
        quats=model.quats.detach(),
        scales=model.scales.detach(),
        opacities=model.opacities.detach(),
        features_dc=model.features_dc.detach().requires_grad_(True),
    )
    if getattr(model, "geometry_logits", None) is not None:
        trial.geometry_logits = model.geometry_logits.detach()

    views = (window[-3], window[-1], window[-2])
    before, gradients = [], []
    with torch.enable_grad():
        for keyframe in views[:2]:
            score = _score(trial, keyframe, near_plane, render)
            before.append(score.detach())
            gradients.append(torch.autograd.grad(score, trial.features_dc)[0])
    before.append(_score(trial, views[2], near_plane, render))

    # Require matching descent directions in both views, per channel. The
    # weaker gradient limits the step to at most 0.01 SH units (~0.72/255).
    a, b = gradients
    strength = torch.minimum(a.abs(), b.abs())
    direction = 0.5 * (a.sign() + b.sign())
    step = 0.01 * direction * (strength / (strength + 1e-8))
    trial.features_dc = trial.features_dc - step
    after = [_score(trial, view, near_plane, render) for view in views]
    # Reject the entire proposal if any view lacks support or fails to improve.
    accepted = (torch.stack(after) < torch.stack(before)).all()
    if bool(accepted & torch.isfinite(step).all()):
        model.features_dc.copy_(trial.features_dc)
        return True
    return False
