"""Shared robust influence for RGB and predicted-depth observations."""

import torch


@torch.no_grad()
def reliability(photo, depth_error, depth, alpha, valid):
    """Detached weights with a floor so sparse new surfaces can still be learned.

    A depth prediction has a relative scale error as well as a noise floor.
    Corroborating depth can preserve the support of bright or textured edges.
    This is a robust residual model, not calibrated sensor covariance.
    """
    scale = 0.03 + 0.08 * depth
    z = torch.where(valid, depth_error / scale, 0)
    # High opacity alone does not prove a correct surface. Reduce the influence
    # of inconsistent rays while retaining evidence for missing map regions.
    trust = (1 + (photo / 0.15).square() + z.square()).rsqrt()
    return 0.3 + 0.7 * alpha.clamp(0, 1) * trust


def mapping_losses(image, alpha, sample, *, normalized, ssim=False):
    from .ssim_loss import image_loss
    from .tracking_loss import apply_exposure
    from .window_adjustment import _observation

    target, lit, depth, valid = _observation(sample)
    rgb = apply_exposure(image[..., :3], sample.get("exposure"))
    photo = (rgb - target).abs().mean(-1) * lit[..., 0]
    z = image[..., 3]
    covered = valid[..., 0]
    if normalized:
        z = z / alpha.clamp_min(0.5)
        covered = covered & (alpha >= 0.5)
    geometry = torch.where(covered, z - depth[..., 0], 0).abs()
    weights = reliability(photo, geometry, depth[..., 0], alpha, covered)
    appearance = image_loss(rgb, target, lit, weights) if ssim else (weights * photo).mean()
    return dict(main_loss=0.9 * appearance, depth_loss=0.1 * (weights * geometry).mean())
