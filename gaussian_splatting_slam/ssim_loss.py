"""Fused masked 80% L1 + 20% (1 - SSIM) for exposure-adjusted mapping RGB."""

import torch


class _ImageLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rgb, target, lit, weights):
        import _splatslam_rgbd as cuda

        weight = rgb.new_empty(0) if weights is None else weights.contiguous()
        loss, gradient = cuda.ssim_loss(
            rgb.contiguous(), target.contiguous(), lit.contiguous(), weight
        )
        ctx.save_for_backward(gradient)
        return loss

    @staticmethod
    def backward(ctx, upstream):
        (gradient,) = ctx.saved_tensors
        return gradient * upstream, None, None, None


def image_loss(rgb, target, lit, weights=None):
    """Only RGB and its upstream parameters (including exposure) are trainable."""
    return _ImageLoss.apply(rgb, target, lit, weights)
