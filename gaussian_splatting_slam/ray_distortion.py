"""Full-resolution, edge-aware depth spread for RGB-D joint mapping."""

import torch


class _Distortion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, alpha, second, depth):
        import _splatslam_rgbd as cuda

        loss, *gradients = cuda.ray_distortion(
            image.contiguous(), alpha.contiguous(), second.contiguous(), depth.contiguous()
        )
        ctx.save_for_backward(*gradients)
        return loss

    @staticmethod
    def backward(ctx, upstream):
        image, alpha, second = ctx.saved_tensors
        return image * upstream, alpha * upstream, second * upstream, None


def distortion_loss(image, alpha, second, depth):
    """Penalize multiple depths per ray using a robust metric scale at observed depth."""
    return _Distortion.apply(image, alpha, second, depth[..., 0])
