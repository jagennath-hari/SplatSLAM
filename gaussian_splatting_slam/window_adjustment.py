"""Local RGB-D pose and brightness refinement for the active keyframes."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .raster_tracking import FrozenMap, camera_increment
from .tracking_loss import apply_exposure
from .tracking_raster import pinhole
from .view_cache import cached_view_value


def _prepare_targets(image, depth):
    valid = torch.isfinite(depth) & (depth > 0.01)
    if not valid.any():
        raise ValueError("Mapping requires valid predicted depth")
    target = image.float() / 255
    return target, target.sum(-1, keepdim=True) > 0.01, depth, valid


def _observation(sample):
    """Keep RGB, depth and both masks tied to the current input tensors."""
    inputs = (sample["image"], sample["depth_image"])
    return cached_view_value(sample, "observed", inputs, _prepare_targets)


def rgbd_losses(rgb, z, sample):
    """MonoGS mapping objective, with accumulated axial depth before normalization."""
    target, lit, depth, valid = _observation(sample)
    rgb = apply_exposure(rgb, sample.get("exposure"))
    photo = (rgb - target).abs() * lit
    geometry = torch.where(valid, z - depth, 0).abs()
    return dict(main_loss=0.9 * photo.mean(), depth_loss=0.1 * geometry.mean())


_MIN_ALPHA = 0.5


class _FusedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, alpha, exposure, target, lit, depth, valid):
        import _splatslam_rgbd as cuda

        values, grad, ga = cuda.normalized_loss(
            image,
            alpha,
            exposure,
            target.contiguous(),
            lit.contiguous(),
            depth.contiguous(),
            valid.contiguous(),
            _MIN_ALPHA,
        )
        ctx.save_for_backward(grad, ga, values[2:] if exposure.numel() else None)
        return values[0], values[1]

    @staticmethod
    def backward(ctx, photo, geometry):
        grad, ga, ge = ctx.saved_tensors
        weights = torch.stack((photo, photo, photo, geometry))
        exposure = None if ge is None else ge * photo
        return grad * weights, ga * geometry, exposure, None, None, None, None


def normalized_losses(image, alpha, sample, *, fused=False):
    """Supervise expected axial depth only where accumulated coverage is reliable."""
    target, lit, depth, valid = _observation(sample)
    exposure = sample.get("exposure")
    if fused:
        ab = (
            image.new_empty(0)
            if exposure is None
            else torch.as_tensor(exposure, dtype=image.dtype, device=image.device).contiguous()
        )
        photo, geometry = _FusedLoss.apply(image, alpha, ab, target, lit, depth, valid)
    else:
        rgb = apply_exposure(image[..., :3], exposure)
        photo = 0.9 * ((rgb - target).abs() * lit).mean()
        coverage = alpha[..., None]
        z = image[..., 3:4] / coverage.clamp_min(_MIN_ALPHA)
        residual = torch.where(valid & (coverage >= _MIN_ALPHA), z - depth, 0)
        geometry = 0.1 * residual.abs().mean()
    return dict(main_loss=photo, depth_loss=geometry)


class LocalPose:
    """Left SE(3) increment to world-to-camera, using the tracker's CUDA pose derivative."""

    def __init__(self, view, sample):
        self.view = view
        self.sample = sample
        c2w = view.camera_to_worlds[0]
        self.axes = c2w.new_tensor([1, -1, -1, 1])
        self.pose = torch.eye(4, device=c2w.device, dtype=c2w.dtype)
        self.pose[:3] = c2w * self.axes
        self.rotation = c2w.new_zeros(3, requires_grad=True)
        self.translation = c2w.new_zeros(3, requires_grad=True)

    @property
    def intrinsics(self):
        return pinhole(self.view)[:4]

    def backward(self, model, near_plane):
        # gsplat does not differentiate its view matrix. Re-render only the active
        # poses at the same map state, using the pose-only adjoint. The map and
        # exposure have already received their gradients from the mapping pass.
        scene = FrozenMap(
            model,
            self.pose,
            self.intrinsics,
            *self.sample["image"].shape[:2],
            downsample=1,
            near_plane=near_plane,
            stable_projection=True,
        )
        basis = self.pose[:3, :3]
        delta = torch.cat((basis @ self.rotation, basis @ self.translation))
        rgb, z, _ = scene.render(delta, normalize=False)
        losses = rgbd_losses(rgb, z[..., None], self.sample)
        self.rotation.grad, self.translation.grad = torch.autograd.grad(
            sum(losses.values()), (self.rotation, self.translation)
        )

    @torch.no_grad()
    def retract(self, twist, matrix):
        if not np.isfinite(twist).all():
            raise RuntimeError("Non-finite local camera increment")
        dr, dt = camera_increment(twist)
        axes = Rotation.from_matrix(matrix[:3, :3]) * dr.inv()
        matrix[:3, :3] = axes.as_matrix()
        matrix[:3, 3] -= axes.apply(dt)
        self.pose.copy_(torch.as_tensor(matrix))
        self.view.camera_to_worlds[0].copy_(self.pose[:3] * self.axes)
        # Adam moments persist across retractions, but increments are local.
        self.rotation.zero_()
        self.translation.zero_()


class WindowAdjustment:
    """Recreate the keyframe Adam optimizer whenever the active window changes."""

    def __init__(self, window, local_ba, exposure, *, fused=None):
        self.poses = {}
        self.exposures = {}
        for rank, (view, sample) in enumerate(reversed(window)):
            index = sample["frame_index"]
            if index == 0:
                continue
            if local_ba and rank < 3:
                self.poses[index] = LocalPose(view, sample)
            if exposure:
                self.exposures[index] = sample["exposure"]
        groups = []
        if self.poses:
            groups.extend(
                [
                    dict(params=[p.rotation for p in self.poses.values()], lr=0.0015),
                    dict(params=[p.translation for p in self.poses.values()], lr=0.0005),
                ]
            )
        if self.exposures:
            groups.append(dict(params=list(self.exposures.values()), lr=0.01))
        self.optimizer = torch.optim.Adam(groups, fused=fused)

    def begin(self):
        for exposure in self.exposures.values():
            exposure.requires_grad_()

    def step(self, model, near_plane, *, joint_render=False):
        if not joint_render:
            for pose in self.poses.values():
                pose.backward(model, near_plane)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.poses:
            # One host read for all active cameras.
            poses = list(self.poses.values())
            rows = [torch.cat((p.rotation, p.translation, p.pose.view(-1))) for p in poses]
            rows = torch.stack(rows).detach().cpu().double().numpy()
            for pose, row in zip(poses, rows):
                pose.retract(row[:6], row[6:].reshape(4, 4))

    def finish(self):
        updates = {}
        for index, pose in self.poses.items():
            updates[index] = dict(index=index, world_from_cv=pose.pose.tolist())
        for index, exposure in self.exposures.items():
            exposure.detach_()
            if not torch.isfinite(exposure).all():
                raise RuntimeError("Non-finite keyframe exposure")
            updates.setdefault(index, dict(index=index))["exposure"] = exposure.tolist()
        return list(updates.values())
