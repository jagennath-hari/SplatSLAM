"""Online density control for the RGB-D mapper."""

import math

import torch
from gsplat._torch_impl import quat_to_rotmat
from scipy.spatial import cKDTree

from .map_policy import retention_score, surface_representatives
from .opacity import brush_children, split_children
from .surface import tangent_children
from .tracking_raster import constants


@torch.no_grad()
def adaptive_scales(points, depth, grid_scales):
    """Use RMS spacing within the new cloud and bound isolated seeds by one grid cell."""
    if len(points) < 4:
        return grid_scales
    xyz = points.cpu().numpy()
    distances = cKDTree(xyz).query(xyz, 4)[0][:, 1:]
    spacing2 = points.new_tensor((distances**2).mean(axis=1)).clamp_min_(1e-7)
    valid = depth[torch.isfinite(depth) & (depth > 0)]
    factor = (0.01 * valid.median()).clamp_max(0.05)
    return torch.minimum((spacing2 * factor).log()[:, None] * 0.5, grid_scales)


def axis_detail(model, view, sample):
    """Estimate luminance variation along each projected one-sigma axis.

    Pull central differences back through the perspective Jacobian. Ignore
    depth discontinuities so a foreground silhouette cannot split a surface
    behind it. Input coordinates use Nerfstudio's camera convention.
    """
    depth = sample["depth_image"][..., 0]
    h, w = depth.shape
    if min(h, w) < 3:
        return torch.zeros_like(model.scales)
    x, y = model.xys.round().long().unbind(1)
    inside = (x > 0) & (x < w - 1) & (y > 0) & (y < h - 1)
    x, y = x.clamp(1, w - 2), y.clamp(1, h - 2)
    center = depth[y, x]
    pose = view.camera_to_worlds[0, :3]
    z = ((pose[:, 3] - model.means) * pose[:, 2]).sum(1)
    valid = inside & (model.radii.flatten() > 2) & (center > 0) & (z > 0)
    valid &= (center - z).abs() < 0.03 + 0.06 * center
    gray = sample["image"].float().mean(-1) / 255
    dx = (gray[y, x + 1] - gray[y, x - 1]) * 0.5
    dy = (gray[y + 1, x] - gray[y - 1, x]) * 0.5
    for other in (depth[y, x - 1], depth[y, x + 1], depth[y - 1, x], depth[y + 1, x]):
        valid &= (other > 0) & ((other - center).abs() < 0.03 + 0.04 * center)
    dz = dx * (x - view.cx.squeeze()) + dy * (y - view.cy.squeeze())
    grad = torch.stack((view.fx.squeeze() * dx, -view.fy.squeeze() * dy, dz), 1)
    world = grad @ pose[:, :3].T
    axes = quat_to_rotmat(torch.nn.functional.normalize(model.quats))
    local = torch.bmm(world[:, None], axes).squeeze(1)
    detail = local.abs() * model.scales.exp() / z.clamp_min(0.2)[:, None]
    return torch.where(valid[:, None], detail.clamp_max(1), 0)


class DensityControl:
    """Collect per-Gaussian screen gradients over the actual mapping views."""

    def __init__(
        self,
        points,
        densify,
        prune,
        *,
        native=False,
        conservative=False,
        transmit=False,
        structure=False,
        brush=False,
        persistent=False,
        reserve=False,
        protect=False,
        detail_policy=None,
        tangent=False,
        retain_surfaces=False,
    ):
        self.tangent = tangent
        self.retain_surfaces = retain_surfaces
        self.persistent = persistent
        self.reserve = reserve
        self.detail_policy = detail_policy
        self.split_child = points.new_zeros(len(points), dtype=torch.bool) if protect else None
        self.bootstrap = True
        self.brush = brush
        self.transmit = transmit
        self.native = native
        self.conservative = conservative
        self.densify = densify
        self.prune = prune
        # Gradient sum, view count, max radius, birth step and last visible step.
        self.stats = points.new_zeros(len(points), 5)
        self.detail = points.new_zeros(len(points), 3) if structure else None
        self.detail_step = -15

    def keyframe(self):
        """Discard bootstrap evidence once, then optionally span keyframe changes."""
        if self.bootstrap or not self.persistent:
            self.stats[:, :3].zero_()
        self.bootstrap = False

    def resize(self, keep, count, step, *, split_count=0):
        new = self.stats.new_zeros(count, 5)
        new[:, 3:] = step
        self.stats = torch.cat((self.stats[keep], new))
        if self.split_child is not None:
            # New rows are ordered as two child blocks followed by clones.
            child = self.split_child.new_zeros(count)
            child[: 2 * split_count] = True
            self.split_child = torch.cat((self.split_child[keep], child))
        if self.detail is not None:
            self.detail = torch.cat((self.detail[keep], new[:, :3]))

    @torch.no_grad()
    def observe(self, model, step, height, width, depth_xy, *, view=None, sample=None):
        xy, radii = model.xys, model.radii.flatten()
        if xy.grad is None:
            return
        visible = radii > 0
        # gsplat returns a derivative per pixel. Express it in normalized image units.
        # RGB and depth have separate projection graphs. Sum their signed
        # derivatives before measuring the gradient magnitude of a center.
        total = xy.grad
        if depth_xy is not None and depth_xy.grad is not None:
            total = total + depth_xy.grad
        grad = (total * constants((width * 0.5, height * 0.5), xy.device)).norm(dim=-1)
        if hasattr(xy, "_absgrad"):
            # The signed gradient still sets the floor. A fourfold excess
            # of per-pixel variation indicates strong opposing residuals.
            grad = torch.maximum(grad, 0.25 * xy._absgrad)
        # Analyze the most recent view once per 15 updates, not every replay.
        if self.detail is not None and step - self.detail_step >= 15:
            self.detail = torch.maximum(self.detail, axis_detail(model, view, sample))
            self.detail_step = step
        self.stats[:, 0] += torch.where(visible, grad, 0.0)
        self.stats[:, 1] += visible
        self.stats[:, 2] = torch.maximum(self.stats[:, 2], radii.float())
        self.stats[:, 4].masked_fill_(visible, step)

    @staticmethod
    def _supported(support, conflicts):
        # These counts come from live depth frames, independent of window replays.
        return (support >= 3) & (support >= conflicts)

    @torch.no_grad()
    def reset(self, model, optimizer, step, initial, support, conflicts):
        due = step == 500 if initial else step % 2001 == 0
        if not self.prune or not due:
            return 0
        # Retain visible detail after bootstrap. Never raise a faded opacity.
        mask = (
            torch.ones_like(self.stats[:, 4], dtype=torch.bool)
            if initial
            else (step - self.stats[:, 4] >= 150) & ~self._supported(support, conflicts)
        )
        limit = 0.01 if initial else 0.4
        param = model.opacities
        reset_all = self.native and (initial or not self.conservative)
        if reset_all:
            param.grad = None
            if not initial:
                mask = self.stats[:, 4] != step
                # Reproduce the pinned MonoGS reset literally. Its visible
                # entries receive probabilities in the raw logit parameter.
                param[~mask] = param[~mask].sigmoid()
        else:
            mask &= param[:, 0].sigmoid() > limit
        param[mask] = math.log(limit / (1 - limit))
        state = optimizer.state.get(param)
        if state:
            for key in ("exp_avg", "exp_avg_sq"):
                if reset_all:
                    state[key].zero_()
                else:
                    state[key][mask] = 0
        return len(mask) if reset_all else int(mask.sum())

    @torch.no_grad()
    def plan(
        self,
        model,
        step,
        initial,
        capacity,
        support,
        conflicts,
        *,
        return_parents=False,
        contribution=None,
        window=(),
        stats=None,
    ):
        """Choose deletions, exact clones and two-child splits.

        With return_parents, also return the original row indices used to
        gather the appended parameters, including the retired split parents.
        """
        gradient, views, radius, birth, _ = self.stats.unbind(1)
        score = gradient / views.clamp_min(1)
        if self.detail is not None:
            variation, axis = self.detail.max(1)
            score = score * (1 + variation)
            self.detail.zero_()
        if self.detail_policy is not None:
            score = self.detail_policy.adjust(score, initial)
        size = model.scales.exp().amax(dim=1)
        keep = torch.ones_like(views, dtype=torch.bool)
        if self.prune:
            opacity = model.opacities[:, 0].sigmoid()
            if initial:
                weak = opacity < 0.005
            elif self.conservative:
                # Give new rows time to gain opacity. A repeated depth contradiction
                # is stronger evidence than a low-opacity but supported feature.
                mature = step - birth >= 30
                unsupported = ~self._supported(support, conflicts)
                weak = mature & (
                    (opacity < 0.25)
                    | (size > 0.6)
                    | (conflicts >= 3)
                    | ((opacity < 0.7) & unsupported)
                )
            elif self.native:
                # The original densification postfix clears projected radii
                # before the size test. Its world-space cutoff is 0.1 * 6 m.
                weak = (opacity < 0.7) | (size > 0.6)
            else:
                # Require time and observations to recover after a reset or insertion.
                suspect = (opacity < 0.7) | (size > 0.1) | (radius > 20)
                unconfirmed = ~self._supported(support, conflicts)
                weak = (
                    (step - birth >= 150)
                    & (views >= 3)
                    & ((opacity < 0.05) | (suspect & unconfirmed))
                )
            if self.split_child is not None and not initial:
                # A split reduces opacity. Let one independently observed child
                # survive its first maintenance interval. Require repeated depth
                # agreement thereafter. Replays alone cannot earn protection.
                observed = (support >= 2) | ((step - birth <= 150) & (support >= 1))
                reliable = observed & (conflicts == 0) & (opacity >= 0.05) & (size <= 0.6)
                weak &= ~(self.split_child & reliable)
            if self.retain_surfaces and not initial:
                preserve = surface_representatives(model, support, conflicts, contribution)
                if stats is not None:
                    stats["surfaces_preserved"] = int((weak & preserve).sum())
                weak &= ~preserve
            # Bound changes in support per maintenance pass, even on a camera cut.
            budget = min(len(keep) // (10 if initial else 50), len(keep) - 100)
            if self.conservative and not initial:
                budget = min(len(keep) // 10, len(keep) - 100)
            elif self.native:
                budget = len(keep) - 100
            if budget > 0:
                idx = torch.where(weak)[0]
                if len(idx) > budget:
                    rank = opacity
                    if self.conservative and not initial and contribution is not None:
                        rank = retention_score(opacity, support, conflicts, contribution)
                    idx = idx[rank[idx].topk(budget, largest=False).indices]
                keep[idx] = False
        pruned = len(keep) - int(keep.sum())
        slots = min(capacity - len(keep) + pruned, len(keep) // 10)
        if self.native:
            slots = capacity - len(keep) + pruned
        if self.reserve and initial:
            # The initial image receives many more updates than later views.
            # Cap single-view growth, without evicting existing seed rows.
            slots = min(slots, max(0, capacity // 3 - len(keep) + pruned))
        active = (
            torch.where(keep & (score >= 0.0002) & (views >= (1 if self.native else 2)))[0]
            if self.densify
            else keep.new_empty(0, dtype=torch.long)
        )
        if len(active) > slots:
            active = active[score[active].topk(slots).indices]
        self.stats[:, :3].zero_()
        if self.brush:
            # All selected rows split, including small high-gradient splats.
            split, clone = active, active[:0]
        else:
            # MonoGS scales the configured extent by the six-metre scene radius.
            boundary = (0.3 if initial else 0.01) * (6 if self.native else 1)
            large = size[active] > boundary
            if self.detail is not None:
                large |= variation[active] > 0.1
            split, clone = active[large], active[~large]
        keep[split] = False
        # Parents are retired only when both children fit in the map.
        source = torch.cat((split, split, clone))
        extra = {
            name: getattr(model, name)[source]
            for name in ("means", "quats", "scales", "features_dc", "features_rest", "opacities")
        }
        if hasattr(model, "geometry_logits"):
            extra["geometry_logits"] = model.geometry_logits[source]
        n = len(split)
        if n:
            scales = model.scales[split].exp()
            axes = quat_to_rotmat(torch.nn.functional.normalize(model.quats[split]))
            if self.brush:
                brush_children(extra, n, scales, axes)
            elif self.detail is not None:
                major = torch.where(variation[split] > 0.1, axis[split], scales.argmax(1))
                split_children(extra, n, scales, axes, major=major[:, None])
            elif self.transmit:
                split_children(extra, n, scales, axes)
            elif self.native:
                # Two independent local Gaussian offsets, rotated into world axes.
                offsets = torch.randn_like(extra["means"][: 2 * n]) * scales.repeat(2, 1)
                extra["means"][: 2 * n] += torch.bmm(
                    axes.repeat(2, 1, 1), offsets[..., None]
                ).squeeze(-1)
            else:
                major = scales.argmax(1)
                direction = axes[torch.arange(n, device=split.device), :, major]
                shift = direction * (size[split, None] * 0.5)
                extra["means"][:n] += shift
                extra["means"][n : 2 * n] -= shift
            if not self.brush and not self.transmit and self.detail is None:
                extra["scales"][: 2 * n] -= math.log(1.6)
            if self.tangent and not initial:
                pairs = tangent_children(extra["means"], model.means[split], window)
                if stats is not None:
                    stats["tangent_pairs"] = pairs
            if self.detail_policy is not None:
                self.detail_policy.color_children(extra, split, model)
        result = keep, extra, len(clone), n, pruned
        return (*result, source) if return_parents else result
