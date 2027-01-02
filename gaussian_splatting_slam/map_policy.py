"""Opt-in map growth and retention experiments for predicted RGB-D keyframes."""

import torch

from .tracking_loss import apply_exposure


def residual_evidence(evidence, batch):
    """Allocate detail on reliable surfaces and identify weak centers for replacement."""
    alpha, rendered, mass, color, xy, z = evidence
    depth = batch["depth_image"][..., 0]
    tolerance = 0.05 + 0.08 * depth
    agree = (depth > 0) & torch.isfinite(depth) & ((rendered - depth).abs() <= tolerance)
    target = batch["image"].float() / 255
    predicted = apply_exposure(color, batch.get("exposure"))
    error = (predicted - target).abs().mean(-1)
    # Ignore tiny differences and bound the influence of saturated outliers.
    residual = ((error - 0.03) / 0.22).clamp(0, 1)
    residual = torch.where(agree & (alpha >= 0.5) & torch.isfinite(error), residual, 0)
    h, w = depth.shape
    x, y = xy.round().long().unbind(1)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clamp(0, w - 1), y.clamp(0, h - 1)
    surface = (z.flatten() - depth[y, x]).abs() <= tolerance[y, x]
    # A center behind a foreground edge or outside the field of view has no
    # replacement evidence. Protect strong contributors to the current view.
    replace = torch.where(inside & surface & (mass > 0), residual[y, x] / (1 + mass), 0)
    return alpha, rendered, mass, residual, replace


def residual_retention(evidence, scores):
    """Lower the capacity ranking of low-impact splats at poorly fitted pixels."""
    return scores * (1 - 0.25 * evidence[4])


def sample_pixels(valid, depth, evidence=None, anchors=None):
    """Prefer uncovered pixels while preserving a uniform sample of surface detail."""
    budget = int(valid.sum()) // 128
    priority = None
    if evidence is not None:
        alpha, rendered, _ = evidence[:3]
        tolerance = 0.05 + 0.08 * depth
        # A confident occluder should not seed a second surface behind it.
        covered = alpha >= (0.5 if len(evidence) > 3 else 0.85)
        valid = valid & (~covered | (depth <= rendered + tolerance))
        priority = (~covered | (depth + tolerance < rendered)).flatten()

    width = depth.shape[1]
    mask = valid.flatten()
    chosen = None
    if anchors is not None and budget >= 4:
        x, y = anchors.unbind(1)
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < depth.shape[0])
        ids = torch.unique((y * width + x)[inside])
        ids = ids[mask[ids]]
        chosen = ids[torch.randperm(len(ids), device=ids.device)[: budget // 4]]
        mask = mask.clone()
        mask[chosen] = False
        budget -= len(chosen)
    ids = torch.where(mask)[0]
    ids = ids[torch.randperm(len(ids), device=ids.device)]
    if evidence is not None and len(evidence) > 3 and budget:
        # Sample without replacement via an exponential race. The baseline
        # weight reserves support everywhere, including newly exposed surfaces.
        weight = 1 + 2 * priority[ids] + 5 * evidence[3].flatten()[ids]
        ranked = (
            (torch.empty_like(weight).exponential_() / weight)
            .topk(min(budget, len(ids)), largest=False)
            .indices
        )
        ids = ids[ranked]
    elif priority is not None:
        # Reserve up to half the remaining budget for holes. When they are
        # scarce, spend the rest on detail instead of starving later keyframes.
        holes = ids[priority[ids]]
        fill = holes[: min(budget // 2, len(holes) // 32)]
        priority.zero_()
        priority[fill] = True
        # Only the first budget rows can be needed to complete the sample.
        pool = ids[:budget]
        ids = torch.cat((fill, pool[~priority[pool]]))
    ids = ids[:budget]
    if chosen is not None:
        ids = torch.cat((chosen, ids))
    return ids // width, ids % width


def new_voxels(existing, candidates, *, cells_per_meter=100):
    """Reject occupied cells and keep the first candidate in each new cell."""
    # Pack three signed 21-bit cell coordinates. The map stays near the origin
    # (10 km in each direction). Existing rows precede candidates in a stable sort.
    points = torch.cat((existing, candidates))
    x, y, z = (points * cells_per_meter).floor().long().unbind(1)
    bits = (1 << 21) - 1
    keys = ((x & bits) << 42) | ((y & bits) << 21) | (z & bits)
    ordered, permutation = keys.sort(stable=True)
    first = torch.ones_like(keys, dtype=torch.bool)
    first[permutation[1:]] = ordered[1:] != ordered[:-1]
    return first[len(existing) :]


def observe_keyframe(support, conflicts, contribution, mass, consistent, contradiction):
    """Update once per input keyframe, never on replay. Occlusion carries no evidence."""
    visible = mass >= 0.25  # summed alpha times incoming transmittance, in pixels
    agree = visible & consistent
    reject = visible & contradiction
    support.add_(agree.int()).sub_(reject.int()).clamp_(0, 8)
    conflicts.add_(reject.int()).sub_(agree.int()).clamp_(0, 8)
    # Saturate footprint area so one large splat cannot dominate the retention score.
    value = mass / (mass + 4.0)
    contribution.copy_(torch.where(visible, 0.75 * contribution + 0.25 * value, contribution))


def retention_score(opacity, support, conflicts, contribution):
    """Protect repeat contributors and demote contradicted geometry at capacity."""
    reliability = ((support - conflicts) / 4).clamp(-1, 1)
    return opacity * (1 + 0.5 * reliability + 0.25 * contribution)


@torch.no_grad()
def surface_representatives(model, support, conflicts, contribution):
    """Keep one strong contributor per occupied 2 cm cell with independent support."""
    opacity = model.opacities.detach().sigmoid().flatten()
    size = model.scales.detach().amax(1).exp()
    valid = (support >= 3) & (conflicts == 0) & (contribution >= 0.15)
    valid &= (opacity >= 0.15) & (size <= 0.6)
    rank = (contribution * opacity).masked_fill(~valid, -1)
    order = rank.argsort(descending=True, stable=True)
    # Stable sorting in new_voxels selects the highest-ranked row on ties.
    points = model.means.detach()
    first = new_voxels(points[:0], points[order], cells_per_meter=50)
    return valid & torch.empty_like(valid).scatter_(0, order, first)


@torch.no_grad()
def geometry_step(optimizer, support, conflicts, contribution):
    """Damp actual Adam displacements, including momentum, on reliable rows."""
    strength = ((support - 2) / 4).clamp(0, 1) * (contribution / 0.25).clamp(0, 1)
    strength = (0.9 * strength).masked_fill_(conflicts > 0, 0)[:, None]
    previous = []
    for group in optimizer.param_groups:
        if group["name"] in ("means", "scales", "quats"):
            (param,) = group["params"]
            if param.grad is not None:
                previous.append((param, param.clone()))
    optimizer.step()
    for param, old in previous:
        param.lerp_(old, strength)
    return strength


@torch.no_grad()
def freeze_geometry(optimizer, frozen):
    """Stop Adam moving stable geometry, including motion from its first moment."""
    mask = frozen[:, None]
    for group in optimizer.param_groups:
        if group["name"] not in ("means", "scales", "quats"):
            continue
        (parameter,) = group["params"]
        if parameter.grad is None:
            continue
        parameter.grad.masked_fill_(mask, 0)
        state = optimizer.state.get(parameter)
        if state:
            state["exp_avg"].masked_fill_(mask, 0)
