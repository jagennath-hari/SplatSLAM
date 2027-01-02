"""Optional geometric opacity and transmittance-aware RGB-D densification."""

import math

import torch
from torch.nn.functional import softplus


def enable_geometry(model, groups):
    """Optimize depth visibility separately from the color compositing weights."""
    model.geometry_logits = torch.nn.Parameter(torch.zeros_like(model.opacities))
    base = next(group for group in groups if group["name"] == "opacities")
    groups.append(dict(base, name="geometry_logits", params=[model.geometry_logits]))


def consistency(model):
    """Weakly anchor ambiguous or unobserved geometry without changing RGB opacity."""
    target = model.opacities.detach().sigmoid()
    return 0.01 * (model.geometry_logits.sigmoid() - target).square().mean()


def half_logit(logit):
    """Split optical thickness in two, avoiding cancellation at small opacity."""
    # sigmoid(child) = 1 - sqrt(1 - sigmoid(parent)).
    return logit - softplus(0.5 * softplus(logit))


def brush_children(extra, count, scales, axes):
    """Brush's symmetric three-axis split, without its screen-extent cap.

    The mapper retains only a scalar projected radius. Brush's screen
    cap requires the normalized bounding box extent along each axis.
    See ArthurBrussee/brush@532458c, crates/brush-train/src/train.rs.
    """
    power = 1 / math.sqrt(2)
    variance = scales.square()
    ratio = variance / variance.amax(1, keepdim=True).clamp_min(1e-30)
    width = 1 - (1 - power) * ratio
    local = scales * (1 - width.square()).clamp_min(0).sqrt()
    shift = torch.bmm(axes, local.unsqueeze(-1)).squeeze(-1)
    extra["means"][:count] -= shift
    extra["means"][count:] += shift
    extra["scales"] += width.log().repeat(2, 1)
    for name in ("opacities", "geometry_logits"):
        if name in extra:
            # 1 - (1 - alpha)^power, using optical thickness for stability.
            child = -torch.expm1(-power * softplus(extra[name][:count]))
            extra[name].copy_(torch.logit(child, eps=1 / 255).repeat(2, 1))


def split_children(extra, count, scales, axes, *, major=None):
    """Match parent-center transmittance and the mixture's split-axis variance.

    Default to the largest local axis. For two children with means ±s
    and width w in parent standard deviations, use w²+s²=1. Each child's
    center contribution attenuates by exp(-s²/(2w²)). Bound the displacement
    so the compensated opacity never exceeds the original, even for nearly
    opaque surfaces. Projected footprints remain an approximation.
    """
    fields = ["opacities"]
    if "geometry_logits" in extra:
        fields.append("geometry_logits")
    parent = extra["opacities"][:count]
    if len(fields) == 2:
        parent = torch.maximum(parent, extra["geometry_logits"][:count])
    # s <= 0.6 limits the shrink to 20% along the major axis.
    attenuation = softplus(-0.5 * softplus(parent)).clamp_max(0.5 * (0.6 / 0.8) ** 2)
    width = (1 + 2 * attenuation).rsqrt()
    if major is None:
        major = scales.argmax(1, keepdim=True)
    direction = axes.gather(2, major[:, None].expand(-1, 3, -1)).squeeze(-1)
    shift = direction * scales.gather(1, major) * (2 * attenuation).sqrt() * width
    extra["means"][:count] += shift
    extra["means"][count : 2 * count] -= shift
    extra["scales"][: 2 * count].scatter_add_(1, major.repeat(2, 1), width.log().repeat(2, 1))
    for key in fields:
        logits = extra[key][:count]
        # Convert the center opacity back to the child's peak opacity. Roundoff
        # for logits near saturation must never manufacture an infinite logit.
        peak = half_logit(logits).sigmoid() * attenuation.exp()
        child = torch.minimum(logits, torch.logit(peak, eps=torch.finfo(peak.dtype).eps))
        extra[key][: 2 * count] = child.repeat(2, 1)


@torch.no_grad()
def prepare_resize(model, optimizer, additions, parents, split_count, transmit):
    """Rebalance retained clones before gathering survivor rows and their Adam state."""
    if hasattr(model, "geometry_logits") and parents is None:
        additions["geometry_logits"] = additions["opacities"]
    if not transmit or parents is None:
        return
    clones = parents[2 * split_count :]
    if not len(clones):
        return
    for key in ("opacities", "geometry_logits"):
        if key not in additions:
            continue
        param = getattr(model, key)
        half = half_logit(param[clones])
        param[clones] = half
        additions[key][2 * split_count :] = half
        state = optimizer.state.get(param)
        if state:
            state["exp_avg"][clones] = 0
            state["exp_avg_sq"][clones] = 0
