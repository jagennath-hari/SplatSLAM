"""Bounded angular color updates on an RGB-D window with fixed geometry."""

import math

import torch


def fit_views(window):
    """Spread the fitting views over the active history, reserving the penultimate view."""
    count = min(5, len(window) - 1)
    past = [window[round(i * (len(window) - 3) / max(count - 2, 1))] for i in range(count - 1)]
    return [*past, window[-1]]


def angular_step(rows, bases, rest):
    """Take a gradient step only in the angular subspace spanned by valid observations."""
    rhs, weight = torch.stack(rows, 1).split((3, 1), dim=-1)
    basis = torch.stack(bases, 1)
    total = weight.sum(1)
    mean = (basis * weight).sum(1) / total.clamp_min(1e-6)

    # The degree-one real basis is a scaled orthogonal transform of a unit
    # ray. Measure chord distance there so higher bands never widen the gate.
    chord2 = (basis[:, :, :3] - basis[:, -1:, :3]).square().sum(2) * (4 * math.pi / 3)
    seen = weight[..., 0] >= 0.1
    span = (chord2 * seen).amax(1, keepdim=True)
    count = seen.sum(1, keepdim=True)
    active = []
    for order, degrees in enumerate((3, 6, 12), 1):
        eligible = seen[:, -1:] & (count >= order + 2)
        eligible &= span >= 2 * (1 - math.cos(math.radians(degrees)))
        active.append(eligible.expand(-1, 2 * order + 1))
    enabled = torch.cat(active, 1)

    # Centering separates the DC step. The trace upper-bounds the largest
    # eigenvalue of the weighted normal matrix. Its use avoids an ill-posed
    # 15x15 solve with at most five views, without projecting to a single axis.
    design = (basis - mean[:, None]) * enabled[:, None]
    trace = (weight * design.square().sum(-1, keepdim=True)).sum(1)
    grad = torch.bmm(design.transpose(1, 2), rhs)
    delta = grad / (trace + 0.0025 * total + 0.001)[:, None]

    # Bound directional color by 0.06 RGB/channel for *any* ray by the SH
    # addition theorem. Leave previously learned but unsupported bands intact.
    budget = 0.06**2 * (4 * math.pi / 15)
    fixed = rest * (~enabled)[..., None]
    remaining = (budget - fixed.square().sum(1, keepdim=True)).clamp_min(0)
    trial = (rest + delta) * enabled[..., None]
    norm2 = trial.square().sum(1, keepdim=True).clamp_min(1e-12)
    proposal = fixed + trial * (remaining / norm2).clamp_max(1).sqrt()
    compensation = (mean[..., None] * (proposal - rest)).sum(1)
    return compensation, proposal
