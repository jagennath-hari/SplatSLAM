"""Single-entry caches for derived data owned by one camera or RGB-D sample."""

import torch


def cached_view_value(owner, key, inputs, prepare):
    """Reuse a result only while all source tensors and their versions match."""
    entry = owner.get(key)
    if entry is not None:
        sources, versions, value = entry
        if all(
            x is src and not x.requires_grad and x._version == v
            for x, src, v in zip(inputs, sources, versions, strict=True)
        ):
            return value
        del owner[key]

    value = prepare(*inputs)
    # Inference tensors lack version counters. Never retain their derived values
    # or reuse a target's autograd graph across mapping steps.
    if not torch.is_inference_mode_enabled() and all(
        not x.is_inference() and not x.requires_grad for x in inputs
    ):
        owner[key] = inputs, tuple(x._version for x in inputs), value
    return value
