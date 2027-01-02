"""Real degree-two harmonics in the gsplat camera-to-Gaussian convention."""

import math

import torch

_SCALE = math.sqrt(15 / (16 * math.pi))
_INV_SQRT3 = 1 / math.sqrt(3)


def basis2(direction):
    """Evaluate coefficients 4 through 8 for unit directions ending in (x, y, z)."""
    x, y, z = direction.unbind(-1)
    xx, yy = x.square(), y.square()
    return _SCALE * torch.stack(
        (2 * x * y, -2 * y * z, (2 * z.square() - xx - yy) * _INV_SQRT3, -2 * x * z, xx - yy),
        dim=-1,
    )


@torch.no_grad()
def rotate2_(coeffs, rotations, owner):
    """Rotate each Gaussian's (5, 3) SH block by its owner's world rotation."""
    if not len(coeffs):
        return coeffs

    # basis2(d)[i] = _SCALE * d.T @ Q[i] @ d. The five symmetric traceless
    # matrices are orthogonal with squared Frobenius norm 2. Rotate each
    # matrix by R Q R.T and project back once per keyframe, shared by RGB.
    s = _INV_SQRT3
    q = coeffs.new_tensor(
        [
            [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
            [[0, 0, 0], [0, 0, -1], [0, -1, 0]],
            [[-s, 0, 0], [0, -s, 0], [0, 0, 2 * s]],
            [[0, 0, -1], [0, 0, 0], [-1, 0, 0]],
            [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
        ]
    )
    r = rotations.to(coeffs)[:, None]
    rotated = r @ q @ r.transpose(-2, -1)
    transform = 0.5 * (q.flatten(1) @ rotated.flatten(2).transpose(1, 2))

    # Bound the gathered 5x5 transforms and output scratch on large maps.
    for block, keys in zip(coeffs.split(16384), owner.split(16384)):
        block.copy_(torch.bmm(transform[keys], block))
    return coeffs
