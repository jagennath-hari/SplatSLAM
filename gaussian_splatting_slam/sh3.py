"""Third-order real spherical harmonics in gsplat's camera-to-point convention."""

import math

import torch


def basis3(direction):
    """Evaluate the seven degree-three terms for unit directions ending in xyz."""
    x, y, z = direction.unbind(-1)
    xx, yy, zz = x.square(), y.square(), z.square()
    a = -math.sqrt(35 / (32 * math.pi))
    b = math.sqrt(105 / (16 * math.pi))
    c = -math.sqrt(21 / (32 * math.pi)) * (4 * zz - xx - yy)
    return torch.stack(
        (
            a * y * (3 * xx - yy),
            2 * b * x * y * z,
            c * y,
            math.sqrt(7 / (16 * math.pi)) * z * (2 * zz - 3 * (xx + yy)),
            c * x,
            b * z * (xx - yy),
            a * x * (xx - 3 * yy),
        ),
        dim=-1,
    )


@torch.no_grad()
def rotate3_(coeffs, rotations, owner):
    """Rotate the degree-three block once per keyframe, then gather by owner."""
    if not len(coeffs):
        return
    # At a fixed non-nodal latitude the seven columns are scaled Fourier
    # modes of azimuth. Seven equally spaced samples give orthogonal columns,
    # so the left inverse is just a row-normalized transpose. For a world
    # rotation R, enforce B(d) C_new = B(R^T d) C_old on this exact basis.
    angles = torch.arange(7, device=coeffs.device, dtype=torch.float64) * (2 * math.pi / 7)
    z = 0.3
    r = math.sqrt(1 - z * z)
    directions = torch.stack((r * angles.cos(), r * angles.sin(), angles.new_full((7,), z)), 1)
    basis = basis3(directions)
    inverse = (basis / basis.square().sum(0)).T
    transform = (inverse @ basis3(directions @ rotations.double())).to(coeffs)
    for block, keys in zip(coeffs.split(16384), owner.split(16384)):
        block.copy_(torch.bmm(transform[keys], block))
