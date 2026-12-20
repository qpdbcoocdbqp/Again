import copy

import math

import typing as T

import warnings

import numpy as np

from scipy.spatial.transform import Rotation


import torch

from flito_lite.plibs import linalg_utils

@linalg_utils.disable_tf32_and_autocast()
def get_cross_product_matrix(
    v: T.Union[np.ndarray, torch.Tensor],
) -> T.Union[np.ndarray, torch.Tensor]:
    """
    Given a (*, 3) vector v, return a (*, 3, 3) cross_product matrix [v]_x,
    such that for all (3,) vector u, we have v * u = [v]_x * u.

    Vx = np.array([
        [0,    -v[2],  v[1]],
        [v[2],   0,   -v[0]],
        [-v[1], v[0],    0],
    ])

    """
    is_numpy = False
    if isinstance(v, np.ndarray):
        is_numpy = True
        v = torch.from_numpy(v)

    *b_shape, d = v.shape
    assert d == 3
    Vx = torch.zeros(*b_shape, 3, 3, dtype=v.dtype, device=v.device)
    Vx[..., 0, 1] = -v[..., 2]
    Vx[..., 0, 2] = v[..., 1]
    Vx[..., 1, 2] = -v[..., 0]
    Vx = Vx - Vx.transpose(-1, -2)

    if is_numpy:
        Vx = Vx.detach().cpu().numpy()

    return Vx  # (*, 3, 3)


@linalg_utils.disable_tf32_and_autocast()
def inv_intrinsic_tensors(intrinsic: torch.Tensor):
    """
    Compute the inverse of intrinsic matrices, assuming
    [fx s cx; 0 fy cy; 0 0 b]

    Args:
        intrinsic: (*, 3, 3)

    Returns:
        inv_intrinsic: (*, 3, 3)
    """

    fx = intrinsic[..., 0, 0]
    s = intrinsic[..., 0, 1]
    cx = intrinsic[..., 0, 2]
    fy = intrinsic[..., 1, 1]
    cy = intrinsic[..., 1, 2]
    b = intrinsic[..., 2, 2]

    inv_intrinsic = torch.zeros_like(intrinsic)
    inv_intrinsic[..., 0, 0] = 1 / fx
    inv_intrinsic[..., 0, 1] = -s / (fx * fy)
    inv_intrinsic[..., 0, 2] = -(cx * fy - cy * s) / (b * fx * fy)
    inv_intrinsic[..., 1, 1] = 1 / fy
    inv_intrinsic[..., 1, 2] = -cy / (b * fy)
    inv_intrinsic[..., 2, 2] = 1 / b

    return inv_intrinsic

