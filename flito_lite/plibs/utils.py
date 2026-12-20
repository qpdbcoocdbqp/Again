import copy

import json

import math

import os

from timeit import default_timer as timer


import typing as T

import numpy as np

import torch

from flito_lite.plibs import linalg_utils, rigid_motion

def reshape(
    arr: T.Union[torch.Tensor, T.List[torch.Tensor], T.Dict[str, T.Any]],
    start: int = 0,
    end: int = -1,  # included
    shape: T.Union[int, T.List[int], T.Tuple[int]] = None,
) -> T.Union[torch.Tensor, T.List[torch.Tensor], T.Dict[str, T.Any]]:
    """
    Given a dict or a list containing tensor,
    reshape dimension `start` to `end` to the new shape
    """
    if isinstance(shape, int):
        shape = [shape]
    shape = list(shape)

    if isinstance(arr, torch.Tensor):
        arr_shape = arr.shape
        if end < 0:
            end = end + arr.ndim
        new_shape = list(arr_shape[:start]) + list(shape) + list(arr_shape[end + 1 :])
        arr = arr.reshape(*new_shape)
        return arr
    elif isinstance(arr, (list, tuple)):
        return [reshape(x, start=start, end=end, shape=shape) for x in arr]
    elif isinstance(arr, dict):
        for key, val in arr.items():
            arr[key] = reshape(val, start=start, end=end, shape=shape)
        return arr
    else:
        return arr


@linalg_utils.disable_tf32_and_autocast()
def generate_camera_rays(
    cam_poses: torch.Tensor,  # (m, 4, 4) target camera pose, cam to world
    intrinsics: torch.Tensor,  # (m, 3, 3)  intrinsic matrix of the camrea
    width_px: int,
    height_px: int,
    subsample: int = 1,  # only trace 1 ray every subsample sensor pixels
    offsets: T.Union[float, str, torch.Tensor] = "center",
    use_quick_inv_intrinsic: bool = False,
    normalize_ray_direction: bool = True,
    device: torch.device = None,
):
    """
    Generate camera rays (origin and direction) in the world coordinate.
    The function reproduces `o3d.t.geometry.RaycastingScene.create_rays_pinhole`
    when offset = ''center.

    Args:
        cam_poses:
            (m, 4, 4) homegeneous matrix that transforms the camera coord to world coord
            Note that to use the rays to render an image, you can have the y axis inverted in the cam_poses.
        intrinsics:
            (m, 3, 3) intrinsic matrix for each camera pose
        width_px:
            number of pixels on the sensor (before subsample)
        height_px:
            number of pixels on the sensor (before subsample)
        subsample:
            subsample the sensor (camera ray)
        offsets:
            float or (m, h, w) that will be added to the pixel location on the sensor
            If 0 or 'center', ray will be coming from the center of a pixel
            'rand': offset = [-0.5, 0.5)
        normalize_ray_direction:
            if True, we return normalized ray direction
        device:

    Returns:
        ray_origins_w:  (m, h', w', 3)
        ray_directions_w:  (m, h', w', 3)  normalized to unit norm

    Note:
        The function does not flip the y axis (which should be handled by the image coordinate)
        To use the rays to render an image, you can have the y axis inverted in the cam_poses.

    Important:
        This only supports pinhole camera!
    """

    if device is None:
        device = cam_poses.device

    m = cam_poses.size(0)

    # generate u v w on the sensor coord
    u, v = torch.meshgrid(
        torch.arange(0, width_px, subsample, dtype=cam_poses.dtype, device=device),
        torch.arange(0, height_px, subsample, dtype=cam_poses.dtype, device=device),
        indexing="xy",
    )  # u: (h', w') for x,  v: (h', w') for y in the sensor coord
    u = u + 0.5  # (h', w')
    v = v + 0.5  # (h', w')

    # uv1 = torch.stack((u, v, torch.ones_like(u)), dim=-1).to(dtype=cam_poses.dtype)  # (h', w', 3)
    # uv1_shape = uv1.shape  # (h', w', 3)
    # uv1 = uv1.expand(m, *uv1_shape).unsqueeze(-1)  # (m, h', w', 3, 1)
    # if isinstance(offsets, str):
    #     if offsets == 'center':
    #         pass
    #     elif offsets == 'rand':
    #         offsets = torch.rand_like(uv1) - 0.5
    #         offsets[..., 2, 0] = 0
    #         uv1 = uv1 + offsets
    #     else:
    #         raise NotImplementedError
    # elif isinstance(offsets, torch.Tensor):
    #     # given the 2d uv offset (m, 2)
    #     offsets = torch.cat([offsets, torch.zeros([m, 1], dtype=offsets.dtype, device=device)], dim=1)
    #     uv1 = uv1 + offsets.unsqueeze(1).unsqueeze(2).unsqueeze(-1) #m(m, 1, 1, 3 ,1)
    # else:
    #     raise NotImplementedError
    #
    # # compute the inverse of the intrinsic matrices
    # inv_intrinsics = torch.linalg.inv(intrinsics)  # (m, 3, 3)
    # inv_intrinsics = inv_intrinsics.reshape(m, 1, 1, 3, 3)  # (m, 1, 1, 3, 3)
    # ray_directions_c = inv_intrinsics @ uv1  # (m, h', w', 3, 1)
    #
    # # cam coord -> world coord
    # cam_poses = cam_poses.reshape(m, 1, 1, 4, 4)  # (m, 1, 1, 4, 4)
    # ray_directions_w = cam_poses[..., :3, :3] @ ray_directions_c  # (m, h', w', 3, 1), not normalized
    # ray_origins_w = cam_poses[..., :3, 3].expand(m, *uv1_shape)  # (m, h', w', 3)
    #
    # # normalize direction
    # ray_directions_w = ray_directions_w.squeeze(-1)  # (m, h', w', 3)
    # ray_directions_w = ray_directions_w / torch.linalg.vector_norm(ray_directions_w, dim=-1, keepdims=True)  # (m, h', w', 3)
    #
    # return ray_origins_w, ray_directions_w

    uv = torch.stack((u, v), dim=-1).to(dtype=cam_poses.dtype)  # (h', w', 2)
    uv_shape = uv.shape  # (h', w', 2)
    uv = uv.expand(m, *uv_shape)  # (m, h', w', 2)
    if isinstance(offsets, str):
        if offsets == "center":
            pass
        elif offsets == "rand":
            offsets = torch.rand_like(uv) - 0.5  # (m, h', w', 2)
            uv = uv + offsets
        else:
            raise NotImplementedError
    elif isinstance(offsets, torch.Tensor):
        # given the 2d uv offset (m, 2)
        uv = uv + offsets.to(dtype=uv.dtype, device=device).unsqueeze(1).unsqueeze(2)  # (m, 1, 1, 2)
    else:
        raise NotImplementedError

    return generate_camera_rays_from_uv(
        cam_poses=cam_poses,
        intrinsics=intrinsics,
        uv=uv,  # (m, h', w', 2)
        use_quick_inv_intrinsic=use_quick_inv_intrinsic,
        normalize_ray_direction=normalize_ray_direction,
        device=device,
    )


@linalg_utils.disable_tf32_and_autocast()
def generate_camera_rays_from_uv(
    cam_poses: torch.Tensor,  # (m, 4, 4) target camera pose, cam to world
    intrinsics: torch.Tensor,  # (m, 3, 3)  intrinsic matrix of the camrea
    uv: torch.Tensor,  # (m, *p, 2)
    use_quick_inv_intrinsic: bool = False,
    normalize_ray_direction: bool = True,
    device=torch.device("cpu"),
) -> T.Union[torch.Tensor, torch.Tensor]:
    """
    Generate camera rays (origin and direction) in the world coordinate given
    uv coordinate on the image. The uv coordinate on image is origin at top left,
    u to right, v to bottom.

    Args:
        cam_poses:
            (m, 4, 4) homegeneous matrix that transforms the camera coord to world coord
            Note that to use the rays to render an image, you can have the y axis inverted in the cam_poses.
        intrinsics:
            (m, 3, 3) intrinsic matrix for each camera pose
        width_px:
            number of pixels on the sensor (before subsample)
        height_px:
            number of pixels on the sensor (before subsample)
        uv:
            uv coordinate.  uv[..., 0]: u coordinate [0, w], uv[..., 1]: v coordinate [0, h],
        device:

    Returns:
        ray_origins_w:  (m, *p, 3)
        ray_directions_w:  (m, *p, 3)  normalized to unit norm

    Note:
        The function does not flip the y axis (which should be handled by the image coordinate)
        To use the rays to render an image, you can have the y axis inverted in the cam_poses.

    Important:
        This only supports pinhole camera!
    """

    m = cam_poses.size(0)
    _m, *p_shape, _2 = uv.shape
    assert m == _m
    assert _2 == 2

    uv1 = torch.cat((uv, torch.ones(_m, *p_shape, 1, dtype=uv.dtype, device=uv.device)), dim=-1).to(
        dtype=cam_poses.dtype, device=device
    )  # (m, *p, 3)

    # compute the inverse of the intrinsic matrices
    if use_quick_inv_intrinsic:
        inv_intrinsics = rigid_motion.inv_intrinsic_tensors(intrinsics.to(device=device))  # (m, 3, 3)
    else:
        inv_intrinsics = torch.linalg.inv(intrinsics.to(device=device))  # (m, 3, 3)
    inv_intrinsics = inv_intrinsics.reshape(m, *([1] * len(p_shape)), 3, 3)  # (m, 1, 1, 3, 3)
    ray_directions_c = linalg_utils.matmul(inv_intrinsics, uv1.unsqueeze(-1))  # (m, *p, 3, 1)

    # cam coord -> world coord
    cam_poses = cam_poses.reshape(m, *([1] * len(p_shape)), 4, 4).to(device=device)  # (m, *p, 4, 4)
    ray_directions_w = linalg_utils.matmul(cam_poses[..., :3, :3], ray_directions_c)  # (m, *p, 3, 1), not normalized
    ray_origins_w = cam_poses[..., :3, 3].clone().expand(m, *p_shape, 3)  # (m, *p, 3)
    ray_directions_w = ray_directions_w.squeeze(-1)  # (m, *p, 3)

    if normalize_ray_direction:
        # normalize direction
        ray_directions_w = ray_directions_w / torch.linalg.vector_norm(
            ray_directions_w, dim=-1, keepdims=True
        )  # (m, *p, 3)

    return ray_origins_w, ray_directions_w


@linalg_utils.disable_tf32_and_autocast()
def get_plucker_representation(
    ray_origin: torch.Tensor,
    ray_direction: torch.Tensor,
):
    """
    Compute the plucker representation of the rays.

    Args:
        ray_origin:
            (*, 3)
        ray_direction:
            (*, 3) normalized

    Returns:
        (*, 6)  (ro x rd, rd)
    """
    roxrd = torch.cross(ray_origin, ray_direction, dim=-1)  # (*, 3)
    plucker = torch.cat([roxrd, ray_direction], dim=-1)  # (*, 6)
    return plucker

