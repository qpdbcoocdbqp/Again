import copy

import gc

import math

import os

from timeit import default_timer as timer


import typing as T

import imageio.v3 as iio

import numpy as np

import torch

from flito_lite.plibs import gs_utils, rigid_motion

try:
    from flito_lite.trainers import st_trainer
except ImportError:
    st_trainer = None


def determine_crop_and_pad(
    alpha: torch.Tensor,
    keep_optical_axis: bool = True,
    fill_ratio: float = 0.9,
    th_alpha: float = 0.8,
    pad_x_ratio: float = 0.5,
    pad_y_ratio: float = 0.5,
):
    """
    Given an alpha map of an object-centric image,
    determine the crop and pad to create an input
    conditioning image.

    The function determines the crop and pad only ---
    no actually cropping nor resizing is applied.

    Args:
        alpha:
            (h, w) float [0, 1]
        keep_optical_axis:
            bool, if True, it keeps the optical axis at the center of the cropped image.
        fill_ratio:
            float, how large the object occupies the field of view
        th_alpha:
            float
        pad_x_ratio:
            float, [0, 1]. how much padding to be assigned to the left of the padding
        pad_y_ratio:
            float, [0, 1]. how much padding to be assigned to the top of the padding

    Returns:
        crop_x1:
            int, left most along width
        crop_y1:
            int, top most along height
        crop_x2:
            int, right most along width
        crop_y2:
            int, bottom most along height
        pad_left:
            int, how much to pad after cropping on the left
        pad_right:
            int, how much to pad after cropping on the right
        pad_top:
            int, how much to pad after cropping on the top
        pad_bottom:
            int, how much to pad after cropping on the bottom
    Notes:
        the resulted image can be cropped and padded with
        ```
            # rgb: (f, h, w, 3)
            rgb = rgb[:, crop_y1:crop_y2, crop_x1:crop_x2]  # (num_frames, h', w', 3)
            if pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0:
                rgb = torch.nn.functional.pad(
                    rgb,  # (num_frames, h', w', 3)
                    ((0, 0, pad_left, pad_right, pad_top, pad_bottom)),
                    mode="constant",
                    value=0,
                )  # (num_frames, h', w', 3)
        ```
    """
    h = alpha.size(-2)
    w = alpha.size(-1)

    rows = torch.any(alpha > th_alpha, dim=1)  # (h,)  bool
    cols = torch.any(alpha > th_alpha, dim=0)  # (w,)  bool

    y_min, y_max = torch.where(rows)[0][[0, -1]]
    x_min, x_max = torch.where(cols)[0][[0, -1]]

    x_min = x_min.item()
    x_max = x_max.item()
    y_min = y_min.item()
    y_max = y_max.item()

    if keep_optical_axis:
        center_x = w / 2
        center_y = h / 2
        bbox_size = max(
            max(abs(x_max - center_x), abs(x_min - center_x)),
            max(abs(y_max - center_y), abs(y_min - center_y)),
        )
        bbox_size = bbox_size * 2
    else:
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        bbox_size = max(x_max - x_min, y_max - y_min)

    crop_size = int(bbox_size / fill_ratio)  # the image size we should crop before resize
    pad_size = crop_size - bbox_size

    pad_x_front = pad_size * pad_x_ratio
    pad_y_front = pad_size * pad_y_ratio

    crop_x1 = int(center_x - bbox_size / 2 - pad_x_front)
    crop_y1 = int(center_y - bbox_size / 2 - pad_y_front)
    crop_x2 = crop_x1 + crop_size
    crop_y2 = crop_y1 + crop_size

    pad_left = max(0, -crop_x1)
    pad_top = max(0, -crop_y1)
    pad_right = max(0, crop_x2 - w)
    pad_bottom = max(0, crop_y2 - h)

    crop_x1 = max(0, crop_x1)
    crop_y1 = max(0, crop_y1)
    crop_x2 = min(w, crop_x2)
    crop_y2 = min(h, crop_y2)

    return dict(
        crop_x1=crop_x1,
        crop_y1=crop_y1,
        crop_x2=crop_x2,
        crop_y2=crop_y2,
        pad_left=pad_left,
        pad_right=pad_right,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
    )

