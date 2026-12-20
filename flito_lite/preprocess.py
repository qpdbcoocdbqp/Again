"""Image preprocessing: background removal (rembg) -> crop and center by alpha -> resize to the conditioning resolution; outputs RGBA in [0, 1]."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from flito_lite.eval_scripts import st_paper_utils


def should_remove_bg(img: Image.Image, no_rembg: bool) -> bool:
    """The remove_bg argument for preprocess_image: an image with its own transparent pixels always takes the remove_bg path (its alpha is used, not discarded); otherwise the --no-rembg flag decides."""
    has_alpha = img.mode == "RGBA" and bool((np.asarray(img)[..., 3] != 255).any())
    return has_alpha or not no_rembg


def preprocess_image(
    input_img: Image.Image,
    crop: bool = True,
    remove_bg: bool = True,
    fill_ratio: float = 0.8,
    keep_optical_axis: bool = True,
    img_resolution: int = 518,
) -> dict[str, torch.Tensor]:
    """Image preprocessing moved out of fastapi_lito_demo.py."""
    input_img = ImageOps.exif_transpose(input_img)

    if remove_bg:
        has_alpha = input_img.mode == "RGBA" and not np.all(np.array(input_img)[:, :, 3] == 255)
        if has_alpha:
            output = input_img
        else:
            import rembg

            # CPU by default: the CUDA build of onnxruntime pre-allocates about 4.6 GiB of GPU memory
            session = rembg.new_session("u2net", providers=["CPUExecutionProvider"])
            output = rembg.remove(input_img.convert("RGB"), session=session)
        output_np = np.array(output)
        alpha = output_np[:, :, 3]
    else:
        if input_img.mode != "RGBA":
            input_img = input_img.convert("RGBA")
        output_np = np.array(input_img)
        output_np[:, :, 3] = 255
        alpha = output_np[:, :, 3]

    if crop:
        cdict = st_paper_utils.determine_crop_and_pad(
            alpha=torch.from_numpy(alpha).float() / 255.0,
            keep_optical_axis=keep_optical_axis,
            fill_ratio=fill_ratio,
            th_alpha=0.8,
            pad_x_ratio=0.5,
            pad_y_ratio=0.5,
        )
        rgba = torch.from_numpy(output_np)
        rgba = rgba[cdict["crop_y1"] : cdict["crop_y2"], cdict["crop_x1"] : cdict["crop_x2"]].clone()
        pad_l, pad_r, pad_t, pad_b = cdict["pad_left"], cdict["pad_right"], cdict["pad_top"], cdict["pad_bottom"]
        if pad_l > 0 or pad_r > 0 or pad_t > 0 or pad_b > 0:
            rgba = F.pad(rgba, (0, 0, pad_l, pad_r, pad_t, pad_b), mode="constant", value=0)
        output_np = rgba.detach().cpu().clone().numpy()
    else:
        h, w = output_np.shape[:2]
        if remove_bg:
            max_dim = max(h, w)
            pad_t = (max_dim - h) // 2
            pad_b = max_dim - h - pad_t
            pad_l = (max_dim - w) // 2
            pad_r = max_dim - w - pad_l
            output_np = np.pad(output_np, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=0)
        else:
            min_dim = min(h, w)
            sy = (h - min_dim) // 2
            sx = (w - min_dim) // 2
            output_np = output_np[sy : sy + min_dim, sx : sx + min_dim]

    output = Image.fromarray(output_np.astype(np.uint8)).resize((img_resolution, img_resolution), Image.Resampling.LANCZOS)
    output_with_alpha = np.array(output).astype(np.float32) / 255.0
    premul = output_with_alpha[:, :, :3] * output_with_alpha[:, :, 3:4]
    return {
        "premultiplied_rgb": torch.from_numpy(premul).float(),
        "rgba": torch.from_numpy(output_with_alpha).float(),
    }
