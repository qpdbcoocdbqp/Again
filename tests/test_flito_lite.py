"""flito_lite 的 CPU 單元測試 (不需 GPU / 權重)。"""

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from flito_lite.int8 import Int8Linear, _quantize, load_int8_weights
from flito_lite.preprocess import preprocess_image, should_remove_bg


def test_int8_linear_fp16_no_overflow():
    """回歸：先 x@q 再乘 scale 會在 fp16 溢位成 NaN；scale 必須先乘進權重。"""
    torch.manual_seed(0)
    w = torch.randn(64, 4096) * 0.02
    x = torch.randn(8, 4096) * 40
    q, scale = _quantize(w)
    y = Int8Linear(q, scale, None)(x.half())
    ref = x @ w.T
    assert torch.isfinite(y).all()
    assert ((y.float() - ref).norm() / ref.norm()) < 0.02


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(8, 4)
        self.norm = torch.nn.Module()
        self.norm.scale = torch.nn.Parameter(torch.zeros(4))
        self.ext = torch.nn.Linear(2, 2)


def _tiny_file(tmp_path, with_norm=True):
    q, scale = _quantize(torch.randn(4, 8))
    t = {"lin.weight.qweight": q, "lin.weight.scale": scale, "lin.bias": torch.ones(4)}
    if with_norm:
        t["norm.scale"] = torch.full((4,), 3.0)
    path = tmp_path / "w.safetensors"
    save_file(t, str(path))
    return str(path)


def test_load_int8_weights_replaces_linear_and_loads_norm_scale(tmp_path):
    m = _Tiny()
    load_int8_weights(m, _tiny_file(tmp_path), external_prefixes=("ext.",))
    assert isinstance(m.lin, Int8Linear)
    assert torch.equal(m.norm.scale.data, torch.full((4,), 3.0))  # RMSNorm 的 scale 不是量化 scale


def test_load_int8_weights_raises_on_uncovered_param(tmp_path):
    with pytest.raises(RuntimeError, match="does not cover"):
        load_int8_weights(_Tiny(), _tiny_file(tmp_path, with_norm=False), external_prefixes=("ext.",))


@pytest.mark.parametrize("no_rembg", [False, True])
def test_transparent_input_keeps_alpha(no_rembg):
    arr = np.zeros((64, 64, 4), np.uint8)
    arr[16:48, 16:48] = (255, 0, 0, 255)
    img = Image.fromarray(arr, "RGBA")
    assert should_remove_bg(img, no_rembg)
    rgba = preprocess_image(img, remove_bg=should_remove_bg(img, no_rembg), img_resolution=64)["rgba"]
    solid = rgba[..., 3] > 0.5 if rgba.shape[-1] == 4 else rgba[3] > 0.5
    r = rgba[..., 0][solid] if rgba.shape[-1] == 4 else rgba[0][solid]
    assert solid.any() and (r > 0.9).float().mean() > 0.95


def test_opaque_input_honours_no_rembg_flag():
    img = Image.new("RGBA", (8, 8), (1, 2, 3, 255))
    assert should_remove_bg(img, False) and not should_remove_bg(img, True)
