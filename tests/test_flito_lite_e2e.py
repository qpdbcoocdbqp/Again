"""flito_lite 端到端冒煙測試：需要 CUDA 與 slim int8 權重，缺任一就略過。"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

WEIGHTS = Path.home() / ".cache/huggingface/hub/flito_1step_int8_lite.safetensors"

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and WEIGHTS.exists()), reason="需要 CUDA 與 flito_1step_int8_lite.safetensors"
)


def test_generate_finite_gaussians(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    from flito_lite import config as C
    from flito_lite.int8 import load_int8_weights
    from flito_lite.pipeline import FLiTo, save_ply
    from flito_lite.preprocess import preprocess_image, should_remove_bg

    arr = np.zeros((256, 256, 4), np.uint8)
    arr[64:192, 80:176] = (200, 60, 40, 255)
    img = Image.fromarray(arr, "RGBA")
    rgba = preprocess_image(img, remove_bg=should_remove_bg(img, True), img_resolution=C.COND_PX)["rgba"]

    model = FLiTo()
    load_int8_weights(model, str(WEIGHTS), external_prefixes=("patch_encoder.dinov2_model.", "ss_decoder."))
    model.to("cuda")
    gen = torch.Generator("cuda").manual_seed(0)
    latent = model.sample_latent(rgba, steps=1, generator=gen)
    assert torch.isfinite(latent).all()
    assert 0.5 < latent.std().item() < 4  # 正規化尺度下 LATENT_STD≈1.65

    gs = model.decode_gaussians(latent)
    assert all(torch.isfinite(v).all() for v in gs.values() if v.is_floating_point())
    assert save_ply(gs, str(tmp_path / "o.ply")) > 1000
