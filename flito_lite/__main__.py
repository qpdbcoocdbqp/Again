"""python -m flito_lite --image main.png --out main.ply"""

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # @torch.compile inside the model fails on the Windows inductor; run eager

import torch
from PIL import Image

from flito_lite import config as C
from flito_lite.int8 import load_int8_weights, quantize_remaining_linears
from flito_lite.pipeline import FLiTo, save_ply
from flito_lite.preprocess import preprocess_image, should_remove_bg

DEFAULT_WEIGHTS = Path.home() / ".cache/huggingface/hub/flito_1step_int8.safetensors"
DINOV2_PREFIX = "patch_encoder.dinov2_model."  # Meta DINOv2 weights are loaded separately, not in the FLiTo int8 file
SS_PREFIX = "ss_decoder."  # TRELLIS decoder weights are loaded separately


def gpu_stat(tag: str) -> None:
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        g = 2**30
        print(f"[GPU {tag}] card in use {(total - free) / g:.2f} GiB | torch allocated {torch.cuda.memory_allocated() / g:.2f}"
              f" | peak {torch.cuda.max_memory_allocated() / g:.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(prog="flito_lite")
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("flito_out.ply"))
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="int8 safetensors")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None, help="fix the initial noise so results are reproducible")
    ap.add_argument("--no-rembg", action="store_true",
                    help="skip background removal and treat the whole image as an opaque object. An image with a transparent background (RGBA) uses its own alpha automatically, so this is not needed for it")
    ap.add_argument("--quant-dino", action="store_true",
                    help="also quantize Meta DINOv2 to int8, saving about 0.9 GiB of VRAM; measured latent error rises from about 11%% to about 36%%, so it is off by default")
    args = ap.parse_args()

    device = torch.device(args.device)
    t0 = time.time()
    model = FLiTo()  # CPU fp32 skeleton (contains DINOv2 weights and the TRELLIS decoder)
    stats = load_int8_weights(model, str(args.weights), external_prefixes=(DINOV2_PREFIX, SS_PREFIX))
    print(f"int8 weights: {stats['linear']} Linear -> Int8Linear, {stats['other']} non-Linear dequantized, "
          f"{stats['plain']} unquantized tensors, {stats['skipped']} unused keys skipped")
    if args.quant_dino:
        n, saved = quantize_remaining_linears(model)
        print(f"DINOv2 extra quantization: {n} Linear layers, saves about {saved:.2f} GiB")
    model.to(device)
    print(f"loaded in {time.time() - t0:.1f}s")
    gpu_stat("model ready")

    img = Image.open(args.image).convert("RGBA")
    # remove_bg=True: use the alpha if present, otherwise run rembg; remove_bg=False: treat the whole image as opaque
    rgba = preprocess_image(img, remove_bg=should_remove_bg(img, args.no_rembg), img_resolution=C.COND_PX)["rgba"]

    if args.seed is not None:
        torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    latent = model.sample_latent(rgba, steps=args.steps)
    print(f"  sampling: {time.time() - t0:.2f}s")
    t0 = time.time()
    gs = model.decode_gaussians(latent)
    print(f"  decoding: {time.time() - t0:.2f}s")
    n = save_ply(gs, str(args.out))
    gpu_stat("done")
    print(f"done: {args.out.resolve()} ({n} Gaussians)")


if __name__ == "__main__":
    main()
