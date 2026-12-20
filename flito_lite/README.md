# flito_lite

Standalone inference build of FLiTo 1-step image-to-3D: pure PyTorch, runs directly on Windows, and does not depend on the original ml-lito / ml-flito repos,
pixi, pytorch3d, spconv, nvdiffrast, kaolin or xformers.

```
python -m flito_lite.pack                       # one-off: slim the int8 file down to what inference needs (1.70 -> 0.84 GiB)
python -m flito_lite --image main.png --out main.ply --weights <flito_1step_int8_lite.safetensors>
```
The output is a standard 3D Gaussian Splatting `.ply`. Common options: `--seed` fixes the noise; `--no-rembg` skips background removal (the whole image is treated as opaque; an image with its own transparent background uses that alpha automatically, so the flag is not needed for it);
`--quant-dino` also quantizes DINOv2 (saves about 0.9 GiB of VRAM but the output error grows noticeably; off by default).

## External resources needed at run time (downloaded and cached automatically on first use)
- int8 weights file (`--weights`, default `~/.cache/huggingface/hub/flito_1step_int8.safetensors`)
- Meta DINOv2 ViT-L/14-reg weights (`torch.hub` cache)
- TRELLIS sparse-structure decoder (`huggingface_hub`, `microsoft/TRELLIS-image-large`)
- rembg u2net background-removal model (runs on CPU to keep VRAM free)

## Code origin and licenses
`models/ plibs/ trellis/ dinov2/ eval_scripts/` are sliced out of the original sources (only inference-reachable definitions are kept; content is copied verbatim
apart from import paths, and DINOv2 weight loading is built into this package).
License texts are in `licenses/`: Apple ml-flito / ml-lito (apple-amlr, non-commercial research use), TRELLIS, Meta DINOv2 (Apache-2.0).
`config.py` is machine-generated from the original ckpt config and the lito.yaml bundled with the tokenizer.
Hand-written parts: `pipeline.py`, `int8.py`, `preprocess.py`, `pack.py`, `__main__.py`.

## Verification (RTX 5070 Laptop 8GB, torch 2.14+cu132)
- With the original fp32 weights and the same random seed, compared against the original repo's implementation: the latent and all five Gaussian fields are bit-identical (difference 0.0).
- Relative latent error between int8 and fp32 is about 11% (DINOv2 kept in fp32); about 36% if DINOv2 is quantized too.
