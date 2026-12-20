"""Slim a full int8 safetensors down to what inference needs (drops the unused non-EMA generator, the tokenizer encoder, etc.).

python -m flito_lite.pack [src.safetensors] [dst.safetensors]
"""

import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

KEEP_PREFIXES = (
    "velocity_estimator_ema.module.",  # generator (EMA)
    "patch_encoder.",  # learnable part of the image encoder (the DINOv2 backbone is not in the file)
    "pretrained_tokenizer.gs_decoder.",
    "pretrained_tokenizer.voxel_decoder.",
)


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".cache/huggingface/hub/flito_1step_int8.safetensors"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_lite.safetensors")
    out, total, kept = {}, 0, 0
    with safe_open(str(src), framework="pt") as f:
        meta = f.metadata() or {}
        for k in f:
            total += 1
            if k.startswith(KEEP_PREFIXES):
                out[k] = f.get_tensor(k).contiguous()
                kept += 1
    meta["packed_for"] = "flito_lite"
    save_file(out, str(dst), metadata=meta)
    print(f"{kept}/{total} tensors -> {dst} ({dst.stat().st_size / 2**30:.2f} GiB, source {src.stat().st_size / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
