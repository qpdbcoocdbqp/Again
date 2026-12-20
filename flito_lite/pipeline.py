"""FLiTo 1-step inference pipeline: image -> generator samples shape tokens -> tokenizer decodes 3D Gaussians -> .ply.

Inference path only. The sampling (single-step MeanFlow) and decoding logic follows, section by section, the original repo's
LiToDiTTrainer.inference_sample_latent_imf / get_image_conditioning /
LightTokenizationTrainer.inference_init_coords_for_decoder / estimate_occ_grid / estimate_gaussians.
Submodule names match the original state_dict, so the original weights (including the int8 file) load directly.
"""

import json
import math

import torch
from safetensors.torch import load_file

from flito_lite import config as C
from flito_lite.models.dino import SpatialDinov2
from flito_lite.models.dit_imf import MultiHeadFullSelfDiffusionTransformer
from flito_lite.models.point_decoder import GaussianDecoderXv, SSLatentDecoder
from flito_lite.plibs import gs_utils, ppoint, sh_utils
from flito_lite.trellis.models.sparse_structure_vae import SparseStructureDecoder


def _set_numerics() -> None:
    """Same global numerics settings as the original repo (top level of lito_trainer.py). The original results were produced under them:
    fp32 conv/rnn use TF32 and fp16/bf16 matmul avoids reduced-precision reduction. Without them the output differs at bf16 level."""
    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if (major, minor) >= (2, 9):
        torch.backends.fp32_precision = "none"
        torch.backends.cuda.matmul.fp32_precision = "none"
        torch.backends.cudnn.fp32_precision = "none"
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        torch.backends.cudnn.rnn.fp32_precision = "tf32"
    else:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


_set_numerics()

ATTN_BACKEND = "pytorch"  # xformers / flash_attn are usually unavailable on Windows; plain PyTorch attention is enough


class _Holder(torch.nn.Module):
    """Keeps state_dict keys as `velocity_estimator_ema.module.*` (originally an EMA wrapper)."""

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module


class _Tokenizer(torch.nn.Module):
    """Decoder side of the tokenizer; keys: pretrained_tokenizer.{gs_decoder,voxel_decoder}.*"""

    def __init__(self):
        super().__init__()
        self.gs_decoder = GaussianDecoderXv(**C.GS_DECODER)
        self.voxel_decoder = SSLatentDecoder(**C.VOXEL_DECODER)


def load_ss_decoder() -> SparseStructureDecoder:
    """Decoder of the TRELLIS sparse-structure VAE (Hugging Face; downloaded once, then served from cache)."""
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(C.TRELLIS_REPO, C.TRELLIS_SS_DECODER + ".json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    decoder = SparseStructureDecoder(**cfg["args"])
    decoder.load_state_dict(load_file(hf_hub_download(C.TRELLIS_REPO, C.TRELLIS_SS_DECODER + ".safetensors")))
    return decoder.eval().requires_grad_(False)


class FLiTo(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_encoder = SpatialDinov2(**C.DINO)  # contains Meta DINOv2 (weights loaded separately)
        self.velocity_estimator_ema = _Holder(MultiHeadFullSelfDiffusionTransformer(**C.DIT))
        self.pretrained_tokenizer = _Tokenizer()
        self.ss_decoder = load_ss_decoder()
        self.eval().requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    # ------------------------------------------------------------------ sampling
    def get_image_conditioning(self, rgba: torch.Tensor) -> torch.Tensor:
        """rgba: (b, q, h, w, 4) in [0, 1], rgb is straight alpha -> (b, q * tokens, dim_cond)."""
        straight_rgb, alpha = rgba[..., :3], rgba[..., 3:4]
        out = self.patch_encoder(
            premultiplied_rgb=(straight_rgb * alpha).permute(0, 1, 4, 2, 3),  # (b, q, 3, h, w)
            xyz_w=None,
            plucker=None,
            alpha=alpha.permute(0, 1, 4, 2, 3),  # (b, q, 1, h, w)
            H_c2w=None,
            intrinsic=None,
            drop_camera=None,
            use_grad_checkpointing=False,
        )
        feat = out["out_tokens"]  # (b, q, num_extra + phpw, d)
        b, q, n, d = feat.shape
        return feat.reshape(b, q * n, d)

    @torch.no_grad()
    def sample_latent(
        self, rgba: torch.Tensor, steps: int = 1, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """rgba: (h, w, 4) in [0, 1] -> unnormalized shape tokens (1, num_latent, dim_latent)."""
        device = self.device
        assert rgba.ndim == 3 and rgba.shape[-1] == 4
        cond_rgba = rgba[None, None].to(device)  # (1, 1, h, w, 4)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            cond_tokens = self.get_image_conditioning(cond_rgba)  # (1, nc, dc)
            x0 = torch.randn(1, C.NUM_LATENT, C.DIM_LATENT, device=device, generator=generator)
            x = self._imf_sampling(x0, cond_tokens, steps)
        return x * C.LATENT_STD + C.LATENT_MEAN  # restore the tokenizer scale

    def _imf_sampling(self, x0: torch.Tensor, cond_tokens: torch.Tensor, num_steps: int) -> torch.Tensor:
        model = self.velocity_estimator_ema.module
        b, device = x0.shape[0], x0.device
        ts = torch.linspace(C.T_EPS, 1.0, num_steps + 1, dtype=torch.float, device=device)
        zeros = torch.zeros((b,), dtype=torch.float, device=device)
        cfg_scale_t = torch.full((b,), 1.0, dtype=torch.float, device=device)  # this model does not use cfg
        cfg_end_t = torch.full((b,), 1.0, dtype=torch.float, device=device)
        autocast_enabled = torch.is_autocast_enabled(device.type)
        # Nested autocast as in the original: the outer one is off so the state accumulates in fp32, and it is switched back on for the network forward
        with torch.autocast(device_type=device.type, enabled=False):
            x = x0.float()
            for i in range(num_steps):
                with torch.autocast(device_type=device.type, enabled=autocast_enabled):
                    u = model(
                        tokens=x,
                        t_start=ts[i].reshape(1).expand(b),
                        t_end=ts[i + 1].reshape(1).expand(b),
                        cfg_scale=cfg_scale_t,
                        cfg_start_time=zeros,
                        cfg_end_time=cfg_end_t,
                        cond=cond_tokens,
                        cond_drop_mask=None,
                        modality_idxs=[0],  # u-head (mean velocity)
                        attn_backend=None,
                        rope_coord_tokens=None,
                        rope_coord_cond=None,
                        rope_coord_t_start=None,
                        rope_coord_t_end=None,
                        rope_coord_t_delta=None,
                        rope_coord_cfg_scale=None,
                        rope_coord_cfg_start_time=None,
                        rope_coord_cfg_end_time=None,
                        rope_use_grad_checkpointing=False,
                        ffn_use_grad_checkpointing=False,
                    )[0]
                x = x.float() + (ts[i + 1] - ts[i]).reshape(1, 1, 1).float() * u.float()
        return x

    # ------------------------------------------------------------------ decoding
    @torch.no_grad()
    def _occupied_voxels(self, latent: torch.Tensor) -> ppoint.PackedPoint:
        """voxel decoder -> TRELLIS decoder -> 64^3 occupancy grid -> centers of occupied voxels (packed)."""
        b = latent.shape[0]
        ss_latent = self.pretrained_tokenizer.voxel_decoder(latent)["ss_latent"]  # (b, d, 16, 16, 16)
        with torch.autocast(device_type=ss_latent.device.type, dtype=torch.bfloat16, enabled=True):
            logit = self.ss_decoder(ss_latent)  # (b, 1, 64, 64, 64)
        occ = logit.to(dtype=ss_latent.dtype).sigmoid() >= C.OCC_THRESHOLD
        g = C.OCC_GRID_SIZE
        assert occ.shape[-3:] == (g, g, g), occ.shape
        bijk = torch.nonzero(occ[:, 0].permute(0, 3, 2, 1), as_tuple=False)  # (num_voxels, 4)
        cell = 2.0 / g  # coordinate range [-1, 1]
        xyz = (bijk[:, 1:].float() + 0.5) * cell - 1.0
        xyz = xyz[torch.argsort(bijk[:, 0])]
        seq_lens = torch.bincount(bijk[:, 0], minlength=b)
        return ppoint.PackedPoint(
            coord=xyz.to(device=latent.device, dtype=torch.float32), seq_lens=seq_lens.to(device=latent.device)
        )

    @torch.no_grad()
    def decode_gaussians(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        """latent: (1, num_latent, dim_latent) -> dict(xyz_w, rgb_sh, opacity, scaling, quaternion)."""
        b, nl, dl = latent.shape
        device = latent.device
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):  # default fp16, same as the original
            init_coord = self._occupied_voxels(latent)
            if init_coord.bn == 0:
                raise RuntimeError("voxel decoder predicted no occupied cells (is the input image blank?)")
            latent_coord = ppoint.PackedPoint(
                coord=torch.zeros(b * nl, 3, dtype=latent.dtype, device=device), seq_lens=[nl] * b
            )
            gs_dicts = self.pretrained_tokenizer.gs_decoder(
                latent_coord=latent_coord,
                latent=latent.reshape(b * nl, dl),
                given_region_coord=init_coord,
                use_grad_checkpointing=False,
                attn_backend=ATTN_BACKEND,
            )
        return gs_dicts[0]


def save_ply(gs: dict[str, torch.Tensor], path: str) -> int:
    """Save the result of decode_gaussians as a standard 3DGS .ply and return the number of Gaussians."""
    n = math.prod(gs["xyz_w"].shape[:-1])
    g = gs_utils.Gaussians(
        sh_degree=sh_utils.get_sh_degree_from_total_dim(gs["rgb_sh"].size(-2)),
        xyz_w=gs["xyz_w"].reshape(n, 3),
        rgb_sh=gs["rgb_sh"].reshape(n, -1, 3),
        rgb_sh_dc=None,
        rgb_sh_rest=None,
        scaling_logit=None,
        quaternion_prenorm=None,
        opacity_logit=None,
        scaling=gs["scaling"].reshape(n, 3),
        quaternion=gs["quaternion"].reshape(n, 4),
        opacity=gs["opacity"].reshape(n, 1),
        min_scaling=0,
        scaling_activation_type="none",
    )
    g.save_ply(filename=str(path))
    return n
