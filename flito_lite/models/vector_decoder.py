import copy

import math

import typing as T

from timm.models.vision_transformer import Mlp


try:
    import xformers
    import xformers.ops as xops

    _SwiGLU = xformers.ops.SwiGLU
except ImportError:
    xformers = None
    xops = None
    from flito_lite.models.layers import SwiGLU as _SwiGLU


import torch

from flito_lite.models import layers, perceiver_encoder

from flito_lite.models.layers import FinalLayer

from flito_lite.plibs import utils

class Upsample2DLayer(torch.nn.Module):
    """
    Upsample by nearest neighbor, followed by a conv layer.
    """

    def __init__(
        self,
        scale_factor: int,
        in_channels: int,
        out_channels: int,
        add_conv: bool = True,
    ):
        super().__init__()
        self.scale_factor = int(scale_factor)
        self.add_conv = add_conv

        if self.scale_factor % 2 == 0:
            kernel_size = self.scale_factor + 1
        else:
            kernel_size = self.scale_factor

        padding = (kernel_size - 1) // 2

        if self.add_conv:
            self.conv = torch.nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
            )
        else:
            self.conv = None

    def forward(self, x: torch.Tensor):
        """
        Args:
            x:
                (b, c, h, w)

        Returns:
            (b, c, h * s, w * s)
        """

        x = torch.nn.functional.interpolate(
            input=x,  # (b, c, h, w)
            scale_factor=self.scale_factor,
            mode="nearest-exact",
            align_corners=None,
            antialias=False,
        )  # (b, c, h', w')

        if self.add_conv:
            x = self.conv(x)

        return x


class VectorDecoder(torch.nn.Module):
    """
    Architecture overview:

    We first use a perceiver encoder (learned z (queries) -> shape token (key, value))
    to gather information from shape tokens. Then we gradually upsample z.


    Input: shape token s

    Let z be a set of learned init query. The shape of z is (q, ho, wo)
    z <- perceiver_encoder(q=z, kv=s)

    for i in range(L):
      z <- upsample(z)    # (q, h, w) -> (q, 2h, 2w)
      z <- block_diagonal_attention_within(q, ho, wo)

    z <- final_linear(z)
    """

    def __init__(
        self,
        dim_input_token: int,
        init_query_q: int,
        init_query_h: int,
        init_query_w: int,
        init_method: str,
        dim_output: int,
        # perceiver
        dim_perceiver: int,
        perceiver_num_blocks: int,
        perceiver_dim_qkv: int,
        perceiver_num_self_attn: int,
        perceiver_num_self_heads: int,
        perceiver_num_cross_heads: int,
        perceiver_dropout_prob: float,
        perceiver_use_rmsnorm: bool,
        perceiver_mlp_ratio: int,
        perceiver_add_write_back: bool,
        # super-res
        upsample_num_blocks: int,
        upsample_kernel_size: int,
        #
        perceiver_mlp_type: str = "timm",
        perceiver_linear_in_attn_add_bias: bool = True,
        perceiver_mlp_add_bias: bool = True,
    ):
        super().__init__()
        self.dim_input_token = dim_input_token
        self.init_shape = (init_query_q, init_query_h, init_query_w)
        self.dim_perceiver = dim_perceiver
        self.init_method = init_method
        self.dim_output = dim_output

        # init query
        if self.init_method == "learned_randn":
            self.init_query = torch.nn.Parameter(torch.randn(*self.init_shape, self.dim_perceiver))  # (q, h, w, d)
        elif self.init_method == "learned_randn+poshw":
            assert self.dim_perceiver % 4 == 0
            self.hw_pos_encoder = layers.FourierEmbed(
                dim_pos=2,  # 2hw
                include_input=False,
                min_freq_log2=0,
                max_freq_log2=math.log2(max(self.init_shape[1:])) + 1,
                num_freqs=self.dim_perceiver // 4,
                log_sampling=True,
            )  # output dim = 2hw * num_freqs * 2sin_cos
            self.q_pos_encoder = torch.nn.Embedding(
                num_embeddings=self.init_shape[0],
                embedding_dim=self.dim_perceiver,
            )
            self.dim_pos_output = self.hw_pos_encoder.dim_out
            assert self.dim_perceiver == self.dim_pos_output, f"{self.dim_perceiver}, {self.dim_pos_output}"
            self.init_query = torch.nn.Parameter(torch.randn(*self.init_shape, self.dim_perceiver))  # (q, h, w, d)
        elif self.init_method == "learned_randn+poszyx":
            assert self.dim_perceiver % 4 == 0
            self.zyx_pos_encoder = layers.FourierEmbed(
                dim_pos=3,  # 3zyx
                include_input=True,
                min_freq_log2=0,
                max_freq_log2=math.log2(max(self.init_shape[1:])) + 1,
                num_freqs=self.dim_perceiver // 4,
                log_sampling=True,
            )  # output dim = 3qhw * num_freqs * 2sin_cos + 3xyz
            self.dim_pos_output = self.zyx_pos_encoder.dim_out
            self.init_query_linear = torch.nn.Linear(
                in_features=self.dim_pos_output,
                out_features=self.dim_perceiver,
            )
            self.init_query = torch.nn.Parameter(torch.randn(*self.init_shape, self.dim_perceiver))  # (q, h, w, d)

        else:
            raise NotImplementedError

        # perceiver encoder
        self.encoder = perceiver_encoder.PerceiverEncoder(
            dim_latent=self.dim_perceiver,
            dim_token=self.dim_input_token,
            num_blocks=perceiver_num_blocks,
            dim_qkv=perceiver_dim_qkv,
            num_self_attn=perceiver_num_self_attn,
            num_self_heads=perceiver_num_self_heads,
            num_cross_heads=perceiver_num_cross_heads,
            dropout_prob=perceiver_dropout_prob,
            use_rmsnorm=perceiver_use_rmsnorm,
            mlp_ratio=perceiver_mlp_ratio,
            add_write_back=perceiver_add_write_back,
            keep_block_bug=False,
            mlp_type=perceiver_mlp_type,
            linear_in_attn_add_bias=perceiver_linear_in_attn_add_bias,
            mlp_add_bias=perceiver_mlp_add_bias,
        )
        # output is dim_perceiver

        # upsample layer (b, q*h*w, d) -> (b, q*2h*2w, d)
        blocks = []
        current_shape = [s for s in self.init_shape]
        current_dim = self.dim_perceiver
        for block_idx in range(upsample_num_blocks):
            block_dict = dict()

            # print(f'block_idx: {block_idx}, current_dim: {current_dim}')

            # we use conv2d with stride for the upsampling:
            # (b, q*h*w, d) -> (bq, d, h, w) -> (bq, d, 2h, 2w) -> (bq, 2h, 2w, d) -> (b, q*2h*2w, d)
            assert current_dim // 2 >= 1
            block_dict["conv"] = Upsample2DLayer(
                scale_factor=upsample_kernel_size,
                in_channels=current_dim,
                out_channels=current_dim // 2,
            )
            current_dim = current_dim // 2
            current_shape = [
                current_shape[0],
                current_shape[1] * upsample_kernel_size,
                current_shape[2] * upsample_kernel_size,
            ]

            # print(f'  after upsample dim: {current_dim}')
            # print(f'  current_shape: {current_shape}')

            # block diagonal self attention (centered)
            block_dict["self_center"] = layers.SelfAttentionLayer(
                dim_in=current_dim,
                dim_qkv=current_dim * 2,
                num_heads=perceiver_num_self_heads,
                dropout_prob=perceiver_dropout_prob,
                use_rmsnorm=perceiver_use_rmsnorm,
            )

            block_dict = torch.nn.ModuleDict(block_dict)
            blocks.append(block_dict)

        self.blocks = torch.nn.ModuleList(blocks)
        self.output_shape = current_shape  # (3qhw,)
        self.dim_upsample_output = current_dim

        # final linear layer
        if self.dim_upsample_output != self.dim_output:
            self.final_linear = torch.nn.Linear(
                in_features=self.dim_upsample_output,
                out_features=self.dim_output,
            )
        else:
            self.final_linear = None

    def forward(
        self,
        input_tokens: torch.Tensor,
    ):
        """
        Args:
            input_tokens:
                (b, num_tokens, dim_input_token)

        Returns:
            output_map:
                (b, q, hu, wu, dim_output)
        """

        b, m, dim_in = input_tokens.shape
        q, h, w = self.init_shape
        qhw = q * h * w

        if self.init_method in ["learned_randn+poshw", "learned_randn+posqhw"]:
            qidxs, hidxs, widxs = torch.meshgrid(
                torch.arange(q, device=input_tokens.device),
                torch.arange(h, device=input_tokens.device),
                torch.arange(w, device=input_tokens.device),
                indexing="ij",
            )  # (q, h, w)
            qhw_idxs = torch.stack([qidxs, hidxs, widxs], dim=-1)  # (q, h, w, 3qhw)
        elif self.init_method in ["learned_randn+poszyx"]:
            qidxs, hidxs, widxs = torch.meshgrid(
                (torch.arange(q, device=input_tokens.device) + 0.5) * (2.0 / q) - 1,
                (torch.arange(h, device=input_tokens.device) + 0.5) * (2.0 / h) - 1,
                (torch.arange(w, device=input_tokens.device) + 0.5) * (2.0 / w) - 1,
                indexing="ij",
            )  # (q, h, w)
            qhw_idxs = torch.stack([qidxs, hidxs, widxs], dim=-1)  # (q, h, w, 3qhw)
        else:
            qhw_idxs = None

        # get init query
        if self.init_method == "learned_randn":
            latents = self.init_query.expand(b, q, h, w, self.dim_perceiver)  # (b, q, h, w, d)
        elif self.init_method == "learned_randn+poshw":
            latents = self.init_query.expand(b, q, h, w, self.dim_perceiver)  # (b, q, h, w, d)
            hw_pose = self.hw_pos_encoder(qhw_idxs[..., 1:].expand(b, q, h, w, 2))  # (b, q, h, w, dim_pose)
            q_pose = (
                self.q_pos_encoder(qhw_idxs[..., 0]).unsqueeze(0).expand(b, q, h, w, self.dim_perceiver)
            )  # (q, h, w, dim_pose)
            latents = latents + hw_pose + q_pose
        elif self.init_method == "learned_randn+posqhw":
            latents = self.init_query.expand(b, q, h, w, self.dim_perceiver)  # (b, q, h, w, d)
            qhw_pose = self.qhw_pos_encoder(qhw_idxs.expand(b, q, h, w, 3))  # (b, q, h, w, dim_pose)
            latents = latents + qhw_pose
        elif self.init_method == "learned_randn+poszyx":
            latents = self.init_query.expand(b, q, h, w, self.dim_perceiver)  # (b, q, h, w, d)
            qhw_pose = self.zyx_pos_encoder(qhw_idxs.expand(b, q, h, w, 3))  # (b, q, h, w, dim_pose)
            latents = latents + self.init_query_linear(qhw_pose)
        else:
            raise NotImplementedError

        # perceiver encoder
        latents = self.encoder(
            input_tokens=input_tokens,  # (b, m, dim_in)
            latent_tokens=latents.reshape(b, qhw, self.dim_perceiver),  # (b, qhw, d)
            return_all_layers=False,
        )  # (b, qhw, d)
        latents = latents.reshape(b * q, h, w, latents.size(-1))  # (bq, h, w, d)
        latents = latents.permute(0, 3, 1, 2)  # (bq, d, h, w)

        # print(f'b, q, h, w: {b}, {self.init_shape}')
        # print(f'after encoder, latent shape: {latents.shape}')

        # upsample
        block_h = self.init_shape[1]
        block_w = self.init_shape[2]
        for block_idx, block in enumerate(self.blocks):
            # latents: (bq, d, h, w)

            conv = block["conv"]
            self_center = block["self_center"]

            # print(f'block_idx = {block_idx}:')

            # conv upsampling
            latents = conv(latents)  # (bq, du, hu, wu)
            # print(f'  after conv, latent shape: {latents.shape}')

            # self_attn
            _bq, du, hu, wu = latents.shape
            nh = hu // block_h
            nw = wu // block_w
            latents = latents.reshape(_bq, du, nh, block_h, nw, block_w)
            latents = latents.permute(0, 2, 4, 3, 5, 1)  # (_bq, nh, nw, block_h, block_w, du)
            latents = latents.reshape(_bq * nh * nw, block_h * block_w, du)  # (_bq * nh * nw, block_h * block_w, du)

            latents = self_center(latents)  # (_bq * nh * nw, block_h * block_w, du)
            du = latents.size(-1)
            latents = latents.reshape(_bq, nh, nw, block_h, block_w, du)
            latents = latents.permute(0, 5, 1, 3, 2, 4)  # (bq, du, nh, block_h, nw, block_w)
            latents = latents.reshape(_bq, du, hu, wu)  # (bq, du, hu, wu)

            # print(f'  after 1st, latent shape: {latents.shape}')

        # latents: (bq, d, h, w) -> (b, q, h, w, d)
        _bq, du, hu, wu = latents.shape
        latents = latents.permute(0, 2, 3, 1).reshape(b, q, hu, wu, du)  # (b, q, hu, wu, du)

        # final linear
        if self.final_linear is not None:
            latents = self.final_linear(latents)  # (b, q, hu, wu, du)

        return latents  # (b, q, hu, wu, du)

