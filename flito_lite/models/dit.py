import typing as T

import einops

from timm.models.vision_transformer import DropPath, Mlp


import torch

from torch import nn


import torch.nn.functional as F

from flito_lite.models.layers import CrossAttentionLayer, FinalLayer, SelfAttentionLayer

def pixart_modulate(x, shift, scale):
    return x * (1 + scale) + shift


class ConditionEmbedder(nn.Module):
    """
    Embeds condition tokens into vector representations. Also handles dropout for classifier-free guidance.
    """

    def __init__(
        self,
        dim_cond_token,
        dim_hidden,
        cond_drop_prob,
    ):
        super().__init__()
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.y_proj = Mlp(
            in_features=dim_cond_token,
            hidden_features=dim_hidden,
            out_features=dim_hidden,
            act_layer=approx_gelu,
            drop=0.0,
        )
        self.register_buffer("y_embedding", nn.Parameter(torch.randn(dim_cond_token) / dim_cond_token**0.5))
        self.cond_drop_prob = cond_drop_prob

    def token_drop(
        self,
        cond: torch.Tensor,  # (b, n, d)
        force_drop_ids: torch.Tensor = None,  # (b,) bool, if true, condition will be dropped
    ):
        """
        Drops cond to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(cond.shape[0], device=cond.device) < self.cond_drop_prob  # (b,)
        else:
            drop_ids = force_drop_ids == 1  # (b,)
        cond = torch.where(drop_ids[:, None, None], self.y_embedding, cond)
        return cond  # (b, n, d)

    def forward(
        self,
        cond: torch.Tensor,  # (b, n, d)
        train: bool,
        force_drop_ids: torch.Tensor = None,  # (b,) long, bidxs whose cond should be dropped
    ):
        if train:
            assert cond.shape[-1] == self.y_embedding.shape[-1]
        use_dropout = self.cond_drop_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            cond = self.token_drop(cond, force_drop_ids)
        cond = self.y_proj(cond)
        return cond


class Linear(nn.Linear):
    def reset_parameters(self) -> None:
        torch.nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            torch.nn.init.constant_(self.bias, 0)


class SwiGLUFeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, multiple_of=256):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = Linear(dim, hidden_dim, bias=False)
        self.w2 = Linear(hidden_dim, dim, bias=True)
        self.w3 = Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

