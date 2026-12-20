import contextlib

import io

import math

import typing as T

from timm.models.vision_transformer import Mlp


try:
    import xformers
    import xformers.ops

    _SwiGLU = xformers.ops.SwiGLU
except ImportError:
    xformers = None
    from flito_lite.models.layers import SwiGLU as _SwiGLU


import torch

import torch.nn.functional

from flito_lite.models.layers import SwiGLU as SwiGLU_raw

from flito_lite.plibs import linalg_utils, sh_utils, utils

from flito_lite.plibs.ppoint import PackedPoint

try:
    with contextlib.redirect_stdout(io.StringIO()):  # TRELLIS prints its sparse and attention backends on import
        import flito_lite.trellis.models.structured_latent_vae.decoder_mesh as slat_vae_mesh
        import flito_lite.trellis.modules.sparse as sp

        import flito_lite.integrations.trellis.representations.mesh as trellis_mesh

    TRELLIS_IMPORTED = True
    TRELLIS_IMPORT_ERROR = None  # else: why the TRELLIS sparse head is unavailable, for `sdf_mesh`'s error message
except Exception as e:  # noqa: BLE001
    # Only the mesh decoder's TRELLIS sparse head (MeshDecoder_v2's sparse_impl="trellis") needs these modules,
    # and its sparse backends (spconv, flash_attn) are not available on every install (e.g. macOS);
    # sparse_impl="lito" runs without them. Everything else in this file works without them.
    TRELLIS_IMPORT_ERROR = f"{type(e).__name__}: {e}"
    slat_vae_mesh = None
    sp = None
    trellis_mesh = None
    TRELLIS_IMPORTED = False


from flito_lite.models.layers import CrossAttentionLayer, FinalLayer, SelfAttentionLayer, get_pos_enc_cls, modulate

from flito_lite.models.perceiver_encoder import PerceiverEncoder

from flito_lite.models.spoint_encoder import SPointPerceiverEncoder

from flito_lite.models.vector_decoder import VectorDecoder

def get_output_mlp(
    dim_in: int,
    dim_hidden: int,
    dim_out: int,
    num_layers: int,
    mlp_type: str,
    mlp_add_bias: bool,
    contract: bool,
    force_fp32_for_final_layer: bool = False,
):
    # dim_in -> dim_hidden -> dim_in -> dim_hidden -> dim_in -> dim_out
    layers = []
    current_dim = dim_in
    for layer_idx in range(num_layers):
        layers.append(
            torch.nn.LayerNorm(
                normalized_shape=current_dim,
                eps=1e-6,
            )
        )
        if mlp_type == "timm":
            approx_gelu = lambda: torch.nn.GELU(approximate="tanh")
            layers.append(
                Mlp(
                    in_features=current_dim,
                    hidden_features=dim_hidden,
                    act_layer=approx_gelu,
                    drop=0,
                    bias=mlp_add_bias,
                    out_features=dim_in if contract else dim_hidden,
                )
            )
        elif mlp_type == "swiglu":
            layers.append(
                _SwiGLU(
                    in_features=current_dim,
                    hidden_features=dim_hidden,
                    out_features=dim_in if contract else dim_hidden,
                    bias=mlp_add_bias,
                )
            )
        elif mlp_type == "swiglu_raw":
            layers.append(
                SwiGLU_raw(
                    in_features=current_dim,
                    hidden_features=dim_hidden,
                    out_features=dim_in if contract else dim_hidden,
                    bias=mlp_add_bias,
                )
            )
        else:
            raise NotImplementedError

        current_dim = dim_in if contract else dim_hidden

    layers.append(
        FinalLayer(
            dim_input=current_dim,
            dim_output=dim_out,
            force_fp32=force_fp32_for_final_layer,
        )
    )
    return torch.nn.Sequential(*layers)


class GaussianDecoderXv(torch.nn.Module):
    """
    Gaussian decoder estimates 3d gaussians given shape token.

    latent (packed) + init query (packed) -> perceiver -> shape mlp + color mlp -> gaussians
    """

    def __init__(
        self,
        dim_latent: int,
        given_point_inputs: T.List[str],  # 'xyz', 'xyz_encoded'
        num_given_mlp_layers: int,
        # perceiver
        perceiver_dim: int,
        perceiver_num_blocks: int,
        perceiver_num_self_attn: int,
        perceiver_cross_attn_type: str,  # 'global', 'localized_knn', 'localized_voxel'
        perceiver_self_attn_type: str,  # 'global', 'localized_knn', 'localized_voxel'
        # gs
        gs_expansion_ratio: int,
        gs_num_output_mlp_layers: int,
        gs_shape_outputs: T.List[str],
        gs_color_outputs: T.List[str],
        #
        extra_latent_inputs: T.List[str] = None,  # "latent_xyz"  "latent_xyz_encoded"
        num_latent_mlp_layers: int = 0,
        region_coord_src: str = "input",  # "input", "latent_coord"
        # perceiver attention settings
        perceiver_num_in_cluster: T.Union[int, T.List[int]] = None,
        perceiver_num_clusters: T.Union[int, T.List[int]] = None,
        perceiver_cross_cell_widths: T.Union[float, T.List[float]] = None,
        perceiver_self_cell_widths: T.Union[float, T.List[float]] = None,
        # region properties
        region_scaling: float = 2 / 64.0,  # radius of a region voxel
        # gaussian properties
        rgb_sh_degree: int = 0,  # 0-4
        bound_output_rgb: bool = True,
        fixed_bound_output_rgb_bug: bool = False,
        # properties
        use_unit_opacity: bool = False,
        opacity_logit_bias: float = 0.0,
        opacity_logit_scale: float = 1.0,
        min_opacity: float = None,
        max_opacity: float = None,
        min_opacity_clip: float = None,
        max_opacity_clip: float = None,
        max_scaling: float = None,
        scaling_activation: str = "sigmoid",
        scaling_scalar: float = 1.0,
        scaling_logit_bias: float = 0.0,
        min_scaling: float = 0.0,
        num_heads: int = 8,
        mlp_type: str = "timm",
        linear_in_attn_add_bias: bool = True,
        mlp_add_bias: bool = True,
        # positional encoding for point
        pos_enc_name_xyz: str = "fourier",
        pos_enc_config: T.Dict[str, T.Any] = dict(
            dim_pos=3,
            include_input=False,
            min_freq_log2=0,
            max_freq_log2=12,
            num_freqs=32,
            log_sampling=True,
        ),
        use_fp32_for_final_layer: bool = False,
    ):
        super().__init__()
        self.dim_latent = dim_latent
        self.gaussian_expansion_ratio = gs_expansion_ratio
        self.gs_expansion_ratio = gs_expansion_ratio
        self.given_point_inputs = given_point_inputs

        self.init_gaussian_bookkeep(
            region_scaling=region_scaling,
            rgb_sh_degree=rgb_sh_degree,
            bound_output_rgb=bound_output_rgb,
            fixed_bound_output_rgb_bug=fixed_bound_output_rgb_bug,
            use_unit_opacity=use_unit_opacity,
            opacity_logit_bias=opacity_logit_bias,
            opacity_logit_scale=opacity_logit_scale,
            min_opacity=min_opacity,
            max_opacity=max_opacity,
            min_opacity_clip=min_opacity_clip,
            max_opacity_clip=max_opacity_clip,
            max_scaling=max_scaling,
            scaling_activation=scaling_activation,
            scaling_scalar=scaling_scalar,
            scaling_logit_bias=scaling_logit_bias,
            min_scaling=min_scaling,
        )

        # perceiver
        self.xyz_encoding = get_pos_enc_cls(pos_enc_name_xyz)(
            **pos_enc_config,
        )
        assert self.given_point_inputs is not None
        self.given_point_start_dim_dict = dict()
        self.given_point_num_dim_dict = dict()
        current_dim = 0
        for name in self.given_point_inputs:
            if name == "xyz":
                self.given_point_start_dim_dict[name] = current_dim
                self.given_point_num_dim_dict[name] = 3
                current_dim += 3
            elif name == "xyz_encoded":
                self.given_point_start_dim_dict[name] = current_dim
                self.given_point_num_dim_dict[name] = self.xyz_encoding.dim_out
                current_dim += self.xyz_encoding.dim_out
            else:
                raise NotImplementedError
        self.point_linear_dim_in = current_dim
        self.point_linear = torch.nn.Linear(
            in_features=self.point_linear_dim_in,
            out_features=perceiver_dim,
        )
        if num_given_mlp_layers is not None and num_given_mlp_layers > 0:
            self.point_mlp = get_output_mlp(
                dim_in=perceiver_dim,
                dim_hidden=perceiver_dim,
                dim_out=perceiver_dim,
                num_layers=num_given_mlp_layers,
                mlp_type=mlp_type,
                mlp_add_bias=mlp_add_bias,
                contract=False,
            )
        else:
            self.point_mlp = None

        # adjust latent dimension to account for xyz
        self.region_coord_src = region_coord_src
        self.extra_latent_inputs = extra_latent_inputs if extra_latent_inputs is not None else []
        for name in self.extra_latent_inputs:
            if name == "latent_xyz":
                self.dim_latent += 3
            elif name == "latent_xyz_encoded":
                self.dim_latent += self.xyz_encoding.dim_out
            else:
                raise NotImplementedError
        if num_latent_mlp_layers is not None and num_latent_mlp_layers > 0:
            self.latent_mlp = get_output_mlp(
                dim_in=self.dim_latent,
                dim_hidden=perceiver_dim,
                dim_out=perceiver_dim,
                num_layers=num_latent_mlp_layers,
                mlp_type="swiglu_raw" if mlp_type == "swiglu" else mlp_type,
                mlp_add_bias=mlp_add_bias,
                contract=False,
            )
            dim_latent_in = perceiver_dim
        else:
            self.latent_mlp = None
            dim_latent_in = self.dim_latent

        self.perceiver = SPointPerceiverEncoder(
            dim_latent=perceiver_dim,  # query
            dim_token=dim_latent_in,  # kv
            num_blocks=perceiver_num_blocks,
            dim_qkv=perceiver_dim,
            cross_attn_type=perceiver_cross_attn_type,
            self_attn_type=perceiver_self_attn_type,
            num_in_cluster=perceiver_num_in_cluster,
            num_clusters=perceiver_num_clusters,
            cross_cell_widths=perceiver_cross_cell_widths,
            self_cell_widths=perceiver_self_cell_widths,
            num_self_attn=perceiver_num_self_attn,
            num_self_heads=num_heads,
            num_cross_heads=num_heads,
            dropout_prob=0,
            use_rmsnorm=True,
            mlp_ratio=4,
            mlp_type=mlp_type,
            linear_in_attn_add_bias=linear_in_attn_add_bias,
            mlp_add_bias=mlp_add_bias,
            add_kv_linear=True,
        )

        # gs output mlp
        self.gs_shape_outputs = gs_shape_outputs
        self.gs_color_outputs = gs_color_outputs
        self.gs_shape_info = self.get_gs_info(output_types=self.gs_shape_outputs)
        self.gs_color_info = self.get_gs_info(output_types=self.gs_color_outputs)

        self.gs_output_shape_mlp = get_output_mlp(
            dim_in=perceiver_dim,
            dim_hidden=perceiver_dim,
            dim_out=self.gs_shape_info["total_dim"] * self.gs_expansion_ratio,
            num_layers=gs_num_output_mlp_layers,
            mlp_type=mlp_type,
            mlp_add_bias=mlp_add_bias,
            contract=False,
            force_fp32_for_final_layer=use_fp32_for_final_layer,
        )
        self.gs_output_color_mlp = get_output_mlp(
            dim_in=perceiver_dim,
            dim_hidden=perceiver_dim,
            dim_out=self.gs_color_info["total_dim"] * self.gs_expansion_ratio,
            num_layers=gs_num_output_mlp_layers,
            mlp_type=mlp_type,
            mlp_add_bias=mlp_add_bias,
            contract=False,
            force_fp32_for_final_layer=use_fp32_for_final_layer,
        )

    def init_gaussian_bookkeep(
        self,
        region_scaling: float,
        rgb_sh_degree: int,  # 0-4
        bound_output_rgb: bool,
        fixed_bound_output_rgb_bug: bool = False,
        use_unit_opacity: bool = False,
        opacity_logit_bias: float = 0.0,
        opacity_logit_scale: float = 1.0,
        min_opacity: float = None,
        max_opacity: float = None,
        min_opacity_clip: float = None,
        max_opacity_clip: float = None,
        max_scaling: float = None,
        scaling_activation: str = "softplus",
        scaling_scalar: float = 1.0,
        scaling_logit_bias: float = 0.0,
        min_scaling: float = 0.0,
    ):
        self.region_scaling = region_scaling
        self.rgb_sh_degree = rgb_sh_degree
        self.bound_output_rgb = bound_output_rgb
        self.fixed_bound_output_rgb_bug = fixed_bound_output_rgb_bug
        self.use_unit_opacity = use_unit_opacity
        self.opacity_logit_bias = opacity_logit_bias
        self.opacity_logit_scale = opacity_logit_scale
        self.min_opacity = min_opacity
        self.max_opacity = max_opacity
        self.min_opacity_clip = min_opacity_clip
        self.max_opacity_clip = max_opacity_clip
        self.max_scaling = max_scaling
        self.scaling_activation = scaling_activation
        self.scaling_scalar = scaling_scalar
        self.scaling_logit_bias = scaling_logit_bias
        self.min_scaling = min_scaling

        self.dim_rgb = ((self.rgb_sh_degree + 1) ** 2) * 3
        dim_scaling = 3

        # we set opacity to be 0.99 directly
        if self.use_unit_opacity:
            dim_opacity = 0
        else:
            dim_opacity = 1

        # individual dimension
        self.output_num_dim_dict = dict(
            xyz_w=3,  # (3,)
            opacity_logit=dim_opacity,  # (1,)
            scaling_logit=dim_scaling,  # (3,)
            quaternion_prenorm=4,  # (4,)
            rgb_sh=self.dim_rgb,  # (sh+1)**2 * 3
            normal_w=3,  # (3,)
            albedo=3,  # (3,)
            roughness_metallic=2,  # (2,)
        )

    def get_gs_info(self, output_types: T.List[str]):
        total_dim = 0
        start_dim_dict = dict()
        num_dim_dict = dict()
        for i in range(len(output_types)):
            assert output_types[i] in self.output_num_dim_dict
            start_dim_dict[output_types[i]] = total_dim
            num_dim_dict[output_types[i]] = self.output_num_dim_dict[output_types[i]]
            total_dim += self.output_num_dim_dict[output_types[i]]

        return dict(
            total_dim=total_dim,
            start_dim_dict=start_dim_dict,
            num_dim_dict=num_dim_dict,
        )

    def decode_gs(
        self,
        out: torch.Tensor,
        info: T.Dict[str, T.Any],
        scaling_logit_bias: float,
        scaling_scalar: float,
        min_scaling: float = None,
        max_scaling: float = None,
    ) -> T.Dict[str, torch.Tensor]:
        """
        Extract feature from out.

        Args:
            out:
                (*, d)
            info:
                total_dim:
                start_dim_dict:  key -> start_dim
                num_dim_dict:   key -> ndim
            scaling_scalar:


        Returns:

        """
        assert "total_dim" in info
        assert out.size(-1) == info["total_dim"]
        out_dict = dict()
        for key in info["start_dim_dict"]:
            arr = out[..., info["start_dim_dict"][key] : info["start_dim_dict"][key] + info["num_dim_dict"][key]]

            if key == "xyz_w":
                out_dict["xyz_w"] = arr  # (*, 3)

            elif key == "quaternion_prenorm":
                quaternion = torch.nn.functional.normalize(arr, dim=-1)  # (*, 4)
                out_dict["quaternion"] = quaternion  # (*, 4)

            elif key == "scaling_logit":
                scaling_logit = arr
                scaling_logit = scaling_logit + scaling_logit_bias
                if self.scaling_activation == "exp":
                    scaling = linalg_utils.exp(scaling_logit)  # (*, 2 or 3)
                elif self.scaling_activation == "softplus":
                    scaling = torch.nn.functional.softplus(scaling_logit)  # (*, 2 or 3)
                elif self.scaling_activation == "sigmoid":
                    scaling = scaling_logit.sigmoid()  # (*, 2 or 3)
                else:
                    raise NotImplementedError
                scaling = scaling * scaling_scalar

                if min_scaling is not None and min_scaling > 1e-8:
                    scaling = (scaling**2 + min_scaling**2).sqrt()

                # if self.use_2d_gaussians:
                #     scaling_z = 1e-6 * torch.ones(
                #         *scaling.shape[:-1], 1, dtype=scaling.dtype, device=scaling.device
                #     )  # (b, num_gaussian, 1)
                #     scaling = torch.cat(
                #         [
                #             scaling,  # (b, num_gaussian, 2)
                #             scaling_z,  # (b, num_gaussian, 1)
                #         ],
                #         dim=-1,
                #     )  # (b, num_gaussian, 3)

                if max_scaling is not None:
                    scaling = torch.clamp(scaling, max=max_scaling)

                out_dict["scaling"] = scaling

            elif key == "rgb_sh":
                if self.bound_output_rgb:
                    assert self.rgb_sh_degree == 0, f"{self.rgb_sh_degree=}"
                    arr = sh_utils.RGB2SH(arr.sigmoid())
                arr = utils.reshape(
                    arr,
                    start=-1,
                    end=-1,
                    shape=[(self.rgb_sh_degree + 1) ** 2, 3],
                )
                out_dict["rgb_sh"] = arr  # (*, (sh+1)**2, 3)

            elif key == "opacity_logit":
                if self.bound_output_rgb and not self.fixed_bound_output_rgb_bug:
                    arr = sh_utils.RGB2SH(arr.sigmoid())

                arr = self.opacity_logit_scale * arr + self.opacity_logit_bias
                opacity = arr.sigmoid()  # (*, 1)

                if self.min_opacity is not None or self.max_opacity is not None:
                    min_opacity = self.min_opacity if self.min_opacity is not None else 0
                    max_opacity = self.max_opacity if self.max_opacity is not None else 1
                    opacity = opacity * (max_opacity - min_opacity) + min_opacity

                if self.min_opacity_clip is not None or self.max_opacity_clip is not None:
                    opacity = torch.clamp(opacity, min=self.min_opacity_clip, max=self.max_opacity_clip)

                out_dict["opacity"] = opacity  # (*, 1)

            elif key == "normal_w":
                normal_w = torch.nn.functional.normalize(arr, dim=-1)  # (*, 3)

                # flip normal_w so it is on the same hemisphere as (0, 0, 1)
                ref_dir = torch.tensor([0.0, 0.0, 1.0], dtype=normal_w.dtype, device=normal_w.device)  # (3,)
                with torch.no_grad():
                    _sign = ((normal_w.detach() * ref_dir).sum(dim=-1) >= 0).to(
                        dtype=normal_w.dtype
                    ) * 2 - 1  # (*,) {1, -1}
                normal_w = normal_w * _sign.unsqueeze(-1)  # (*, 3)

                out_dict["normal_w"] = normal_w  # (*, 3)

            elif key == "albedo":
                out_dict["albedo"] = arr  # (*, 3rgb)

            elif key == "roughness_metallic":
                out_dict["roughness_metallic"] = arr  # (*, 2_roughness_metallic)

            else:
                raise NotImplementedError

        return out_dict

    def forward(
        self,
        latent_coord: PackedPoint,  # (n1+n2+...+nb, dn)
        latent: torch.Tensor,  # (n1+n2+...+nb, dim_latent)
        given_region_coord: T.Optional[PackedPoint],  # (m1+m2+...+mb, dn)
        use_grad_checkpointing: bool = False,
        attn_backend: str = "xformers",
    ):
        """
        Args:
            latent_coord:
                (n1+n2+...+nb, dn), packed latent coordinate to indicate sample boundary,
                ie, only latent_coord.seq_lens is important, the coordinate can be dummy.
            latent:
                (n1+n2+...+nb, d)
            given_region_coord:
                (m1+m2+...+mb, dn)

        Returns:
            (b,) list of dict containing
                xyz_w:
                    (num_occ_cells, num_gaussian_per_cell, 3xyz_w) [-1, 1]
                scaling:
                    (num_occ_cells, num_gaussian_per_cell, 3xyz), after activation
                quaternion:
                    (num_occ_cells, num_gaussian_per_cell, 4xyzw), normalized
                opacity:
                    (num_occ_cells, num_gaussian_per_cell, 1), [0, 1]
                rgb_sh:
                    (num_occ_cells, (sh_degree+1)**2, 3rgb), raw
        """

        if self.region_coord_src == "input":
            assert given_region_coord is not None
        elif self.region_coord_src == "latent_coord":
            assert latent_coord is not None
            given_region_coord = latent_coord

            if isinstance(given_region_coord, torch.Tensor):
                _b, _l, _dn = given_region_coord.shape
                given_region_coord = PackedPoint(
                    coord=given_region_coord.reshape(_b * _l, _dn),  # (bl, dn)
                    seq_lens=[_l] * _b,
                )
        else:
            raise NotImplementedError(self.region_coord_src)

        # print(f"given_region_coord.coord: {given_region_coord.coord}")
        # print(f"given_region_coord.seq_lens: {given_region_coord.seq_lens}")

        assert isinstance(given_region_coord, PackedPoint), f"{type(given_region_coord)}"

        init_query = []
        for name in self.given_point_inputs:
            if name == "xyz":
                init_query.append(given_region_coord.coord)  # (bm, 3)
            elif name == "xyz_encoded":
                assert self.xyz_encoding is not None
                init_query.append(self.xyz_encoding(given_region_coord.coord))  # (bm, d)
            else:
                raise NotImplementedError
        init_query = torch.cat(init_query, dim=-1) if len(init_query) > 1 else init_query[0]  # (bm, d)
        init_query = self.point_linear(init_query)  # (bm, d)
        if self.point_mlp is not None:
            init_query = self.point_mlp(init_query)  # (bm, d)

        # construct latent
        latent = [latent]
        for name in self.extra_latent_inputs:
            if name == "latent_xyz":
                latent.append(latent_coord.coord)  # (bl, 3)
            elif name == "latent_xyz_encoded":
                assert self.xyz_encoding is not None
                latent.append(self.xyz_encoding(latent_coord.coord))  # (bl, d)
            else:
                raise NotImplementedError
        latent = torch.cat(latent, dim=-1) if len(latent) > 1 else latent[0]  # (bl, d)
        if self.latent_mlp is not None:
            # print(f"latent: {latent.shape}, {latent.dtype}, {latent.device}")
            latent = self.latent_mlp(latent)  # (bl, d)

        # perceiver
        query_latent = self.perceiver(
            input_tokens=latent,  # kv  (bn, dim_latent)
            latent_tokens=init_query,  # query  # (bm, d)
            coord_input_tokens=latent_coord,  # (bn, dn)
            coord_latents=given_region_coord,  # (bm, dn)
            use_grad_checkpointing=use_grad_checkpointing,
            attn_backend=attn_backend,
        )  # (bm, d)

        # gs output mlp
        bm, d = query_latent.shape
        shape_out = self.gs_output_shape_mlp(query_latent).reshape(
            bm, self.gs_expansion_ratio, -1
        )  # (bm, k, dim_shape)

        shape_out_dict = self.decode_gs(
            shape_out,
            info=self.gs_shape_info,
            scaling_logit_bias=self.scaling_logit_bias,
            scaling_scalar=self.scaling_scalar,
            min_scaling=self.min_scaling,
            max_scaling=self.max_scaling,
        )  # dict containing (bm, k, dim_shape)
        color_out = self.gs_output_color_mlp(query_latent).reshape(
            bm, self.gs_expansion_ratio, -1
        )  # (bm, k, dim_color)

        color_out_dict = self.decode_gs(
            color_out,
            info=self.gs_color_info,
            scaling_logit_bias=self.scaling_logit_bias,
            scaling_scalar=self.scaling_scalar,
            min_scaling=self.min_scaling,
            max_scaling=self.max_scaling,
        )  # dict containing (bm, k, dim_shape)

        _bm, k, _d = shape_out.shape

        # combine shape and color
        shape_out_dict.update(color_out_dict)

        if self.use_unit_opacity:
            opacity = torch.ones(bm, k, 1, dtype=color_out.dtype, device=color_out.device)  # (bm, k, 1)
            shape_out_dict["opacity"] = opacity

        # merge info from shape and region
        shape_out_dict["xyz_w"] = (
            (shape_out_dict["xyz_w"].sigmoid() * 2 - 1)  # (bm, k, 3)  [-1, 1]
            * self.region_scaling
        )  # (bm, k, 3) [-r, r]
        shape_out_dict["xyz_w"] = shape_out_dict["xyz_w"] + given_region_coord.coord.unsqueeze(-2)  # (bm, k, 3)

        # convert to dict of list
        # gs_dict = dict()
        # current_idx = 0
        # for ib in range(given_region_coord.batch_size):
        #     seq_len = given_region_coord.seq_lens[ib]
        #     end_idx = current_idx + seq_len
        #     for key in ["xyz_w", "scaling", "quaternion", "opacity", "rgb_sh"]:
        #         if key not in gs_dict:
        #             gs_dict[key] = []
        #         gs_dict[key].append(shape_out_dict[key][current_idx:end_idx])  # (num_occ_cells, num_gaussian_per_cell, d)
        #
        #     current_idx = end_idx

        # convert to list of gs_dict
        gs_dicts = []
        current_idx = 0
        for ib in range(given_region_coord.batch_size):
            seq_len = given_region_coord.seq_lens[ib]
            end_idx = current_idx + seq_len
            gs_dict = dict()
            for key in [
                "xyz_w",
                "scaling",
                "quaternion",
                "opacity",
                "rgb_sh",
                "normal_w",
                "albedo",
                "roughness_metallic",
            ]:
                if shape_out_dict.get(key, None) is None:
                    continue
                gs_dict[key] = shape_out_dict[key][current_idx:end_idx]  # (num_occ_cells, num_gaussian_per_cell, d)
            gs_dicts.append(gs_dict)
            current_idx = end_idx

        return gs_dicts


class SSLatentDecoder(torch.nn.Module):
    """
    Sparse Structure latent decoder estimates 3d gaussians given shape token.
    """

    def __init__(
        self,
        num_latent: int,
        dim_latent: int,
        # ss_latent
        res_ss_latent: int,  # 16
        dim_ss_latent: int,  # 8
        # block
        num_blocks: int,
        dim_perceiver: int,
        dim_qkv: int,
        num_self_attn: int = 0,
        num_self_heads: int = 4,
        num_cross_heads: int = 4,
        dropout_prob: float = 0.0,
        use_rmsnorm: bool = True,
        mlp_ratio: int = 2,
        mlp_type: str = "timm",
        linear_in_attn_add_bias: bool = True,
        mlp_add_bias: bool = True,
        # input linear
        add_input_linear: bool = False,
        dim_input_linear: int = -1,
    ):
        super().__init__()

        self.num_latent = num_latent
        self.dim_latent = dim_latent
        self.res_ss_latent = res_ss_latent
        self.dim_ss_latent = dim_ss_latent
        self.add_input_linear = add_input_linear
        self.dim_input_linear = dim_input_linear

        # input linear (applied to shape tokens)
        if self.add_input_linear:
            self.input_linear = torch.nn.Linear(
                in_features=self.dim_latent,
                out_features=self.dim_input_linear,
            )
            self.dim_actual_token = self.dim_input_linear
        else:
            self.input_linear = None
            self.dim_actual_token = self.dim_latent

        self.net = VectorDecoder(
            dim_input_token=self.dim_actual_token,
            init_query_q=self.res_ss_latent,
            init_query_h=self.res_ss_latent,
            init_query_w=self.res_ss_latent,
            init_method="learned_randn+poszyx",
            dim_output=self.dim_actual_token,
            dim_perceiver=dim_perceiver,
            perceiver_num_blocks=num_blocks,
            perceiver_dim_qkv=dim_qkv,
            perceiver_num_self_attn=num_self_attn,
            perceiver_num_self_heads=num_self_heads,
            perceiver_num_cross_heads=num_cross_heads,
            perceiver_dropout_prob=dropout_prob,
            perceiver_use_rmsnorm=use_rmsnorm,
            perceiver_mlp_ratio=mlp_ratio,
            perceiver_add_write_back=False,
            perceiver_mlp_type=mlp_type,
            perceiver_mlp_add_bias=mlp_add_bias,
            perceiver_linear_in_attn_add_bias=linear_in_attn_add_bias,
            upsample_num_blocks=0,
            upsample_kernel_size=1,
        )

        # final layer
        self.final_layer = FinalLayer(
            dim_input=self.dim_actual_token,
            dim_output=self.dim_ss_latent,
            dim_cond_feature=0,
        )

    def forward(
        self,
        latent_tokens: torch.Tensor,  # (b, num_latent, dim_latent)
    ):
        """
        Args:
            latent_tokens:
                (b, num_latent, dim_latent)  The latent representing the shape

        Returns:
            ss_latent:
                (b, dim_ss_latent, res_z, res_y, res_x)
        """

        b, _num_latent, _dim_latent = latent_tokens.shape

        # input linear on shape token
        if self.input_linear is not None:
            latent_tokens = self.input_linear(latent_tokens)  # (b, num_latent, dim_actual_token)

        # main network
        out = self.net(input_tokens=latent_tokens)  # (b, q, h, w, d)
        assert out.size(-1) == self.dim_actual_token

        # final layer
        out = self.final_layer(out)  # (b, q, h, w, dim_ss_latent)
        out = out.permute(0, 4, 1, 2, 3)  # (b, dim_ss_latent, q, h, w)
        assert out.shape == (b, self.dim_ss_latent, self.res_ss_latent, self.res_ss_latent, self.res_ss_latent)

        out_dict = dict(
            ss_latent=out,
        )

        return out_dict

