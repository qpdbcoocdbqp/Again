import typing as T

from timm.models.vision_transformer import Mlp


try:
    import xformers.ops

    _SwiGLU = xformers.ops.SwiGLU
except ImportError:
    xformers = None
    from flito_lite.models.layers import SwiGLU as _SwiGLU


import torch

from flito_lite.models.layers import FourierEmbed, RMSNorm

from flito_lite.plibs import ppoint

class SPointCrossAttentionLayer(torch.nn.Module):
    def __init__(
        self,
        dim_q: int,
        dim_kv: int,
        dim_qkv: int,
        cross_attn_type: str,
        num_heads: int = 8,
        dropout_prob: float = 0.0,
        use_rmsnorm: bool = True,
        add_bias: bool = True,
    ):
        """
        Args:
            dim_q:
                dimension of the input query tokens
            dim_kv:
                dimension of the input kv tokens (tokens that will be attended to)
            dim_qkv:
                feature dimension of qkv.
                Since we want to use flash attention, force them to be the same.
            cross_attn_type:
                'global': typical global attention
                'localized_knn': assign kv to the cloest query
                'localized_voxel':  assign kv to the query in the same voxel
            num_heads:
                number of heads in the multihead attention.
            dropout_prob:
                dropout probability.
            use_rmsnorm:
                whether to use rms norm.
            add_bias:
                whether to add bias in linear qkv and output
        """
        super().__init__()
        assert dim_qkv % num_heads == 0
        self.dim_q = dim_q
        self.dim_kv = dim_kv
        self.dim_qkv = dim_qkv
        self.cross_attn_type = cross_attn_type
        self.num_heads = num_heads
        self.use_rmsnorm = use_rmsnorm
        self.dim_head = self.dim_qkv // self.num_heads
        self.dropout_prob = dropout_prob
        self.add_bias = add_bias

        # linear projection
        self.linear_q = torch.nn.Linear(
            in_features=self.dim_q,
            out_features=self.dim_qkv,
            bias=self.add_bias,
        )
        self.linear_kv = torch.nn.Linear(
            in_features=self.dim_kv,
            out_features=2 * self.dim_qkv,
            bias=self.add_bias,
        )
        self.linear_out = torch.nn.Linear(
            in_features=self.dim_qkv,
            out_features=self.dim_q,
            bias=self.add_bias,
        )
        if self.use_rmsnorm:
            self.rmsnorm_q = RMSNorm(self.dim_qkv)
            self.rmsnorm_k = RMSNorm(self.dim_qkv)

        # pre layer normalization
        self.layernorm_q = torch.nn.LayerNorm(self.dim_q)
        self.layernorm_kv = torch.nn.LayerNorm(self.dim_kv)

    def _forward_xformers(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        coord_query: ppoint.PackedPoint,
        coord_key: ppoint.PackedPoint,
        cell_width: T.Optional[float] = None,
        use_cached: bool = False,
        debug: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            query:
                (bn, dim_q)
            key_value:
                (bm, dim_kv)
            coord_query:
                (bn, dn) packed
            coord_key:
                (bm, dn) packed
            cell_width:
                cell width used in voxel windowed cross attention

        Returns:
            (bn, dim_q)
        """

        bn, dim_q = query.shape
        bm, dim_kv = key_value.shape

        # pre layer norm
        query = self.layernorm_q(query)  # (bn, dq)
        key_value = self.layernorm_kv(key_value)  # (bm, dkv)

        # linear projection
        query = self.linear_q(query)  # (bn, dim_qkv)
        key_value = self.linear_kv(key_value)  # (bm, 2 * dim_qkv)
        key, value = torch.chunk(key_value, chunks=2, dim=-1)  # (bm, dim_qkv)

        if self.use_rmsnorm:
            query = self.rmsnorm_q(query)
            key = self.rmsnorm_k(key)

        # attention
        query = query.reshape(bn, self.num_heads, self.dim_head)  # (bn, h, dim_head)
        key = key.reshape(bm, self.num_heads, self.dim_head)  # (bm, h, dim_head)
        value = value.reshape(bm, self.num_heads, self.dim_head)  # (bm, h, dim_head)

        if self.cross_attn_type == "global":
            # each query can attend to all kv
            out = ppoint.cross_softmax_attention_with_packed_qkv(
                packed_query_coord=coord_query,  # (bn, dn)
                packed_query=query,  # (bn, h, dim_head)
                packed_kv_coord=coord_key,  # (bm, dn)
                packed_key=key,  # (bm, h, dim_head)
                packed_value=value,  # (bm, h, dim_head)
                save_to_cache=use_cached,
            )  # (bn, h, dim_qkv)
        elif self.cross_attn_type == "localized_knn":
            # each query attends to its nonoverlapping cluster
            out = ppoint.localized_knn_cross_softmax_attention_with_packed_qkv(
                packed_query_coord=coord_query,  # (bn, dn)
                packed_query=query,  # (bn, h, dim_head)
                packed_kv_coord=coord_key,  # (bm, dn)
                packed_key=key,  # (bm, h, dim_head)
                packed_value=value,  # (bm, h, dim_head)
                use_cached=use_cached,
                cache_name="localized_knn_cross",
                debug=debug,
            )  # (bn, h, dim_qkv)
        elif self.cross_attn_type == "localized_voxel":
            # each query attends to kv within the same voxel
            #
            # It is the responsibility of the one who creating the queries to
            # ensure queries cover the entire scene (all kvs).
            #
            # Note: we can have multiple queries in the same voxel (they simply attend to the same kv)
            assert cell_width is not None
            out = ppoint.voxel_windowed_cross_softmax_attention_with_packed_qkv(
                packed_query_coord=coord_query,  # (bn, dn)
                packed_query=query,  # (bn, h, dim_head)
                packed_kv_coord=coord_key,  # (bm, dn)
                packed_key=key,  # (bm, h, dim_head)
                packed_value=value,  # (bm, h, dim_head)
                cell_width=cell_width,
                use_cached=use_cached,
                cache_name="voxel_windowed_cross",
                debug=debug,
            )  # (bn, h, dim_qkv)
        else:
            raise NotImplementedError

        out = self.linear_out(out.reshape(bn, self.dim_qkv))  # (bn, dim_v)

        return out

    def _forward_flash(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        coord_query: ppoint.PackedPoint,
        coord_key: ppoint.PackedPoint,
        cell_width: T.Optional[float] = None,
        use_cached: bool = False,
        debug: bool = False,
    ) -> torch.Tensor:
        """
        Use flash_attn_varlen_kvpacked_func as backend to compute cross attention.

        Args:
            query:
                (bn, dim_q)
            key_value:
                (bm, dim_kv)
            coord_query:
                (bn, dn) packed
            coord_key:
                (bm, dn) packed
            cell_width:
                cell width used in voxel windowed cross attention

        Returns:
            (bn, dim_q)
        """

        bn, dim_q = query.shape
        bm, dim_kv = key_value.shape

        # pre layer norm
        query = self.layernorm_q(query)  # (bn, dq)
        key_value = self.layernorm_kv(key_value)  # (bm, dkv)

        # linear projection
        query = self.linear_q(query)  # (bn, dim_qkv)
        key_value = self.linear_kv(key_value)  # (bm, 2 * dim_qkv)
        key_value = key_value.reshape(bm, 2, self.num_heads * self.dim_head)  # (bm, 2kv, dim_qkv)

        # if self.use_rmsnorm:
        #     query = self.rmsnorm_q(query)
        #     key_value = torch.stack(
        #         [
        #             self.rmsnorm_k(key_value[:, 0]),  # (bn, dim_qkv)
        #             key_value[:, 1],   # (bn, dim_qkv)
        #         ], dim=1)  # (bn, 2kv, dim_qkv)

        if self.use_rmsnorm:
            query = self.rmsnorm_q(query)  # (bn, dim_qkv)

            packed_k, packed_v = torch.chunk(key_value, chunks=2, dim=1)  # (bn, dim_qkv)
            packed_k = self.rmsnorm_k(packed_k)  # (bn, dim_qkv)

            query = query.reshape(bn, self.num_heads, self.dim_head)
            packed_k = packed_k.reshape(bm, self.num_heads, self.dim_head)
            packed_v = packed_v.reshape(bm, self.num_heads, self.dim_head)

            key_value = None
        else:
            query = query.reshape(bn, self.num_heads, self.dim_head)  # (bn, h, dim_head)
            key_value = key_value.reshape(bm, 2, self.num_heads, self.dim_head)  # (bm, 2kv, h, dim_head)
            packed_k = None
            packed_v = None

        # attention
        if self.cross_attn_type == "global":
            # each query can attend to all kv
            if key_value is not None:
                out = ppoint.cross_softmax_attention_with_packed_qkv_flash_stacked(
                    packed_query_coord=coord_query,  # (bn, dn)
                    packed_query=query,  # (bn, h, dim_head)
                    packed_kv_coord=coord_key,  # (bm, dn)
                    packed_kv=key_value,  # (bm, 2kv, h, dim_head)
                    save_to_cache=use_cached,
                )  # (bn, h, dim_qkv)
            else:
                out = ppoint.cross_softmax_attention_with_packed_qkv_flash(
                    packed_query_coord=coord_query,  # (bn, dn)
                    packed_query=query,  # (bn, h, dim_head)
                    packed_kv_coord=coord_key,  # (bm, dn)
                    packed_key=packed_k,  # (bm, h, dim_head)
                    packed_value=packed_v,  # (bm, h, dim_head)
                    save_to_cache=use_cached,
                )  # (bn, h, dim_qkv)

        elif self.cross_attn_type == "localized_knn":
            # each query attends to its nonoverlapping cluster
            if key_value is not None:
                out = ppoint.localized_knn_cross_softmax_attention_with_packed_qkv_flash_stacked(
                    packed_query_coord=coord_query,  # (bn, dn)
                    packed_query=query,  # (bn, h, dim_head)
                    packed_kv_coord=coord_key,  # (bm, dn)
                    packed_kv=key_value,  # (bm, 2kv, h, dim_head)
                    use_cached=use_cached,
                    cache_name="localized_knn_cross",
                    debug=debug,
                )  # (bn, h, dim_qkv)
            else:
                out = ppoint.localized_knn_cross_softmax_attention_with_packed_qkv_flash(
                    packed_query_coord=coord_query,  # (bn, dn)
                    packed_query=query,  # (bn, h, dim_head)
                    packed_kv_coord=coord_key,  # (bm, dn)
                    packed_key=packed_k,  # (bm, h, dim_head)
                    packed_value=packed_v,  # (bm, h, dim_head)
                    use_cached=use_cached,
                    cache_name="localized_knn_cross",
                    debug=debug,
                )  # (bn, h, dim_qkv)

        elif self.cross_attn_type == "localized_voxel":
            # each query attends to kv within the same voxel
            #
            # It is the responsibility of the one who creating the queries to
            # ensure queries cover the entire scene (all kvs).
            #
            # Note: we can have multiple queries in the same voxel (they simply attend to the same kv)
            assert cell_width is not None
            if key_value is not None:
                out = ppoint.voxel_windowed_cross_softmax_attention_with_packed_qkv_flash_stacked(
                    packed_query_coord=coord_query,  # (bn, dn)
                    packed_query=query,  # (bn, h, dim_head)
                    packed_kv_coord=coord_key,  # (bm, dn)
                    packed_kv=key_value,  # (bm, 2kv, h, dim_head)
                    cell_width=cell_width,
                    use_cached=use_cached,
                    cache_name="voxel_windowed_cross",
                    debug=debug,
                )  # (bn, h, dim_qkv)
            else:
                out = ppoint.voxel_windowed_cross_softmax_attention_with_packed_qkv_flash(
                    packed_query_coord=coord_query,  # (bn, dn)
                    packed_query=query,  # (bn, h, dim_head)
                    packed_kv_coord=coord_key,  # (bm, dn)
                    packed_key=packed_k,  # (bm, h, dim_head)
                    packed_value=packed_v,  # (bm, h, dim_head)
                    cell_width=cell_width,
                    use_cached=use_cached,
                    cache_name="voxel_windowed_cross",
                    debug=debug,
                )  # (bn, h, dim_qkv)

        else:
            raise NotImplementedError

        out = self.linear_out(out.reshape(bn, self.dim_qkv))  # (bn, dim_v)
        return out

    def _forward_pytorch(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        coord_query: ppoint.PackedPoint,
        coord_key: ppoint.PackedPoint,
        cell_width: T.Optional[float] = None,
        use_cached: bool = False,
        debug: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            query:
                (bn, dim_q)
            key_value:
                (bm, dim_kv)
            coord_query:
                (bn, dn) packed
            coord_key:
                (bm, dn) packed

        Returns:
            (bn, dim_q)
        """
        bn, dim_q = query.shape
        bm, dim_kv = key_value.shape

        # pre layer norm
        query = self.layernorm_q(query)  # (bn, dq)
        key_value = self.layernorm_kv(key_value)  # (bm, dkv)

        # linear projection
        query = self.linear_q(query)  # (bn, dim_qkv)
        key_value = self.linear_kv(key_value)  # (bm, 2 * dim_qkv)
        key, value = torch.chunk(key_value, chunks=2, dim=-1)  # (bm, dim_qkv)

        if self.use_rmsnorm:
            query = self.rmsnorm_q(query)
            key = self.rmsnorm_k(key)

        # attention
        query = query.reshape(bn, self.num_heads, self.dim_head)  # (bn, h, dim_head)
        key = key.reshape(bm, self.num_heads, self.dim_head)  # (bm, h, dim_head)
        value = value.reshape(bm, self.num_heads, self.dim_head)  # (bm, h, dim_head)

        if self.cross_attn_type == "global":
            out = ppoint.cross_softmax_attention_with_packed_qkv_pytorch(
                packed_query_coord=coord_query,  # (bn, dn)
                packed_query=query,  # (bn, h, dim_head)
                packed_kv_coord=coord_key,  # (bm, dn)
                packed_key=key,  # (bm, h, dim_head)
                packed_value=value,  # (bm, h, dim_head)
                save_to_cache=use_cached,
            )  # (bn, h, dhead)
        elif self.cross_attn_type == "localized_knn":
            out = ppoint.localized_knn_cross_softmax_attention_with_packed_qkv_pytorch(
                packed_query_coord=coord_query,  # (bn, dn)
                packed_query=query,  # (bn, h, dim_head)
                packed_kv_coord=coord_key,  # (bm, dn)
                packed_key=key,  # (bm, h, dim_head)
                packed_value=value,  # (bm, h, dim_head)
                use_cached=use_cached,
                cache_name="localized_knn_cross",
                debug=debug,
            )  # (bn, h, dhead)
        else:
            raise NotImplementedError(f"cross_attn_type={self.cross_attn_type} not implemented for pytorch backend yet")

        out = self.linear_out(out.reshape(bn, self.dim_qkv))  # (bn, dim_v)

        return out

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        coord_query: ppoint.PackedPoint,
        coord_key: ppoint.PackedPoint,
        cell_width: T.Optional[float] = None,
        use_cached: bool = False,
        use_grad_checkpointing: bool = False,
        debug: bool = False,
        attn_backend: str = "xformers",
    ) -> torch.Tensor:
        """
        Args:
            query:
                (bn, dim_q)
            key_value:
                (bm, dim_kv)
            coord_query:
                (bn, dn) packed
            coord_key:
                (bm, dn) packed
            cell_width:
                cell width used by voxel windowed cross attention
            attn_backend:
                "xformers"
                "flash"
                "pytorch"

        Returns:
            (bn, dim_q)
        """
        if use_grad_checkpointing:
            if attn_backend == "xformers":
                return torch.utils.checkpoint.checkpoint(
                    self._forward_xformers,
                    query,
                    key_value,
                    coord_query,
                    coord_key,
                    cell_width,
                    use_cached,
                    debug,
                    use_reentrant=False,
                )
            elif attn_backend == "flash":
                return torch.utils.checkpoint.checkpoint(
                    self._forward_flash,
                    query,
                    key_value,
                    coord_query,
                    coord_key,
                    cell_width,
                    use_cached,
                    debug,
                    use_reentrant=False,
                )
            elif attn_backend == "pytorch":
                return torch.utils.checkpoint.checkpoint(
                    self._forward_pytorch,
                    query,
                    key_value,
                    coord_query,
                    coord_key,
                    cell_width,
                    use_cached,
                    debug,
                    use_reentrant=False,
                )
            else:
                raise NotImplementedError(attn_backend)
        else:
            if attn_backend == "xformers":
                return self._forward_xformers(
                    query=query,
                    key_value=key_value,
                    coord_query=coord_query,
                    coord_key=coord_key,
                    cell_width=cell_width,
                    use_cached=use_cached,
                    debug=debug,
                )
            elif attn_backend == "flash":
                return self._forward_flash(
                    query=query,
                    key_value=key_value,
                    coord_query=coord_query,
                    coord_key=coord_key,
                    cell_width=cell_width,
                    use_cached=use_cached,
                    debug=debug,
                )
            elif attn_backend == "pytorch":
                return self._forward_pytorch(
                    query=query,
                    key_value=key_value,
                    coord_query=coord_query,
                    coord_key=coord_key,
                    cell_width=cell_width,
                    use_cached=use_cached,
                    debug=debug,
                )
            else:
                raise NotImplementedError(attn_backend)


class SPointSelfAttentionLayer(torch.nn.Module):
    def __init__(
        self,
        dim_in: int,
        dim_qkv: int,
        self_attn_type: str,
        num_heads: int = 8,
        dropout_prob: float = 0.0,
        use_rmsnorm: bool = True,
        add_bias: bool = True,
    ):
        """
        Args:
            dim_in:
                feature dimension of the input tokens
            dim_qkv:
                feature dimension of qkv.
                Since we want to use flash attention, force them to be the same.
            self_attn_type:
                'global': typical global attention
                'localized_knn': tokens within the same cluster attend to each other
                'localized_voxel': tokens within the same voxel attend to each other
            num_heads:
                number of heads in the multihead attention.
            dropout_prob:
                dropout probability.
            use_rmsnorm:
                whether to use rms norm.
            add_bias:
                whether to add bias in linear qkv and output
        """
        super().__init__()
        assert dim_qkv % num_heads == 0, f"{dim_qkv}, {num_heads}"
        self.dim_in = dim_in
        self.dim_qkv = dim_qkv
        self.self_attn_type = self_attn_type
        self.num_heads = num_heads
        self.use_rmsnorm = use_rmsnorm
        self.dim_head = self.dim_qkv // self.num_heads
        self.dropout_prob = dropout_prob
        self.add_bias = add_bias

        # linear projection
        self.linear_qkv = torch.nn.Linear(
            in_features=self.dim_in,
            out_features=3 * self.dim_qkv,
            bias=self.add_bias,
        )
        self.linear_out = torch.nn.Linear(
            in_features=self.dim_qkv,
            out_features=self.dim_in,
            bias=self.add_bias,
        )
        if self.use_rmsnorm:
            self.rmsnorm_q = RMSNorm(self.dim_qkv)
            self.rmsnorm_k = RMSNorm(self.dim_qkv)

    def _forward_xformers(
        self,
        x: torch.Tensor,  # (bn, d)
        coord: ppoint.PackedPoint,  # (bn, dn)
        k: T.Optional[T.Union[int, T.List[int]]] = None,  # (b,)
        cell_width: T.Optional[float] = None,
        shift_ratio: T.Union[float, torch.Tensor] = 0,
        debug: bool = False,
    ):
        bn, d = x.shape

        # project to qkv
        qkv = self.linear_qkv(x)  # (bn, 3*dim_qkv)
        query, key, value = torch.chunk(qkv, chunks=3, dim=-1)  # (bn, dim_qkv)

        if self.use_rmsnorm:
            query = self.rmsnorm_q(query)  # (bn, dim_qkv)
            key = self.rmsnorm_k(key)  # (bn, dim_qkv)

        query = query.reshape(bn, self.num_heads, self.dim_head)  # (bn, h, dim_head)
        key = key.reshape(bn, self.num_heads, self.dim_head)  # (bn, h, dim_head)
        value = value.reshape(bn, self.num_heads, self.dim_head)  # (bn, h, dim_head)

        # attention
        if self.self_attn_type == "global":
            # each token attends to all other tokens
            # we reuse cross attention (setting qkv to be the same)
            out = ppoint.cross_softmax_attention_with_packed_qkv(
                packed_query_coord=coord,  # (bn, dn)
                packed_query=query,
                packed_kv_coord=coord,  # (bn, dn)
                packed_key=key,
                packed_value=value,
                save_to_cache=True,
            )  # (bn, h, dhead)
        elif self.self_attn_type == "localized_knn":
            # randomly divide tokens into k non-overlapping clusters.
            #
            # Note: k can be different for different samples in the batch
            assert key is not None
            out = ppoint.localized_knn_self_softmax_attention_packed(
                packed_coord=coord,  # (bn, dn)
                packed_query=query,
                packed_key=key,
                packed_value=value,
                k=k,
                use_cached=False,  # different cluster for different layer
                cache_name=None,
                printout=debug,
            )  # (bn, h, dhead)
        elif self.self_attn_type == "localized_voxel":
            # tokens in the same voxel attend to each other
            out = ppoint.voxel_windowed_self_softmax_attention(
                packed_coord=coord,
                packed_query=query,
                packed_key=key,
                packed_value=value,
                cell_width=cell_width,
                shift=shift_ratio * cell_width,
                save_to_cache=True,
                printout=debug,
            )  # (bn, h, dhead)
        else:
            raise NotImplementedError

        out = self.linear_out(out.reshape(bn, self.dim_qkv))  # (bn, dim_in)

        return out  # (bn, dim_in)

    def _forward_flash(
        self,
        x: torch.Tensor,  # (bn, d)
        coord: ppoint.PackedPoint,  # (bn, dn)
        k: T.Optional[T.Union[int, T.List[int]]] = None,  # (b,)
        cell_width: T.Optional[float] = None,
        shift_ratio: T.Union[float, torch.Tensor] = 0,
        debug: bool = False,
    ):
        bn, d = x.shape

        # project to qkv
        qkv = self.linear_qkv(x)  # (bn, 3qkv * dim_qkv)
        qkv = qkv.reshape(bn, 3, self.num_heads * self.dim_head)  # (bn, 3qkv, dim_qkv)

        if self.use_rmsnorm:
            packed_q, packed_k, packed_v = torch.chunk(qkv, chunks=3, dim=1)  # (bn, 1, dim_qkv)
            packed_q = self.rmsnorm_q(packed_q)  # (bn, 1, dim_qkv)
            packed_k = self.rmsnorm_k(packed_k)  # (bn, 1, dim_qkv)

            packed_q = packed_q.reshape(bn, self.num_heads, self.dim_head)  # (bn, num_head, dim_head)
            packed_k = packed_k.reshape(bn, self.num_heads, self.dim_head)  # (bn, num_head, dim_head)
            packed_v = packed_v.reshape(bn, self.num_heads, self.dim_head)  # (bn, num_head, dim_head)

            qkv = None
        else:
            qkv = qkv.reshape(bn, 3, self.num_heads, self.dim_head)  # (bn, 3qkv, num_head, dim_head)
            packed_q = None
            packed_k = None
            packed_v = None

        # attention
        if self.self_attn_type == "global":
            # each token attends to all other tokens
            if qkv is not None:
                out = ppoint.self_softmax_attention_with_packed_qkv_flash_stacked(
                    packed_coord=coord,  # (bn, dn)
                    packed_qkv=qkv,  # (bn, 3qkv, num_head, dim_head)
                )  # (bn, h, dhead)
            else:
                out = ppoint.self_softmax_attention_with_packed_qkv_flash(
                    packed_coord=coord,  # (bn, dn)
                    packed_query=packed_q,
                    packed_key=packed_k,
                    packed_value=packed_v,  # (bn, num_head, dim_head)
                )  # (bn, h, dhead)
        elif self.self_attn_type == "localized_knn":
            # randomly divide tokens into k non-overlapping clusters.
            #
            # Note: k can be different for different samples in the batch
            assert k is not None
            if qkv is not None:
                out = ppoint.localized_knn_self_softmax_attention_packed_flash_stacked(
                    packed_coord=coord,  # (bn, dn)
                    packed_qkv=qkv,  # (bn, 3qkv, num_head, dim_head)
                    k=k,
                    use_cached=False,  # different cluster for different layer
                    cache_name=None,
                    printout=debug,
                )  # (bn, h, dhead)
            else:
                out = ppoint.localized_knn_self_softmax_attention_packed_flash(
                    packed_coord=coord,  # (bn, dn)
                    packed_query=packed_q,
                    packed_key=packed_k,
                    packed_value=packed_v,
                    k=k,
                    use_cached=False,  # different cluster for different layer
                    cache_name=None,
                    printout=debug,
                )  # (bn, h, dhead)
        elif self.self_attn_type == "localized_voxel":
            # tokens in the same voxel attend to each other
            if qkv is not None:
                out = ppoint.voxel_windowed_self_softmax_attention_flash_stacked(
                    packed_coord=coord,  # (bn, dn)
                    packed_qkv=qkv,  # (bn, 3qkv, num_head, dim_head)
                    cell_width=cell_width,
                    shift=shift_ratio * cell_width,
                    save_to_cache=True,
                    printout=debug,
                )  # (bn, h, dhead)
            else:
                out = ppoint.voxel_windowed_self_softmax_attention_flash(
                    packed_coord=coord,  # (bn, dn)
                    packed_query=packed_q,
                    packed_key=packed_k,
                    packed_value=packed_v,
                    cell_width=cell_width,
                    shift=shift_ratio * cell_width,
                    save_to_cache=True,
                    printout=debug,
                )  # (bn, h, dhead)
        else:
            raise NotImplementedError

        out = self.linear_out(out.reshape(bn, self.dim_qkv))  # (bn, dim_in)

        return out  # (bn, dim_in)

    def _forward_pytorch(
        self,
        x: torch.Tensor,  # (bn, d)
        coord: ppoint.PackedPoint,  # (bn, dn)
        k: T.Optional[T.Union[int, T.List[int]]] = None,  # (b,)
        cell_width: T.Optional[float] = None,
        shift_ratio: T.Union[float, torch.Tensor] = 0,
        debug: bool = False,
    ):
        bn, d = x.shape

        # project to qkv
        qkv = self.linear_qkv(x)  # (bn, 3*dim_qkv)
        query, key, value = torch.chunk(qkv, chunks=3, dim=-1)  # (bn, dim_qkv)

        if self.use_rmsnorm:
            query = self.rmsnorm_q(query)  # (bn, dim_qkv)
            key = self.rmsnorm_k(key)  # (bn, dim_qkv)

        query = query.reshape(bn, self.num_heads, self.dim_head)  # (bn, h, dim_head)
        key = key.reshape(bn, self.num_heads, self.dim_head)  # (bn, h, dim_head)
        value = value.reshape(bn, self.num_heads, self.dim_head)  # (bn, h, dim_head)

        # attention
        if self.self_attn_type == "global":
            out = ppoint.self_softmax_attention_with_packed_qkv_pytorch(
                packed_coord=coord,
                packed_query=query,
                packed_key=key,
                packed_value=value,
            )  # (bn, h, dhead)
        elif self.self_attn_type == "localized_voxel":
            out = ppoint.voxel_windowed_self_softmax_attention_pytorch(
                packed_coord=coord,
                packed_query=query,
                packed_key=key,
                packed_value=value,
                cell_width=cell_width,
                shift=shift_ratio * cell_width,
                save_to_cache=True,
                printout=debug,
            )  # (bn, h, dhead)
        else:
            raise NotImplementedError(f"self_attn_type={self.self_attn_type} not implemented for pytorch backend yet")

        out = self.linear_out(out.reshape(bn, self.dim_qkv))  # (bn, dim_in)

        return out  # (bn, dim_in)

    def forward(
        self,
        x: torch.Tensor,
        coord: ppoint.PackedPoint,
        k: T.Optional[T.Union[int, T.List[int]]] = None,
        cell_width: T.Optional[float] = None,
        shift_ratio: T.Union[float, torch.Tensor] = 0,
        use_grad_checkpointing: bool = False,
        debug: bool = False,
        attn_backend: str = "xformers",
    ) -> torch.Tensor:
        """
        Args:
            x:
                (bn, dim_in) packed feature
            coord:
                (bn, dn), packed coordinate
            k:
                int or list of (b,), number of clusters.  when k = 1, it is equivalent to global attention.
                only needed if using `localized_knn`
            cell_width:
                float, cell width used by voxel_windowed
            shift_ratio:
                used by voxel window attention. It will shift by shift_ratio * cell_width.
            attn_backend:
                "xformers"
                "flash"
                "pytorch"

        Returns:
            (bn, dim_in)
        """

        if use_grad_checkpointing:
            if attn_backend == "flash":
                return torch.utils.checkpoint.checkpoint(
                    self._forward_flash,
                    x,  # (bn, d)
                    coord,  # (bn, dn)
                    k,
                    cell_width,
                    shift_ratio,
                    debug,
                    use_reentrant=False,
                )
            elif attn_backend == "xformers":
                return torch.utils.checkpoint.checkpoint(
                    self._forward_xformers,
                    x,  # (bn, d)
                    coord,  # (bn, dn)
                    k,
                    cell_width,
                    shift_ratio,
                    debug,
                    use_reentrant=False,
                )
            elif attn_backend == "pytorch":
                return torch.utils.checkpoint.checkpoint(
                    self._forward_pytorch,
                    x,  # (bn, d)
                    coord,  # (bn, dn)
                    k,
                    cell_width,
                    shift_ratio,
                    debug,
                    use_reentrant=False,
                )
            else:
                raise NotImplementedError(attn_backend)
        else:
            if attn_backend == "flash":
                return self._forward_flash(
                    x=x,  # (bn, d)
                    coord=coord,  # (bn, dn)
                    k=k,
                    cell_width=cell_width,
                    shift_ratio=shift_ratio,
                    debug=debug,
                )
            elif attn_backend == "xformers":
                return self._forward_xformers(
                    x=x,  # (bn, d)
                    coord=coord,  # (bn, dn)
                    k=k,
                    cell_width=cell_width,
                    shift_ratio=shift_ratio,
                    debug=debug,
                )
            elif attn_backend == "pytorch":
                return self._forward_pytorch(
                    x=x,  # (bn, d)
                    coord=coord,  # (bn, dn)
                    k=k,
                    cell_width=cell_width,
                    shift_ratio=shift_ratio,
                    debug=debug,
                )
            else:
                raise NotImplementedError(attn_backend)


class SPointPerceiverEncoderBlock(torch.nn.Module):
    """
    Each perceiver encoder block is composed of
    1. cross attention (q: latent (packed point) -> kv: tokens (packed point))
        'global': typical global attention
        'localized_knn': assign kv to the cloest query
        'localized_voxel':  assign kv to the query in the same voxel
    2. self attention (q: latent (packed point) -> kv: latent (packed point))
        'global': typical global attention
        'localized_knn': tokens within the same cluster attend to each other
        'localized_voxel': tokens within the same voxel attend to each other
    3. mlp
    """

    def __init__(
        self,
        dim_latent: int,  # query
        dim_token: int,  # kv
        dim_qkv: int,
        cross_attn_type: str,  # see above comments for options
        self_attn_type: str,  # see above comments for options
        num_self_attn: int = 2,
        num_self_heads: int = 8,
        num_cross_heads: int = 8,
        dropout_prob: float = 0.0,
        use_rmsnorm: bool = True,
        mlp_ratio: float = 4,
        mlp_type: str = "swiglu",
        linear_in_attn_add_bias: bool = False,
        mlp_add_bias: bool = False,
        add_kv_linear: bool = False,  # because we use prenorm (a layernorm before linear layers in multihead attetion), we might consider adding linear layers
    ):
        super().__init__()
        self.cross_attn_type = cross_attn_type
        self.self_attn_type = self_attn_type
        self.add_kv_linear = add_kv_linear

        if self.add_kv_linear:
            self.kv_linear = torch.nn.Linear(
                in_features=dim_token,
                out_features=dim_token,
                bias=False,  # followed by layernorm
            )
        else:
            self.kv_linear = None

        self.ca_ln = torch.nn.LayerNorm(dim_latent, eps=1e-6)

        self.ca_layer = SPointCrossAttentionLayer(
            dim_q=dim_latent,
            dim_kv=dim_token,
            dim_qkv=dim_qkv,
            cross_attn_type=self.cross_attn_type,
            num_heads=num_cross_heads,
            dropout_prob=dropout_prob,
            use_rmsnorm=use_rmsnorm,
            add_bias=linear_in_attn_add_bias,
        )

        mlp_hidden_dim = int(dim_latent * mlp_ratio)
        if mlp_type == "timm":
            approx_gelu = lambda: torch.nn.GELU(approximate="tanh")
            self.ca_mlp = Mlp(
                in_features=dim_latent,
                hidden_features=mlp_hidden_dim,
                act_layer=approx_gelu,
                drop=0,
                bias=mlp_add_bias,
            )
        elif mlp_type == "swiglu":
            self.ca_mlp = _SwiGLU(
                in_features=dim_latent,
                hidden_features=mlp_hidden_dim,
                out_features=None,
                bias=mlp_add_bias,
            )
        else:
            raise NotImplementedError

        # self attention blocks
        _self_attention_layers = []
        _mlp_layers = []
        _ln1_layers = []
        _ln2_layers = []
        for _ in range(num_self_attn):
            ln1 = torch.nn.LayerNorm(dim_latent, eps=1e-6)
            ln2 = torch.nn.LayerNorm(dim_latent, eps=1e-6)
            _ln1_layers.append(ln1)
            _ln2_layers.append(ln2)

            sa_layer = SPointSelfAttentionLayer(
                dim_in=dim_latent,
                dim_qkv=dim_qkv,
                self_attn_type=self.self_attn_type,
                num_heads=num_self_heads,
                dropout_prob=dropout_prob,
                use_rmsnorm=use_rmsnorm,
                add_bias=linear_in_attn_add_bias,
            )
            _self_attention_layers.append(sa_layer)

            mlp_hidden_dim = int(dim_latent * mlp_ratio)
            if mlp_type == "timm":
                approx_gelu = lambda: torch.nn.GELU(approximate="tanh")
                mlp_layer = Mlp(
                    in_features=dim_latent,
                    hidden_features=mlp_hidden_dim,
                    act_layer=approx_gelu,
                    drop=0,
                    bias=mlp_add_bias,
                )
            elif mlp_type == "swiglu":
                mlp_layer = _SwiGLU(
                    in_features=dim_latent,
                    hidden_features=mlp_hidden_dim,
                    out_features=None,
                    bias=mlp_add_bias,
                )
            else:
                raise NotImplementedError
            _mlp_layers.append(mlp_layer)

        self.ln1_layers = torch.nn.ModuleList(_ln1_layers)
        self.ln2_layers = torch.nn.ModuleList(_ln2_layers)
        self.sa_layers = torch.nn.ModuleList(_self_attention_layers)
        self.mlp_layers = torch.nn.ModuleList(_mlp_layers)

    def forward(
        self,
        query: torch.Tensor,  # packed
        key_value: torch.Tensor,  # packed
        coord_query: ppoint.PackedPoint,
        coord_key: ppoint.PackedPoint,
        k: T.Optional[T.Union[int, T.List[int]]],  # for knn self attention
        cross_cell_width: T.Optional[float],
        self_cell_width: T.Optional[float],
        use_grad_checkpointing: bool = False,
        attn_backend: str = "xformers",
        debug: bool = False,
    ):
        r"""
        Args:
            query:
                (bn, dim_latent) packed feature
            key_value:
                (bm, dim_kv)  packed feature
            coord_query:
                (bn, dn)
            coord_key:
                (bm, dn)
            k:
                int or list of (b,), number of clusters / patches.  1: typical global attention.
                Increasing k increases locality
            cross_cell_width:
                cell width used in voxel windowed cross attention
            self_cell_width:
                cell width used in voxel windowed self attention

            attn_backend:
                "xformers" for xformers
                "flash" for flash attention
                "pytorch" for pytorch sdpa

        Returns:
            latents:
                (bn, dim_latent)
        """

        if self.kv_linear is not None:
            key_value = self.kv_linear(key_value)  # (bm, dim_kv)

        # cross attention (latent -> input token)
        query = query + self.ca_layer(
            query=query,
            key_value=key_value,
            coord_query=coord_query,
            coord_key=coord_key,
            cell_width=cross_cell_width,
            use_cached=True,
            use_grad_checkpointing=use_grad_checkpointing,
            attn_backend=attn_backend,
            debug=debug,
        )  # (b, n, dim_latent)

        query = query + self.ca_mlp(self.ca_ln(query))  # (b, n, dim_latent)

        # self attention (latent -> latent)
        for i, (ln1, sa_layer, ln2, mlp_layer) in enumerate(
            zip(
                self.ln1_layers,
                self.sa_layers,
                self.ln2_layers,
                self.mlp_layers,
            )
        ):
            query = query + sa_layer(
                x=ln1(query),
                coord=coord_query,
                k=k,
                cell_width=self_cell_width,
                shift_ratio=0.5 * (i % 2),
                use_grad_checkpointing=use_grad_checkpointing,
                attn_backend=attn_backend,
                debug=debug,
            )  # (b, n, dim_latent)
            query = query + mlp_layer(ln2(query))  # (b, n, dim_latent)

        return query  # (b, n, dim_latent)


class SPointPerceiverEncoder(torch.nn.Module):
    """
    Perceiver encoder that takes a set of input tokens as kv and
    a set of latent tokens as query. For each layer, the latent tokens use
    cross attention to gather info from input tokens, then
    perform self attention among latents.
    """

    def __init__(
        self,
        dim_latent: int,
        dim_token: int,
        num_blocks: int,
        dim_qkv: int,
        cross_attn_type: str,
        self_attn_type: str,
        num_in_cluster: T.Union[int, T.List[int]] = None,
        num_clusters: T.Union[int, T.List[int]] = None,
        cross_cell_widths: T.Union[float, T.List[float]] = None,
        self_cell_widths: T.Union[float, T.List[float]] = None,
        num_self_attn: int = 2,
        num_self_heads: int = 8,
        num_cross_heads: int = 8,
        dropout_prob: float = 0.0,
        use_rmsnorm: bool = True,
        mlp_ratio: float = 4,
        mlp_type: str = "swiglu",
        linear_in_attn_add_bias: bool = False,
        mlp_add_bias: bool = False,
        add_kv_linear: bool = False,
    ):
        """
        Args:
            dim_latent:
                feature dimension of the latent vectors
            dim_token:
                feature dimension of the input tokens
            num_blocks:
                number of encoder blocks to use
            dim_qkv:
                dimension of the qkv used in cross and self attention
            cross_attn_type:
                'global': typical global attention
                'localized_knn': assign kv to the cloest query
                'localized_voxel:  assign kv to the query in the same voxel (no two queries in the same voxel)
            self_attn_type:
                'global': typical global attention
                'localized_knn': tokens within the same cluster attend to each other
                'localized_voxel': tokens within the same voxel attend to each other
            num_in_cluster:
                int or (num_blocks,) number of clusters = total points / num_in_cluster
            num_clusters:
                int or (num_blocks,), if given, ignore k_ratio and directly set it as the number of clusters
            cross_cell_widths:
                float or (num_blocks,), cell width used by voxel windowed cross attention
            self_cell_widths:
                float or (num_blocks,), cell width used by voxel windowed self attention
            num_self_attn:
                number of self attention in each encoder block
            num_self_heads:
                number of self attention heads in each encoder block
            num_cross_heads
                number of cross attention heads in each encoder block
            dropout_prob:
                dropout prob
            use_rmsnorm:
                whether to use rmsnorm (normalize the mean and std during cross and
                self attention at the output of the Wq, Wk, Wv)
            mlp_ratio:
                mlp expansion ratio
            add_kv_linear:
                whether to add a linear layer to input tokens (kv)

        Notes:
            1. when using voxel windowed cross attention, it is important that
            the queries are constructed by larger cells than the input points.
        """
        super().__init__()
        self.dim_latent = dim_latent
        self.dim_token = dim_token
        self.num_blocks = num_blocks
        self.num_in_cluster = num_in_cluster
        if self.num_in_cluster is not None:
            if isinstance(self.num_in_cluster, int):
                self.num_in_cluster = [self.num_in_cluster] * num_blocks
        self.num_clusters = num_clusters
        if self.num_clusters is not None and isinstance(self.num_clusters, int):
            self.num_clusters = [self.num_clusters] * num_blocks

        self.cross_attn_type = cross_attn_type
        self.self_attn_type = self_attn_type
        self.cross_cell_widths = cross_cell_widths
        if self.cross_cell_widths is not None:
            if isinstance(self.cross_cell_widths, (int, float)):
                self.cross_cell_widths = [self.cross_cell_widths] * num_blocks
        self.self_cell_widths = self_cell_widths
        if self.self_cell_widths is not None:
            if isinstance(self.self_cell_widths, (int, float)):
                self.self_cell_widths = [self.self_cell_widths] * num_blocks

        # encoder blocks
        self.blocks = []
        for _layer_idx in range(num_blocks):
            self.blocks.append(
                SPointPerceiverEncoderBlock(
                    dim_latent=dim_latent,
                    dim_token=self.dim_token,
                    dim_qkv=dim_qkv,
                    cross_attn_type=self.cross_attn_type,
                    self_attn_type=self.self_attn_type,
                    num_self_attn=num_self_attn,
                    num_self_heads=num_self_heads,
                    num_cross_heads=num_cross_heads,
                    dropout_prob=dropout_prob,
                    use_rmsnorm=use_rmsnorm,
                    mlp_ratio=mlp_ratio,
                    mlp_type=mlp_type,
                    linear_in_attn_add_bias=linear_in_attn_add_bias,
                    mlp_add_bias=mlp_add_bias,
                    add_kv_linear=add_kv_linear,
                )
            )
        self.blocks = torch.nn.ModuleList(self.blocks)

    def set_num_clusters(self, num_clusters: T.Union[int, T.List[int]]):
        if num_clusters is not None and isinstance(num_clusters, int):
            num_clusters = [num_clusters] * self.num_blocks
        self.num_clusters = num_clusters

    def convert_num_in_cluster_to_num_clusters(self, ref_num_points: int):
        """Converts num_in_cluster (which determines number of points in a cluster)
        to number of clusters."""
        # num_cluster = ref_num_points * k_ratio
        self.num_clusters = [max(1, round(ref_num_points / num_in_cluster)) for num_in_cluster in self.num_in_cluster]

    def forward(
        self,
        input_tokens: torch.Tensor,  # kv
        latent_tokens: torch.Tensor,  # query
        coord_input_tokens: ppoint.PackedPoint,  # only need when using localized attention
        coord_latents: ppoint.PackedPoint,  # needed if using localized cross or self attention
        use_grad_checkpointing: bool = False,
        attn_backend: str = "xformers",
        debug: bool = False,
    ) -> T.Dict[str, T.List[torch.Tensor]]:
        r"""
        Args:
            input_tokens:
                (bm, dim_token), key/value
            latent_tokens:
                (bn, dim_latent), query
            coord_input_tokens:
                (bm, dn)
            coord_latents:
                (bn, dn)

        Returns:
            latent_tokens:
                (bn, dim_latent) final layer's latent output
        """

        for i, block in enumerate(self.blocks):
            if self.num_clusters is not None:
                _num_cluster = self.num_clusters[i]
            elif self.num_in_cluster is not None:
                _num_cluster = [
                    max(1, round(seq_len / self.num_in_cluster[i])) for seq_len in coord_latents.seq_lens.tolist()
                ]
            else:
                _num_cluster = None

            latent_tokens = block(
                query=latent_tokens,  # (bn, d), query
                key_value=input_tokens,  # (bm, d), kv
                coord_query=coord_latents,  # (bn, dn)
                coord_key=coord_input_tokens,  # (bm, dn)
                k=_num_cluster,  # for self attn
                cross_cell_width=self.cross_cell_widths[i] if self.cross_cell_widths is not None else None,
                self_cell_width=self.self_cell_widths[i] if self.self_cell_widths is not None else None,
                use_grad_checkpointing=use_grad_checkpointing,
                attn_backend=attn_backend,
                debug=debug,
            )
            if debug:
                assert torch.isfinite(latent_tokens).all(), (
                    f"nan: {torch.isnan(latent_tokens).any()} inf: {torch.isinf(latent_tokens).any()}"
                )
        return latent_tokens

