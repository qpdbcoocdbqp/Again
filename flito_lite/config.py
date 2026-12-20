"""Model configuration for FLiTo 1-step inference.

Machine-generated from the original ckpt config (plm_config) and the lito.yaml bundled with the tokenizer; values were not edited by hand.
"""

NUM_LATENT = 8192
DIM_LATENT = 32
LATENT_MEAN = 0.0661
LATENT_STD = 1.6464
T_EPS = 0
COND_PX = 518  # side length of the (square) conditioning image

# Constructor args of the generator (MultiHeadFullSelfDiffusionTransformer)
DIT = {'num_latent': 8192,
 'dim_latent': 32,
 'dim_cond_token': 5120,
 'patch_size': 1,
 'num_time_start_tokens': 32,
 'num_time_end_tokens': 32,
 'num_time_delta_tokens': 32,
 'num_cfg_scale_tokens': 0,
 'num_cfg_start_time_tokens': 0,
 'num_cfg_end_time_tokens': 0,
 'use_adaln_time_start': False,
 'use_adaln_time_end': False,
 'use_adaln_time_delta': False,
 'use_adaln_cfg_scale': False,
 'use_adaln_cfg_start_time': False,
 'use_adaln_cfg_end_time': False,
 'num_shared_blocks': 30,
 'num_modality_blocks': 0,
 'num_modalities': 1,
 'dim_hidden': 1536,
 'num_self_heads': 24,
 'use_rmsnorm': True,
 'use_swiglu': True,
 'norm_type': 'rmsnorm',
 'mlp_ratio': 3,
 'learn_positional_encoding': False}

# Image encoder SpatialDinov2 (patch_encoder_name = dinov2_vitl14_reg_rgba_4_11_17_23)
DINO = {
    'model_type': "dinov2_vitl14_reg",
    'dino_layer_idxs': [4, 11, 17, 23],
    'dino_normalize_tokens': False,
    'dino_normalize_concat_tokens': True,
    'dino_use_cls': True,
    'dino_use_registers': True,
    'learnable_model_type': "linear",
    'learnable_model_params': {'out_channels': 1024, 'input_types': ("rgb", "alpha"), 'add_layer_norm': False},
    'learnable_model_first_transforms_rgb': True,
    'learnable_add_joint_layernorm': False,
    'width_px': COND_PX,
    'height_px': COND_PX,
}

# Tokenizer decoder side (gs_decoder_config / voxel_decoder_config from lito.yaml)
GS_DECODER = {'dim_latent': 32,
 'given_point_inputs': ['xyz', 'xyz_encoded'],
 'num_given_mlp_layers': 1,
 'perceiver_dim': 512,
 'perceiver_num_blocks': 6,
 'perceiver_num_self_attn': 2,
 'perceiver_cross_attn_type': 'global',
 'perceiver_self_attn_type': 'localized_voxel',
 'gs_expansion_ratio': 64,
 'gs_num_output_mlp_layers': 1,
 'gs_shape_outputs': ['xyz_w', 'quaternion_prenorm', 'scaling_logit'],
 'gs_color_outputs': ['opacity_logit', 'rgb_sh'],
 'perceiver_num_in_cluster': None,
 'perceiver_num_clusters': None,
 'perceiver_cross_cell_widths': None,
 'perceiver_self_cell_widths': 0.25,
 'region_scaling': 0.05,
 'rgb_sh_degree': 3,
 'bound_output_rgb': False,
 'fixed_bound_output_rgb_bug': True,
 'use_unit_opacity': False,
 'opacity_logit_bias': 0.1,
 'opacity_logit_scale': 1.0,
 'min_opacity': 0,
 'max_opacity': 1,
 'min_opacity_clip': None,
 'max_opacity_clip': None,
 'max_scaling': None,
 'scaling_activation': 'sigmoid',
 'scaling_scalar': 0.01,
 'scaling_logit_bias': 0,
 'min_scaling': 0.001,
 'num_heads': 8,
 'mlp_type': 'swiglu',
 'linear_in_attn_add_bias': True,
 'mlp_add_bias': False,
 'pos_enc_name_xyz': 'fourier',
 'pos_enc_config': {'dim_pos': 3,
                    'include_input': False,
                    'min_freq_log2': 0,
                    'max_freq_log2': 12,
                    'num_freqs': 32,
                    'log_sampling': True}}

VOXEL_DECODER = {'num_latent': None,
 'dim_latent': 32,
 'res_ss_latent': 16,
 'dim_ss_latent': 8,
 'num_blocks': 4,
 'dim_perceiver': 512,
 'dim_qkv': 1024,
 'num_self_attn': 2,
 'num_self_heads': 8,
 'num_cross_heads': 8,
 'dropout_prob': 0,
 'use_rmsnorm': True,
 'mlp_ratio': 4,
 'add_input_linear': True,
 'dim_input_linear': 512}

# TRELLIS sparse-structure VAE decoder (Hugging Face); decodes the voxel_decoder ss_latent into a 64^3 occupancy grid
TRELLIS_REPO = "microsoft/TRELLIS-image-large"
TRELLIS_SS_DECODER = "ckpts/ss_dec_conv3d_16l8_fp16"
OCC_GRID_SIZE = 64
OCC_THRESHOLD = 0.5
