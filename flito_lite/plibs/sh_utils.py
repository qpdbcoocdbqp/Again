import torch

from flito_lite.plibs import linalg_utils

C0 = 0.28209479177387814


def get_sh_degree_from_total_dim(total_dim: int):
    # compute sh_degree given total dim
    return int(total_dim**0.5) - 1


@linalg_utils.disable_tf32_and_autocast()
def RGB2SH(rgb):
    return (rgb - 0.5) / C0

