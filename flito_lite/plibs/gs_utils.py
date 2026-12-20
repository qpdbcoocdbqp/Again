import os

import typing as T

import numpy as np

import torch

from flito_lite.plibs import linalg_utils, ply_utils, rigid_motion, sh_utils

@linalg_utils.disable_tf32_and_autocast()
def inverse_sigmoid(x):
    return torch.logit(x)


@linalg_utils.disable_tf32_and_autocast()
def build_rotation(quaternion: torch.Tensor, normalized: bool = False):
    """
    convert unit quaternion to rotation matrix, corresponding to R_g2w

    Args:
        quaternion: (*n, 4) quaternion, real part first
        normalized: whether quaternion is already normalized

    Returns:
        (*n, 3, 3)
    """
    if normalized:
        q = quaternion
    else:
        q = torch.nn.functional.normalize(quaternion, dim=-1)  # (*n, 4)

    # Euler-Rodrigues formula: R = I + 2 w [v]_x + 2 [v]_x^2 for q = (w, v)
    w = q[..., :1, None]  # (*n, 1, 1)
    vx = rigid_motion.get_cross_product_matrix(q[..., 1:])  # (*n, 3, 3)
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    return eye + 2 * w * vx + 2 * (vx @ vx)  # (*n, 3, 3)


def _write_spz(
    filename: str,
    sh_degree: int,
    positions: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    alphas: np.ndarray,
    colors: np.ndarray,
    sh: T.Optional[np.ndarray],
    antialiased: bool = False,
    version: int = 3,
):
    """
    A spz file from flat float32 arrays (`Gaussians.save_spz` and `Gaussians.ply_to_spz`).

    Args:
        filename: output .spz path.
        sh_degree: spherical-harmonics degree.
        positions: (n*3,) xyz.
        scales: (n*3,) log scales.
        rotations: (n*4,) quaternions, xyzw.
        alphas: (n,) opacity logits.
        colors: (n*3,) DC coefficients, rgb.
        sh: (n*((sh_degree+1)**2-1)*3,) the other coefficients, channel innermost, or None.
        antialiased: whether the splat should be rendered with mip-splatting.
        version: spz format version.
    """
    if os.path.dirname(filename):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
    cloud = spz.GaussianCloud()
    cloud.sh_degree = sh_degree
    cloud.antialiased = antialiased
    cloud.positions = positions
    cloud.scales = scales
    cloud.rotations = rotations
    cloud.alphas = alphas
    cloud.colors = colors
    if sh is not None:
        cloud.sh = sh

    pack_options = spz.PackOptions()
    if hasattr(pack_options, "version"):
        pack_options.version = version
    success = spz.save_spz(cloud, pack_options, filename=filename)
    assert success, f"spz.save_spz failed for {filename}"


class Gaussians:
    def __init__(
        self,
        sh_degree: int,
        xyz_w: torch.Tensor,  # (*b, n, 3xyz_w)
        rgb_sh: T.Optional[torch.Tensor],  # (*b, n, (sh+1)**2, 3rgb)
        rgb_sh_dc: T.Optional[torch.Tensor],  # (*b, n, 1, 3rgb)
        rgb_sh_rest: T.Optional[torch.Tensor],  # (*b, n, (sh+1)**2-1, 3rgb)
        scaling_logit: T.Optional[torch.Tensor],  # (*b, n, 3xyz) logit
        quaternion_prenorm: T.Optional[torch.Tensor],  # (*b, n, 4)
        opacity_logit: T.Optional[torch.Tensor],  # (*b, n, 1)  logit
        scaling: T.Optional[torch.Tensor] = None,  # (*b, n, 3xyz)
        quaternion: T.Optional[torch.Tensor] = None,  # (*b, n, 4xyzw)
        opacity: T.Optional[torch.Tensor] = None,  # (*b, n, 1)
        min_scaling: float = 0,
        scaling_activation_type: str = "exp",
    ):
        """
        Data structure to store 3d gaussians.

        Ref: https://github.com/graphdeco-inria/gaussian-splatting/

        Args:
            sh_degree:
                degree of spherical harmonics
            xyz_w:
                (*b, n, 3xyz_w)  gaussian center/mean in the world coordinate
            rgb_sh:
                (*b, n, (sh+1)**2, 3rgb), spherical harmonic coefficients for rgb.
                If given, rgb_sh_dc and rgb_sh_rest will be ignored.
            rgb_sh_dc:
                (*b, n, 1, 3rgb) 0th-degree sh coefficient of rgb color of each gaussian
            rgb_sh_rest:
                (*b, n, (sh+1)**2-1, 3rgb), higher degree spherical harmonic coefficients for rgb
            scaling_logit:
                (*b, n, 3xyz) the logit (before exp()) of the std of the gaussians
            quaternion_prenorm:
                (*b, n, 4xyzw), the quaternion before normalizing to unit norm to represent the rotation R_g2w
            opacity_logit:
                (*b, n, 1) the logit (before sigmoid()) of the opacity of the gaussians
            min_scaling:
                float, the minimum std of the gaussians. It will be added to scaling if given (see code).
            scaling_activation_type:
                'exp', 'softplus'
        """
        self.sh_degree = sh_degree
        self.xyz_w = xyz_w  # (*b, n, 3)
        self.min_scaling = min_scaling
        self.scaling_activation_type = scaling_activation_type

        self.rgb_sh = rgb_sh  # (*b, n, (sh+1)**2, 3rgb) or None
        self._rgb_sh_dc = rgb_sh_dc  # (*b, n, 1, 3) or None
        self._rgb_sh_rest = rgb_sh_rest  # (*b, n, (sh+1)**2-1, 3rgb) or None

        if self.scaling_activation_type == "exp":
            self.scaling_activation = torch.exp
            self.inverse_scaling_activation = torch.log
        elif self.scaling_activation_type == "softplus":
            self.scaling_activation = torch.nn.functional.softplus
            self.inverse_scaling_activation = lambda x: x + torch.log(-torch.expm1(-x))
        elif self.scaling_activation_type == "none":
            self.scaling_activation = None
            self.inverse_scaling_activation = None
        else:
            raise NotImplementedError

        if scaling is None:
            assert scaling_logit is not None
            self.scaling = self.scaling_activation(scaling_logit)  # (*b, n, 3)
        else:
            self.scaling = scaling

        if self.min_scaling > 1e-8:
            self.scaling = (self.scaling**2 + self.min_scaling**2).sqrt()

        if quaternion is None:
            assert quaternion_prenorm is not None
            self.quaternion = torch.nn.functional.normalize(quaternion_prenorm, dim=-1)  # (*b, n, 4)
        else:
            self.quaternion = quaternion

        if opacity is None:
            self.opacity = torch.sigmoid(opacity_logit)  # (*b, n, 1)
        else:
            self.opacity = opacity

    def check(self):
        assert 0 <= self.sh_degree <= 3, f"{self.sh_degree=}"
        assert self.xyz_w.is_cuda
        if self.rgb_sh is not None:
            assert self.rgb_sh.is_cuda
        if self.rgb_sh_dc is not None:
            assert self.rgb_sh_dc.is_cuda
        if self.rgb_sh_rest is not None:
            assert self.rgb_sh_rest.is_cuda
        assert self.scaling.is_cuda
        assert self.quaternion.is_cuda
        assert self.opacity.is_cuda

    @property
    def bshape(self):
        """return *b"""
        return self.xyz_w.shape[:-2]  # if no b_shape, returns [] (len=0)

    @property
    def get_rgb_sh(self):
        if self.rgb_sh is not None:
            shs = self.rgb_sh
        else:
            if self.rgb_sh_rest is not None:
                shs = torch.cat([self.rgb_sh_dc, self.rgb_sh_rest], dim=-2)  # (*b, n, (sh+1)**2, 3rgb)
            else:
                shs = self.rgb_sh_dc
        assert shs.size(-2) >= (self.sh_degree + 1) ** 2
        return shs

    @property
    def rgb_sh_dc(self):
        if self.rgb_sh is None:
            return self._rgb_sh_dc
        else:
            return self.rgb_sh[..., :1, :]  # (*b, n, 1, 3rgb)

    @property
    def rgb_sh_rest(self):
        if self.rgb_sh is None:
            return self._rgb_sh_rest
        else:
            return self.rgb_sh[..., 1:, :]  # (*b, n, (sh+1)**2-1, 3rgb)

    def get_R_g2w(self):
        """
        Return R_g2w  (*b, n, 3, 3)
        """
        return self.build_rotation(self.quaternion)  # (*b, n, 3, 3)

    def get_z_w(self):
        """
        Return the z axis of the gaussian in the world coordinate, ie R_g2w[..., 2].
        (n, 3)
        """
        return self.build_z_w(self.quaternion)  # (n, 3)

    def get_cov3d(self):
        """
        Returns the 3d covariance matrix (*b, n, 3xyz, 3xyz) of the gaussians.
        """
        R_g2w = self.get_R_g2w()  # (*b, n, 3xyz, 3xyz)
        R_g2w = self.scaling.unsqueeze(-1) * R_g2w  # (*b, n, 3, 3)
        cov = R_g2w.transpose(-1, -2) @ R_g2w  # (*b, n, 3, 3)
        return cov

    @staticmethod
    def build_rotation(r: torch.Tensor):
        """
        convert unit quaternion to rotation matrix, corresponing to R_g2w

        Args:
            r: (*n, 4xyzw) quaternion

        Returns:
            (*n, 3, 3)
        """
        return build_rotation(quaternion=r)

    @staticmethod
    def build_z_w(r):
        """
        given unit quaternion, return the third column in the rotation matrix.

        Args:
            r: (*b, n, 4xyzw)

        Returns:
            (*b, n, 3, 3)
        """
        return build_rotation(quaternion=r)[..., :, 2]  # (*b, n, 3)

    def get_smallest_principal_component(self):
        """
        Return the axis direction that corresponds to the smallest std, ie R_g2w[..., min_idx].
        (*b, n, 3)
        """
        R_g2w = self.get_R_g2w()  # (*b, n, 3, 3)
        stds = self.scaling  # (*b, n, 3)
        min_idx = torch.argmin(stds, dim=-1)  # (*b, n)
        # batch_indices = torch.arange(R_g2w.size(0), device=R_g2w.device)  # (n,)
        # out = R_g2w[batch_indices, :, min_idx]  # (n, 3)

        ndim_b = R_g2w.ndim - 3
        out = torch.gather(
            input=R_g2w,  # (*b, n, 3, 3)
            dim=-1,  # column of R_g2w
            index=min_idx.unsqueeze(-1).unsqueeze(-1).expand(*([-1] * (ndim_b + 1)), 3, 1),  # (*b, n, 3, 1)
        ).squeeze(-1)  # (*b, n, 3)
        return out

    def construct_list_of_attributes(self):
        """Names of the ply properties written by `save_ply`, in file order (the 3D gaussian splatting layout)."""
        num_dc = self.rgb_sh_dc.shape[1] * self.rgb_sh_dc.shape[2]
        num_rest = 3 * ((self.sh_degree + 1) ** 2 - 1) if self.rgb_sh_rest is not None else 0
        return (
            ["x", "y", "z", "nx", "ny", "nz"]
            + [f"f_dc_{i}" for i in range(num_dc)]
            + [f"f_rest_{i}" for i in range(num_rest)]
            + ["opacity"]
            + [f"scale_{i}" for i in range(self.scaling.shape[1])]
            + [f"rot_{i}" for i in range(self.quaternion.shape[1])]
        )

    def save_ply(self, filename: str):
        """
        Save the gaussians as a ply file in the layout of the original 3D gaussian splatting code, which most
        viewers and converters (e.g., spz) read. Every property is float32.
        """
        assert len(self.bshape) == 0
        if os.path.dirname(filename):
            os.makedirs(os.path.dirname(filename), exist_ok=True)

        n = self.xyz_w.shape[0]

        def channel_major(sh: torch.Tensor) -> torch.Tensor:
            # (n, k, 3rgb) -> (n, 3rgb * k): all coefficients of r, then g, then b
            return sh.detach().permute(0, 2, 1).reshape(n, -1).cpu().float()

        if self.rgb_sh_rest is not None:
            f_rest = channel_major(self.rgb_sh_rest)  # (n, ((sh+1)**2-1)*3)
        else:
            f_rest = torch.zeros(n, ((self.sh_degree + 1) ** 2 - 1) * 3, dtype=torch.float32)

        columns = [
            self.xyz_w.detach().cpu().float(),  # (n, 3)  x, y, z
            torch.zeros(n, 3, dtype=torch.float32),  # (n, 3)  nx, ny, nz (unused)
            channel_major(self.rgb_sh_dc),  # (n, 3)  f_dc_*
            f_rest,  # (n, ((sh+1)**2-1)*3)  f_rest_*
            inverse_sigmoid(self.opacity).detach().cpu().float(),  # (n, 1)  opacity, saved as logit
            self.scaling.detach().log().cpu().float(),  # (n, 3)  scale_*, saved as log
            self.quaternion.detach().cpu().float(),  # (n, 4)  rot_*
        ]
        values = torch.cat(columns, dim=1).numpy()  # (n, k) float32, contiguous

        # Reinterpret-cast the contiguous (n, k) float32 array as (n,) packed-float records, without a
        # per-row copy.
        records = values.view([(name, "f4") for name in self.construct_list_of_attributes()]).reshape(-1)
        ply_utils.write_ply(filename, {"vertex": records})

    @staticmethod
    def load_ply(
        filename: str,
        sh_degree: int = None,
        device: torch.device = torch.device("cpu"),
    ) -> "Gaussians":
        """Load gaussians from a ply file in the layout written by `save_ply`."""
        vertex = next(iter(ply_utils.read_ply(filename).values()))  # (n,) records of the first element
        n = len(vertex)

        def indexed(prefix: str) -> T.List[str]:
            # property names `{prefix}..._{i}`, sorted by i
            names = [name for name in vertex.dtype.names if name.startswith(prefix)]
            return sorted(names, key=lambda name: int(name.rsplit("_", 1)[-1]))

        def stack(names: T.List[str]) -> torch.Tensor:
            # the given properties as a (n, len(names)) float tensor
            values = np.stack([vertex[name] for name in names], axis=-1) if names else np.zeros((n, 0))
            return torch.from_numpy(values).to(dtype=torch.float, device=device)

        f_rest_names = indexed("f_rest_")  # channel-major: all coefficients of r, then g, then b
        assert len(f_rest_names) % 3 == 0
        if sh_degree is not None:
            assert len(f_rest_names) == 3 * (sh_degree + 1) ** 2 - 3
        else:
            sh_degree = round((len(f_rest_names) // 3 + 1) ** 0.5) - 1
        num_rest = (sh_degree + 1) ** 2 - 1

        return Gaussians(
            sh_degree=sh_degree,
            xyz_w=stack(["x", "y", "z"]),  # (n, 3)
            rgb_sh=None,
            rgb_sh_dc=stack(["f_dc_0", "f_dc_1", "f_dc_2"]).unsqueeze(-2),  # (n, 1, 3rgb)
            rgb_sh_rest=stack(f_rest_names).reshape(n, 3, num_rest).transpose(-1, -2),  # (n, (sh+1)**2-1, 3rgb)
            scaling_logit=stack(indexed("scale_")),  # (n, 3)
            quaternion_prenorm=stack(indexed("rot")),  # (n, 4)
            opacity_logit=stack(["opacity"]),  # (n, 1)
        )

    def save_spz(self, filename: str, antialiased: bool = False, version: int = 3):
        """
        Save the gaussians as a spz file (lossy compression of 3DGS).

        Args:
            filename: Output .spz path.
            antialiased: Whether the splat should be rendered with mip-splatting.
                Set to True only if the model was trained with antialiasing.
            version: spz format version. 3 is the latest sparkjs-compatible version
                as of 2026.
        """
        assert len(self.bshape) == 0

        # spz expects 1D contiguous float32 arrays per attribute.
        xyz_w = self.xyz_w.detach().cpu().float().numpy().reshape(-1)  # (n*3,)
        rgb_sh_dc = (
            self.rgb_sh_dc.detach().flatten(start_dim=1).contiguous().cpu().float().numpy().reshape(-1)
        )  # (n*3,)
        if self.rgb_sh_rest is not None:
            # Stored as (n, (sh+1)**2-1, 3rgb); spz wants channel as the innermost (fastest) axis,
            # which matches a plain flatten without transpose.
            rgb_sh_rest = (
                self.rgb_sh_rest.detach().flatten(start_dim=1).contiguous().cpu().float().numpy().reshape(-1)
            )  # (n*((sh+1)**2-1)*3,)
        else:
            rgb_sh_rest = None
        opacities = inverse_sigmoid(self.opacity).detach().cpu().float().squeeze(-1).numpy()  # (n,) logit
        scale = self.scaling.detach().log().cpu().float().numpy().reshape(-1)  # (n*3,) log scale
        rotation = (
            self.quaternion.detach()[..., [1, 2, 3, 0]].cpu().float().numpy().reshape(-1)
        )  # (n*4,) xyzw. need to convert from (w, x, y, z) to (x, y, z, w)
        _write_spz(
            filename=filename,
            sh_degree=self.sh_degree,
            positions=xyz_w,
            scales=scale,
            rotations=rotation,
            alphas=opacities,
            colors=rgb_sh_dc,
            sh=rgb_sh_rest,
            antialiased=antialiased,
            version=version,
        )

    @staticmethod
    def ply_to_spz(ply_filename: str, spz_filename: str, antialiased: bool = False, version: int = 3):
        """
        The spz of a ply written by `save_ply`: byte for byte what `save_spz` writes for the same gaussians (those with
        `rgb_sh_rest`; without it `save_ply` writes zeros where `save_spz` writes nothing). The ply holds exactly the
        float32 values `save_spz` computes (logit opacity, log scale, ...), which go to spz as they are; `load_ply`
        then `save_spz` would pass them through the activations and back, changing some (saturated opacities become
        infinite logits).

        Args:
            ply_filename: a ply in `save_ply`'s layout.
            spz_filename: output .spz path.
            antialiased: as `save_spz`.
            version: as `save_spz`.
        """
        vertex = next(iter(ply_utils.read_ply(ply_filename).values()))  # (n,) records of the first element
        n = len(vertex)

        def indexed(prefix: str) -> T.List[str]:
            # property names `{prefix}..._{i}`, sorted by i
            names = [name for name in vertex.dtype.names if name.startswith(prefix)]
            return sorted(names, key=lambda name: int(name.rsplit("_", 1)[-1]))

        def columns(names: T.List[str]) -> np.ndarray:
            # the given properties as a (n, len(names)) float32 array
            return np.stack([vertex[name] for name in names], axis=-1).astype(np.float32, copy=False)

        f_rest_names = indexed("f_rest_")
        assert len(f_rest_names) % 3 == 0
        num_rest = len(f_rest_names) // 3
        # f_rest is channel-major (all coefficients of r, then g, then b); spz wants the channel innermost
        sh = columns(f_rest_names).reshape(n, 3, num_rest).transpose(0, 2, 1).reshape(-1) if num_rest else None
        _write_spz(
            filename=spz_filename,
            sh_degree=round((num_rest + 1) ** 0.5) - 1,
            positions=columns(["x", "y", "z"]).reshape(-1),  # (n*3,)
            scales=columns(indexed("scale_")).reshape(-1),  # (n*3,) log scale
            rotations=columns(["rot_1", "rot_2", "rot_3", "rot_0"]).reshape(-1),  # (n*4,) xyzw from (w, x, y, z)
            alphas=columns(["opacity"]).reshape(-1),  # (n,) logit
            colors=columns(["f_dc_0", "f_dc_1", "f_dc_2"]).reshape(-1),  # (n*3,)
            sh=sh,  # (n*num_rest*3,) or None
            antialiased=antialiased,
            version=version,
        )

