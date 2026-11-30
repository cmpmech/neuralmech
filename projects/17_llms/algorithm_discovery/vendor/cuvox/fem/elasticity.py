import numpy as np
import numpy.typing as npt

from ..core.backend import cp, cpt
from . import volumetric
from .boundary import face_weights
from .elements import Material, OffAxis, strain_matrix
from .voxels import SPDVoxelModel


class Elasticity(SPDVoxelModel):
    """Linear elasticity on a voxel grid: a `SPDVoxelModel` of an elastic material, each voxel's
    coefficient its Young's modulus; vectors are displacements (nf, nodes per axis). The
    material is `isotropic` or `orthotropic` in 3D, `plane_stress`, `plane_strain` or a 3D
    one `off_axis` (nf = 3) in 2D (`materials.elasticity`)."""

    def _check_material(self, material: Material, ndim: int) -> None:
        """Raise unless `material` is elastic in `ndim` dimensions."""
        plain = material.kinematics is strain_matrix and material.nf == ndim
        off_axis = isinstance(material.kinematics, OffAxis) and ndim == 2
        if not (plain or off_axis):
            kinds = (
                "isotropic" if ndim == 3 else "plane_stress, plane_strain or off_axis"
            )
            raise ValueError(
                f"material must be elastic in {ndim}D (materials.elasticity {kinds}), got {material}"
            )

    def face_load(self, axis: int, side: int, traction: npt.ArrayLike) -> cpt.NDArray:
        """Consistent nodal forces (nf, nodes per axis) of a uniform `traction` (its first nf components) on the solid voxels of the face `axis`, `side` (0 low, 1 high)."""
        weights = face_weights(self.solid, axis, side, self.degree, self.h)

        # the traction times the weights on the face nodes, per component
        F = np.zeros((self.nf, *self.nodes))
        face = [slice(None)] * self.ndim
        face[axis] = -1 if side else 0
        for f in range(self.nf):
            F[(f, *face)] = traction[f] * weights
        return cp.asarray(F, cp.float32)

    def pressure_load(self, pressure: npt.ArrayLike) -> cpt.NDArray:
        """Consistent nodal forces (ndim, nodes per axis) of the stress -`pressure` I: the integral of `pressure` div v over the solid voxels, `pressure` (nodes per axis) multilinear in a voxel of degree 1 (a pore pressure times Biot's coefficient, a thermal stress)."""
        pressure = cp.asarray(pressure)
        if pressure.shape != self.nodes:
            raise ValueError(
                f"pressure has shape {pressure.shape}, expected {self.nodes}"
            )
        dtype = np.result_type(pressure, np.float32)
        out = cp.empty((self.ndim, *self.nodes), dtype)
        p = cp.ascontiguousarray(pressure, dtype)
        volumetric.pressure_load(p, self._solid_degree1, self.h, out)
        return out

    def dilatation(self, u: npt.ArrayLike) -> cpt.NDArray:
        """The integral of N_n div `u` over the solid voxels for every node n, (nodes per axis) of the displacements `u` (ndim, nodes per axis): the transpose of `pressure_load`."""
        u = cp.asarray(u)
        if u.shape != (self.ndim, *self.nodes):
            raise ValueError(
                f"u has shape {u.shape}, expected {(self.ndim, *self.nodes)}"
            )
        dtype = np.result_type(u, np.float32)
        out = cp.empty(self.nodes, dtype)
        volumetric.dilatation(
            cp.ascontiguousarray(u, dtype), self._solid_degree1, self.h, out
        )
        return out

    @property
    def _solid_degree1(self) -> cpt.NDArray[cp.bool_]:
        """The voxels with material, of a model of degree 1 and ndim components."""
        if self.nf != self.ndim:
            raise ValueError(f"needs ndim components, got {self.nf} (off_axis)")
        if self.degree != 1:
            raise ValueError(f"needs voxels of degree 1, got degree {self.degree}")
        return self.solid
