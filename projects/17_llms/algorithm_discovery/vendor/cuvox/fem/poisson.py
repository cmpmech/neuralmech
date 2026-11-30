from .elements import Material, gradient_matrix
from .voxels import SPDVoxelModel


class Poisson(SPDVoxelModel):
    """Steady conduction on a voxel grid, -div(k grad u) = f: a `SPDVoxelModel` of a conduction
    material (`isotropic(ndim)` of `materials.conduction`), each voxel's coefficient its
    conductivity k; vectors are (1, nodes per axis)."""

    def _check_material(self, material: Material, ndim: int) -> None:
        """Raise unless `material` is a scalar field."""
        if material.kinematics is not gradient_matrix or material.nf != 1:
            raise ValueError(
                f"material must be a scalar field (materials.conduction), got {material}"
            )
