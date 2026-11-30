"""The generic element kernels (kernels/generic.cu): any degree, a dense unit element matrix.

A model's operator is the sum over its voxels of the stored coefficient times a unit
element matrix K; these kernels apply it at every dof, the fixed ones included, and
evaluate the voxel quantities outside the solve: vector-Jacobian products and gradients
at the voxel centres. They are the reference of the fast marches and cost O(dofs^2) per
element.
"""

import math

import numpy as np
import numpy.typing as npt

from ..core.backend import cp, cpt
from .elements import centre_gradients, mass
from .multigrid import Kernels, lattice
from .space import Space


# ---------------------------------- generic elements ---------------------------------
class GenericElements:
    """The generic element kernels of a space, its stored voxel coefficients and a unit element matrix."""

    def __init__(
        self, module: Kernels, space: Space, coeff: cpt.NDArray, K: npt.ArrayLike
    ) -> None:
        """Kernels of `module` (generic.cu of the space's degree), `coeff` the model's stored coefficients (fp32 or labels behind their table), `K` the (nf * nodes)^2 matrix of a unit coefficient, rows nf * node + component, or one per material (MATERIALS) stacked."""
        nedof = space.nf * (space.degree + 1) ** space.grid.ndim
        if np.ndim(K) not in (2, 3) or np.shape(K)[-2:] != (nedof, nedof):
            raise ValueError(
                f"K has shape {np.shape(K)}, expected (..., {nedof}, {nedof})"
            )
        self.module, self.space, self.coeff = module, space, coeff
        self.K, self.K64 = cp.asarray(K, cp.float32), cp.asarray(K, cp.float64)
        M = mass(space.grid.ndim, space.degree)  # of one field
        self.M, self.M64 = cp.asarray(M, cp.float32), cp.asarray(M, cp.float64)
        # the Walsh-basis table of generic.cu holds the module's stiffness, not any K
        known = module.stiffness
        self.walsh = known is not None and np.array_equal(np.asarray(K), known)
        ndim, voxels = space.grid.ndim, space.grid.voxels
        self.DN = cp.asarray(centre_gradients(ndim, space.degree), cp.float32)
        self.lattice = lattice(tuple(n + 1 for n in voxels))  # the voxel corners
        self.N = np.int64(math.prod(space.nodes))
        self.colour_voxels = math.prod((n + 1) // 2 for n in voxels)

    def vector(self, name: str, v: cpt.NDArray) -> cpt.NDArray:
        """`v` as a contiguous fp32 device array of `space.shape`."""
        if v.shape != self.space.shape:
            raise ValueError(f"{name} has shape {v.shape}, expected {self.space.shape}")
        return cp.ascontiguousarray(v, cp.float32)

    def apply(self, x: cpt.NDArray) -> cpt.NDArray:
        """The sum of c_e K x_e over the voxels, at every dof, `space.shape`: fp64 for an fp64 `x`, else fp32."""
        double = x.dtype == cp.float64
        if double:
            if x.shape != self.space.shape:
                raise ValueError(f"x has shape {x.shape}, expected {self.space.shape}")
            x, K = cp.ascontiguousarray(x), self.K64
        else:
            x, K = self.vector("x", x), self.K

        # fp64 at p = 1 by K in the Walsh basis, its zeros dropped at compile time
        walsh = double and self.walsh
        name = "generic_apply64" if double else "generic_apply"
        name, matrix = ("voxel_apply64", ()) if walsh else (name, (K,))
        y = cp.zeros(self.space.shape, x.dtype)
        for colour in range(2**self.space.grid.ndim):
            args = (x, y, *matrix, self.coeff, *self.lattice, self.N, np.int32(colour))
            self.module.launch(name, self.colour_voxels, args)
        return y

    def add_mass(self, x: cpt.NDArray, weights: cpt.NDArray, y: cpt.NDArray) -> None:
        """y += the sum of weights_e M x_e over the voxels at every dof, M the unit mass of each component; `x` and `y` contiguous of `space.shape`, both fp64 or both fp32, `weights` fp32 per voxel."""
        name = "generic_mass64" if x.dtype == cp.float64 else "generic_mass"
        M = self.M64 if x.dtype == cp.float64 else self.M
        for colour in range(2**self.space.grid.ndim):
            args = (x, y, M, weights, *self.lattice, self.N, np.int32(colour))
            self.module.launch(name, self.colour_voxels, args)

    def vjp(self, u: cpt.NDArray, lam: cpt.NDArray) -> cpt.NDArray:
        """-lam_e^T K u_e of every voxel e for a unit coefficient, (voxels per axis) fp32."""
        u, lam = self.vector("u", u), self.vector("lam", lam)
        out = cp.empty(self.space.grid.voxels, cp.float32)
        args = (u, lam, out, self.K, *self.lattice, self.N)
        self.module.pointwise("generic_vjp", out.size, args)
        return out

    def gradient(self, u: cpt.NDArray) -> cpt.NDArray:
        """The gradient of `u` at the voxel centres, (nf, ndim, voxels per axis) fp32."""
        u = self.vector("u", u)
        space = self.space
        G = cp.empty((space.nf, space.grid.ndim, *space.grid.voxels), cp.float32)
        args = (u, G, self.DN, *self.lattice, self.N)
        self.module.pointwise("generic_gradient", math.prod(space.grid.voxels), args)
        G *= np.float32(1 / space.grid.h)
        return G
