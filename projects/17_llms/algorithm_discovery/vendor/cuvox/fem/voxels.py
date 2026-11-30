import functools
import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ..core.backend import ON_GPU, cp, cpt
from .elements import Material, gradient_flux, voxel_bound
from .elements import mass as unit_mass
from .elements import stiffness as unit_stiffness
from .generic import GenericElements
from .highorder import HighOrder
from .krylov import ConjugateGradient, energy_stop
from .space import Labels, Space, Values
from .multigrid import (
    LABEL_FRONT,
    NULL,
    POINTWISE_BLOCKS,
    THREADS,
    BoxMultigrid,
    compile_kernels,
    mass_behind,
    reduction_buffer,
    robin_behind,
    with_mass,
    voxel_level,
    with_robin,
)

_admissible = cp.ReductionKernel(
    "float32 x",
    "bool ok",
    "x >= 0.f && isfinite(x)",
    "a && b",
    "ok = a",
    "true",
    "_admissible",
)  # every value finite and >= 0, in one pass


def labels_with_table(
    labels: npt.ArrayLike,
    table: npt.ArrayLike,
    materials: npt.ArrayLike | None = None,
) -> cpt.NDArray[cp.uint8]:
    """uint8 `labels` behind their table of at most 256 values and the material of each label, 0 by default (common.cuh `coefficient_of`, `material_of`)."""
    table = np.asarray(table, np.float32)
    if (
        table.ndim != 1
        or table.size > 256
        or not np.all(np.isfinite(table) & (table >= 0))
    ):
        raise ValueError(f"the label table must be up to 256 values >= 0, got {table}")
    materials = np.zeros(table.size, np.uint8) if materials is None else materials
    if np.shape(materials) != table.shape:
        raise ValueError(f"materials must be one per label, got {materials}")

    # the materials and the table in front of the labels
    out = cp.empty(LABEL_FRONT + math.prod(np.shape(labels)), cp.uint8)
    materials = np.pad(np.asarray(materials, np.uint8), (0, 256 - table.size))
    values = np.pad(table, (0, 256 - table.size))
    if ON_GPU:
        out[:256].set(materials)
        out[256:LABEL_FRONT].view(cp.float32).set(values)
    else:  # a numpy array takes no set
        out[:256] = materials
        out[256:LABEL_FRONT].view(cp.float32)[...] = values
    out = out[LABEL_FRONT:].reshape(np.shape(labels))
    _set_labels(out, labels, table.size)
    return out


def _set_labels(out: cpt.NDArray[cp.uint8], labels: npt.ArrayLike, n: int) -> None:
    """Validated integer `labels` in [0, `n`) into `out`, in place."""
    labels = cp.asarray(labels)
    if labels.dtype.kind not in "biu":
        raise ValueError(f"labels must be integers, got {labels.dtype}")
    low, high = (int(labels.min()), int(labels.max())) if labels.size else (0, 0)
    if low < 0 or high >= n:
        raise ValueError(f"labels must lie in [0, {n}), got [{low}, {high}]")
    out[...] = labels


_start_vectors = cp.ElementwiseKernel(
    "float32 prescribed, float32 x0, float32 load, raw uint8 bits, int64 N",
    "float32 u, float32 Ff",
    "const int f = i / N; const unsigned b = bits[i % N]; const bool fr = (b >> f) & 1;"
    "u = (b >> (f + 4)) & 1 ? prescribed : fr ? x0 : 0.f; Ff = fr ? load : 0.f",
    "start_vectors",
)  # the start u (prescribed and initial values) and the loads on the free dofs

_fixed_bits = cp.ElementwiseKernel(
    "raw bool fixed, int64 N, int32 nf",
    "uint8 bits",
    "unsigned b = 0; for (int f = 0; f < nf; f++) b |= (unsigned)fixed[f * N + i] << (f + 4); bits = b",
    "fixed_bits",
)  # bit f + 4 of a node for a fixed component f (bit f: free, of a voxel level 0)


def voxel_coefficients(
    coefficient: npt.ArrayLike, table: npt.NDArray | None, kscale: float
) -> cpt.NDArray:
    """The fp32 voxel coefficients times `kscale`, or with `table` their uint8 labels behind it times `kscale`."""
    if table is None:
        return cp.multiply(
            cp.asarray(coefficient), np.float32(kscale), dtype=cp.float32
        )
    return labels_with_table(coefficient, table * np.float32(kscale))


def voxel_values(coeff: cpt.NDArray, table: npt.ArrayLike | None) -> cpt.NDArray:
    """The value of every voxel of the stored coefficients `coeff`: `coeff` itself (values), or `table` at its labels."""
    return coeff if table is None else cp.asarray(table)[coeff]


class DeviceCoefficient(NamedTuple):
    """A validated coefficient on the device."""

    array: cpt.NDArray  # (voxels per axis) fp32 values, or the integer labels
    table: (
        npt.NDArray | None
    )  # (at most 256,) fp32 values of the labels, None for values


def split_coefficient(
    coefficient: Values | Labels, voxels: tuple[int, ...]
) -> DeviceCoefficient:
    """The validated per-voxel array of `coefficient` and its fp32 table, None for `Values`."""
    if isinstance(coefficient, Values):
        array = cp.asarray(coefficient.array, cp.float32)
        if array.shape != voxels:
            raise ValueError(f"values have shape {array.shape}, expected {voxels}")
        if not bool(_admissible(array)):
            raise ValueError("values must be finite and >= 0")
        return DeviceCoefficient(array, None)

    # labels, their range checked where they are stored (`labels_with_table`)
    if isinstance(coefficient, Labels):
        if np.shape(coefficient.labels) != voxels:
            raise ValueError(
                f"labels have shape {np.shape(coefficient.labels)}, expected {voxels}"
            )
        table = np.asarray(coefficient.table, np.float32)
        return DeviceCoefficient(cp.asarray(coefficient.labels), table)
    raise ValueError(f"a coefficient is Values or Labels, got {type(coefficient)}")


def node_bits(
    fixed: npt.ArrayLike, nf: int, shape: tuple[int, ...]
) -> cpt.NDArray[cp.uint8]:
    """uint8 per node of the (`nf`, *`shape`) booleans `fixed`, bit f + 4 for a fixed component f."""
    fixed = cp.ascontiguousarray(cp.asarray(fixed, cp.bool_))
    if fixed.shape != (nf, *shape):
        raise ValueError(f"fixed has shape {fixed.shape}, expected {(nf, *shape)}")
    N = math.prod(shape)
    return _fixed_bits(fixed, np.int64(N), np.int32(nf), cp.empty(N, cp.uint8))


def free_mask(bits: cpt.NDArray[cp.uint8], nf: int) -> cpt.NDArray[cp.float32]:
    """(`nf`, N) float32 of the N node `bits`, 1 at the free dofs (bit f for component f), else 0."""
    return ((bits >> cp.arange(nf, dtype=cp.uint8)[:, None]) & 1).astype(cp.float32)


def fixed_mask(bits: cpt.NDArray[cp.uint8], nf: int) -> cpt.NDArray[cp.float32]:
    """(`nf`, N) float32 of the N node `bits`, 1 at the fixed dofs (bit f + 4 for component f), else 0."""
    shifts = cp.arange(4, 4 + nf, dtype=cp.uint8)[:, None]
    return ((bits >> shifts) & 1).astype(cp.float32)


_count_bits = cp.ReductionKernel(
    "uint8 bits", "int64 n", "__popc(bits & 15)", "a + b", "n = a", "0", "count_bits"
)  # the free bits


_free_residual = cp.ElementwiseKernel(
    "T y, T load, float32 robin, T u, raw uint8 bits, int64 N",
    "T r",
    "r = (bits[i % N] >> (i / N)) & 1 ? load - y - robin * u : T(0)",
    "free_residual",
)  # load - (y + robin u) at the free dofs (bit f of node i % N), zero elsewhere

_unlagged = cp.ElementwiseKernel(
    "float32 was, float32 now, bool solid",
    "raw int32 flag",
    "if (solid ? (was > 0.f ? !(now > 0.f && now <= 2.f * was) : now != 0.f)"
    " : !(now <= 2.f * was)) flag[0] = 1",
    "unlagged",
)  # flag a voxel above twice its coefficient, or turned solid or void (`solid`)


def _lags(old: list[cpt.NDArray], new: list[cpt.NDArray]) -> bool:
    """Whether coarse levels of the stiffness and mass `old` precondition `new` (`_terms`): the same solid voxels, none above twice its old value."""
    flag = cp.zeros(1, cp.int32)
    for k, (was, now) in enumerate(zip(old, new)):
        _unlagged(was, now, k == 0, flag)
    return not bool(flag[0])


class Solution(NamedTuple):
    """The result of `SPDVoxelModel.solve`."""

    u: cpt.NDArray  # (nf, nodes per axis) float32 field
    iterations: int  # CG iterations


class SPDVoxelModel:
    """A symmetric positive definite voxel problem of a `Material`, solved by box-multigrid
    CG; `Elasticity` and `Poisson` subclass it.

    A voxel is an element of degree p (bilinear/trilinear at p = 1), its coefficient the
    material's factor, or a byte label into a table of them; zero is void, and nodes without
    solid are removed rather than held by a soft material. Vectors are (nf, nodes per
    axis), p * voxels + 1 nodes per axis. The kernels are compiled for a unit voxel; the
    stiffness scales with h^(ndim - 2), the mass with h^ndim, which the stored coefficients
    carry.
    """

    def __init__(
        self,
        space: Space,
        stiffness: Values | Labels,
        material: Material | Sequence[Material],
        *,
        mass: Values | None = None,
        fixed: npt.ArrayLike | None = None,
        robin: npt.ArrayLike | None = None,
        coarsest_dofs: int = 200,
        graph: bool = True,
        fp16: bool = True,
    ) -> None:
        """Operator, hierarchy and CG workspace.

        Args:
            space: the grid, element degree and components per node of the vectors.
            stiffness: the coefficient of every voxel, 0 for void.
            material: the physics of a unit coefficient (`cuvox.fem.materials`), `space.nf`
                components; or one per label of `Labels` stiffness, label l then
                `table[l]` times the unit stiffness of material l (the plies, fibres
                and matrix of a laminate), at degree 1.
            mass: the coefficient m of the term m u . v of every voxel (the consistent
                mass, every component); None for none.
            fixed: `space.shape` booleans, the Dirichlet dofs; None for none.
            robin: `space.shape` Robin coefficients >= 0, added to the diagonal
                (`boundary.Robin`); None for none.
            coarsest_dofs: dofs of the coarsest level at most, inverted densely.
            graph: replay a CG iteration as a CUDA graph (on the GPU).
            fp16: in 3D the CG directions and the cycle's level-0 iterate in fp16, one
                scale each; False keeps them fp32, for coefficient contrasts (about 1e4
                and above) whose iterates exceed fp16's range.
        """
        self.space, grid = space, space.grid
        self.ndim, self.degree = grid.ndim, space.degree
        # the distinct materials, and with one per label the material of each label
        per_label = None if isinstance(material, Material) else tuple(material)
        if per_label is not None:
            if not isinstance(stiffness, Labels) or len(per_label) != np.size(
                stiffness.table
            ):
                raise ValueError(
                    f"a material per label needs Labels of as many values, got {len(per_label)} materials"
                )
            if space.degree != 1:
                raise ValueError(
                    f"a material per label needs p = 1, got {space.degree}"
                )
        self.materials = (
            (material,) if per_label is None else tuple(dict.fromkeys(per_label))
        )
        for each in self.materials:
            self._check_material(each, grid.ndim)
            if each.nf != space.nf:
                raise ValueError(f"material has {each.nf} components, space {space.nf}")
            if len(each.C) != each.kinematics(np.zeros((1, self.ndim))).shape[0]:
                raise ValueError(f"material is not one of {self.ndim}D, got {each}")
        self.material, self.nf = self.materials[0], space.nf
        self.kscale = grid.h ** (self.ndim - 2)
        # the voxel coefficients, their values times h^(ndim - 2), with the labels'
        # materials in front of their table
        array, self.table = split_coefficient(stiffness, grid.voxels)
        if per_label is None:
            self.coeff = voxel_coefficients(array, self.table, self.kscale)
        else:
            self.label_materials = np.array(
                [self.materials.index(m) for m in per_label], np.uint8
            )
            table = self.table * np.float32(self.kscale)
            self.coeff = labels_with_table(array, table, self.label_materials)
        if mass is not None:  # its values times h^ndim behind the coefficients
            self.coeff = with_mass(self.coeff, self._stored_mass(mass))
        self.has_mass = mass is not None
        self._at_rebuild = None  # `_terms` at the last rebuild, once `update` lags

        # the Dirichlet bits, the kernels and the hierarchy
        self.nodes = space.nodes
        self.N, self.h = math.prod(self.nodes), grid.h
        labels = self.table is not None
        fixed = cp.zeros(space.shape, cp.bool_) if fixed is None else fixed
        # uint8 per node, bit f for a free component f (by the setup), bits 4 on: fixed
        self.free = node_bits(fixed, self.nf, self.nodes)
        if robin is not None:  # behind the free bits (`robin_of` in common.cuh)
            self.free = with_robin(self.free, robin, self.nf)

        # the CG, its vectors in the multigrid's workspace
        n = self.nf * self.N
        # in 3D the CG directions and z in fp16 (`precondition16`)
        half = fp16 and self.ndim == 3
        entries = ConjugateGradient.workspace_entries(n, half)
        if self.degree == 1:
            module = compile_kernels(
                self.ndim,
                self.material,
                labels,
                robin=robin is not None,
                mass=self.has_mass,
                others=self.materials[1:],
            )
            # D^-1 A of a sum of terms is bounded by the largest bound of a term
            upper = max(voxel_bound(K) for K in self._unit_matrices())
            fine = voxel_level(self.coeff, self.free, upper)
            mg = BoxMultigrid(module, fine, coarsest_dofs, workspace=entries)
        else:
            args = (self.coeff, self.free, self.degree, self.material, coarsest_dofs)
            mg = HighOrder(
                *args,
                workspace=entries,
                half=half,
                robin=robin is not None,
                mass=self.has_mass,
            )
        # the top level's kernels hold the CG's
        self.module = mg.module
        # the CG takes mg's methods, never self's: a cycle would keep the GPU memory
        self.multigrid = mg
        # one level: fp32 in a workspace of its own
        one_level = self.degree == 1 and len(mg.levels) == 1
        fp16 = half and not one_level
        with mg.slabs.allocating():
            self.cg = ConjugateGradient(
                self.module,
                n,
                mg.residual_update,
                mg.direction_apply,
                mg.precondition16 if fp16 else mg.precondition,
                (n + THREADS - 1) // THREADS,
                graph,
                workspace=None if one_level else mg.extra[:entries],
                half=fp16,
            )
            # the 3 sums per block of a degree-p strain energy (`HighOrder.start`)
            blocks = mg.march_grid("high_start")[0] if self.degree > 1 else 0
            self.red = reduction_buffer(max(POINTWISE_BLOCKS, 3 * blocks))

    def _check_material(self, material: Material, ndim: int) -> None:
        """Raise unless `material` is of the model's physics in `ndim` dimensions: any material here, a subclass names its own."""

    def _stored_mass(self, mass: Values) -> cpt.NDArray:
        """The validated fp32 masses of `mass` times h^ndim."""
        if not isinstance(mass, Values):
            raise ValueError(f"mass must be Values, got {type(mass)}")
        array = split_coefficient(mass, self.space.grid.voxels).array
        return array * np.float32(self.space.grid.h**self.ndim)

    def _unit_matrices(self) -> list[npt.NDArray[np.float64]]:
        """The element matrices of a unit coefficient, the stiffness of every material and the mass if any."""
        Ks = [unit_stiffness(self.ndim, m, self.degree) for m in self.materials]
        if not self.has_mass:
            return Ks
        return [*Ks, np.kron(unit_mass(self.ndim, 1), np.eye(self.nf))]

    @property
    def free_mask(self) -> cpt.NDArray:
        """(nf, nodes) float32, 1 at the free dofs."""
        return free_mask(self.free, self.nf)

    @property
    def ndofs(self) -> int:
        return int(_count_bits(self.free))

    @property
    def solid(self) -> cpt.NDArray[cp.bool_]:
        """The voxels with material, stiffness > 0."""
        return voxel_values(self.coeff, self.table) > 0

    def apply(self, x: cpt.NDArray, y: cpt.NDArray, red=NULL, slot: int = 0) -> None:
        """y = A x on the free dofs, red[slot] = x . y if red (a `reduction_buffer`)."""
        self.multigrid.apply(x, y, red, slot)

    def precondition(self, r: cpt.NDArray, out: cpt.NDArray) -> None:
        """One V-cycle of the multigrid for A z = `r` into `out`: z near A^-1 r at the free dofs, zero elsewhere; both contiguous float32 of every dof, `r` zero off the free dofs (a preconditioner for a solver of the caller's)."""
        for name, v in (("r", r), ("out", out)):
            if v.dtype != cp.float32 or v.size != self.nf * self.N:
                raise ValueError(f"{name} must be float32 of {self.nf * self.N} dofs")
            if not v.flags.c_contiguous:
                raise ValueError(f"{name} must be contiguous")
        work = self._cycle_work
        z = self.multigrid.precondition(r.reshape(-1), NULL, *work)
        out.reshape(-1)[...] = z

    @functools.cached_property
    def _cycle_work(self) -> tuple[cpt.NDArray, cpt.NDArray]:
        """The two level-0 vectors a V-cycle of `precondition` works in, at first use."""
        n = self.nf * self.N
        return cp.empty(n, cp.float32), cp.empty(n, cp.float32)

    def update(
        self,
        stiffness: Values | Labels | None = None,
        *,
        mass: Values | None = None,
        fixed: npt.ArrayLike | None = None,
        bounds: bool = True,
        lag: bool = False,
    ) -> bool:
        """New voxel coefficients in place and the hierarchy after them; returns whether the coarse levels were rebuilt.

        Args:
            stiffness: `Values` or `Labels` of the table of construction; None keeps them.
            mass: new masses of a model with a mass term; None keeps them.
            fixed: new `space.shape` booleans of the Dirichlet dofs, which always rebuilds;
                None keeps them.
            bounds: re-estimate the smoother bounds of the rebuilt levels.
            lag: keep the coarse levels of the last rebuild while they still precondition
                the new operator: the same solid voxels, and no stiffness or mass above
                twice its value at that rebuild (docs/fem/voxels.md); level 0 follows
                the new coefficients, the solution is the new one, and the iterations
                grow as the coefficients drift. The first such update rebuilds.
        """
        if mass is not None:
            if not self.has_mass:
                raise ValueError("update takes a mass only for a model with one")
            mass_behind(self.coeff)[...] = self._stored_mass(mass)
        if stiffness is not None:
            self._update_stiffness(stiffness)
        if fixed is not None:  # the setup derives the free bits below them
            self.free[...] = node_bits(fixed, self.nf, self.nodes)

        # level 0 alone while the coarse levels still precondition, else a rebuild
        if (
            lag
            and fixed is None
            and self._at_rebuild is not None
            and _lags(self._at_rebuild, self._terms())
        ):
            self.multigrid.refresh()
            return False
        self.multigrid.setup(bounds)
        if lag or self._at_rebuild is not None:
            self._at_rebuild = [t.copy() for t in self._terms()]
        return True

    def _terms(self) -> list[cpt.NDArray]:
        """The stored stiffness of every voxel as values (a view, or the table looked up), and its mass if any (a view)."""
        stiffness = voxel_values(self.coeff, self.table)
        if not self.has_mass:
            return [stiffness]
        return [stiffness, mass_behind(self.coeff)]

    def _update_stiffness(self, stiffness: Values | Labels) -> None:
        """The voxel coefficients of `stiffness` in place, of the kind of construction."""
        array, table = split_coefficient(stiffness, self.coeff.shape)
        if (table is None) != (self.table is None):
            raise ValueError("update takes the coefficient kind of construction")
        if table is None:
            cp.multiply(array, np.float32(self.kscale), out=self.coeff)
        else:
            if not np.array_equal(table, self.table):
                raise ValueError("update keeps the label table of construction")
            _set_labels(self.coeff, array, self.table.size)

    @functools.cached_property
    def generic(self) -> GenericElements:
        """The generic element kernels of the model's voxels (`generic.py`), at first use; with several materials their unit stiffnesses in turn."""
        Ks = [unit_stiffness(self.ndim, m, self.degree) for m in self.materials]
        K = Ks[0] if len(Ks) == 1 else np.stack(Ks)
        return GenericElements(self.module, self.space, self.coeff, K)

    def mass_apply(self, u: cpt.NDArray) -> cpt.NDArray:
        """The mass term M u at every dof, the fixed ones included, `space.shape`: fp64 for an fp64 `u`, else fp32 (M u_n / dt of a backward Euler step)."""
        if not self.has_mass:
            raise ValueError("the model has no mass term")
        if u.shape != self.space.shape:
            raise ValueError(f"u has shape {u.shape}, expected {self.space.shape}")

        # the generic kernels' mass term
        dtype = cp.float64 if u.dtype == cp.float64 else cp.float32
        x = cp.ascontiguousarray(cp.asarray(u), dtype)
        y = cp.zeros(self.space.shape, dtype)
        self.generic.add_mass(x, mass_behind(self.coeff), y)
        return y

    def _generic_apply(self, u: cpt.NDArray) -> cpt.NDArray:
        """The voxel terms applied to `u` at every dof, the Robin term aside: fp64 for an fp64 `u`, else fp32."""
        u = cp.asarray(u)
        u = u if u.dtype == cp.float64 else u.astype(cp.float32, copy=False)
        y = self.generic.apply(u)
        if self.has_mass:
            y += self.mass_apply(u)
        return y

    def _applied(self, u: cpt.NDArray) -> cpt.NDArray:
        """A u at every dof, the Robin term included: fp64 for an fp64 `u`, else fp32."""
        y = self._generic_apply(u)
        if self.module.robin:
            y += robin_behind(self.free, self.nf).reshape(y.shape) * cp.asarray(u)
        return y

    def vjp(self, u: cpt.NDArray, lam: cpt.NDArray) -> cpt.NDArray:
        """-lam^T (dA/dc_v) u of every voxel v for its stiffness coefficient c_v, (voxels per axis) fp32.

        For an objective J(u) and its adjoint A lam = dJ/du, dJ/dc_v is the explicit
        derivative plus this; the compliance F^T u has lam = u, its sensitivity vjp(u, u).
        """
        if self.degree > 1:
            out = self.generic.vjp(u, lam)
            out *= np.float32(self.kscale)
            return out
        # the voxel matrix folded into fine.cu's kernels, one vector read when lam is u
        same = lam is u
        if not same and len(self.materials) > 1:
            raise ValueError("vjp of several materials needs lam is u (the compliance)")
        u, lam = self.generic.vector("u", u), self.generic.vector("lam", lam)
        out = cp.empty(self.coeff.shape, cp.float32)
        if same:
            self._element_energies(u, out)
        else:
            lattice = self.multigrid.levels[0].lattice
            self.module.launch("element_vjp", out.size, (u, lam, out, *lattice))
        out *= np.float32(-self.kscale if same else self.kscale)
        return out

    def _element_energies(self, u: cpt.NDArray, out: cpt.NDArray) -> None:
        """u_e^T K u_e of every voxel e for a unit coefficient into `out` (voxels per axis, fp32), at degree 1; `u` contiguous fp32 of `space.shape`."""
        args = (u, out, self.coeff, *self.multigrid.levels[0].lattice, NULL)
        self.module.launch("element_energy", out.size, args)

    def gradient(self, u: cpt.NDArray) -> cpt.NDArray:
        """The gradient of `u` at the voxel centres, (nf, ndim, voxels per axis) fp32."""
        return self.generic.gradient(u)

    def flux(self, u: cpt.NDArray) -> cpt.NDArray:
        """The flux c C grad u at the voxel centres, (nf, ndim, voxels per axis) fp32: the stress of elasticity, k grad u of conduction."""
        G = self.gradient(u)
        flux = cp.zeros_like(G)
        voxel_material = 0
        if len(self.materials) > 1:
            voxel_material = cp.asarray(self.label_materials)[self.coeff]
        for k, material in enumerate(self.materials):
            CG = cp.asarray(gradient_flux(material, self.ndim), cp.float32)
            this = (CG @ G.reshape(len(CG), -1)).reshape(G.shape)
            flux += this if len(self.materials) == 1 else this * (voxel_material == k)
        if self.table is None:
            return flux * (self.coeff / np.float32(self.kscale))
        return flux * cp.asarray(self.table)[self.coeff]

    def reaction(
        self, u: cpt.NDArray, load: npt.ArrayLike | None = None
    ) -> cpt.NDArray:
        """A u - `load` at the fixed dofs, 0 elsewhere, `space.shape` (fp64 for an fp64 `u`, else fp32): what the supports exert, the forces of elasticity or the heat of conduction."""
        r = self._applied(u)
        if load is not None:
            r -= cp.asarray(load, r.dtype)
        fixed = fixed_mask(self.free, self.nf).reshape(r.shape) > 0
        return cp.where(fixed, r, r.dtype.type(0))

    def residual(
        self, u: cpt.NDArray, load: npt.ArrayLike | None = None
    ) -> cpt.NDArray:
        """`load` - A u at the free dofs, 0 elsewhere, `space.shape`: fp64 for an fp64 `u` (below fp32's rounding of u, for refinement by fp32 solves), else fp32."""
        y = self._generic_apply(u)
        u = cp.asarray(u, y.dtype).reshape(y.shape)
        load = y.dtype.type(0) if load is None else cp.asarray(load, y.dtype)
        robin = np.float32(0)
        if self.module.robin:
            robin = robin_behind(self.free, self.nf).reshape(y.shape)
        return _free_residual(y, load, robin, u, self.free, np.int64(self.N))

    def energy(self, u: cpt.NDArray) -> float:
        """u^T A u / 2 over all dofs, the Robin term aside (the strain energy of elasticity)."""
        u = cp.ascontiguousarray(u, cp.float32)
        if self.has_mass:
            return 0.5 * float(
                cp.vdot(u, self._generic_apply(u.reshape(self.space.shape)))
            )
        if self.degree > 1:  # u . A u over all dofs
            self.multigrid.start(u, NULL, NULL, self.red)
            return 0.5 * float(self.red[0])
        args = (u, NULL, self.coeff, *self.multigrid.levels[0].lattice, self.red)
        self.module.pointwise("element_energy", self.coeff.size, args)
        return 0.5 * float(self.red[0])

    def solve(
        self,
        load: npt.ArrayLike | None,
        prescribed: npt.ArrayLike | None = None,
        x0: npt.ArrayLike | None = None,
        *,
        etol: float = 5e-6,
        rtol: float | None = None,
        maxiter: int = 1000,
        fmg: bool | None = None,
        out: cpt.NDArray | None = None,
        atol: float | None = None,
    ) -> Solution:
        """The field u for the nodal loads `load`.

        Args:
            load: (nf, nodes per axis) nodal loads, None for none.
            prescribed: (nf, nodes per axis) prescribed values, read at the fixed dofs.
            x0: initial guess, read at the free dofs.
            etol: energy stop (`energy_stop`), the relative accuracy of the compliance.
            rtol: residual stop instead, |r| <= rtol |r_0|, r_0 the residual after the
                start (and its full-multigrid correction).
            maxiter: CG iterations at most.
            fmg: start CG from a full-multigrid correction of the initial guess; by default
                without `x0` (a warm start is already close).
            out: (nf, nodes per axis) float32 buffer of u, which may be `prescribed` or
                `x0`; by default a new one.
            atol: residual stop instead, |r| <= atol; with `rtol` the looser of the two.
        """
        n = self.nf * self.N
        mg, cg = self.multigrid, self.cg
        fmg = x0 is None if fmg is None else fmg

        def vector(v):
            return np.float32(0) if v is None else cp.asarray(v, cp.float32).reshape(-1)

        if out is None:
            out = cp.empty(n, cp.float32)
        if out.dtype != cp.float32 or out.size != n or not out.flags.c_contiguous:
            raise ValueError("out must be a contiguous float32 array of every dof")

        # u in the returned vector, which the CG iterates, the loads f in its directions
        u, f, r = out.reshape(-1), cg.start, cg.r
        starts = (vector(prescribed), vector(x0), vector(load), self.free)
        _start_vectors(*starts, np.int64(self.N), u, f)
        if fmg:  # the coarse levels' correction of u, from r = f - A u
            mg.residual(u, f, r)
            mg.fmg(r, u, cg.scratch)
        mg.coarsest_ready()  # on the host beside the end of the setup, before any wait

        # r = f - A u and the energy of u in one pass; f is dead after it
        mg.start(u, f, r, cg.red)
        xax, fx, rr = cp.asnumpy(cg.red[:3])
        energy = 0.5 * xax - fx
        if fmg and rr > 0:  # a V-cycle on level 0, its iterate over f: u += c, r -= A c
            cg.red[3] = rr  # the scale of the fp16 iterate
            x = cg.p[0].v if cg.half else cg.p[0]
            c = cg.precondition(r, cg.red, x, cg.z)
            mg.start_correction(c, r, u, cg.red)
            cac, rc, rr = cp.asnumpy(cg.red[:3])
            energy += 0.5 * cac - rc
        # the CG from u, to the energy or the residual stop
        residual = rtol is not None or atol is not None
        stop = None if residual else energy_stop(etol, energy)
        iterations = cg.solve(u, stop, rtol or 0.0, maxiter, rr, atol or 0.0)
        return Solution(u.reshape(self.nf, *self.nodes), iterations)
