"""Degree-p elements on the voxels, above a hierarchy of lower degrees and the voxels.

A voxel is one element of degree p (Gauss-Lobatto-Legendre nodes, p + 1 Gauss points per
axis), applied matrix-free by the marches of high.cu, which fuse every node update into the
element pass and take the diagonal from 1 / the coefficient sum per node. Its Galerkin coarse
level is a degree-q level on the same voxels (`coarse_degree`), down to the trilinear voxel
level of a `BoxMultigrid`: the transfers are the interpolation I of the coarse nodes at the
fine ones and its transpose.
"""

import math

import numpy as np

from ..core.backend import ON_GPU, cp, cpt
from .elements import Material, jacobi_bound, stiffness
from .elements import mass as unit_mass
from .multigrid import (
    NULL,
    POINTWISE_BLOCKS,
    BoxMultigrid,
    Half,
    Iterates,
    chebyshev_coefficients,
    compile_kernels,
    high_threads,
    high_tiles,
    lattice,
    multiprocessors,
    reduction_buffer,
    robin_behind,
    unpacked,
    view_at,
    voxel_level,
    with_robin,
)

_reciprocal_sum = cp.ReductionKernel(
    "uint16 x",
    "float32 y",
    "x ? 1.f / __uint_as_float((unsigned)x << 16) : 0.f",
    "a + b",
    "y = a",
    "0",
    "_reciprocal_sum",
)  # the sum of 1 / the nonzero bf16 values held as uint16

_masked_sum = cp.ReductionKernel(
    "uint16 x, uint16 mask",
    "float32 y",
    "mask ? __uint_as_float((unsigned)x << 16) : 0.f",
    "a + b",
    "y = a",
    "0",
    "_masked_sum",
)  # the sum of the bf16 values held as uint16 where `mask` is nonzero


def _upper(ndim: int, material: Material, p: int, mass: bool) -> float:
    """The Jacobi bound of the degree-p element of a unit coefficient, the larger of its stiffness and its mass (`mass`): D^-1 A of their sum lies below it."""
    upper = jacobi_bound(stiffness(ndim, material, p))
    return max(upper, jacobi_bound(unit_mass(ndim, p))) if mass else upper


def coarse_degree(ndim: int, p: int) -> int:
    """Degree of the coarse level of a degree-p level, 1 for the voxels: half of p in 3D, the voxels in 2D (a degree in between hardly saves iterations there)."""
    return 1 if ndim == 2 else (p + 1) // 2


class HighOrder:
    """V-cycle of a degree-p level over its coarse level (`coarse_degree`) by single-step Chebyshev passes, and the passes of the CG and its start on that level."""

    def __init__(
        self,
        coeff: cpt.NDArray,
        free: cpt.NDArray[cp.uint8],
        p: int,
        material: Material,
        coarsest_dofs: int = 200,
        workspace: int = 0,
        half: bool = False,
        robin: bool = False,
        mass: bool = False,
    ) -> None:
        """Degree-p level and the hierarchy below it.

        Args:
            coeff: (voxels per axis) coefficients, fp32 or labels (`compile_kernels`).
            free: the node bits of the degree-p nodes (`voxels.node_bits`), p * voxels + 1
                per axis, bit f + 4 for a fixed component f; the level writes bit f for a
                free one.
            p: element degree, above 1.
            material: the physics of a unit coefficient (`elements.Material`).
            coarsest_dofs: coarsen until a level has at most this many dofs.
            workspace: float32 entries for the caller at the front of `extra`, free
                during the cycle.
            half: the scales of `precondition16` (3D).
            robin: Robin coefficients behind `free` (`with_robin`); the coarse level
                takes I^T of them, the coarse face weights of a constant one.
            mass: the mass term m u . v of every component, the fp32 masses
                behind `coeff` (`with_mass`); the coarse levels take its Galerkin
                product, the mass of their degree.
        """
        ndim, labels = coeff.ndim, coeff.dtype == cp.uint8
        q = coarse_degree(ndim, p)
        terms = dict(robin=robin, mass=mass)
        module = compile_kernels(ndim, material, labels, p, q, **terms)
        if q > 1:  # the coarse level's kernels compiling beside this level's setup
            compile_kernels(ndim, material, labels, q, coarse_degree(ndim, q), **terms)
        self.module, self.p = module, p
        self.coeff, self.free = coeff, free

        # the degree-p node lattice and the tiles of its marches
        self.elements = coeff.shape
        self.shape = tuple(p * e + 1 for e in self.elements)
        self.N = math.prod(self.shape)
        self.lattice = lattice(self.shape)
        self.tiles = high_tiles(ndim, material.nf, p)
        self.threads = high_threads(ndim, material.nf, p, self.tiles)
        self.grids = {}  # march name: (blocks, layers)

        # the coarse level, its nodes fixed where the degree-p ones are (`degree_fixed`)
        coarse = math.prod(q * e + 1 for e in self.elements)
        n = material.nf * coarse
        stride = -(-n // 64) * 64
        if q == 1:
            vertices = free.reshape(self.shape)[(slice(None, None, p),) * ndim]
            bits = cp.ascontiguousarray(vertices & 0xF0).reshape(-1)
            if robin:
                bits = with_robin(
                    bits, self._restricted("high_restrict", coarse), material.nf
                )
            upper = _upper(ndim, material, 1, mass)
            self.mg = below = BoxMultigrid(
                module,
                voxel_level(coeff, bits, upper),
                coarsest_dofs,
                workspace=workspace + 3 * stride,
            )
            self.coarse = None
            # the restriction kernel, its threads and the free bits it masks with
            self.down = ("high_restrict", coarse, self.mg.levels[0].free)
            self.yc = below.extra[workspace + 2 * stride :][:n]
        else:
            # a degree-q level below, its fixed bits restricted from this level's
            if 2 * n > material.nf * self.N:  # within an fp16 vector of this level
                raise ValueError(f"degree {q} below degree {p} needs too many dofs")
            bits = cp.empty(coarse, cp.uint8)
            self.module.launch("degree_fixed", coarse, (free, bits, *self.lattice))
            if robin:
                bits = with_robin(
                    bits, self._restricted("degree_restrict", coarse), material.nf
                )
            self.coarse = below = HighOrder(
                coeff,
                bits,
                q,
                material,
                coarsest_dofs,
                workspace=workspace + 2 * stride,
                robin=robin,
                mass=mass,
            )
            self.mg = self.coarse.mg
            self.down = ("degree_restrict", coarse, bits)
        self.slabs = self.mg.slabs
        self.extra = below.extra[:workspace]
        # the coarse right-hand side and first iterate (the second: yc, or over degree q the smoother residual)
        self.bc, self.xc = (below.extra[workspace + i * stride :][:n] for i in range(2))
        with self.slabs.allocating():
            element = stiffness(ndim, material, p)
            # degree 2 on [upper / 40, upper], before and after the coarse correction
            upper = _upper(ndim, material, p, mass)
            steps = chebyshev_coefficients(upper, 2, 40.0)
            self.cheb = cp.asarray(steps, cp.float32).ravel()
            # bf16: 1 / the coefficient sum per node, with a mass term its mass sum behind
            self.inverse = cp.empty((1 + mass) * self.N, cp.uint16)
            # the scales of the smoother iterates and z, the arithmetic mean diagonals, xc . xc
            self.half, self.diagonal_mean = half, float(element.diagonal().mean())
            self.mass_mean = float(unit_mass(ndim, p).diagonal().mean()) * mass
            if half:
                self.scales16, self.means = cp.zeros(2), cp.ones(2, cp.float32)
                self.red = reduction_buffer(POINTWISE_BLOCKS)
        self.operator = (coeff, free, self.inverse, *self.lattice)  # of every march
        self._coefficients()

    def _restricted(self, name: str, coarse: int) -> cpt.NDArray:
        """I^T of the Robin coefficients behind `free` on the `coarse` nodes below, unmasked."""
        nf = self.module.nf
        out, every = cp.empty(nf * coarse, cp.float32), cp.full(coarse, 15, cp.uint8)
        robin = robin_behind(self.free, nf)
        self.module.launch(name, coarse, (robin, out, every, *self.lattice))
        return out

    def _coefficients(self) -> None:
        """The parts of this level that follow the voxel coefficients: free bits, inverse, the mean diagonal."""
        self.module.launch("high_free", self.N, self.operator[:3] + self.lattice)
        if self.half:
            inverse = self.inverse[: self.N]
            solid = _reciprocal_sum(inverse) / cp.count_nonzero(inverse)
            self.means[0] = self.diagonal_mean * solid
            if self.mass_mean:  # and the mean mass sum around the solid nodes
                masses = _masked_sum(self.inverse[self.N :], inverse)
                self.means[0] += self.mass_mean * masses / cp.count_nonzero(inverse)

    def refresh(self) -> None:
        """The data of this level and of the fine level of every hierarchy below after new voxel coefficients, their coarse levels kept."""
        self._coefficients()
        (self.coarse or self.mg).refresh()

    def setup(self, bounds: bool = True) -> None:
        """Rebuild in place after new voxel coefficients (`coeff` written in place), down to the voxels; `bounds` re-estimates their smoother bounds."""
        self._coefficients()
        (self.coarse or self.mg).setup(bounds)

    def march_grid(self, name: str) -> tuple[int, int]:
        """(blocks, element layers per block) of the march `name`: the fewest layer steps over the waves of resident blocks, a block also computing the layer below its own."""
        if name not in self.grids:
            kernel = self.module.get_function(f"{name}_kernel")
            resident = (
                cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                    kernel.kernel.ptr, self.threads, 0
                )
                if ON_GPU
                else 1  # a block at a time on a host core
            )
            E, slots = self.elements, resident * multiprocessors()
            tiles = math.prod(-(-e // t) for e, t in zip(E[1:], self.tiles))
            steps = {
                z: -(-tiles * -(-E[0] // z) // slots) * (z + 1)
                for z in range(32, 0, -1)
            }
            layers = min(steps, key=steps.get)  # the most layers of the fewest steps
            self.grids[name] = (tiles * -(-E[0] // layers), layers)
        return self.grids[name]

    def march(self, name: str, args: tuple[cpt.NDArray | np.generic, ...]) -> None:
        """Launch a degree-p march of high.cu on its `march_grid`."""
        blocks, layers = self.march_grid(name)
        args = (*args, np.int32(layers))
        self.module.get_function(f"{name}_kernel")((blocks,), (self.threads,), args)

    def coarsest_ready(self) -> None:
        """The inverse of the coarsest level of the last setup, computed on first use."""
        self.mg.coarsest_ready()

    def apply(self, x: cpt.NDArray, y: cpt.NDArray, red=NULL, slot: int = 0) -> None:
        """y = A x, red[slot] = x . y if red."""
        args = (x, y, *self.operator, red, np.int32(slot))
        self.march("high_apply", args)

    def residual(self, x: cpt.NDArray, b: cpt.NDArray, y: cpt.NDArray) -> None:
        """y = b - A x."""
        self.march("high_residual", (x, b, y, *self.operator))

    def start(self, u: cpt.NDArray, f, r, red) -> None:
        """r = f - A u (f and r may be NULL), red[0..2] = (u . A u over all dofs, f . u, r . r)."""
        self.march("high_start", (u, f, r, *self.operator, red))

    def start_correction(self, c, r: cpt.NDArray, u: cpt.NDArray, red) -> None:
        """u += c and r -= A c in place, red[0..2] = (c . A c, r . c, r . r of the new r); c may be `Half`."""
        args = (*unpacked(c), r, u, *self.operator, red)
        self.march("high_start_correction" + "16" * isinstance(c, Half), args)

    def residual_update(self, p, r: cpt.NDArray, red) -> None:
        """CG residual step r -= red[6] A p in place, red[11] = r . r; p may be `Half`."""
        args = (*unpacked(p), r, *self.operator, red)
        self.march("high_residual_update" + "16" * isinstance(p, Half), args)

    def direction_apply(self, z, p, p1, red, x, r) -> None:
        """CG direction p1 = z + red[5] p and step x += red[6] p (x the uint64 device address of the iterate), red[7..10] = (p1 . q, r . q, q . q, z . q) of q = A p1; z, p, p1 may be `Half`."""
        args = (*unpacked(z, p, p1), x, r, *self.operator, red)
        self.march("high_direction_apply" + "16" * isinstance(p, Half), args)

    def restrict(self, r: cpt.NDArray, b: cpt.NDArray) -> None:
        """b = I^T r on the free dofs of the coarse level."""
        name, threads, free = self.down
        self.module.launch(name, threads, (r, b, free, *self.lattice))

    def precondition(
        self, r: cpt.NDArray, red, x: cpt.NDArray, z: cpt.NDArray
    ) -> cpt.NDArray:
        """V-cycle for A z = r from zero into x, red[0] = r . z if red, z its work vector; returns x."""
        args = self.operator

        def step(name, i, X, XF, Y, XC=NULL, sums=NULL):  # Chebyshev step i
            launch = (X, XF, XC, r, Y, self.cheb, np.int32(i), *args, sums, np.int32(0))
            self.march(f"high_{name}", launch)

        # smoothing from zero, its first step formed on the fly, and the residual
        self.march("high_smooth", (r, x, self.cheb, *args))
        self.march("high_residual", (x, r, z, *args))
        # the coarse cycle; the voxels' correction added on the fly by the steps after it
        self.restrict(z, self.bc)
        if self.coarse is None:
            xc = self.mg.cycle(self.bc, 0, work=Iterates(self.xc, self.yc))
            self.march("high_post", (x, xc, r, z, self.cheb, *args))
            step("step_post_dot", 1, z, x, x, xc, red)
        else:  # its second iterate over the restricted residual, I xc added in place
            xc = self.coarse.precondition(self.bc, NULL, self.xc, z[: self.bc.size])
            self.module.launch(
                "degree_prolong", self.N, (x, xc, x, self.free, *self.lattice)
            )
            step("step", 0, x, x, z)
            step("step_dot", 1, z, x, x, sums=red)
        return x

    def precondition16(
        self, r: cpt.NDArray, red, x: cpt.NDArray, z: cpt.NDArray
    ) -> Half:
        """`precondition` with x and z fp16 views of the size of r and the smoother residual bf16 over z; returns x as `Half`, scaled after the coarse correction (before it from r . r = red[3])."""
        n, m = np.int64(r.size), np.int64(self.bc.size)
        s1, s2 = self.scales16[:1], self.scales16[1:]

        def step(name, i, X, sX, XF, sXF, Y, sY, XC=NULL, sums=NULL):  # step i
            launch = (X, sX, XF, sXF, XC, r, Y, sY, self.cheb, np.int32(i))
            self.march(f"high_{name}16", (*launch, *self.operator, sums, np.int32(0)))

        # smoothing from zero, its first step formed on the fly, and the residual
        scale = (red, s1, self.means[:1], n)
        self.module.get_function("scale_iterate_kernel")((1,), (1,), scale)
        self.march("high_smooth16", (r, x, s1, self.cheb, *self.operator))
        self.march("high_residual16", (x, s1, r, z, *self.operator))
        # the coarse cycle and the scale of the iterate after its correction
        name, threads, free = self.down
        self.module.launch(f"{name}_bf16", threads, (z, self.bc, free, *self.lattice))
        if self.coarse is None:
            xc = self.mg.cycle(self.bc, 0, work=Iterates(self.xc, self.yc))
        else:  # its second iterate over the restricted residual
            work = view_at(z, 0, self.bc.shape, cp.float32)
            xc = self.coarse.precondition(self.bc, NULL, self.xc, work)
        self.mg.module.pointwise("dot", int(m), (xc, xc, m, self.red, np.int32(0)))
        scale = (self.red[:1], s1, s2, self.means[1:], m)
        self.module.get_function("scale_correction_kernel")((1,), (1,), scale)
        # the post-smoothing from the corrected iterate, on the fly from the voxels
        if self.coarse is None:
            post = (x, s1, xc, r, z, s2, self.cheb, *self.operator)
            self.march("high_post16", post)
            step("step_post_dot", 1, z, s2, x, s1, x, s2, xc, red)
        else:  # I xc added in place
            prolong = (x, s1, xc, x, s2, self.free, *self.lattice)
            self.module.launch("degree_prolong16", self.N, prolong)
            step("step", 0, x, s2, x, s2, z, s2)
            step("step_dot", 1, z, s2, x, s2, x, s2, sums=red)
        return Half(x, s2)

    def fmg(self, r: cpt.NDArray, u: cpt.NDArray, buffer: cpt.NDArray) -> None:
        """Coarse part of a full-multigrid start, r = f - A u: the coarse level solves from its own start and a V-cycle, u += I of its result, the caller's V-cycle follows; coarser vectors in float32 `buffer`, at least the coarse level's size."""
        n = self.bc.size
        self.restrict(r, self.bc)
        self.xc.fill(0)
        # its full-multigrid start, then a V-cycle on its residual
        if self.coarse is None:
            self.mg.fmg(self.bc, self.xc, buffer)
            self.mg.residual(self.xc, self.bc, self.yc)
            self.xc += self.mg.cycle(self.yc, 0, work=Iterates(self.bc, buffer[:n]))
            self.module.launch(
                "high_prolong", self.N, (self.xc, u, self.free, *self.lattice)
            )
        else:  # u += I xc, then the V-cycle on the residual in bc, u += I of its result
            self.coarse.fmg(self.bc, self.xc, buffer)
            fine = (self.free, *self.lattice)
            self.module.launch("degree_prolong", self.N, (u, self.xc, u, *fine))
            self.coarse.residual(self.xc, self.bc, self.bc)
            c = self.coarse.precondition(self.bc, NULL, self.xc, buffer[:n])
            self.module.launch("degree_prolong", self.N, (u, c, u, *fine))
