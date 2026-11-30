"""Nonlinear voxel problems of a pointwise `Law`, matrix-free.

Every pass recomputes the gradient, stress and tangent of each Gauss point from the
current u; only a law with history stores its committed values per point (`state`),
which every pass reads and `commit` alone writes. The box multigrid of the law at rest
(a `SPDVoxelModel` of `Law.linear`) preconditions the tangent.
"""

import functools
import itertools
import math
import re

import numpy as np
import numpy.typing as npt

from ..core.backend import ON_GPU, cp, cpt, csp
from ..core.graphs import capture
from ..core.krylov import Linear
from .elements import Law, basis, stiffness
from .multigrid import (
    KERNEL_DIR,
    NULL,
    POINTWISE_BLOCKS,
    RED_COUNTER,
    THREADS,
    Iterates,
    Kernels,
    lattice,
    reduction_buffer,
)
from .newton import Balance, NoEquilibrium, fgmres
from .tangent import TangentMultigrid
from .space import Labels, Space, Values
from .voxels import SPDVoxelModel, labels_with_table, split_coefficient, voxel_values

# the slots of the tangent CG's scalars in its reduction buffer, as in nonlinear.cu
CG = dict(rz=0, pq=1, rr=2, qz=3, alpha=4, rz_old=5, negative=6)


def _real_table(name: str, values: npt.ArrayLike) -> str:
    entries = ", ".join(f"{v:.17e}" for v in np.ravel(values))
    return f"__constant__ real {name}[{np.size(values)}] = {{{entries}}};\n"


def _point_weights(ndim: int, p: int) -> npt.NDArray[np.float64]:
    """The weights of the (p + 1)**ndim Gauss points of a degree-`p` voxel, axis 0 the slowest, summing to 1."""
    w = basis(p).weights
    return functools.reduce(np.kron, [w] * ndim)


def _degree_tables(ndim: int, p: int) -> str:
    """The tables of nonlinear.cu at degree `p` > 1, of the 1D basis on its GLL nodes: PHI and DPHI at the p + 1 Gauss points, the p of the reduced rule and the centre (p + 1 rows each), D2PHI at the Gauss points, the point weights WQ and WR times 2**ndim, the nodes GLL."""
    nodes, n = basis(p).nodes, p + 1
    coefficients = np.polynomial.polynomial.polyfit(nodes, np.eye(n), p)
    gauss, reduced = (np.polynomial.legendre.leggauss(m) for m in (n, p))

    def derivative(x, m):  # (points, nodes) of the m-th derivatives at x in [0, 1]
        c = np.polynomial.polynomial.polyder(coefficients, m)
        return np.polynomial.polynomial.polyval(x, c).T

    # the points of each rule on [0, 1], rows padded to p + 1
    rules = [(1 + gauss[0]) / 2, (1 + reduced[0]) / 2, np.array([0.5])]
    rows = [((0, n - len(x)), (0, 0)) for x in rules]
    phi = [np.pad(derivative(x, 0), r) for x, r in zip(rules, rows)]
    dphi = [np.pad(derivative(x, 1), r) for x, r in zip(rules, rows)]
    corners, wr = 2**ndim, functools.reduce(np.kron, [reduced[1] / 2] * ndim)
    return (
        _real_table("PHI", phi)
        + _real_table("DPHI", dphi)
        + _real_table("D2PHI", derivative(rules[0], 2))
        + _real_table("WQ", corners * _point_weights(ndim, p))
        + _real_table("WR", corners * wr)
        + _real_table("GLL", nodes)
    )


@functools.cache
def _compile_law(
    law: Law,
    labels: bool = False,
    decay: float | None = None,
    double: bool = False,
    degree: int = 1,
) -> Kernels:
    """The kernels of nonlinear.cu with the device functions of `law`, once per configuration; with `decay` the second-gradient term weighed by exp(-decay J) (HESSIAN), with `double` the voxel passes in fp64, `law.state` history values per Gauss point (STATE), a degree-`degree` element per voxel (PDEG above 1)."""
    nf, ndim = law.linear.nf, law.ndim
    defines = "".join(f"#define {k} ((real){v:.17e})\n" for k, v in law.constants)
    kdiag = stiffness(ndim, law.linear, degree).diagonal().max()
    code = (
        (KERNEL_DIR / "common.cuh").read_text()
        + f"#define NG {nf * ndim}\n"
        + f"#define KDIAG ((real){kdiag:.17e})\n"
        + defines
        + (_degree_tables(ndim, degree) if degree > 1 else "")
        + (KERNEL_DIR / "laws" / law.source).read_text()
        + (KERNEL_DIR / "nonlinear.cu").read_text()
    )

    # the configuration's flags
    options = ("-std=c++17", f"-DNDIM={ndim}", f"-DNF={nf}")
    options += ("-DLABELS",) * labels
    if decay is not None:
        options += ("-DHESSIAN", f"-DDAMPING=((real){decay:.17e})")
    options += ("-DDOUBLE",) * double
    options += (f"-DSTATE={law.state}",) * (law.state > 0)
    options += (f"-DPDEG={degree}",) * (degree > 1)
    names = dict.fromkeys(re.findall(r"(\w+_kernel)\s*\(", code))  # once per #if branch
    return Kernels([(code, options, list(names), {})], nf)


class NonlinearModel:
    """A nonlinear voxel problem of a `Law`: a voxel's energy is its coefficient times the law's.

    A voxel is an element of degree p (`space.degree`) at (p + 1)**ndim Gauss points. Vectors
    are (nf, nodes per axis) as in `SPDVoxelModel`; u holds the prescribed values at the
    fixed dofs, the residual and tangent are zero there. A law with history keeps it in
    `state`, (law.state, (p + 1)**ndim Gauss points, voxels per axis) of `dtype`, the points
    with axis 0 the slowest (`weights`), zero at construction.
    """

    decay = None  # of the second-gradient term's weight exp(-decay J), which `ThirdMedium` adds
    symmetric = True  # the tangent; False under that weight
    kr = 0.0

    def __init__(
        self,
        space: Space,
        stiffness: Values | Labels,
        law: Law,
        *,
        fixed: npt.ArrayLike | None = None,
        dtype: npt.DTypeLike = np.float32,
        coarsest_dofs: int = 200,
    ) -> None:
        """Kernels, and the multigrid of the law at rest.

        Args:
            space: the grid, element degree and components of the law.
            stiffness: the coefficient of every voxel, 0 for void.
            law: the physics of a unit coefficient (`cuvox.fem.materials.hyperelasticity`).
            fixed: `space.shape` booleans, the Dirichlet dofs; None for none.
            dtype: of the vectors and the voxel passes, float32 or float64 (the
                preconditioner stays fp32).
            coarsest_dofs: dofs of the coarsest level of the preconditioner at most.
        """
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise ValueError(f"dtype must be float32 or float64, got {dtype}")
        self.real = self.dtype.type
        if space.grid.ndim != law.ndim:
            raise ValueError(f"law is of {law.ndim}D, space of {space.grid.ndim}D")
        self.space, self.law, self.h, self.ndim = space, law, space.grid.h, law.ndim
        self.degree = space.degree

        # the preconditioner's model of the law at rest, the voxel coefficients
        self.linear = SPDVoxelModel(
            space,
            stiffness,
            law.linear,
            fixed=fixed,
            coarsest_dofs=coarsest_dofs,
            graph=False,
        )
        self.nf, self.nodes, self.N = self.linear.nf, self.linear.nodes, self.linear.N
        array, self.table = split_coefficient(stiffness, space.grid.voxels)
        if self.table is None:  # a copy: `update` writes it in place
            self.coeff = array.copy()
        else:
            self.coeff = labels_with_table(array, self.table)

        # the kernels of the law and their buffers
        double, p = self.dtype == np.float64, self.degree
        self.module = _compile_law(law, self.table is not None, self.decay, double, p)
        self.single = None  # the fp32 kernels of `stencil`, at first use
        self.lattice = lattice(self.nodes)
        # the Gauss points of a voxel, their weights, the history at them
        self.weights = cp.asarray(_point_weights(self.ndim, p))
        points = (law.state, self.weights.size, *space.grid.voxels)
        self.state = cp.zeros(points, self.dtype)
        self.history = (self.state,) if law.state else ()  # the passes' last argument
        self.red = reduction_buffer(POINTWISE_BLOCKS, 2)  # the residual pass sums 2
        n = self.nf * self.N
        self.work = Iterates(cp.empty(n, cp.float32), cp.empty(n, cp.float32))
        self.elements = self.connectivity = None  # of `assemble`, at first use

    @property
    def free(self) -> cpt.NDArray:
        """uint8 per node, bit f for a free component f (`SPDVoxelModel.free`)."""
        return self.linear.free

    @property
    def ndofs(self) -> int:
        return self.linear.ndofs

    @property
    def solid(self) -> cpt.NDArray[cp.bool_]:
        """The voxels with material, stiffness > 0."""
        return voxel_values(self.coeff, self.table) > 0

    @functools.cached_property
    def free_dofs(self) -> cpt.NDArray:
        """The indices of the free dofs, f * N + n."""
        return cp.flatnonzero(self.linear.free_mask.ravel())

    def _check(self, **vectors: cpt.NDArray) -> None:
        """Raise unless every vector is a contiguous device array of `dtype` and nf N entries (the kernels take raw pointers)."""
        n = self.nf * self.N
        for name, v in vectors.items():
            if not (
                isinstance(v, cp.ndarray)
                and v.dtype == self.dtype
                and v.size == n
                and v.flags.c_contiguous
            ):
                raise ValueError(
                    f"{name} must be a contiguous {self.dtype} device array of {n} "
                    f"entries, got {getattr(v, 'dtype', type(v))} {np.shape(v)}"
                )

    def forces(self, u: cpt.NDArray, out: cpt.NDArray) -> None:
        """The internal forces of `u` at the free dofs into `out`, the pass launched without reading its sums (nothing waits for the device)."""
        self._check(u=u, out=out)
        out.fill(0)
        args = (u, out, self.coeff, self.free, self.real(self.h), self.real(self.kr))
        args += (*self.lattice, self.red, *self.history)
        self.module.pointwise("nonlinear_residual", self.coeff.size, args)

    def residual(self, u: cpt.NDArray, out: cpt.NDArray) -> Balance:
        """The internal forces of `u` at the free dofs into `out`; their energy (inf where a voxel inverts, J <= 0) and fp32 floor."""
        self.forces(u, out)
        energy, squares = cp.asnumpy(self.red[:2])
        rounding = np.finfo(self.dtype).eps / 2
        return Balance(float(energy), rounding * math.sqrt(squares))

    def apply(
        self,
        u: cpt.NDArray,
        x: cpt.NDArray,
        out: cpt.NDArray,
        red: cpt.NDArray | np.uint64 = NULL,
        slot: int = 0,
    ) -> None:
        """out = K_t(u) x at the free dofs, red[slot] = x^T K_t x of the voxels if red (x . out for x zero off the free dofs)."""
        self._check(u=u, x=x, out=out)
        out.fill(0)
        args = (u, x, out, self.coeff, self.free, self.real(self.h), self.real(self.kr))
        args += (*self.lattice, red, np.int32(slot), *self.history)
        self.module.pointwise("nonlinear_tangent", self.coeff.size, args)

    def apply_transpose(self, u: cpt.NDArray, x: cpt.NDArray, out: cpt.NDArray) -> None:
        """out = K_t(u)^T x at the free dofs."""
        self._check(u=u, x=x, out=out)
        self._transpose(u, x, out, self.free)

    def _transpose(
        self, u: cpt.NDArray, x: cpt.NDArray, out: cpt.NDArray, bits: cpt.NDArray
    ) -> None:
        """out = K_t(u)^T x at the dofs of the node `bits` (bit f for component f): the free ones, or every dof of all bits set (an adjoint's reaction)."""
        out.fill(0)
        args = (u, x, out, self.coeff, bits, self.real(self.h), self.real(self.kr))
        args += (*self.lattice, *self.history)
        self.module.pointwise("nonlinear_transpose", self.coeff.size, args)

    def stencil(
        self, u: cpt.NDArray, out: cpt.NDArray, *, transpose: bool = False
    ) -> None:
        """The tangent at `u` (its transpose with `transpose`) between the free dofs into `out`, a full fp32 stencil of nf x nf blocks of the voxel corners (kernels/tangent.cu), zero at the fixed dofs; at degree p its Galerkin product I^T K_t I, I the multilinear interpolation of the corners at the free dofs of the nodes (a corner free where its vertex node is); computed in fp32 whatever `dtype` (for preconditioners)."""
        self._check(u=u)
        out.fill(0)
        self._single("nonlinear_stencil", u, out, transpose)

    def diagonal(
        self, u: cpt.NDArray, out: cpt.NDArray, *, transpose: bool = False
    ) -> None:
        """The nf x nf diagonal blocks of the tangent at `u` (transposed with `transpose`) between the free dofs into `out`, fp32 (nf, nf, nodes), block (i, k) of node n at out[i, k, n], zero at the fixed dofs; at degree above 1 (the smoother of `TangentMultigrid`)."""
        self._check(u=u)
        if self.degree == 1:
            raise ValueError("diagonal blocks need degree above 1, got 1")
        if out.size != self.nf * self.nf * self.N or out.dtype != cp.float32:
            raise ValueError(f"out must be float32 of {self.nf**2 * self.N} entries")
        out.fill(0)
        self._single("nonlinear_diagonal", u, out, transpose)

    def _single(
        self, name: str, u: cpt.NDArray, out: cpt.NDArray, transpose: bool
    ) -> None:
        """Launch the fp32 kernel `name` of a voxel per thread on the tangent at `u` into `out`."""
        if self.single is None:
            labels = self.table is not None
            self.single = _compile_law(self.law, labels, self.decay, False, self.degree)
        args = (u.astype(cp.float32, copy=False), out, self.coeff, self.free)
        args += (np.float32(self.h), np.float32(self.kr), *self.lattice)
        history = tuple(s.astype(cp.float32, copy=False) for s in self.history)
        args += (np.int32(transpose), *history)
        self.single.pointwise(name, self.coeff.size, args)

    def precondition(self, r: cpt.NDArray) -> cpt.NDArray:
        """A V-cycle of the law at rest for `r` (zero off the free dofs), in fp32; the result's buffer is reused by the next call."""
        r = r.astype(cp.float32, copy=False)
        z = self.linear.multigrid.precondition(r, NULL, *self.work)
        return z.astype(self.dtype, copy=False)

    def update(self, stiffness: Values | Labels) -> None:
        """New voxel coefficients (or labels of the table of construction), in place; the preconditioner follows."""
        self.linear.update(stiffness)
        array, _ = split_coefficient(stiffness, self.coeff.shape)
        if self.table is None:
            self.coeff[...] = array
        else:
            self.coeff[...] = labels_with_table(array, self.table)
        self.__dict__.pop("free_dofs", None)  # void may have changed

    def commit(self, u: cpt.NDArray) -> None:
        """The history of every Gauss point of the solid voxels advanced to the equilibrium `u` by the law, in place: the only writer of `state`.

        Raises:
            ValueError: for a law without history.
        """
        self._check(u=u)
        if not self.law.state:
            raise ValueError(f"{self.law.source} has no history to commit")
        args = (u, self.state, self.coeff, self.real(self.h), *self.lattice)
        self.module.pointwise("nonlinear_commit", self.coeff.size, args)

    def vjp(self, u: cpt.NDArray, lam: cpt.NDArray) -> cpt.NDArray:
        """-lam . dR/dc_e at `u` for every voxel e, (voxels per axis) of `dtype`: for an objective J(u) and its adjoint K_t^T lam = dJ/du, dJ/dc_e is the explicit derivative plus this (R is linear in c_e)."""
        self._check(u=u, lam=lam)
        if self.law.state:
            raise ValueError(f"{self.law.source} has history: no adjoint of its path")
        out = cp.empty(self.coeff.shape, self.dtype)
        args = (u, lam, out, self.real(self.h), *self.lattice)
        self.module.pointwise("nonlinear_vjp", self.coeff.size, args)
        return out

    def gradient(self, u: cpt.NDArray) -> cpt.NDArray:
        """The gradient of `u` at the voxel centres, (nf, ndim, voxels per axis) of `dtype`."""
        self._check(u=u)
        G = cp.empty((self.nf, self.ndim, *self.coeff.shape), self.dtype)
        args = (u, G, self.real(self.h), *self.lattice)
        self.module.pointwise("nonlinear_gradient", self.coeff.size, args)
        return G

    def flux(self, u: cpt.NDArray) -> cpt.NDArray:
        """The law's flux c P(grad u) at the voxel centres, (nf, ndim, voxels per axis) of `dtype`: the first Piola stress of hyperelasticity; NaN where a voxel inverts, without the second-gradient term of `ThirdMedium`."""
        self._check(u=u)
        if self.law.state:
            raise ValueError(f"{self.law.source} has history: no stress at the centres")
        P = cp.empty((self.nf, self.ndim, *self.coeff.shape), self.dtype)
        args = (u, P, self.coeff, self.real(self.h), *self.lattice)
        self.module.pointwise("nonlinear_flux", self.coeff.size, args)
        return P

    def assemble(self, u: cpt.NDArray) -> csp.csr_matrix:
        """The tangent at `u` on the free dofs, assembled, (free dofs)^2 in dof order f * N + n."""
        self._check(u=u)
        nedof = self.nf * (self.degree + 1) ** self.ndim
        if self.elements is None:  # the voxel tangents and the dofs of their nodes
            self.elements = cp.empty((self.coeff.size, nedof, nedof), self.dtype)
            p = self.degree
            offsets = np.array(
                list(itertools.product(range(p + 1), repeat=self.ndim))
            ).T
            first = p * np.indices(self.coeff.shape).reshape(self.ndim, -1)
            nodes = np.ravel_multi_index(
                tuple(first[:, :, None] + offsets[:, None, :]), self.nodes
            )
            dofs = nodes[:, :, None] + self.N * np.arange(self.nf)  # component fastest
            self.connectivity = cp.asarray(dofs.reshape(-1, nedof))

        # the voxel tangents
        args = (u, self.elements, self.coeff, self.real(self.h), self.real(self.kr))
        args += (*self.lattice, *self.history)
        self.module.pointwise("nonlinear_element", self.coeff.size, args)

        # summed into a CSR matrix, restricted to the free dofs
        dofs = self.connectivity
        rows = cp.broadcast_to(dofs[:, :, None], self.elements.shape)
        cols = cp.broadcast_to(dofs[:, None, :], self.elements.shape)
        n = self.nf * self.N
        K = csp.coo_matrix(
            (self.elements.ravel().astype(cp.float64), (rows.ravel(), cols.ravel())),
            shape=(n, n),
        ).tocsr()
        return K[self.free_dofs][:, self.free_dofs]


class ThirdMedium(NonlinearModel):
    """A `NonlinearModel` with the regularization of third-medium contact: kr / 2 |grad grad u|^2 in every voxel, whatever its coefficient, weighed by exp(-5 J) at each point (Frederiksen, Sigmund, Ferrari 2025, after Bluhm, Sigmund, Poulios 2021). The weight makes the tangent nonsymmetric and the forces no gradient: `residual` reports no energy (nan), and Newton backtracks on |R|.

    The void (third medium) is a voxel of small coefficient (1e-6 of the solid); kr is
    usually 1e-6 L^2 (K + 4 mu / 3) of the solid, L the length of the domain.
    """

    decay = 5.0
    symmetric = False

    def __init__(
        self,
        space: Space,
        stiffness: Values | Labels,
        law: Law,
        kr: float,
        *,
        fixed: npt.ArrayLike | None = None,
        dtype: npt.DTypeLike = np.float32,
        coarsest_dofs: int = 200,
    ) -> None:
        if not (kr >= 0 and law.linear.nf == law.ndim):
            raise ValueError(f"kr must be >= 0 for a vector law, got {kr}, {law}")
        self.kr = float(kr)
        super().__init__(
            space,
            stiffness,
            law,
            fixed=fixed,
            dtype=dtype,
            coarsest_dofs=coarsest_dofs,
        )

    def residual(self, u: cpt.NDArray, out: cpt.NDArray) -> Balance:
        """The forces of `u` at the free dofs into `out`; no energy (nan), inf where a voxel inverts."""
        balance = super().residual(u, out)
        return balance._replace(
            energy=math.inf if balance.energy == math.inf else math.nan
        )


class TangentCG:
    """Flexible PCG on the tangent of `model` preconditioned by its V-cycle, one iteration a CUDA graph (on the GPU), its scalars on the device; a linear solver of `cuvox.fem.newton`.

    An iteration is the cycle (r . z), q . z, the direction p = z + beta p with q = 0, the
    tangent pass q += A p (p . A p) and the step of x and r (r . r); the host
    reads r . r and the curvature flag once per iteration. It stops at |r| <= eta |b|, or
    at p . q <= 0 without the step: with the iterate so far, or M b at the first direction.
    """

    def __init__(
        self, model: NonlinearModel, *, maxiter: int = 2000, graph: bool = True
    ) -> None:
        if model.dtype != np.float32:
            raise ValueError(f"a TangentCG needs a float32 model, got {model.dtype}")
        n = model.nf * model.N
        self.model, self.n, self.maxiter = model, n, maxiter
        self.use_graph = graph and ON_GPU
        self.u, self.x, self.r, self.p, self.q = (
            cp.empty(n, cp.float32) for _ in range(5)
        )
        # the march of the cycle reduces into it too: a block per THREADS dofs at most
        self.red = reduction_buffer(max(POINTWISE_BLOCKS, -(-n // THREADS)))
        self.graph, self.warm = None, False
        self.stream = cp.cuda.Stream(non_blocking=True)

    def iteration(self) -> None:
        m, n, red = self.model, np.int64(self.n), self.red
        z = m.linear.multigrid.precondition(self.r, red, *m.work)
        dot = (self.q, z, n, red, np.int32(CG["qz"]))
        m.module.pointwise("nonlinear_dot", self.n, dot)
        m.module.pointwise("cg_direction", self.n, (z, self.p, self.q, n, red))
        args = (
            self.u,
            self.p,
            self.q,
            m.coeff,
            m.free,
            np.float32(m.h),
            np.float32(m.kr),
        )
        args += (*m.lattice, red, np.int32(CG["pq"]), *m.history)
        m.module.pointwise("nonlinear_tangent", m.coeff.size, args)
        m.module.pointwise("cg_step", self.n, (self.p, self.q, self.x, self.r, n, red))

    def _replay(self) -> None:
        """One iteration, a CUDA graph captured at the second (the first sets the cycle up)."""
        if self.graph is not None:
            self.graph.launch(self.stream)
        elif self.use_graph and self.warm:
            self.graph = capture(self.iteration)
            self.graph.launch(self.stream)
        else:
            self.iteration()
            self.warm = True

    def __call__(self, problem, u: cpt.NDArray, b: cpt.NDArray, eta: float) -> Linear:
        if problem is not self.model:
            raise ValueError("a TangentCG solves the tangent of its own model")
        shape = b.shape  # (nf, *nodes) or flat
        u, b = u.reshape(-1), b.reshape(-1)
        cp.cuda.get_current_stream().synchronize()  # u, b and the setup, on another stream
        with self.stream:
            # the coarsest inverse of the last setup: host work the graph does not do
            self.model.linear.multigrid.coarsest_ready()
            cp.copyto(self.u, u)
            cp.copyto(self.r, b)
            for v in (self.x, self.p, self.q):
                v.fill(0)
            # alpha = q . z = 0: the first direction is z
            self.red[:RED_COUNTER].fill(0)
            self.red[CG["rz_old"]] = 1.0
            stop = eta**2 * float(cp.vdot(b, b))

            # the iterations, the host reading r . r and the curvature flag
            for k in range(1, self.maxiter + 1):
                self._replay()
                sums = cp.asnumpy(self.red[: CG["negative"] + 1])
                rr, negative = sums[CG["rr"]], sums[CG["negative"]]
                if negative:
                    if k == 1:
                        cp.copyto(self.x, self.p)
                        self.stream.synchronize()
                    return Linear(self.x.reshape(shape), k, True)
                if rr <= stop:
                    return Linear(self.x.reshape(shape), k, False)
        raise NoEquilibrium(
            f"the tangent CG did not reach eta {eta} in {self.maxiter} iterations"
        )


class TangentGMRES:
    """Flexible GMRES on the tangent of `model`, matrix-free in its precision, preconditioned by the Galerkin multigrid of the tangent at u (`tangent.TangentMultigrid`, fp32), rebuilt per solve; a linear solver of `cuvox.fem.newton` for nonsymmetric tangents (`ThirdMedium`). `transposed` solves with the transpose (adjoints) on the same multigrid."""

    def __init__(
        self,
        model: NonlinearModel,
        *,
        restart: int = 40,
        maxiter: int = 1000,
        transpose: bool = False,
        _multigrid: TangentMultigrid | None = None,
    ) -> None:
        self.model, self.restart, self.maxiter = model, restart, maxiter
        self.transpose = transpose
        self.multigrid = TangentMultigrid(model) if _multigrid is None else _multigrid

    @property
    def transposed(self) -> "TangentGMRES":
        return TangentGMRES(
            self.model,
            restart=self.restart,
            maxiter=self.maxiter,
            transpose=not self.transpose,
            _multigrid=self.multigrid,
        )

    def __call__(self, problem, u: cpt.NDArray, b: cpt.NDArray, eta: float) -> Linear:
        if problem is not self.model:
            raise ValueError("a TangentGMRES solves the tangent of its own model")
        self.multigrid.update(u, transpose=self.transpose)
        tangent = self.model.apply_transpose if self.transpose else self.model.apply
        result = fgmres(
            lambda x, out: tangent(u, x, out),
            self.multigrid,
            b.reshape(-1),
            eta,
            restart=self.restart,
            maxiter=self.maxiter,
        )
        return result._replace(x=result.x.reshape(b.shape))  # shaped as b
