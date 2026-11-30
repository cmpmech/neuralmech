"""Explicit models stated by their rates, one fused kernel a step on the ghost-ring lattice, the ring along the closed axes.

A model is `Rates(fields, body, constants, flux)`: a line or two of CUDA per pass assigning
`d<field>` from the node's fields and its neighbours over the open links (docs/fdm/rates.md
names the helpers). Fields are interleaved per node, `state[..., k]` field k; a link into a
`held` node reads its value, into any other unstepped node it is closed (no flux).
"""

from __future__ import annotations

import keyword
import math
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..core.backend import ON_GPU, cp, cpt
from ..core.graphs import TemporalBlock, define_march
from ..core.lattice import Simulation, axis_geometry, compile_module, grid_block

KERNEL_PATH = Path(__file__).parent / "kernels" / "rates.cu"
PRELUDE_PATH = Path(__file__).parent / "kernels" / "prelude.cuh"
MARCH_WIDTH = 256  # threads across axis 1 of a marching block, fewer if they do not fit
MARCH_ROWS = 64  # rows along axis 0 a marching block covers
STEPPED, HELD = 0x80, 0x40  # the stepped and held bits of a link code, as in rates.cu
LOOK = 4096  # steps at most between two reads of an adaptive clock
RESERVED = {
    "NF",
    "NDIM",
    "STEPS",
    "STEPPED",
    "HELD",
    "WRITES",
    "TICK",
    "DIAGONALS",
    "BOUND",
    "INV_H",
    "bound",
    "P0",
    "P1",
    "P2",
    "t",
    "dt",
}


# -------------------------------- discretization setup -------------------------------
class Rates(NamedTuple):
    """The rates of a model's fields as CUDA: `body` assigns `d<field>` for every field."""

    fields: tuple[str, ...]  # field names in storage order, CUDA identifiers
    body: str  # CUDA: the fields, lap, d2, nb, open, div, the constants, real_t
    constants: dict[str, float]  # names compiled in as constexpr real_t
    flux: str = ""  # CUDA assigning F<field> of a link from <field>_a to <field>_b
    bound: str = ""  # CUDA assigning the link's longest stable step `bound`, as the flux
    links: str = ""  # CUDA assigning L<field> of a link seen from its `end`, as the flux


class Read(NamedTuple):
    """A value of another state at the node, `rd_[k]` in the body of the k-th read."""

    buffers: tuple[cpt.NDArray, cpt.NDArray]  # (Nx_padded, nf) each, by the step's parity
    component: int  # its index in the last axis


@dataclass(kw_only=True)
class Explicit(Simulation):
    """Forward Euler of `rates` on the stepped nodes of `domain`, the links into the others closed.

    A step runs one pass per field group: a pass writes its group's fields from the rates of
    the state the earlier passes left (the symplectic Euler of `groups=(("v",), ("u",))`).
    """

    dx: tuple[float, ...]  # node spacing per axis
    dt: float  # time step
    rates: Rates
    domain: cpt.NDArray | None = field(default=None, repr=False)  # (Nx) bool, stepped
    periodic: tuple[bool, ...] = ()  # per axis; a closed axis if empty
    groups: tuple[tuple[str, ...], ...] = ()  # passes in order; one if empty
    held: cpt.NDArray | None = field(default=None, repr=False)  # (Nx) bool, Dirichlet
    arithmetic: str | None = None  # "float32" or "float64" rates; the precision if None
    diagonals: bool = False  # nb2, open2 and the diagonal links of div
    compensated: tuple[str, ...] = ()  # fields summed with a compensation (Kahan)
    nonnegative: tuple[str, ...] = ()  # fields clipped at 0 after each step
    assigned: tuple[str, ...] = ()  # fields a pass sets to their rate, not advanced
    stages: tuple[float, ...] = (1.0,)  # dt fractions from the step's start; (0.5, 1) midpoint
    steps_per_pass: int = 1  # time steps per pass through memory; 3 marches rows (2D GPU)
    reads: tuple[Read, ...] = field(default=(), repr=False)  # rd_ in the body, Euler

    @property
    def compile_flags(self) -> tuple[str, ...]:
        flags = tuple(f"-DPERIODIC{d}" for d, p in enumerate(self.periodic) if p)
        flags += (f"-DREADS={len(self.reads)}",) if self.reads else ()
        return flags + (("-DBOX",) if self.box else ())

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.dx) != self.ndim or not all(h > 0 for h in self.dx):
            raise ValueError(f"dx needs {self.ndim} spacings > 0, got {self.dx}")
        if not (self.dt > 0 and math.isfinite(self.dt)):
            raise ValueError(f"dt must be finite and > 0, got {self.dt}")

        # names the kernels can define, distinct from theirs
        names = list(self.rates.fields) + list(self.rates.constants)
        if len(set(names)) != len(names) or not all(
            n.isidentifier() and not keyword.iskeyword(n) for n in names
        ):
            raise ValueError(f"fields and constants need distinct identifiers: {names}")
        taken = [
            n for n in names if n in RESERVED or n.startswith(("INV_H_", "INV_H2_", "K_"))
        ]
        if taken:
            raise ValueError(f"names the kernels define: {taken}")

        # the axes, the per-field options and the passes
        self.periodic = tuple(self.periodic) or (False,) * self.ndim
        if len(self.periodic) != self.ndim:
            raise ValueError(f"periodic needs {self.ndim} entries, got {self.periodic}")
        self.compensated = tuple(self.compensated)
        if not set(self.compensated) <= set(self.rates.fields):
            raise ValueError(f"compensated fields {self.compensated} are not fields")

        # a field is clipped or compensated, not both
        self.nonnegative = tuple(self.nonnegative)
        clipped = set(self.nonnegative)
        if not clipped <= set(self.rates.fields) or clipped & set(self.compensated):
            raise ValueError(
                f"nonnegative fields {self.nonnegative} are not uncompensated fields"
            )

        # an assigned field is neither: a pass sets it
        self.assigned = tuple(self.assigned)
        if not set(self.assigned) <= set(self.rates.fields) - set(self.compensated) - clipped:
            raise ValueError(
                f"assigned fields {self.assigned} are not fields, or compensated or clipped"
            )
        if self.rates.bound and math.prod(self.threads) % 32:
            raise ValueError(f"a bound reduces in whole warps: threads {self.threads}")
        self.nf = len(self.rates.fields) + len(
            self.compensated
        )  # the compensations last
        if self.arithmetic not in (None, "float32", "float64"):
            raise ValueError(f"arithmetic is float32 or float64, not {self.arithmetic}")

        self.groups = tuple(tuple(g) for g in self.groups) or (self.rates.fields,)
        written = [f for g in self.groups for f in g]
        if sorted(written) != sorted(self.rates.fields):
            raise ValueError(
                f"groups must split {self.rates.fields} once, got {self.groups}"
            )
        self.stages = tuple(self.stages)
        if not (len(self.stages) in (1, 2) and self.stages[-1] == 1 and 0 < self.stages[0]):
            raise ValueError(f"stages are (1,) or (c, 1) with 0 < c <= 1, not {self.stages}")
        if len(self.stages) == 2 and (
            len(self.groups) > 1 or self.compensated or self.assigned
        ):
            raise ValueError("stages exclude groups, compensated and assigned fields")

        # several steps a pass for a 2D body alone
        bodies = self.rates.flux or self.rates.bound or self.rates.links
        plain = not bodies and len(self.groups) == 1
        if self.steps_per_pass != 1 and not (
            self.steps_per_pass == 3 and self.ndim == 2 and plain and len(self.stages) == 1
        ):
            raise ValueError(
                f"steps_per_pass is 1, or 3 in 2D without flux, bound, links, groups or "
                f"stages, not {self.steps_per_pass}"
            )
        self.links = _links(self)

        # the other states read at the node: their layout and dtype; Euler steps only
        self.reads = tuple(self.reads)
        for r in self.reads:
            for b in r.buffers:
                nf = b.shape[-1]
                if b.shape[:-1] != tuple(self.Nx_padded) or b.dtype != self.dtype:
                    raise ValueError(
                        f"a read of {b.dtype} on {b.shape} is not {self.precision} on "
                        f"{self.Nx_padded} and components"
                    )
                if not 0 <= r.component < nf:
                    raise ValueError(f"component {r.component} is not one of {nf}")
        if self.reads and (len(self.stages) == 2 or self.steps_per_pass != 1):
            raise ValueError("reads take Euler steps, one a pass")

        # a box (the nodes inside the ghost ring stepped, none held): codes from position
        nodes = self.links[tuple(slice(0, n) for n in self.Nx)]
        box = cp.zeros(self.Nx, cp.uint8)
        box[inside(self)] = STEPPED
        self.box = bool(((nodes & cp.uint8(STEPPED | HELD)) == box).all())

    def preamble(self) -> str:
        """The field count, the constants and `rates(r, s, nb, d2, code)` from the bodies, compiled in as source."""
        fields, constants = self.rates.fields, dict(self.rates.constants)
        constants |= {f"INV_H_{d}": 1 / h for d, h in enumerate(self.dx)}
        constants |= {f"INV_H2_{d}": h**-2 for d, h in enumerate(self.dx)}
        rate_t = {None: "real_t", "float32": "float", "float64": "double"}[
            self.arithmetic
        ]
        lines = [
            f"#define NF {self.nf}",
            f"#define STEPS {self.steps_per_pass}",
            f"typedef {rate_t} rate_t;",
        ]
        lines += [f"constexpr rate_t {k} = {float(v)!r};" for k, v in constants.items()]
        lines += [f"constexpr int K_{f} = {k};" for k, f in enumerate(fields)]
        lines += ["#define INV_H {" + ", ".join(f"INV_H_{d}" for d in range(self.ndim)) + "}"]
        lines += [
            "__device__ __forceinline__ rate_t isolap_(const real_t *, const real_t *,",
            "                                          const real_t *, int);",
        ]
        transposed = re.search(r"\bisolap_transposed\s*\(", self.rates.body) is not None
        if transposed:  # compiled only for a body that reads it
            lines += [
                "#define ISOLAP_TRANSPOSED",
                "__device__ __forceinline__ rate_t isolap_transposed_(",
                "    const real_t *, const real_t *, const real_t *, unsigned char, unsigned, int);",
            ]

        # the link bodies, then rates() with the node's fields and helpers in its scope
        flux_fields = sum(1 << k for k, f in enumerate(fields) if _named(f, self.rates.flux))
        lines += [f"#define FLUX_FIELDS {flux_fields}"]
        if self.rates.flux:
            lines += _link_flux(fields, self.rates.flux)
        if self.rates.bound:
            lines += _link_bound(fields, self.rates.bound)
        if self.rates.links:
            lines += ["#define LINKS", *_link_gather(fields, self.rates.links)]
        lines += [
            "__device__ __forceinline__ void rates(real_t *r_, const real_t *s_,",
            "                                      const real_t *nb_, const rate_t *d2_,",
            "                                      const unsigned char code_, const real_t t,",
            "                                      const real_t dt, const int *a_,",
            "                                      const real_t *nd_,",
            "                                      const unsigned dcode_, const rate_t *g_,",
            "                                      const rate_t *gn_, const bool still_,",
            "                                      const real_t *ni_"
            + (", const real_t *rd_) {" if self.reads else ") {"),
        ]

        # the node's fields and Laplacians, the helpers as macros, the body
        for k, f in enumerate(fields):
            lap = " + ".join(f"d2_[{d * self.nf + k}]" for d in range(self.ndim))
            lines += [f"  const rate_t {f} = s_[{k}], lap_{f} = {lap};"]
        lines += [
            "#define nb(f, d, side) rate_t(nb_[(2 * (d) + (side)) * NF + K_##f])",
            "#define open(d, side) ((code_ >> (2 * (d) + (side))) & 1)",
            "#define node(d) a_[d]",
            "#define DIAGONAL_(d0, s0, d1, s1) (4 * ((d0) * (2 * NDIM - (d0) - 3) / 2 + (d1) - 1) + 2 * (s0) + (s1))",
            "#define nb2(f, d0, s0, d1, s1) rate_t(nd_[DIAGONAL_(d0, s0, d1, s1) * NF + K_##f])",
            "#define open2(d0, s0, d1, s1) ((dcode_ >> DIAGONAL_(d0, s0, d1, s1)) & 1)",
            "#define isolap(f) isolap_(s_, nb_, ni_, K_##f)",
        ]
        if transposed:
            lines += [
                "#define isolap_transposed(f) "
                "isolap_transposed_(s_, nb_, nd_, code_, dcode_, K_##f)"
            ]
        if self.rates.flux:
            lines += _divergence(self.ndim)
        if self.rates.links:
            lines += _gathered()
        lines += [
            "  rate_t " + ", ".join(f"d{f}" for f in fields) + ";",
            "#define lap(f) lap_##f",
            "#define d2(f, d) d2_[(d) * NF + K_##f]",
            f"  {self.rates.body};",
            "#undef lap",
            "#undef d2",
            "#undef nb",
            "#undef open",
            "#undef div",
            "#undef div2",
            "#undef node",
            "#undef nb2",
            "#undef open2",
            "#undef isolap",
            *(["#undef isolap_transposed"] if transposed else []),
            *(["#undef links"] if self.rates.links else []),
            "#undef DIAGONAL_",
            *(f"  r_[{k}] = d{f};" for k, f in enumerate(fields)),
            "}",
        ]
        lines += _advance(fields, self.compensated, self.nonnegative, self.assigned)
        if self.reads:
            lines += _gather(self.reads)
        return "\n".join(lines) + "\n"


# -------------------------------------- helpers --------------------------------------
def _named(field: str, code: str) -> bool:
    """Whether `code` names `field` as an identifier, or its ends `<field>_a`, `<field>_b`."""
    return re.search(rf"\b{re.escape(field)}(_a|_b)?\b", code) is not None


def _link_ends(fields: tuple[str, ...]) -> list[str]:
    """The fields at both ends of the link from `a_` to `b_` along `axis` and, with the diagonals, `grad`, as source lines."""
    lines = [
        f"  const rate_t {f}_a = a_[{k}], {f}_b = b_[{k}];"
        for k, f in enumerate(fields)
    ]
    return lines + [
        "#ifdef DIAGONALS",
        "  const rate_t inv_h_[] = INV_H;",
        "#define grad(f, e) (axis >= NDIM ? rate_t(0) : (e) == axis "
        "? rate_t(b_[K_##f] - a_[K_##f]) * inv_h_[e] : (ga_[(e) * NF + K_##f] + gb_[(e) * NF + K_##f]) / 2)",
        "#endif",
    ]


def _link_flux(fields: tuple[str, ...], flux: str) -> list[str]:
    """`link_flux(F, a, b, axis, ga, gb)`: the flux body over a link from node a to node b, as source lines."""
    lines = [
        "__device__ __forceinline__ void link_flux(rate_t *F_, const real_t *a_,",
        "                                          const real_t *b_, const int axis,",
        "                                          const rate_t *ga_, const rate_t *gb_) {",
    ]
    lines += _link_ends(fields)
    lines += ["  rate_t " + ", ".join(f"F{f} = 0" for f in fields) + ";", f"  {flux};"]
    lines += ["#undef grad"]
    return lines + [f"  F_[{k}] = F{f};" for k, f in enumerate(fields)] + ["}"]


def _link_gather(fields: tuple[str, ...], links: str) -> list[str]:
    """`link_gather(L, a, b, axis, end, ga, gb)`: the links body over a link from node a to node b seen from its end (0 at a, 1 at b), as source lines."""
    lines = [
        "__device__ __forceinline__ void link_gather(rate_t *L_, const real_t *a_,",
        "                                            const real_t *b_, const int axis,",
        "                                            const int end, const rate_t *ga_,",
        "                                            const rate_t *gb_) {",
    ]
    lines += _link_ends(fields)
    lines += ["  rate_t " + ", ".join(f"L{f} = 0" for f in fields) + ";", f"  {links};"]
    lines += ["#undef grad"]
    return lines + [f"  L_[{k}] = L{f};" for k, f in enumerate(fields)] + ["}"]


def _link_bound(fields: tuple[str, ...], bound: str) -> list[str]:
    """`link_bound(a, b, axis, ga, gb)`: the bound body over a link from node a to node b, as source lines."""
    lines = [
        "__device__ __forceinline__ rate_t link_bound(const real_t *a_, const real_t *b_,",
        "                                             const int axis, const rate_t *ga_,",
        "                                             const rate_t *gb_) {",
    ]
    lines += _link_ends(fields)
    return lines + ["  rate_t bound;", f"  {bound};", "#undef grad", "  return bound;", "}"]


def _advance(
    fields: tuple[str, ...],
    compensated: tuple[str, ...],
    nonnegative: tuple[str, ...],
    assigned: tuple[str, ...],
) -> list[str]:
    """`advance(s, r, dt)`: s += dt r for the fields of WRITES, a compensated sum (Kahan) for `compensated`, clipped at 0 for `nonnegative`, s = r for `assigned`, as source lines."""
    lines = [
        "__device__ __forceinline__ void advance(real_t *s_, const real_t *r_, const real_t dt) {"
    ]
    for k, f in enumerate(fields):
        if f in compensated:
            c = len(fields) + compensated.index(f)  # the compensation's index
            lines += [
                f"  if (WRITES >> {k} & 1) {{",
                f"    const real_t y = dt * r_[{k}] - s_[{c}], sum = s_[{k}] + y;",
                f"    s_[{c}] = (sum - s_[{k}]) - y;",
                f"    s_[{k}] = sum;",
                "  }",
            ]
        elif f in assigned:
            lines += [f"  if (WRITES >> {k} & 1)", f"    s_[{k}] = r_[{k}];"]
        elif f in nonnegative:  # NaN passes the clip
            lines += [
                f"  if (WRITES >> {k} & 1) {{",
                f"    const real_t v = s_[{k}] + dt * r_[{k}];",
                f"    s_[{k}] = v < 0 ? real_t(0) : v;",
                "  }",
            ]
        else:
            lines += [f"  if (WRITES >> {k} & 1)", f"    s_[{k}] += dt * r_[{k}];"]
    return lines + ["}"]


def _gather(reads: tuple[Read, ...]) -> list[str]:
    """`gather(rd, reads, idx)`: the values of `reads` at node idx, as source lines."""
    lines = [
        "__device__ __forceinline__ void gather(real_t *rd_, const real_t *const *reads_,",
        "                                       const int idx) {",
    ]
    for k, r in enumerate(reads):
        nf = r.buffers[0].shape[-1]
        lines += [f"  rd_[{k}] = reads_[{k}][(size_t)idx * {nf} + {r.component}];"]
    return lines + ["}"]


def _divergence(ndim: int) -> list[str]:
    """`div(f)`: the fluxes out of the node over its open axis links, over h^2, and `div2(f)` with its diagonal links, as source lines."""
    inv = ", ".join(f"INV_H2_{d}" for d in range(ndim))
    return [
        f"  const rate_t inv_h2_[] = {{{inv}}};",
        "  rate_t div_[NF] = {};",
        "  // a still node's axis links cancel exactly, their sum stays 0",
        "  if (!still_)",
        "#pragma unroll",
        "    for (int d = 0; d < NDIM; d++) {",
        "      rate_t up_[NF], lo_[NF];",
        "      link_flux(up_, s_, nb_ + (2 * d + 1) * NF, d, g_, gn_ + (2 * d + 1) * NDIM * NF);",
        "      link_flux(lo_, nb_ + 2 * d * NF, s_, d, gn_ + 2 * d * NDIM * NF, g_);",
        "#pragma unroll",
        "      for (int k = 0; k < NF; k++)",
        "        div_[k] += ((open(d, 1) ? up_[k] : 0) - (open(d, 0) ? lo_[k] : 0)) * inv_h2_[d];",
        "    }",
        "#ifdef DIAGONALS",
        "  // a diagonal from its end below along the first axis, axis NDIM + its slot",
        "  rate_t div2_[NF];",
        "#pragma unroll",
        "  for (int k = 0; k < NF; k++)",
        "    div2_[k] = div_[k];",
        "#pragma unroll",
        "  for (int slot = 0; slot < 2 * NDIM * (NDIM - 1); slot++) {",
        "    rate_t f_[NF];",
        "    const real_t *far_ = nd_ + slot * NF;",
        "    if (slot >> 1 & 1)",
        "      link_flux(f_, s_, far_, NDIM + slot, g_, g_);",
        "    else",
        "      link_flux(f_, far_, s_, NDIM + slot, g_, g_);",
        "#pragma unroll",
        "    for (int k = 0; k < NF; k++)",
        "      div2_[k] += (dcode_ >> slot & 1 ? (slot >> 1 & 1 ? f_[k] : -f_[k]) : 0) * inv_h2_[0];",
        "  }",
        "#define div2(f) div2_[K_##f]",
        "#endif",
        "#define div(f) div_[K_##f]",
    ]


def _gathered() -> list[str]:
    """`links(f)`: the links body summed over the node's open axis links, as source lines."""
    return [
        "  rate_t links_[NF] = {};",
        "#pragma unroll",
        "  for (int d = 0; d < NDIM; d++) {",
        "    rate_t up_[NF], lo_[NF];",
        "    link_gather(up_, s_, nb_ + (2 * d + 1) * NF, d, 0, g_, gn_ + (2 * d + 1) * NDIM * NF);",
        "    link_gather(lo_, nb_ + 2 * d * NF, s_, d, 1, gn_ + 2 * d * NDIM * NF, g_);",
        "#pragma unroll",
        "    for (int k = 0; k < NF; k++)",
        "      links_[k] += (open(d, 1) ? up_[k] : 0) + (open(d, 0) ? lo_[k] : 0);",
        "  }",
        "#define links(f) links_[K_##f]",
    ]


def _links(sim: Explicit) -> cpt.NDArray[cp.uint8]:
    """The link code of every node of `sim.Nx_padded`: STEPPED, and bit 2 d + side where the link is open."""

    def mask(name, values, default):  # (Nx) bool as `sim.Nx_padded`, padding False
        out = cp.zeros(sim.Nx_padded, cp.bool_)
        nodes = tuple(slice(0, n) for n in sim.Nx)
        if values is None:
            out[nodes] = default
            return out
        values = cp.asarray(values, cp.bool_)
        if values.shape != tuple(sim.Nx):
            raise ValueError(f"{name} has shape {values.shape}, expected {sim.Nx}")
        out[nodes] = values
        return out

    interior = cp.zeros(sim.Nx, cp.bool_)
    interior[inside(sim)] = True
    stepped = mask("domain", sim.domain, interior) & mask("interior", interior, False)
    readable = stepped | mask("held", sim.held, False)
    # in bytes throughout: a wider temporary beside a state near the memory's size fails
    code = stepped.astype(cp.uint8) * cp.uint8(STEPPED)
    code |= (readable & ~stepped).astype(cp.uint8) * cp.uint8(HELD)
    for d in range(sim.ndim):
        n = sim.Nx[d]
        for side, shift in ((0, 1), (1, -1)):
            # the neighbour's flag, a periodic axis wrapped over its nodes, not the padding
            neighbour = cp.roll(readable, shift, axis=d)
            if sim.periodic[d]:
                edge, far = (0, n - 1) if side == 0 else (n - 1, 0)
                at = [slice(None)] * sim.ndim
                at[d], src = edge, list(at)
                src[d] = far
                neighbour[tuple(at)] = readable[tuple(src)]
            code |= (stepped & neighbour).astype(cp.uint8) << cp.uint8(2 * d + side)
    return code


def _compile(sim: Explicit, flags: tuple[str, ...]) -> cp.RawModule:
    """The kernels of `sim` compiled with `flags` besides its own."""
    code = PRELUDE_PATH.read_text() + sim.preamble() + KERNEL_PATH.read_text()
    flags = (*sim.compile_flags, *flags)
    flags += ("-DDIAGONALS",) if sim.diagonals else ()
    return compile_module(code, sim.ndim, sim.precision, flags)


def inside(sim: Explicit) -> tuple[slice, ...]:
    """The nodes inside the ghost ring: all of a periodic axis, 1 to n - 2 of a closed one."""
    return tuple(slice(None) if p else slice(1, n - 1) for p, n in zip(sim.periodic, sim.Nx))


def fields(sim: Explicit, state: cpt.NDArray) -> dict[str, cpt.NDArray]:
    """Views of `state` per field name, (Nx) each, the padding dropped."""
    nodes = tuple(slice(0, n) for n in sim.Nx)
    return {f: state[(*nodes, k)] for k, f in enumerate(sim.rates.fields)}


def initial_state(sim: Explicit) -> cpt.NDArray:
    """A zero state of `sim`, (Nx_padded, nf) in its dtype, to fill through `fields`."""
    return cp.zeros((*sim.Nx_padded, sim.nf), sim.dtype)


def link_fluxes(sim: Explicit, state: cpt.NDArray) -> dict[str, cpt.NDArray]:
    """The flux of `state` over the link from each node up along each axis, (ndim, Nx) per field, 0 where it has no stepped end."""
    if not sim.rates.flux:
        raise ValueError("link fluxes need a model with a flux")
    _check_state(sim, state)
    kernel = _compile(sim, ("-DWRITES=0", "-DFLUXES")).get_function("fluxes_kernel")
    out = cp.zeros((sim.ndim, *sim.Nx_padded, sim.nf), sim.dtype)
    geometry = axis_geometry(sim.Nx, sim.strides)
    kernel(*grid_block(sim.Nx, sim.threads), (state, sim.links, out, np.int32(state[..., 0].size), *geometry))
    nodes = (slice(None), *(slice(0, n) for n in sim.Nx))
    return {f: out[(*nodes, k)] for k, f in enumerate(sim.rates.fields)}


# ------------------------------------ time stepping ----------------------------------
class Run(NamedTuple):
    """The buffers, the step and the clock of a simulation."""

    S: tuple[
        cpt.NDArray, cpt.NDArray
    ]  # the buffer pair, step t in S[g t % 2] for g groups
    step: Callable[[int], None]  # launches step t
    clock: cpt.NDArray  # (6,) t at even and odd steps, dt, stop, bound of even and odd steps
    block: TemporalBlock | None = None  # the pass of several steps, `steps_per_pass`


def define_simulation(sim: Explicit, state: cpt.NDArray, *, inplace: bool = False) -> Run:
    """The buffer pair started from `state`, both a copy of it (with `inplace`, `state` itself is the first), the `step(t)` and its clock at t = 0, dt = `sim.dt`, no stop."""
    _check_state(sim, state)
    if len(sim.stages) == 2:
        return _define_stages(sim, state, inplace)
    return define_steps(sim, (state if inplace else state.copy(), state.copy()))


def define_steps(sim: Explicit, S: tuple[cpt.NDArray, ...]) -> Run:
    """`define_simulation` of one stage on the buffer pair `S`, two states of `sim` alike where no step writes.

    For pairs allocated before the steps compile: lattices that read one another's (`reads`).
    """
    for state in S:
        _check_state(sim, state)
    if len(sim.stages) == 2:
        raise ValueError("a pair steps one stage; define_simulation takes two")

    # one kernel per group, the last advancing the clock
    kernels = []
    for j, group in enumerate(sim.groups):
        mask = sum(1 << sim.rates.fields.index(f) for f in group)
        mask |= sum(
            1 << len(sim.rates.fields) + sim.compensated.index(f)
            for f in group
            if f in sim.compensated
        )
        tick = ("-DTICK",) if j == len(sim.groups) - 1 else ()
        flags = (f"-DWRITES={mask}", *tick)
        flags += ("-DBOUND",) if sim.rates.bound else ()
        module = _compile(sim, flags)
        kernels.append(module.get_function("euler_kernel"))
    limit = module.get_function("bound_kernel") if sim.rates.bound else None

    # the clock with no stop, and the argument lists the steps rewrite
    grid, block = grid_block(sim.Nx, sim.threads)
    clock = cp.asarray([0.0, 0.0, sim.dt, *[math.inf] * 3], sim.dtype)
    g = len(kernels)
    geometry = axis_geometry(sim.Nx, sim.strides)
    args = [None, None, sim.links, clock, None, *geometry]
    if sim.reads:  # the pointers to the states read at the node, a table per parity
        held = [[r.buffers[p] for r in sim.reads] for p in (0, 1)]
        tables = [
            cp.asarray([b.data.ptr if ON_GPU else b.ctypes.data for b in h], cp.uint64)
            for h in held
        ]
        args.append(tables[0])
    bound_args = [None, sim.links, clock, None, *geometry]
    parity = [np.int32(0), np.int32(1)]

    def step(t):
        args[4] = parity[t % 2]
        if sim.reads:  # the other states' buffers of this parity
            args[-1] = tables[t % 2]
        if limit is not None:  # the step's bound, from the state it starts from
            bound_args[0], bound_args[3] = S[g * t % 2], parity[t % 2]
            limit(grid, block, bound_args)
        for j, kernel in enumerate(kernels):
            args[0], args[1] = S[(g * t + j) % 2], S[(g * t + j + 1) % 2]
            kernel(grid, block, args)

    # the CPU steps plainly: the march's barriers switch every thread of a block a row
    if not ON_GPU or sim.steps_per_pass == 1:
        return Run(S, step, clock)
    return Run(S, step, clock, _march(sim, module.get_function("march_kernel"), S, clock))


def _check_state(sim: Explicit, state: cpt.NDArray) -> None:
    """Raise unless `state` is a state of `sim`."""
    if state.shape != (*sim.Nx_padded, sim.nf) or state.dtype != sim.dtype:
        raise ValueError(
            f"state must be {sim.precision} on {(*sim.Nx_padded, sim.nf)}, not "
            f"{state.dtype} on {state.shape}"
        )


def _march(
    sim: Explicit, kernel: cp.RawKernel, S: tuple[cpt.NDArray, cpt.NDArray], clock: cpt.NDArray
) -> TemporalBlock:
    """The pass of `kernel` advancing `sim.steps_per_pass` steps from step t, its rows in shared memory."""
    steps, itemsize = sim.steps_per_pass, S[0].itemsize
    # the widest row of threads whose three rows per level fit in shared memory
    limit = cp.cuda.Device().attributes["MaxSharedMemoryPerBlockOptin"]
    codes = 0 if sim.box else steps + 2  # rows of link codes behind the levels
    width = MARCH_WIDTH
    while width > 4 * steps and (steps * 3 * sim.nf * itemsize + codes) * width > limit:
        width //= 2
    shared = (steps * 3 * sim.nf * itemsize + codes) * width
    if shared > limit:
        raise ValueError(f"{sim.nf} components need {shared} B of shared memory")
    kernel.max_dynamic_shared_size_bytes = shared
    grid = (-(-sim.Nx[1] // (width - 2 * steps)), -(-sim.Nx[0] // MARCH_ROWS))
    args = [None, None, sim.links, clock, None, *axis_geometry(sim.Nx, sim.strides)]
    parity = [np.int32(0), np.int32(1)]

    def leap(t):
        args[0], args[1], args[4] = S[t % 2], S[1 - t % 2], parity[t % 2]
        kernel(grid, (width,), args, shared_mem=shared)

    return TemporalBlock(steps, leap)


def _define_stages(sim: Explicit, state: cpt.NDArray, inplace: bool) -> Run:
    """The state started from `state` (with `inplace` itself), twice as `S`, and the `step(t)` of `sim.stages` through a scratch copy."""
    flags = (f"-DWRITES={2 ** len(sim.rates.fields) - 1}", "-DSTAGES")
    flags += ("-DBOUND",) if sim.rates.bound else ()
    first = _compile(sim, flags).get_function("stage_kernel")
    module = _compile(sim, (*flags, "-DTICK"))
    last = module.get_function("stage_kernel")
    limit = module.get_function("bound_kernel") if sim.rates.bound else None

    # the nodes no stage writes hold the state in the scratch copy too
    grid, block = grid_block(sim.Nx, sim.threads)
    current, scratch = state if inplace else state.copy(), state.copy()
    clock = cp.asarray([0.0, 0.0, sim.dt, *[math.inf] * 3], sim.dtype)
    geometry = axis_geometry(sim.Nx, sim.strides)
    c, real = sim.stages[0], state.dtype.type
    stage_args = (
        [current, current, scratch, sim.links, clock, None, real(0), real(c), *geometry],
        [scratch, current, current, sim.links, clock, None, real(c), real(1), *geometry],
    )
    bound_args = [current, sim.links, clock, None, *geometry]
    parity = [np.int32(0), np.int32(1)]

    def step(t):
        if limit is not None:  # the step's bound, from the state it starts from
            bound_args[3] = parity[t % 2]
            limit(grid, block, bound_args)
        for kernel, args in zip((first, last), stage_args):
            args[5] = parity[t % 2]
            kernel(grid, block, args)

    return Run((current, current), step, clock)


def evolve(
    sim: Explicit, run: Run, stops: Iterable[int]
) -> Iterator[tuple[int, cpt.NDArray]]:
    """Step `run` up to each of the increasing step counts `stops`, yielding `(t, current)`.

    `current` is the live buffer after t steps: a record of it needs a copy, and an edit to
    it carries into the run.
    """
    advance = define_march(run.step, run.block)
    t = 0
    for stop in stops:
        if not t <= stop <= sim.N:
            raise ValueError(f"stop {stop} is outside [{t}, {sim.N}]")
        advance(t, stop - t)
        t = stop
        yield t, run.S[len(sim.groups) * t % 2]


def evolve_until(
    sim: Explicit, run: Run, times: Iterable[float]
) -> Iterator[tuple[int, cpt.NDArray]]:
    """Step `run` of a model with a `bound` up to each of the increasing `times`, yielding `(n, current)`.

    n counts the steps launched, the last ones of dt = 0 once t reached the time: the clock is
    read every `LOOK` steps at most, or after the steps the last bound leaves. `current` as
    in `evolve`. Raises RuntimeError where the time step vanishes (a bound of 0 or NaN).
    """
    if not sim.rates.bound:
        raise ValueError("stepping to a time needs a model with a bound")
    advance = define_march(run.step)
    n, last = 0, -math.inf

    # batches of the steps the last bound leaves, until the clock passed the stop
    for stop in times:
        if not stop >= last:
            raise ValueError(f"time {stop} is before {last}")
        run.clock[3] = last = stop

        while (clock := cp.asnumpy(run.clock))[n % 2] < stop:
            t = clock[n % 2]
            dt = min(clock[2], clock[4 + (n - 1) % 2], stop - t)
            if not dt > 0:
                raise RuntimeError(f"the time step vanished at t = {t}")
            steps = min(math.ceil((stop - t) / dt), LOOK)
            advance(n, steps)
            n += steps
        yield n, run.S[len(sim.groups) * n % 2]


class SteadyState(NamedTuple):
    """The result of `steady`."""

    state: cpt.NDArray  # (*Nx_padded, nf) the steady state, the given state itself
    steps: int  # steps taken


def steady(
    sim: Explicit,
    state: cpt.NDArray,
    *,
    tol: float = 1e-9,
    every: int = 200,
    refresh: Callable[[cpt.NDArray], None] | None = None,
) -> SteadyState:
    """March `sim` from `state`, in place, until its rates vanish, at most `sim.N` steps.

    The steps are a pseudo-time march: the state they settle to solves rates = 0, whatever
    `sim.dt` (within its stable step). Raises RuntimeError without a steady state.

    Args:
        sim: the model, with one stage and one group.
        state: (*Nx_padded, nf) the start, overwritten with the steady state.
        tol: relative change of the state over `every` steps that counts as steady.
        every: steps between checks, even.
        refresh: called with the current state after each check, to rewrite what the rates
            read (`sim.reads`) from it, such as a closure evaluated outside the kernel.
    """
    if len(sim.stages) != 1 or len(sim.groups) != 1:
        raise ValueError(
            f"steady takes one stage and one group, not {sim.stages}, {sim.groups}"
        )
    if not (every > 0 and every % 2 == 0):
        raise ValueError(f"every must be even and > 0, got {every}")
    if not tol > 0:
        raise ValueError(f"tol must be > 0, got {tol}")
    run = define_simulation(sim, state, inplace=True)
    previous = state.copy()
    if refresh is not None:
        refresh(state)

    # rounds of `every` steps; after an even count the state sits in `state` itself
    change = math.inf
    for t, _ in evolve(sim, run, range(every, sim.N + 1, every)):
        change = float(cp.linalg.norm(state - previous))
        if change <= tol * float(cp.linalg.norm(state)):
            return SteadyState(state, t)
        cp.copyto(previous, state)
        if refresh is not None:
            refresh(state)
    raise RuntimeError(f"no steady state within {sim.N} steps, last change {change:.2e}")
