import itertools
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import numpy.typing as npt


# ----------------------------------- velocity sets -----------------------------------
@dataclass
class Lattice:
    """A discrete velocity set: `c` the (q, ndim) integer velocities, `w` their weights."""

    c: npt.NDArray[np.int64]
    w: tuple[Fraction, ...]

    @property
    def name(self) -> str:
        """The usual DdQq label."""
        return f"D{self.c.shape[1]}Q{self.c.shape[0]}"

    @property
    def opp(self) -> npt.NDArray[np.int64]:
        """Index of the opposite velocity `-c[i]` for every i."""
        return np.array([np.flatnonzero((self.c == -ci).all(1))[0] for ci in self.c])


def _velocity_set(ndim: int, weights: dict[int, Fraction]) -> Lattice:
    """The velocities in {-1, 0, 1}**ndim whose squared length has a weight, rest first."""
    c = [
        v for v in itertools.product((0, 1, -1), repeat=ndim) if np.dot(v, v) in weights
    ]
    c.sort(key=lambda v: np.dot(v, v))
    return Lattice(np.array(c), tuple(weights[np.dot(v, v)] for v in c))


D2Q5 = _velocity_set(2, {0: Fraction(1, 3), 1: Fraction(1, 6)})
D2Q9 = _velocity_set(2, {0: Fraction(4, 9), 1: Fraction(1, 9), 2: Fraction(1, 36)})
D3Q19 = _velocity_set(3, {0: Fraction(1, 3), 1: Fraction(1, 18), 2: Fraction(1, 36)})
D3Q27 = _velocity_set(
    3, {0: Fraction(8, 27), 1: Fraction(2, 27), 2: Fraction(1, 54), 3: Fraction(1, 216)}
)


# ----------------------------------- kernel helpers ----------------------------------
def preamble(lattice: Lattice) -> str:
    """CUDA source defining `Q` and the tables `c0`, `c1`, `c2`, `w`, `opp` as functions.

    Local arrays indexed by an unrolled loop counter fold into immediates, where a
    `__constant__` table would leave the register array `f[opp(i)]` dynamically indexed.
    """

    def table(name, kind, values):
        body = ", ".join(values)
        return (
            f"__device__ __forceinline__ {kind} {name}(const int i) {{\n"
            f"  const {kind} t[Q] = {{{body}}};\n  return t[i];\n}}\n"
        )

    code = f"#define Q {len(lattice.w)}\n"
    for d in range(lattice.c.shape[1]):
        code += table(f"c{d}", "int", [str(v) for v in lattice.c[:, d]])
    code += table(
        "w", "real_t", [f"(real_t){w.numerator} / {w.denominator}" for w in lattice.w]
    )
    code += table("opp", "int", [str(o) for o in lattice.opp])
    return code
