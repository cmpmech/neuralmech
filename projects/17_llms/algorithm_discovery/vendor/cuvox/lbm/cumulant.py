from dataclasses import dataclass

from .simulation import LatticeBoltzmann
from .velocities import D3Q27


# -------------------------------- discretization setup -------------------------------
@dataclass(kw_only=True)
class Cumulant(LatticeBoltzmann):
    """Weakly compressible, isothermal Navier-Stokes through the cumulant collision.

    The collision of Geier, Schoenherr, Pasquali and Krafczyk (2015): the viscosity sets
    the shear rate `omega_plus` as for two rates, the trace of the second central moments
    relaxes at the bulk rate 1 (`omega_minus` holds it) with the Galilean correction of
    the diagonal, and every cumulant above the second order relaxes to zero each step.
    D2Q9 in 2D, D3Q27 in 3D, the lattices of every velocity in {-1, 0, 1}**ndim. `magic`
    stays at its default: the scheme has no antisymmetric rate to set.
    """

    def __post_init__(self) -> None:
        """Default to D3Q27 in 3D, refuse another lattice or a `magic`, set the bulk rate."""
        if self.lattice is None and len(self.Nx) == 3:
            self.lattice = D3Q27
        if self.magic != LatticeBoltzmann.magic:
            raise ValueError(f"the cumulant collision takes no magic: {self.magic}")
        super().__post_init__()
        if self.lattice.name not in ("D2Q9", "D3Q27"):
            raise ValueError(
                f"the cumulant collision needs D2Q9 or D3Q27, not {self.lattice.name}"
            )
        self.omega_minus = 1.0

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """The flags of two rates and `-DCUMULANT`."""
        return super().compile_flags + ("-DCUMULANT",)


@dataclass(kw_only=True)
class HalfwayCumulant(Cumulant):
    """The cumulant collision with its third-order cumulants at a rate set by the viscosity.

    The third-order rate `omega3` follows from `third_magic`, the product
    `(1 / omega_plus - 1/2) (1 / omega3 - 1/2)`, as two rates' antisymmetric rate from
    `magic`, and the force enters the third-order moments as in two rates, so a
    bounce-back wall sits where two rates at that `magic` put it: halfway at 3/16.
    """

    third_magic: float = 3 / 16
    transposed = False  # the adjoint transposes the cumulant at the third-order rate 1

    def __post_init__(self) -> None:
        """Refuse a product that is not positive."""
        if not self.third_magic > 0:
            raise ValueError(f"third_magic must be positive: {self.third_magic}")
        super().__post_init__()

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """The cumulant's flags and `-DTHIRD_MAGIC`."""
        return super().compile_flags + (f"-DTHIRD_MAGIC={self.third_magic!r}",)


@dataclass(kw_only=True)
class ParametrizedCumulant(Cumulant):
    """The cumulant collision of Geier, Pasquali and Schoenherr (2017), on D3Q27.

    The third-order cumulants relax at the rates of the shear and bulk rates that make
    the diffusion fourth-order accurate, each drawn toward 1 where its cumulant is large
    against `limiter` times the density, and the fourth-order cumulants take the
    corrections in the strain rate. The rates leave (0, 2) for `omega_plus` between
    10/7 and 7/4 (viscosity 1/42 to 1/15), which is refused, as are the poles of the
    corrections at 2/5 and 1 (the bulk rate), near which they grow without bound.
    """

    limiter: float = 0.01
    transposed = False  # the adjoint transposes the cumulant without these rates

    def __post_init__(self) -> None:
        """Refuse D2Q9, a limiter that is not positive and a shear rate the rates fail at."""
        if not self.limiter > 0:
            raise ValueError(f"limiter must be positive: {self.limiter}")
        super().__post_init__()
        if self.lattice.name != "D3Q27":
            raise ValueError(f"the parametrization is D3Q27's, not {self.lattice.name}")
        w, b = self.omega_plus, self.omega_minus
        if (w - b) * (b * (2 + 3 * w) - 8 * w) == 0:
            raise ValueError(f"the parametrization has a pole at omega_plus {w}")
        rates = parametrized_rates(w, b)
        if not all(r > 0 and r < 2 for r in rates):
            raise ValueError(
                f"the parametrized third-order rates {rates} at omega_plus {w} leave (0, 2)"
            )

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """The cumulant's flags, `-DPARAMETRIZED` and `-DLIMITER`."""
        return super().compile_flags + (
            "-DPARAMETRIZED",
            f"-DLIMITER={self.limiter!r}",
        )


# -------------------------------------- helpers --------------------------------------
def parametrized_rates(w: float, b: float) -> tuple[float, float, float]:
    """The third-order rates of Geier et al. (2017) for the shear rate `w` and the bulk rate `b`."""
    w3 = (
        8
        * (w - 2)
        * (b * (3 * w - 1) - 5 * w)
        / (8 * (5 - 2 * w) * w + b * (8 + w * (9 * w - 26)))
    )
    w4 = 8 * (w - 2) * (w + b * (3 * w - 7)) / (b * (56 - 42 * w + 9 * w * w) - 8 * w)
    w5 = (
        24
        * (w - 2)
        * (4 * w * w + w * b * (18 - 13 * w) + b * b * (2 + w * (6 * w - 11)))
        / (
            16 * w * w * (w - 6)
            - 2 * w * b * (216 + 5 * w * (9 * w - 46))
            + b * b * (w * (3 * w - 10) * (15 * w - 28) - 48)
        )
    )
    return w3, w4, w5
