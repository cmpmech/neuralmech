from ..members import Lattice, Model
from ..rates import Rates


# -------------------------------- discretization setup -------------------------------
def diffusion(
    lattice: Lattice,
    field: str,
    *,
    diffusivity: float | None = None,
    isotropic: bool = False,
) -> Model:
    """`field` diffusing on `lattice`: `d<field> = diffusivity lap(<field>) + source`, the heat or the solute of a phase field.

    `diffusivity` and `source` are inputs: a medium's coefficient and a phase's release
    couple into them; uncoupled, `diffusivity` is the value given (None: a coupling must
    give it) and `source` is 0. `isotropic` takes the 9- or 19-point `isolap` (the lattice
    needs `diagonals`). With a `diffusivity` given the model has its transposed rates, the
    cotangent `<field>_bar`, for the value given at every node: the reverse refuses a
    coupling into `diffusivity`. Raises ValueError where `dt` passes the explicit limit of
    the diffusivity given.
    """
    if isotropic and not lattice.diagonals:
        raise ValueError("the isotropic stencil needs a lattice with diagonals")
    if diffusivity is not None:
        limit = 1 / (2 * diffusivity * sum(h**-2 for h in lattice.dx))
        if not 0 < lattice.dt <= limit:
            raise ValueError(f"dt {lattice.dt} exceeds the explicit limit {limit:.3g}")
    laplacian = "isolap" if isotropic else "lap"
    body = f"d{field} = diffusivity * {laplacian}({field}) + source"
    inputs = {"diffusivity": diffusivity, "source": 0.0}
    if diffusivity is None:
        return Model(lattice, Rates((field,), body, {}), inputs=inputs)

    # lap is its own transpose, isolap is not next to a closed link
    bar, transposed = f"{field}_bar", "isolap_transposed" if isotropic else "lap"
    reverse = (
        f"d{bar} = diffusivity * {transposed}({bar}); "
        f"ddiffusivity = {laplacian}({field}) * {bar}; dsource = {bar}"
    )
    return Model(
        lattice,
        Rates((field,), body, {}),
        inputs=inputs,
        transposed=Rates((bar,), reverse, {}),
        uniform=("diffusivity",),
    )
