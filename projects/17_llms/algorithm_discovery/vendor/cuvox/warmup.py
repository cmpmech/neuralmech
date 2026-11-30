"""`python -m cuvox.warmup`: the kernels of fem's common configurations compiled at once into the disk cache.

A new fem configuration compiles in seconds (NVRTC 12.9 on, a minute below), and its heavy
programs serve every material of its kind; a variant of the other packages compiles in about a
second where a run first takes it, its flags set by the run's boundary and fields.
"""

import time

from .fem.elements import Material
from .fem.highorder import coarse_degree
from .fem.materials import conduction
from .fem.materials.elasticity import isotropic, plane_strain, plane_stress
from .fem.multigrid import Kernels, compile_kernels

ELASTIC = {2: plane_stress(0.3), 3: isotropic(0.3)}  # by ndim, the tests' materials


def _degree(
    ndim: int, material: Material, labels: bool, p: int, mass: bool = False
) -> list[Kernels]:
    """The kernels of a degree-p level and of its coarse levels down to the voxels."""
    kernels = []
    while p > 1:
        q = coarse_degree(ndim, p)
        kernels.append(compile_kernels(ndim, material, labels, p, q, mass=mass))
        p = q
    return kernels


def fem() -> list[Kernels]:
    """The kernels of the linear configurations fem's tests take most, in test order, compiling at once on `compile_parallel`'s pool (`Kernels.programs` their futures)."""
    kernels = []

    # elasticity: the voxels, then degree p, with labels at p = 2
    for labels in (False, True):
        for ndim in (2, 3):
            kernels.append(compile_kernels(ndim, ELASTIC[ndim], labels))
    for ndim, p in [(2, 2), (2, 3), (2, 5), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6)]:
        kernels += _degree(ndim, ELASTIC[ndim], False, p)
    for ndim in (2, 3):
        kernels += _degree(ndim, ELASTIC[ndim], True, 2)

    # Poisson
    for labels in (False, True):
        for ndim in (2, 3):
            kernels.append(compile_kernels(ndim, conduction.isotropic(ndim), labels))
    for ndim, p in [(2, 2), (2, 3), (2, 5), (3, 2), (3, 3), (3, 4)]:
        kernels += _degree(ndim, conduction.isotropic(ndim), False, p)

    # mass terms, plane strain, elastic Helmholtz
    for ndim, p in [(2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4)]:
        for material in (ELASTIC[ndim], conduction.isotropic(ndim)):
            kernels += _degree(ndim, material, False, p, mass=True)
    kernels.append(compile_kernels(2, plane_strain(0.3), False))
    kernels += _degree(2, plane_strain(0.3), False, 2)
    for ndim in (2, 3):
        kernels.append(compile_kernels(ndim, ELASTIC[ndim], False, helmholtz=True))
        kernels.append(compile_kernels(ndim, ELASTIC[ndim], False, 2, helmholtz=True))
    return kernels


if __name__ == "__main__":
    start = time.perf_counter()
    programs = {f for k in fem() for f in k.programs.values()}
    for program in programs:
        program.result()  # raises a compile error
    print(f"{len(programs)} programs in {time.perf_counter() - start:.0f} s")
