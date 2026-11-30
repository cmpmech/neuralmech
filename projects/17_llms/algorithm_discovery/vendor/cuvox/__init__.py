"""cuvox: GPU solvers on voxel grids.

`core` what every method shares, `fem` finite elements, `fdm` finite differences, `lbm`
lattice Boltzmann, `fvm` finite volumes, `spectral` pseudospectral steps.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cuvox")
except PackageNotFoundError:  # a checkout on sys.path without an install
    __version__ = "0.1.0"
