"""The array module cuvox computes with, chosen once at import.

cupy where it finds a CUDA device, else `cpu`: numpy, with the kernels compiled for the
host. `CUVOX_DEVICE=cpu` takes the host even beside a GPU, `CUVOX_DEVICE=gpu` insists on
the GPU. Every module imports `cp`, `cpt` and the scipy stand-ins `ndi`, `csp`, `cspla`
and `fft` from here, never cupy or cupyx; a GPU-only path gates on `ON_GPU`, a GPU tier
on `gpu_attributes`.
"""

import importlib
import os

DEVICE = os.environ.get("CUVOX_DEVICE", "")
if DEVICE not in ("", "cpu", "gpu"):
    raise ValueError(f"CUVOX_DEVICE {DEVICE!r} is neither cpu nor gpu")

# the scipy modules by the names cuvox imports them under, from cupyx on the GPU
_SCIPY = {
    "ndi": "ndimage",
    "csp": "sparse",
    "cspla": "sparse.linalg",
    "fft": "fft",
}


def _finds_gpu() -> bool:
    """Whether cupy imports and sees a CUDA device."""
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # cupy missing, or no driver
        return False


ON_GPU = DEVICE != "cpu" and _finds_gpu()
if DEVICE == "gpu" and not ON_GPU:
    raise RuntimeError("CUVOX_DEVICE=gpu, but cupy finds no CUDA device")

if ON_GPU:
    import cupy as cp
    import cupy.typing as cpt
else:  # the names cuvox imports from here
    import numpy.typing as cpt  # noqa: F401

    from . import cpu as cp  # noqa: F401


def gpu_attributes() -> dict[str, int] | None:
    """The current GPU's attributes by CUDA's names (`MultiProcessorCount`, `L2CacheSize`, ...), None on the CPU, which takes no GPU tier."""
    return cp.cuda.Device().attributes if ON_GPU else None


def __getattr__(name: str) -> object:
    """The scipy stand-in `name` (`ndi`, `csp`, `cspla`, `fft`), imported on first use."""
    if name not in _SCIPY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return importlib.import_module(
        f"{'cupyx.scipy' if ON_GPU else 'scipy'}.{_SCIPY[name]}"
    )
