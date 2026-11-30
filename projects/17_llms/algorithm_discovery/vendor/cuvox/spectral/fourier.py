"""The half spectrum of a real FFT on a periodic grid, and its transforms into given buffers.

On the GPU the transforms run on cuFFT plans made once (a complex-to-real transform
overwrites its input), so a step built on them allocates nothing; on the CPU scipy's
transforms allocate their result, copied into the buffer.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

from ..core.backend import ON_GPU, cp, cpt, fft


# -------------------------------- discretization setup -------------------------------
class Spectrum(NamedTuple):
    """The half spectrum of a real FFT on a periodic grid, the last axis halved."""

    shape: tuple[int, ...]  # nodes per axis of the real field
    k: tuple[cpt.NDArray, ...]  # float64 per axis, broadcast to the half spectrum
    k2: cpt.NDArray  # float64 |k|^2, the half spectrum's shape
    dealias: cpt.NDArray[cp.bool_]  # every |k_d| below 2/3 of its axis's largest


def spectrum(shape: tuple[int, ...], spacing: tuple[float, ...]) -> Spectrum:
    """The wavenumbers of the real FFT of a periodic field of `shape` nodes `spacing` apart."""
    if len(shape) != len(spacing) or not all(n >= 2 for n in shape):
        raise ValueError(
            f"shape {shape} and spacing {spacing} need one entry >= 2 per axis"
        )
    ndim = len(shape)
    k = []
    for d, (n, h) in enumerate(zip(shape, spacing)):
        f = cp.fft.rfftfreq(n, h) if d == ndim - 1 else cp.fft.fftfreq(n, h)
        k.append((2 * math.pi * f).reshape([-1 if e == d else 1 for e in range(ndim)]))
    k2 = sum(kd**2 for kd in k)
    # the largest wavenumber of every axis is pi / h, the 2/3 rule keeps below 2 pi / (3 h)
    dealias = math.prod(abs(kd) < 2 / 3 * math.pi / h for kd, h in zip(k, spacing))
    return Spectrum(tuple(shape), tuple(k), k2, dealias.astype(cp.bool_))


class Transform(NamedTuple):
    """Planned transforms of a batch of fields over their last axes, into given buffers."""

    forward: Callable[[cpt.NDArray, cpt.NDArray], None]  # (real, out half spectrum)
    inverse: Callable[[cpt.NDArray, cpt.NDArray], None]  # (half, overwritten), unscaled


def transform(shape: tuple[int, ...], batch: int, precision: str) -> Transform:
    """Real-to-complex and complex-to-real transforms of `batch` fields of `shape` nodes.

    `inverse` leaves the product with the node count, as cuFFT does, and may overwrite
    its input (cuFFT's does). A batch of 0 transforms single fields of `shape`.
    """
    if precision not in ("float32", "float64"):
        raise ValueError(f"precision is float32 or float64, not {precision}")
    axes = tuple(range(-len(shape), 0))
    if not ON_GPU:  # scipy's transforms, in the precision of their input

        def forward(a, out):
            out[...] = fft.rfftn(a, axes=axes)

        def inverse(a, out):
            out[...] = fft.irfftn(a, s=shape, axes=axes, norm="forward")

        return Transform(forward, inverse)

    # cuFFT plans for buffers of the batch's shape and precision
    real = cp.float32 if precision == "float32" else cp.float64
    lead = (batch,) if batch else ()
    half = (*shape[:-1], shape[-1] // 2 + 1)
    x = cp.empty((*lead, *shape), real)
    x_hat = cp.empty((*lead, *half), cp.result_type(real, cp.complex64))
    r2c = fft.get_fft_plan(x, axes=axes, value_type="R2C")
    c2r = fft.get_fft_plan(x_hat, shape=shape, axes=axes, value_type="C2R")
    del x, x_hat
    cufft = cp.cuda.cufft
    return Transform(
        lambda a, out: r2c.fft(a, out, cufft.CUFFT_FORWARD),
        lambda a, out: c2r.fft(a, out, cufft.CUFFT_INVERSE),
    )
