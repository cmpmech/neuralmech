"""Time steps replayed as CUDA graphs, for every method that steps a lattice.

Per-step host work is the launch itself, which on a small grid outweighs the kernel, so
`CHUNK` launches are captured once and replayed. A step may launch kernels only and depend
on t through t modulo a divisor of `CHUNK` (its buffer rotation).
"""

from collections.abc import Callable
from typing import NamedTuple

from .backend import ON_GPU, cp

CHUNK = 24  # launches per captured graph, a multiple of every rotation period (2, 3)


# ----------------------------------- time marching -----------------------------------
def capture(run: Callable[[], None]) -> "cp.cuda.graph.Graph":
    """The launches of `run` recorded as a CUDA graph, without running them."""
    # non-blocking, so legacy-stream work of another thread cannot join the capture
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        stream.begin_capture()
        run()
        return stream.end_capture()


class TemporalBlock(NamedTuple):
    """A step closure advancing several steps a launch, `step(t)` from step t on."""

    steps: int  # odd, so steps t and t + steps sit in opposite buffers
    step: Callable[[int], None]


def define_march(
    step: Callable[[int], None], block: TemporalBlock | None = None
) -> Callable[[int, int], None]:
    """`advance(t, n)` calling `step` for steps t .. t + n - 1, chunks replayed as a graph.

    A graph of `CHUNK` launches is captured once per phase `t % CHUNK` and replayed on
    every later call (on the GPU; the CPU calls every step). With a `block`, its `step`
    advances `block.steps` at once from every t they divide, and `step` the single steps
    at the ends of a segment.
    """
    stride = 1 if block is None else block.steps
    if not (isinstance(stride, int) and stride >= 1 and stride % 2):
        raise ValueError(f"a block advances an odd number of steps >= 1, not {stride}")
    leap = step if block is None else block.step
    graphs = {}

    def advance(t, n):
        # single steps up to the first multiple of the stride
        end = t + n
        for s in range(t, min(end, t + -t % stride)):
            step(s)
        t = min(end, t + -t % stride)

        # whole chunks of leaps replayed, then the rest in leaps and single steps
        leaps = (end - t) // stride
        if ON_GPU and leaps >= 2 * CHUNK:
            phase = t % CHUNK
            if phase not in graphs:
                graphs[phase] = capture(
                    lambda: [leap(phase + k * stride) for k in range(CHUNK)]
                )
            for _ in range(leaps // CHUNK):
                graphs[phase].launch()
            t += leaps // CHUNK * CHUNK * stride
        for s in range(t, end - (end - t) % stride, stride):
            leap(s)
        for s in range(end - (end - t) % stride, end):
            step(s)

    return advance


def march(
    N: int, step: Callable[[int], None], block: TemporalBlock | None = None
) -> None:
    """Call `step(t)` for t in range(N), or `block` for its steps, replaying chunks as a captured graph."""
    define_march(step, block)(0, N)
