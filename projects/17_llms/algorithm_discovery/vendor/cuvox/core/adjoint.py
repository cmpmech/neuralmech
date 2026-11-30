"""The adjoint (reverse mode) of a coupled problem's steps: the gradient of an objective of its outputs.

`Adjoint` compiles the reverse of a `Coupled` problem once, from each member's `Reverse`, each
coupling's transposed kernel and the schedule's reverse; `run` takes steps forward with
checkpoints of the members' `state`, then recomputes each step from them and reverses it, the
driver seeding the objective's cotangents after every step and its `Drive` setting the inputs
before every step taken. Nothing of it runs in the forward problem's own steps.
"""

import functools
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .backend import cp, cpt
from .coupling import (
    THREADS,
    Coupled,
    Input,
    Member,
    Output,
    Reverse,
    Sampled,
    Spread,
    _Advance,
    _Carry,
    _change,
    _check_derivatives,
    _Cycle,
    _InOrder,
    _kernel,
    _Repeat,
    _Runner,
    _Together,
)
from .lattice import raw_module

KERNEL_PATH = Path(__file__).parent / "kernels" / "coupling_reverse.cu"


# ------------------------------------- cotangents ------------------------------------
class Bars:
    """The cotangents of a problem's ports, `bars[port]`: a buffer of the port's shape and dtype each, made once.

    A reverse adds to them; a member's reverse consumes (zeros) its outputs' and a
    coupling's reverse its target's, which their forward overwrote. After `Adjoint.run`,
    `bars[input]` of an input no coupling writes is the gradient with respect to it, held
    over the run, and `bars[output]` with respect to its values when the run began (a
    member's state). `bars[port] += values` adds in place. An output without a buffer of
    its own (an fdm field) gets its cotangent, shaped as its member's `read`, when first
    indexed.
    """

    def __init__(self, members: Sequence[Member]) -> None:
        ports = [(m, port) for m in members for port in m.ports()]
        self._bars = {
            id(port): cp.zeros_like(port.array)
            for _, port in ports
            if port.array is not None
        }
        self._read = {
            id(port): (m, port)
            for m, port in ports
            if port.array is None and isinstance(port, Output)
        }

    def __getitem__(self, port: Output | Input) -> cpt.NDArray:
        if id(port) not in self._bars and id(port) in self._read:
            member, output = self._read[id(port)]
            values = member.read(output)
            self._bars[id(port)] = cp.zeros(values.shape, values.dtype)
        if id(port) not in self._bars:
            raise ValueError(
                f"port {port.name} has no cotangent: no buffer of a member"
            )
        return self._bars[id(port)]

    def __setitem__(self, port: Output | Input, values: cpt.NDArray) -> None:
        bar = self[port]
        if values is not bar:
            cp.copyto(bar, values)

    def zero(self) -> None:
        """Every cotangent 0."""
        for bar in self._bars.values():
            bar.fill(0)


# -------------------------------------- couplings ------------------------------------
@functools.cache
def _reverse_kernel(
    source: str,
    target: str,
    change: str,
    rate: bool,
    components: int,
    ndim: int,
    derivative: tuple[str, tuple[tuple[str, float], ...]] | None,
) -> Callable:
    """The transposed coupling kernel of the dtype chars `source`, `target`, the forward's location `change`, a `rate`, the `components` a point and the map's (derivative, constants)."""
    types = {"f": "float", "d": "double"}
    lines = [f"typedef {types[source]} source_t;", f"typedef {types[target]} target_t;"]
    options = (f"-DNDIM={ndim}", *([change] if change else []))
    options += ("-DRATE",) if rate else ()
    options += (f"-DCOMPONENTS={components}",) if components > 1 else ()
    if derivative is not None:
        expression, constants = derivative
        lines += [f"constexpr source_t {k} = {float(v)!r};" for k, v in constants]
        lines += [
            "__device__ __forceinline__ source_t dmap_(const source_t x) {",
            f"  return {expression};",
            "}",
        ]
        options += ("-DMAPPED",)
    code = "\n".join(lines) + "\n" + KERNEL_PATH.read_text()
    return raw_module(code, options).get_function("coupling_reverse_kernel")


class _Transpose:
    """A coupling's reverse: x_bar += L^T (map'(v) y_bar) in one kernel, v the map's argument the forward tapes.

    ValueError for a transfer between grids (a placement's tables move with its body, a
    derivative not built) and for a map without its derivative, or one that differs from
    the map's differences at the source's values. A source without a buffer (an fdm field,
    copied by the coupling) has its cotangent in `bars`, shaped as its copy.
    """

    def __init__(self, carry: _Carry, bars: Bars) -> None:
        coupling, x, target = carry.coupling, carry.values, carry.target
        name = f"Coupling({carry.output.name}, {coupling.target.name})"
        if isinstance(coupling.source, (Sampled, Spread)):
            raise ValueError(
                f"{name} transfers between grids: its reverse needs the placement's "
                f"tables differentiated in the body's displacement, not built"
            )
        map = coupling.map
        if map is not None and map.derivative is None:
            raise ValueError(f"{name} maps by {map.expression}, without its derivative")
        if map is not None:
            values = cp.zeros(1) if carry.rate else carry.owner.read(carry.output)
            _check_derivatives(
                map.expression, {"x": map.derivative}, {"x": values}, map.constants
            )
        self.carry = carry
        self.xbar, self.ybar = bars[carry.output], bars[coupling.target]
        self.x0bar = cp.zeros_like(x) if carry.rate else self.xbar

        # the forward's location change and components, its map's argument in the source's precision
        grid = carry.target_owner.grid
        change = _change(carry.output.location, coupling.target.location)
        points = math.prod(coupling.target.location.points(grid))
        components = target.size // points
        chars = (x.dtype.char, x.dtype.char)
        args = (carry.rate, components, grid.ndim)
        self.tape, self.taping = None, None
        if map is not None:
            self.tape = cp.empty(target.shape, x.dtype)
            self.taping = _kernel(*chars, change, *args, None)

        # the transposed kernel, one thread per source point
        key = None if map is None else (map.derivative, tuple(map.constants.items()))
        chars = (x.dtype.char, target.dtype.char)
        self.kernel = _reverse_kernel(*chars, change, *args, key)
        self.blocks = ((x.size + THREADS - 1) // THREADS,)
        self.tail = (carry.dt, np.int64(x.size), *carry.tail[1:])

    def forward(self) -> None:
        """The coupling, its map's argument taped."""
        carry = self.carry
        carry.run()
        if self.tape is not None:
            x = carry.values if carry.copy else carry.owner.read(carry.output)
            args = (x, carry.start if carry.rate else x, self.tape, carry.dt)
            self.taping(carry.blocks, (THREADS,), (*args, *carry.tail))

    def reverse(self) -> None:
        """The source's cotangent (and its start's, of a rate) from the target's, consumed."""
        v = self.xbar if self.tape is None else self.tape
        args = (self.ybar, v, self.xbar, self.x0bar, *self.tail)
        self.kernel(self.blocks, (THREADS,), args)
        self.ybar.fill(0)

    def restart(self) -> None:
        """A rate's start, a copy of the source when the step began: its cotangent into the source's."""
        self.xbar += self.x0bar
        self.x0bar.fill(0)


# -------------------------------------- schedules ------------------------------------
class _AdvanceBack:
    """The reverse of a member advanced after the couplings into it: the member's, then the couplings', backward."""

    def __init__(self, runner: _Advance, adjoint: "Adjoint") -> None:
        self.runner, self.member = runner, adjoint._reverses[id(runner.member)]
        self.into = [adjoint._transpose(c) for c in runner.into]

    def members(self) -> list[Member]:
        return [self.runner.member]

    def couple(self) -> None:
        for t in self.into:
            t.forward()

    def forward(self) -> None:
        self.couple()
        self.runner.advance()

    def uncouple(self) -> None:
        for t in reversed(self.into):
            t.reverse()

    def reverse(self, bars: Bars) -> None:
        self.member.advance(bars)
        self.uncouple()


class _TogetherBack:
    """The reverse of members advanced from the same state: their reverses, then every coupling's."""

    def __init__(self, runner: _Together, adjoint: "Adjoint") -> None:
        self.items = [_AdvanceBack(item, adjoint) for item in runner.items]

    def members(self) -> list[Member]:
        return [m for item in self.items for m in item.members()]

    def forward(self) -> None:
        for item in self.items:
            item.couple()
        for item in self.items:
            item.runner.advance()

    def reverse(self, bars: Bars) -> None:
        for item in reversed(self.items):
            item.member.advance(bars)
        for item in reversed(self.items):
            item.uncouple()


class _InOrderBack:
    """The reverse of items in order: theirs, last first."""

    def __init__(self, runner: _InOrder, adjoint: "Adjoint") -> None:
        self.items = [adjoint._back(item) for item in runner.items]

    def members(self) -> list[Member]:
        return [m for item in self.items for m in item.members()]

    def forward(self) -> None:
        for item in self.items:
            item.forward()

    def reverse(self, bars: Bars) -> None:
        for item in reversed(self.items):
            item.reverse(bars)


class _CycleBack:
    """The reverse of a subcycle: its runs last first, each recomputed from the members' state saved before it.

    The forward saves the state of the item's members before every run (on the host, not
    replayed), so a run's reverse reads the buffers that run left: a run more and as many
    states as runs, where recomputing each from the cycle's start would take runs^2 / 2.
    A run's members with a start start before it, and their reverses' `start` follows its
    reverse.
    """

    def __init__(self, runner: _Cycle, adjoint: "Adjoint") -> None:
        self.item = adjoint._back(runner.item)
        self.state = _State(self.item.members(), adjoint._reverses, ())
        self.saved = [self.state.empty() for _ in range(runner.steps)]
        self.runner = runner
        self.reverses = [adjoint._reverses[id(m)] for m in runner.starts]

    def members(self) -> list[Member]:
        return self.item.members()

    def run(self) -> None:
        """A run of the item, its members with a start started first, its maps' arguments taped."""
        self.runner.begin()
        self.item.forward()

    def forward(self) -> None:
        for saved in self.saved:
            self.state.save(saved)
            self.run()

    def reverse(self, bars: Bars) -> None:
        for saved in reversed(self.saved):
            self.state.restore(saved)
            self.run()
            self.item.reverse(bars)
            for r in reversed(self.reverses):
                r.start(bars)


class _RepeatBack:
    """The reverse of a fixed point at its converged state: the transposed pass repeated (the implicit function theorem).

    Each pass reverses the item on the cotangents the last left on the outputs it read
    from the pass before, so their sum over the passes, which the cotangents of what the
    passes read from outside the loop accumulate, is the transposed fixed point's; it stops
    once the largest left on the outputs of the loop's members has fallen below the
    criterion's tolerance relative to its peak (MaxChange's over max |x|), after
    `min_iterations` passes.
    """

    def __init__(self, runner: _Repeat, adjoint: "Adjoint") -> None:
        self.runner, self.item = runner, adjoint._back(runner.item)
        outputs = {
            id(port): port
            for m in self.item.members()
            for port in m.ports()
            if isinstance(port, Output) and port.array is not None
        }
        self.bars = [adjoint.bars[port] for port in outputs.values()]
        self.scratch = [cp.empty(bar.shape) for bar in self.bars]
        self.red = cp.empty(len(self.bars))

    def members(self) -> list[Member]:
        return self.item.members()

    def change(self) -> float:
        """max |cotangent| over the outputs of the loop's members, on the host."""
        for k, (bar, scratch) in enumerate(zip(self.bars, self.scratch)):
            cp.amax(cp.abs(bar, out=scratch), out=self.red[k, ...])
        return float(cp.asnumpy(self.red).max())

    def forward(self) -> None:
        self.runner.iterate(self.item.forward)

    def reverse(self, bars: Bars) -> None:
        runner, node = self.runner, self.runner.node
        values = runner.owner.read(runner.output)
        relative = node.until._relative(values, runner.work)
        peak = self.change()
        for k in range(1, node.max_iterations + 1):
            self.item.reverse(bars)
            change = self.change()
            peak = max(peak, change)
            if k >= node.min_iterations and (change == 0 or change <= relative * peak):
                return
        raise RuntimeError(
            f"the transposed fixed point of {runner.output.name} did not converge in "
            f"{node.max_iterations} passes"
        )


_Back = _AdvanceBack | _TogetherBack | _InOrderBack | _CycleBack | _RepeatBack
_BACKS = {
    _Advance: _AdvanceBack,
    _Together: _TogetherBack,
    _InOrder: _InOrderBack,
    _Cycle: _CycleBack,
    _Repeat: _RepeatBack,
}


class _Saved(NamedTuple):
    """A checkpoint: copies of the state buffers, the phases of the members' reverses, the runs of the subcycles."""

    arrays: list[cpt.NDArray]
    phases: list[int]
    runs: list[int]


class _State:
    """What a checkpoint saves of `members` and `cycles`, and restores, so a recompute replays the same launches.

    The members' `state` buffers (each once) and the phases of their reverses (the parity
    of an fdm lattice's pair), and the runs of the subcycles, which key the graphs they
    replay: a restored problem is the problem as saved, its graphs' phases and its
    members' buffers turned alike.
    """

    def __init__(
        self,
        members: Sequence[Member],
        reverses: Mapping[int, Reverse],
        cycles: Sequence[_Cycle],
    ) -> None:
        seen = {}
        for m in members:
            for a in m.state():
                seen.setdefault(id(a), a)
        self.arrays = list(seen.values())
        unique = {id(m): m for m in members}
        self.reverses = [reverses[k] for k in unique]
        self.cycles = list(cycles)

    def empty(self) -> _Saved:
        """A checkpoint to save into."""
        arrays = [cp.empty_like(a) for a in self.arrays]
        return _Saved(arrays, [0] * len(self.reverses), [0] * len(self.cycles))

    def save(self, saved: _Saved) -> None:
        for a, b in zip(self.arrays, saved.arrays):
            cp.copyto(b, a)
        saved.phases[:] = [r.phase() for r in self.reverses]
        saved.runs[:] = [c.t for c in self.cycles]

    def restore(self, saved: _Saved) -> None:
        for a, b in zip(saved.arrays, self.arrays):
            cp.copyto(b, a)
        for r, phase in zip(self.reverses, saved.phases):
            r.rewind(phase)
        for c, t in zip(self.cycles, saved.runs):
            c.t = t


# ---------------------------------------- adjoint ------------------------------------
def _unset(n: int) -> None:
    """No input set: the inputs as the driver left them."""


def _kept(n: int, bars: Bars) -> None:
    """The cotangents kept: they add up over the steps."""


class Drive(NamedTuple):
    """The inputs a driver sets before every step, set again before every step `Adjoint.run` takes, and their reverse.

    `forward(n)` sets the inputs of step n + 1, n the steps taken since the run began (0 to
    steps - 1, as `seed`'s n counts them after a step): the driver's own loop is
    `for n in range(steps): forward(n); problem.step()`. `reverse(n, bars)` follows the
    reverse of that step (n = steps - 1 down to 0): `bars[input]` then holds the cotangent
    of what `forward(n)` set, plus what the reverses of the later steps left there, which it
    takes into the driver's gradient through the derivative of `forward` and sets to 0. The
    default `reverse` keeps it, so the cotangents add up over the steps: `bars[input]` after
    the run is the gradient with respect to a value added to the input at every step.
    `Drive()` sets nothing.
    """

    forward: Callable[[int], None] = _unset
    reverse: Callable[[int, Bars], None] = _kept


class Adjoint:
    """The reverse of `problem`'s steps, compiled once: the gradient of an objective of the outputs after its steps.

    Every member (and every member a package joined) must give its `state` and `reverse`,
    every coupling's map its derivative; ValueError naming the first that does not, a
    coupling between grids, a member advanced at two nodes of a step (its reverse reads
    its buffers as its one node left them) and a `Subcycle` that reads a member advancing
    after it in the step (its reverse takes the runs again after that member advanced, so
    they would read its value after the step). The steps are `Coupled.step`'s, with the
    inputs a `Drive` sets before each; a driver's `sweep` is not replayed.
    """

    def __init__(self, problem: Coupled) -> None:
        members = (*problem._members, *problem._joined)
        for m in members:
            if type(m).reverse is Member.reverse or type(m).state is Member.state:
                raise ValueError(f"{type(m).__name__} has no reverse or names no state")
        self.problem, self.bars = problem, Bars(members)
        self._members = members

        # the members' reverses, the schedule's with the couplings' transposes in it
        self._reverses = {id(m): m.reverse() for m in members}
        self._transposes = {}
        self._program = self._back(problem._program)
        nodes = Counter(map(id, self._program.members()))
        twice = [type(m).__name__ for m in members if nodes[id(m)] > 1]
        if twice:
            raise ValueError(f"{twice} advance at more than one node of a step")

        # a subcycle's runs, taken again in its reverse, must read no member advanced after it
        order = [id(m) for m in problem._order]
        for cycle in problem._cycles:
            inside, _, carries, _ = cycle._contents
            later = set(order[max(order.index(id(m)) for m in inside) + 1 :])
            for c in carries:
                if id(c.owner) in later:
                    raise ValueError(
                        f"the Subcycle of {[type(m).__name__ for m in inside]} reads "
                        f"Coupling({c.output.name}, {c.coupling.target.name}) from "
                        f"{type(c.owner).__name__}, which advances after it in the step: "
                        f"its reverse would take the runs again from that member's value "
                        f"after the step"
                    )
        self._rates = [self._transposes[id(c)] for c in problem._rates]
        self._state = _State(members, self._reverses, problem._cycles)

    def run(
        self,
        steps: int,
        seed: Callable[[int, Bars], None],
        *,
        every: int | None = None,
        drive: Drive = Drive(),
    ) -> Bars:
        """`steps` steps forward from the current state, then their reverse; the problem left as it began, the inputs `drive` sets at their first step's.

        Args:
            steps: the steps, >= 1.
            seed: `seed(n, bars)` for n = steps, ..., 1 (counted from the run's start),
                while the members hold the state after step n: adds the objective's
                derivatives in the outputs after step n into `bars[output]`.
            every: steps between checkpoints of the members' `state`, by default
                ceil(sqrt(steps)): steps / every + every states held, each step taken
                three times forward and once backward.
            drive: `drive.forward(n)` before step n + 1 every time it is taken (n = 0,
                ..., steps - 1, as the driver's loop), `drive.reverse(n, bars)` right
                after its reverse: the inputs the driver sets each step and their
                cotangents (`Drive`).

        Returns:
            the cotangents, `self.bars`: the gradient in the inputs no coupling writes
            (but what `drive.reverse` takes) and in the outputs' values when the run
            began.
        """
        if not (isinstance(steps, int) and steps >= 1):
            raise ValueError(f"steps must be an integer >= 1, got {steps}")
        every = math.isqrt(steps - 1) + 1 if every is None else every
        if not (isinstance(every, int) and every >= 1):
            raise ValueError(f"every must be an integer >= 1, got {every}")
        if not isinstance(drive, Drive):
            raise ValueError(f"drive must be a Drive, got {drive}")

        # the checkpoints, and the states before the steps of a segment
        state, segments = self._state, range(0, steps, every)
        checkpoints = [state.empty() for _ in segments]
        befores = [state.empty() for _ in range(min(every, steps))]

        # forward, a checkpoint every `every` steps
        for n in range(steps):
            if n % every == 0:
                state.save(checkpoints[n // every])
            drive.forward(n)
            self.problem._step()

        # each segment from its checkpoint: the state before each step, then the steps reversed
        self.bars.zero()
        for r in self._reverses.values():
            r.zero()
        for first, checkpoint in reversed(list(zip(segments, checkpoints))):
            last = min(first + every, steps)
            state.restore(checkpoint)
            for n in range(first, last):
                state.save(befores[n - first])
                if n < last - 1:
                    drive.forward(n)
                    self.problem._step()

            # its steps last first, each recomputed with its maps' arguments, then reversed
            for n in reversed(range(first, last)):
                state.restore(befores[n - first])
                drive.forward(n)
                self._forward()
                seed(n + 1, self.bars)
                self._reverse()
                drive.reverse(n, self.bars)
        state.restore(checkpoints[0])
        return self.bars

    def _forward(self) -> None:
        """One step as `Coupled.step` takes it, the maps' arguments taped."""
        self.problem._begin()
        self._program.forward()

    def _reverse(self) -> None:
        """The reverse of `_forward`, on the cotangents after it."""
        self._program.reverse(self.bars)
        for t in reversed(self._rates):
            t.restart()
        for m in reversed(self._members):
            self._reverses[id(m)].start(self.bars)

    def _back(self, runner: _Runner) -> "_Back":
        return _BACKS[type(runner)](runner, self)

    def _transpose(self, carry: _Carry) -> _Transpose:
        transpose = _Transpose(carry, self.bars)
        self._transposes[id(carry)] = transpose
        return transpose
