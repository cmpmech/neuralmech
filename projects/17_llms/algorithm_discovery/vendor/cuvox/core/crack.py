from typing import NamedTuple


class Crack(NamedTuple):
    """The coefficients of the damage equation `2 (1 - d) H = linear d + threshold - gradient lap(d)`."""

    gradient: float  # of -lap(d)
    linear: float  # of d
    threshold: float  # 2 H below it leaves intact material intact


def _checked(toughness: float, length: float, h: float) -> None:
    """Raise unless `toughness` and `length` are > 0 and `h` >= 0."""
    if not (toughness > 0 and length > 0 and h >= 0):
        raise ValueError(
            f"toughness and length must be > 0, h >= 0: {toughness}, {length}, {h}"
        )


def at2(toughness: float, length: float, *, h: float = 0.0) -> Crack:
    """AT2, crack energy `G_c (d^2 / l + l |grad d|^2) / 2`: damage from the first strain on.

    `h` > 0 divides G_c by 1 + h / (2 l): nodal damage on elements of edge h breaks a band
    one element wider, which adds that factor (docs/fem/fracture.md).
    """
    _checked(toughness, length, h)
    gc = toughness / (1 + h / (2 * length))
    return Crack(gc * length, gc / length, 0.0)


def at1(toughness: float, length: float, *, h: float = 0.0) -> Crack:
    """AT1, crack energy `3 G_c (d / l + l |grad d|^2) / 8`: intact until 2 H reaches `3 G_c / (8 l)`.

    `h` > 0 divides G_c by 1 + 3 h / (8 l), as `at2`.
    """
    _checked(toughness, length, h)
    gc = toughness / (1 + 3 * h / (8 * length))
    return Crack(0.75 * gc * length, 0.0, 0.375 * gc / length)
