"""Typed inputs of the kit components (no Streamlit, no HTML)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from astro_triage.dashboard.lang import tr

NA_WORD = "n/a"


class KitInputError(ValueError):
    """An input the kit refuses to draw (missing interval, non-finite number)."""


def _finite(name: str, x: float | None) -> None:
    if x is not None and not math.isfinite(x):
        raise KitInputError(f"{name} {tr('deve ser finito', 'must be finite')}")


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    def __post_init__(self) -> None:
        _finite("lo", self.lo)
        _finite("hi", self.hi)
        if self.lo > self.hi:
            raise KitInputError(tr("o intervalo exige lo <= hi", "the interval requires lo <= hi"))


@dataclass(frozen=True)
class Value:
    """A point with its interval; ``point=None`` means n/a and carries no interval."""

    point: float | None
    ci: Interval | None

    def __post_init__(self) -> None:
        _finite("point", self.point)
        if self.point is None and self.ci is not None:
            raise KitInputError(tr("valor n/a não pode trazer intervalo", "an n/a value cannot carry an interval"))
        if (
            self.point is not None
            and self.ci is not None
            and not self.ci.lo <= self.point <= self.ci.hi
        ):
            raise KitInputError(tr("o ponto deve ficar dentro do intervalo", "the point must lie inside the interval"))


@dataclass(frozen=True)
class BarRow:
    label: str
    value: Value
    selected: bool = False
    note: str | None = None


@dataclass(frozen=True)
class Verdict:
    """``word`` comes from the caller; this module never writes verdict text."""

    word: str
    d: float | None
    ci: Interval | None
    delta: float | None

    def __post_init__(self) -> None:
        _finite("d", self.d)
        _finite("delta", self.delta)
        if self.delta is not None and self.delta < 0:
            raise KitInputError(tr("delta deve ser não negativo", "delta must not be negative"))
        if self.word != NA_WORD and (self.ci is None or self.delta is None):
            raise KitInputError(tr("veredito exige intervalo e delta", "a verdict requires an interval and delta"))
