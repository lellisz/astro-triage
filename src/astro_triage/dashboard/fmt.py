"""pt-BR number formatting helpers for the dashboard."""

from __future__ import annotations

import math
from typing import Literal

CI_LEVEL = 0.95

Kind = Literal["pct", "pp", "level", "count", "coord", "num"]
NA_TEXT = "n/a"
MINUS = "−"
PP_SUFFIX = " p.p."
_KINDS = ("pct", "pp", "level", "count", "coord", "num")
_DEFAULT_DEC = {"pp": 2, "coord": 0, "num": 3}
_FRACTION_KINDS = ("pct", "pp", "level")


def pt_ci_label() -> str:
    return f"IC {CI_LEVEL * 100:.0f}%"


def pt_int(n: float) -> str:
    return f"{int(n):,}".replace(",", ".")


def pt_pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}".replace(".", ",") + "%"


def pt_g(x: float) -> str:
    return f"{x:g}".replace(".", ",")


def pt_num(x: float, digits: int = 3, signed: bool = False) -> str:
    return f"{x:{'+' if signed else ''}.{digits}f}".replace(".", ",")


def pt_pct_interval(point: float, lo: float, hi: float, digits: int = 1) -> str:
    return f"{pt_pct(point, digits)} ({pt_ci_label()}: {pt_pct(lo, digits)} a {pt_pct(hi, digits)})"


def pt_interval(
    point: float, lo: float, hi: float, mark: str, signed: bool = False
) -> str:
    if mark:
        return mark
    return (
        f"{pt_num(point, 3, signed)} ({pt_ci_label()}: {pt_num(lo, 3, signed)} a "
        f"{pt_num(hi, 3, signed)})"
    )


def _finite(x: float | None) -> float | None:
    if isinstance(x, bool):
        raise TypeError("pt: valor bool não é número")
    if x is None or not math.isfinite(x):
        return None
    return float(x)


def _shown(x: float, kind: Kind) -> float:
    return x * 100 if kind in _FRACTION_KINDS else x


def _decimals(x: float, kind: Kind, dec: int | None) -> int:
    if dec is not None:
        if kind == "count":
            raise ValueError("pt: kind 'count' não aceita dec")
        if dec < 0:
            raise ValueError(f"pt: dec deve ser >= 0, recebido {dec}")
        return dec
    if kind == "pct":
        v = _shown(x, kind)
        return 1 if v == 0 or abs(v) >= 1 else 2
    if kind == "level":
        v = round(_shown(x, kind), 2)
        if v == round(v):
            return 0
        return 1 if v == round(v, 1) else 2
    if kind == "count":
        return 0
    return _DEFAULT_DEC[kind]


def _digits(v: float, d: int) -> str:
    return f"{abs(v):.{d}f}".replace(".", ",")


def _is_zero(v: float, d: int) -> bool:
    return float(f"{abs(v):.{d}f}") == 0


def _render(x: float, kind: Kind, d: int) -> str:
    if kind == "count":
        n = round(x)
        body = f"{abs(n):,}".replace(",", ".")
        return f"{MINUS if n < 0 else ''}{body}"
    v = _shown(x, kind)
    # The handoff forbids "0,00%": a percentage that rounds to zero keeps one decimal.
    if kind == "pct" and _is_zero(v, d):
        d = min(d, 1)
    zero = _is_zero(v, d)
    neg = MINUS if v < 0 and not zero else ""
    body = _digits(v, d)
    if kind == "pp":
        sign = "" if zero else MINUS if v < 0 else "+"
        return f"{sign}{body}{PP_SUFFIX}"
    if kind in ("pct", "level"):
        return f"{neg}{body}%"
    if kind == "coord":
        return f"{neg}{body}°"
    return f"{neg}{body}"


def pt(x: float | None, kind: Kind, *, dec: int | None = None) -> str:
    """Format one number for display in pt-BR; the single formatter of the redesign.

    Input convention per ``kind``: the same units ``pt_pct``, ``web_export.types._format``
    and ``figures.canvas.pt_pct`` already receive, so callers swap without rescaling.

    - ``pct``: a fraction (0.9637 -> "96,4%"). 1 decimal when the percentage is >= 1 or
      zero, 2 decimals when it is between 0 and 1 (0.009016 -> "0,90%"); a value that
      rounds to zero prints "0,0%".
    - ``pp``: a paired difference as a fraction, as the artifact delivers it to
      ``types.est(kind="pp")`` (0.0014 -> "+0,14 p.p."); explicit sign, U+2212 for minus,
      " p.p." suffix, 2 decimals by default (``types.PP_DIGITS``); a value that rounds to
      zero prints without sign.
    - ``level``: a fraction (completeness, threshold); 0.80 -> "80%", with the fewest
      decimals (0 to 2) that keep the value.
    - ``count``: rounded to an integer, "." as thousands separator; ``dec`` is refused.
    - ``coord``: degrees, 0 decimals by default; -0 prints "0°".
    - ``num``: plain number, 3 decimals by default (as ``pt_num``).

    ``dec`` forces the number of decimals (except for a zero percentage, see above).
    None, NaN and infinities give "n/a". Negatives use U+2212. The function only
    formats what it receives: it never adds digits the caller did not pass.
    """
    if kind not in _KINDS:
        raise ValueError(f"pt: kind desconhecido: {kind}")
    v = _finite(x)
    if v is None:
        return NA_TEXT
    return _render(v, kind, _decimals(v, kind, dec))


def pt_range(
    a: float | None,
    b: float | None,
    kind: Kind,
    dec: int | None = None,
    *,
    point: float | None = None,
) -> str:
    """Interval "a a b" (no hyphen), both ends with the same number of decimals.

    The decimals come from ``dec`` if given, else from the point estimate ``point``
    (decision D-13: ends 0.0088 and 0.0105 around a point of 0.010 print "0,9% a 1,1%"),
    else from the end that needs more of them. Any missing end gives "n/a".
    """
    if kind not in _KINDS:
        raise ValueError(f"pt: kind desconhecido: {kind}")
    lo, hi = _finite(a), _finite(b)
    if lo is None or hi is None:
        return NA_TEXT
    p = _finite(point)
    if dec is not None or kind == "count":
        d = dec
    elif p is not None:
        d = _decimals(p, kind, None)
    else:
        d = max(_decimals(lo, kind, None), _decimals(hi, kind, None))
    return f"{pt(lo, kind, dec=d)} a {pt(hi, kind, dec=d)}"
