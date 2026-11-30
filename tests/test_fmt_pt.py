"""The single pt-BR formatter ``pt``/``pt_range``: one case per row of the handoff table (section 2).

Inputs for ``pct``, ``pp`` and ``level`` are fractions (see the ``pt`` docstring), so the
handoff's percentage-unit examples appear here divided by 100.
"""

from __future__ import annotations

import math

import pytest

from astro_triage.dashboard.fmt import pt, pt_range

MINUS = "−"


# One entry per row of the handoff table, plus the required extras.
HANDOFF_TABLE = [
    # Porcentagem >= 1%: 1 casa
    pytest.param(0.9637, "pct", None, "96,4%", id="pct-ge-1-one-decimal"),
    # Porcentagem < 1% e != 0: 2 casas
    pytest.param(0.009016, "pct", None, "0,90%", id="pct-lt-1-two-decimals"),
    pytest.param(0.0013, "pct", None, "0,13%", id="pct-lt-1-two-decimals-b"),
    # Zero: 1 casa, nunca 0,00%
    pytest.param(0, "pct", None, "0,0%", id="pct-zero"),
    pytest.param(0.0, "pct", 2, "0,0%", id="pct-zero-dec2-still-one-decimal"),
    # Precisão de origem em 2 casas: dec=2
    pytest.param(0.0470, "pct", 2, "4,70%", id="pct-dec2-keeps-trailing-zero"),
    # Diferença: sinal explícito, sufixo p.p., menos tipográfico
    pytest.param(-0.0014, "pp", None, f"{MINUS}0,14 p.p.", id="pp-negative-u2212"),
    pytest.param(0.0014, "pp", None, "+0,14 p.p.", id="pp-positive-plus"),
    # Completude/limiar: sempre em %
    pytest.param(0.80, "level", None, "80%", id="level-80"),
    # Contagem: separador de milhar
    pytest.param(292556, "count", None, "292.556", id="count-thousands"),
    # Coordenada: normalizar -0
    pytest.param(-0.0, "coord", None, "0°", id="coord-negative-zero"),
    # Extras
    pytest.param(1.0, "pct", None, "100,0%", id="pct-100"),
    pytest.param(-0.05, "pct", None, f"{MINUS}5,0%", id="pct-negative-u2212"),
    pytest.param(-0.004, "pct", None, f"{MINUS}0,40%", id="pct-small-negative-two-decimals"),
]


@pytest.mark.parametrize(("x", "kind", "dec", "expected"), HANDOFF_TABLE)
def test_pt_handoff_table(x, kind, dec, expected):
    assert pt(x, kind, dec=dec) == expected


def test_pt_range_uses_a_not_hyphen():
    out = pt_range(0.015, 0.017, "pct")
    assert out == "1,5% a 1,7%"
    assert "-" not in out and "–" not in out


def test_pt_range_with_point():
    assert pt_range(0.015, 0.017, "pct", point=0.016) == "1,5% a 1,7%"


def test_pt_range_point_sets_decimals_for_both_ends():
    # D-13: ends 0.0088 and 0.0105 around point 0.010 -> one decimal on both ends.
    assert pt_range(0.0088, 0.0105, "pct", point=0.010) == "0,9% a 1,1%"
    # Without point, the end needing more decimals wins.
    assert pt_range(0.0088, 0.0105, "pct") == "0,88% a 1,05%"


def test_pt_range_missing_end_is_na():
    assert pt_range(None, 0.017, "pct") == "n/a"
    assert pt_range(0.015, float("nan"), "pct") == "n/a"


@pytest.mark.parametrize("bad", [None, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("kind", ["pct", "pp", "level", "count", "coord", "num"])
def test_pt_missing_is_na(bad, kind):
    assert pt(bad, kind) == "n/a"


@pytest.mark.parametrize(
    ("x", "kind", "expected"),
    [
        pytest.param(-0.000001, "pp", "0,00 p.p.", id="pp-tiny-negative"),
        pytest.param(0.000001, "pp", "0,00 p.p.", id="pp-tiny-positive"),
        pytest.param(-0.000001, "pct", "0,0%", id="pct-tiny-negative"),
        pytest.param(-0.4, "coord", "0°", id="coord-rounds-to-zero"),
    ],
)
def test_rounded_zero_has_no_sign(x, kind, expected):
    out = pt(x, kind)
    assert out == expected
    assert MINUS not in out and "-" not in out


def test_minus_is_never_ascii_hyphen():
    for x, kind in [(-0.05, "pct"), (-0.0014, "pp"), (-12.0, "coord"), (-1.5, "num"), (-1234, "count")]:
        out = pt(x, kind)
        assert out.startswith(MINUS), out
        assert "-" not in out, out


def test_count_rounds_and_negative():
    assert pt(1234567.6, "count") == "1.234.568"
    assert pt(-1234, "count") == f"{MINUS}1.234"
    assert pt(0, "count") == "0"


def test_level_minimal_decimals():
    assert pt(0.95, "level") == "95%"
    assert pt(0.955, "level") == "95,5%"
    assert pt(1.0, "level") == "100%"


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        pt(0.5, "percent")
    with pytest.raises(ValueError):
        pt_range(0.1, 0.2, "percent")


@pytest.mark.parametrize("b", [True, False])
def test_bool_raises(b):
    with pytest.raises(TypeError):
        pt(b, "pct")


def test_count_with_dec_raises():
    with pytest.raises(ValueError):
        pt(10, "count", dec=1)


def test_negative_dec_raises():
    with pytest.raises(ValueError):
        pt(0.5, "pct", dec=-1)
