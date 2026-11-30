"""The figure palette (figures/canvas.py) equals the design tokens of web/styles/tokens.css.

The figures are SVG drawn by matplotlib, so they cannot read the CSS variables; this test is
the only link between the two. It reads the token file as text and compares hex by hex.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from astro_triage.web_export.figures import canvas

ROOT = Path(__file__).resolve().parents[1]
TOKENS = ROOT / "web" / "styles" / "tokens.css"
DECL = re.compile(r"^\s*--([a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;", re.MULTILINE)

# canvas constant -> CSS custom property it must equal
PAIRS = {
    "SURFACE": "surface",
    "TEXT": "text",
    "TEXT2": "text-2",
    "TEXT3": "text-3",
    "AXIS": "axis",
    "GRID": "gridline",
    "ACCENT": "accent",
}
SERIES_TOKENS = ("chart-1", "chart-2", "chart-3")


def _tokens(css: str) -> dict[str, str]:
    return {name: value.lower() for name, value in DECL.findall(css)}


def _mismatches(css: str, palette: dict[str, object]) -> list[str]:
    tokens = _tokens(css)
    wanted = [(const, palette[const], token) for const, token in PAIRS.items()]
    wanted += [
        (f"SERIES[{i}]", palette["SERIES"][i], token)
        for i, token in enumerate(SERIES_TOKENS)
    ]
    out = []
    for const, value, token in wanted:
        css_value = tokens.get(token)
        if css_value is None or str(value).lower() != css_value:
            out.append(f"{const}={value} != --{token}={css_value}")
    return out


def _palette() -> dict[str, object]:
    return {name: getattr(canvas, name) for name in (*PAIRS, "SERIES")}


def test_canvas_palette_equals_the_design_tokens():
    assert _mismatches(TOKENS.read_text(encoding="utf-8"), _palette()) == []


def test_handoff_values_of_the_redesign():
    assert (canvas.ACCENT, canvas.TEXT, canvas.TEXT2, canvas.GRID) == (
        "#8fb8e8",
        "#ededed",
        "#a3a3a3",
        "#2a2a2a",
    )


@pytest.mark.parametrize("token", [*PAIRS.values(), *SERIES_TOKENS])
def test_a_changed_token_is_detected(token):
    css = TOKENS.read_text(encoding="utf-8")
    mutated, n = re.subn(
        rf"(--{re.escape(token)}\s*:\s*)#[0-9a-fA-F]{{6}}", r"\g<1>#123456", css
    )
    assert n == 1
    assert _mismatches(mutated, _palette())


def test_a_changed_constant_is_detected():
    palette = {**_palette(), "ACCENT": "#6db3ff"}
    assert _mismatches(TOKENS.read_text(encoding="utf-8"), palette)


def test_a_missing_token_is_detected():
    css = re.sub(
        r"^\s*--accent\s*:.*$", "", TOKENS.read_text(encoding="utf-8"), flags=re.MULTILINE
    )
    assert _mismatches(css, _palette())
