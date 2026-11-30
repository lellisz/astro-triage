"""Overview verdict paragraph: one expected text per class verdict x underpowered case."""

from __future__ import annotations

import re

import pytest

from astro_triage.web_export import web_text
from astro_triage.web_export.types import est

LABEL = {"QSO": "Quasar", "GALAXY": "Galáxia"}
DIFF = {"win": 0.05, "tie": 0.001, "worse": -0.05, "n/a": None}
RULE = (
    "Uma rede só vence o LightGBM se for melhor em quasar e também em galáxia; "
    "o veredito é do par (rede contra LightGBM), não de cada classe."
)
NO_WIN = "Resultado: nenhuma rede venceu o LightGBM no par."
ONLY_QSO = "MLP foi melhor só em quasar, o que não basta para vencer o par."
GAL_UNDECIDED = "Em galáxia, os dados não bastam para decidir."
QSO_WIN = "Em quasar: MLP, melhor que o LightGBM (+5,00 p.p.)."


def _cell(cls: str, state: str, underpowered: bool, net: str = "MLP") -> dict:
    d = DIFF[state]
    ci = (None, None) if d is None else (d - 0.01, d + 0.01)
    return {
        "cls": cls,
        "cls_label": LABEL[cls],
        "net": net,
        "state": state,
        "diff": est(d, *ci, kind="pp", signed=True),
        "underpowered": underpowered,
    }


def _pairs(grid: list[dict]) -> list[dict]:
    nets = dict.fromkeys(g["net"] for g in grid)
    return [
        {
            "net": n,
            "verdict": "win"
            if all(g["state"] == "win" for g in grid if g["net"] == n)
            else "tie",
        }
        for n in nets
    ]


def _text(qso: tuple[str, bool], gal: tuple[str, bool]) -> str:
    grid = [_cell("QSO", *qso), _cell("GALAXY", *gal)]
    return web_text.verdict_paragraph(grid, _pairs(grid))


QSO_CASES = {
    ("win", False): f"{RULE} {QSO_WIN} {GAL_UNDECIDED} {ONLY_QSO} {NO_WIN}",
    ("win", True): f"{RULE} {QSO_WIN} {GAL_UNDECIDED} {ONLY_QSO} {NO_WIN}",
    ("tie", False): (
        f"{RULE} Em quasar: MLP, sem diferença detectável (+0,10 p.p.). "
        f"{GAL_UNDECIDED} {NO_WIN}"
    ),
    ("tie", True): (
        f"{RULE} Em quasar: MLP, sem diferença detectável, mas os dados não bastam para "
        f"decidir (+0,10 p.p.). {GAL_UNDECIDED} {NO_WIN}"
    ),
    ("worse", False): (
        f"{RULE} Em quasar: MLP, pior (descritivo) (−5,00 p.p.). {GAL_UNDECIDED} {NO_WIN}"
    ),
    ("worse", True): (
        f"{RULE} Em quasar: MLP, pior (descritivo) (−5,00 p.p.). {GAL_UNDECIDED} {NO_WIN}"
    ),
    ("n/a", False): (
        f"{RULE} Em quasar: MLP, sem resultado, poucos objetos para relatar. "
        f"{GAL_UNDECIDED} {NO_WIN}"
    ),
    ("n/a", True): (
        f"{RULE} Em quasar: MLP, sem resultado, poucos objetos para relatar. "
        f"{GAL_UNDECIDED} {NO_WIN}"
    ),
}

GAL_CASES = {
    ("win", False): (
        f"{RULE} {QSO_WIN} Em galáxia: MLP, melhor que o LightGBM (+5,00 p.p.). "
        "Resultado: MLP vence o LightGBM no par."
    ),
    ("win", True): (
        f"{RULE} {QSO_WIN} Em galáxia: MLP, melhor que o LightGBM (+5,00 p.p.). "
        "Resultado: MLP vence o LightGBM no par."
    ),
    ("tie", False): (
        f"{RULE} {QSO_WIN} Em galáxia: MLP, sem diferença detectável (+0,10 p.p.). "
        f"{ONLY_QSO} {NO_WIN}"
    ),
    ("tie", True): f"{RULE} {QSO_WIN} {GAL_UNDECIDED} {ONLY_QSO} {NO_WIN}",
    ("worse", False): (
        f"{RULE} {QSO_WIN} Em galáxia: MLP, pior (descritivo) (−5,00 p.p.). "
        f"{ONLY_QSO} {NO_WIN}"
    ),
    ("worse", True): (
        f"{RULE} {QSO_WIN} Em galáxia: MLP, pior (descritivo) (−5,00 p.p.). "
        f"{ONLY_QSO} {NO_WIN}"
    ),
    ("n/a", False): (
        f"{RULE} {QSO_WIN} Em galáxia: MLP, sem resultado, poucos objetos para relatar. "
        f"{ONLY_QSO} {NO_WIN}"
    ),
    ("n/a", True): (
        f"{RULE} {QSO_WIN} Em galáxia: MLP, sem resultado, poucos objetos para relatar. "
        f"{ONLY_QSO} {NO_WIN}"
    ),
}


@pytest.mark.parametrize(("case", "expected"), QSO_CASES.items(), ids=str)
def test_quasar_verdict_table(case, expected) -> None:
    # Galaxy held at the realistic case: a tie without power.
    assert _text(case, ("tie", True)) == expected


@pytest.mark.parametrize(("case", "expected"), GAL_CASES.items(), ids=str)
def test_galaxy_verdict_table(case, expected) -> None:
    assert _text(("win", False), case) == expected


@pytest.mark.parametrize("table", [QSO_CASES, GAL_CASES], ids=["quasar", "galaxia"])
@pytest.mark.parametrize("underpowered", [False, True])
def test_changing_the_verdict_changes_the_text(table, underpowered) -> None:
    texts = {table[(s, underpowered)] for s in DIFF}
    assert len(texts) == len(DIFF)


def test_descriptive_never_reads_as_a_win() -> None:
    for table in (QSO_CASES, GAL_CASES):
        for (state, _), text in table.items():
            if state != "worse":
                continue
            sentence = next(s for s in text.split(". ") if "(descritivo)" in s)
            assert "melhor" not in sentence and "vence" not in sentence
            assert text.endswith(NO_WIN)


def test_each_network_gets_its_quasar_difference() -> None:
    grid = [
        _cell("QSO", "win", False, "MLP"),
        _cell("QSO", "tie", True, "FTT"),
        _cell("GALAXY", "tie", True, "MLP"),
        _cell("GALAXY", "tie", True, "FTT"),
    ]
    text = web_text.verdict_paragraph(grid, _pairs(grid))
    assert (
        "Em quasar: MLP, melhor que o LightGBM (+5,00 p.p.); FTT, sem diferença detectável, "
        "mas os dados não bastam para decidir (+0,10 p.p.)." in text
    )
    assert GAL_UNDECIDED in text
    numbers = re.findall(r"[+−-]?\d[\d.,]*\d", text)
    assert set(numbers) <= {"+5,00", "+0,10"}


def test_a_galaxy_cell_with_power_lists_the_networks() -> None:
    grid = [
        _cell("QSO", "win", False, "MLP"),
        _cell("QSO", "win", False, "FTT"),
        _cell("GALAXY", "tie", True, "MLP"),
        _cell("GALAXY", "tie", False, "FTT"),
    ]
    text = web_text.verdict_paragraph(grid, _pairs(grid))
    assert (
        "Em galáxia: MLP, sem diferença detectável, mas os dados não bastam para decidir "
        "(+0,10 p.p.); FTT, sem diferença detectável (+0,10 p.p.)." in text
    )
    assert "MLP foi melhor só em quasar" in text and "FTT foi melhor só em quasar" in text


def test_two_winners_take_the_plural() -> None:
    grid = [_cell(c, "win", False, n) for c in ("QSO", "GALAXY") for n in ("MLP", "FTT")]
    text = web_text.verdict_paragraph(grid, _pairs(grid))
    assert text.endswith("Resultado: MLP e FTT vencem o LightGBM no par.")


def test_empty_grid_or_pairs_give_no_paragraph() -> None:
    assert web_text.verdict_paragraph([], [{"net": "MLP", "verdict": "tie"}]) == ""
    assert web_text.verdict_paragraph([_cell("QSO", "win", False)], []) == ""
