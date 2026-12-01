"""B12: phase B text rules of the web export (protocol states, purity cards, p.p. margin).

Each test pins the exact text a mutation in ``web_text``, ``pages`` or ``fmt`` would change.
"""

from __future__ import annotations

import math
import re
from types import SimpleNamespace

import pytest

from astro_triage.dashboard import compare_model as CM
from astro_triage.dashboard import constants, fmt
from astro_triage.dashboard import verdict_rule as VR
from astro_triage.web_export import pages, web_text

# "antes", "depois", "já", "ainda" + a date: any order in time (B-03: the artifact only says
# whether the freeze exists). "ainda não aceito" is a state, not an order, and is allowed.
_TEMPORAL = re.compile(
    r"\b(antes|depois|após|quando|em \d{4}|\d{4}-\d{2}-\d{2}|congelad[ao] antes|já)\b",
    re.IGNORECASE,
)

_STATE = {
    "Accepted": "aceito",
    "Proposed": "proposto, ainda não aceito",
    None: "situação não disponível",
    "Superseded": "situação não disponível",
}


@pytest.mark.parametrize("freeze", [True, False])
@pytest.mark.parametrize("status", list(_STATE))
def test_protocol_state_text_every_status_and_freeze(status, freeze) -> None:
    got = web_text.protocol_state_text(status, freeze)
    validation = (
        "Validação: congelada." if freeze else "Validação: não consta como congelada."
    )
    assert got == f"Protocolo da comparação: {_STATE[status]}. {validation}"
    assert not _TEMPORAL.search(got), got
    if status not in ("Proposed",):
        assert "proposto" not in got


@pytest.mark.parametrize("status", [None, "Superseded", ""])
def test_headline_protocol_text_unknown_is_not_available(status) -> None:
    got = web_text.headline_protocol_text(status)
    assert (
        got
        == "Protocolo da comparação: situação não disponível; o resultado é provisório."
    )
    assert "proposto" not in got and "aceito" not in got


def test_headline_protocol_text_known_states() -> None:
    assert web_text.headline_protocol_text("Accepted") == (
        "Protocolo da comparação: aceito; o resultado é provisório."
    )
    assert web_text.headline_protocol_text("Proposed") == (
        "Protocolo da comparação: proposto, ainda não aceito; o resultado é provisório."
    )


# ---- purity cards (D-10, D-19) -------------------------------------------------------------

_NAMES = {"sky": "S", "fixed_test": "T", "fixed_val": "V"}
_FIXED = "um corte fixo, o mesmo em que as redes neurais foram comparadas ao LightGBM"
_SAID = {
    "sky": "“S” é a da regra entregue no conjunto de teste, com o prior P2 do céu.",
    "fixed_test": f"“T” usa {_FIXED}, e vale a mediana das sementes.",
    "fixed_val_alone": f"“V” usa {_FIXED}, no conjunto de validação, não no de teste.",
    "fixed_val_after_test": "“V” usa esse mesmo corte no conjunto de validação, não no de teste.",
}


@pytest.mark.parametrize(
    ("keys", "title", "why_title", "said"),
    [
        (["sky"], "Pureza de quasar", None, None),
        (
            ["sky", "fixed_test"],
            "Duas purezas de quasar",
            "Por que dois números",
            ["sky", "fixed_test"],
        ),
        (
            ["sky", "fixed_val"],
            "Duas purezas de quasar",
            "Por que dois números",
            ["sky", "fixed_val_alone"],
        ),
        (
            ["fixed_test", "fixed_val"],
            "Duas purezas de quasar",
            "Por que dois números",
            ["fixed_test", "fixed_val_after_test"],
        ),
        (
            ["sky", "fixed_test", "fixed_val"],
            "Três purezas de quasar",
            "Por que três números",
            ["sky", "fixed_test", "fixed_val_after_test"],
        ),
    ],
)
def test_purities_text_each_card_combination(keys, title, why_title, said) -> None:
    got = web_text.purities_text(_NAMES, "P2", keys)
    assert got["title"] == title
    assert got["why_title"] == why_title
    if said is None:
        assert got["why_text"] is None
        return
    word = "duas" if len(keys) == 2 else "três"
    assert got["why_text"] == " ".join(
        [f"As {word} purezas medem coisas diferentes e não precisam coincidir."]
        + [_SAID[k] for k in said]
    )
    # only the cards shown are named
    for k, name in _NAMES.items():
        assert (f"“{name}”" in got["why_text"]) == (k in keys)


_SKY_PURITY = {"text": "12,0%", "value": 0.12, "ci_text": "IC 95%: 10,0% a 14,0%"}
_VAL = {
    "purity": {"text": "33,0%", "value": 0.33, "ci_text": ""},
    "completeness": {"text": "80%", "value": 0.8},
    "prior": "P2",
}
_MODEL = SimpleNamespace(
    purity=[(CM.REFERENCE_SYSTEM, 0.3, 0.4, 0.5)], level=0.8, prior="P2"
)
_NA_ROW = {"purity": {"text": fmt.NA_TEXT, "value": None, "ci_text": ""}, "prior": "P2"}


@pytest.mark.parametrize(
    ("sky", "model", "val", "keys"),
    [
        (True, None, None, ["sky"]),
        (True, _MODEL, None, ["sky", "fixed_test"]),
        (True, None, _VAL, ["sky", "fixed_val"]),
        (False, _MODEL, _VAL, ["fixed_test", "fixed_val"]),
        (True, _MODEL, _VAL, ["sky", "fixed_test", "fixed_val"]),
        # a validation purity that is n/a is left out, never shown as a zero card
        (True, _MODEL, {**_VAL, "purity": _NA_ROW["purity"]}, ["sky", "fixed_test"]),
    ],
)
def test_purity_cards_combinations_and_validation_source(
    monkeypatch, sky, model, val, keys
):
    row = {"purity": _SKY_PURITY, "prior": "P2"} if sky else _NA_ROW
    monkeypatch.setattr(pages, "_shipped_row", lambda rows: row)
    cards = pages._purity_cards(model, [], val)
    names = constants.purity_names(VR.RULE_COMPLETENESS)
    assert [c["key"] for c in cards] == keys
    assert [c["name"] for c in cards] == [names[k] for k in keys]
    by = {c["key"]: c for c in cards}
    if "sky" in by:
        assert by["sky"]["value"] == _SKY_PURITY
        assert by["sky"]["source"] == f"teste · {_SKY_PURITY['ci_text']}"
    if "fixed_test" in by:
        assert by["fixed_test"]["value"]["text"] == "40,00%"
        assert "mediana de 5 sementes" in by["fixed_test"]["source"]
    if "fixed_val" in by:
        assert by["fixed_val"]["value"] == _VAL["purity"]
        assert by["fixed_val"]["source"] == "validação · sem IC"
        assert "mediana" not in by["fixed_val"]["source"]


# ---- fmt.pt_margin ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("x", "want"),
    [
        (0.0005, "0,05 p.p."),
        (-0.0005, "0,05 p.p."),
        (-0.0234, "2,34 p.p."),
        (None, "n/a"),
        (math.nan, "n/a"),
        (math.inf, "n/a"),
    ],
)
def test_pt_margin_negative_none_nan(x, want) -> None:
    got = fmt.pt_margin(x)
    assert got == want
    assert not got.startswith(("-", "−", "+"))
