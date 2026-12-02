"""Answer sentence and notes of the overview page, built from templates and the model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from astro_triage.dashboard import fmt
from astro_triage.dashboard.html_system import NA, between_text
from astro_triage.dashboard.kit_types import Value
from astro_triage.dashboard.lang import tr
from astro_triage.dashboard.overview_model import OverviewModel
from astro_triage.dashboard.ui_state import UiState, rule_labels

ACCURACY_NOTE: Final = "acerto alto não garante pureza alta de quasar"
ACCURACY_NOTE_EN: Final = "high accuracy does not guarantee high quasar purity"
PARTIAL_TAG: Final = "parcial"
PARTIAL_TAG_EN: Final = "partial"
CARD_TITLES: Final[Mapping[str, str]] = {
    "purity": "Pureza de quasar",
    "completeness": "Completude de quasar",
    "accuracy": "Acerto geral",
}
CARD_DEFS: Final[Mapping[str, str]] = {
    "purity": "Entre os objetos que o modelo chama de quasar, a fração que é quasar.",
    "completeness": "Entre os quasares do teste, a fração que o modelo chama de quasar.",
    "accuracy": "Fração dos objetos de teste cuja classe prevista é a classe verdadeira.",
}


def _phrase(name: str, value: Value) -> str:
    if value.point is None:
        return f"{name} {NA}"
    return f"{name} {fmt.pt_pct(value.point)} ({between_text(value.ci)})"


def answer(model: OverviewModel, state: UiState) -> str:
    """One sentence with purity and completeness of the selected row, its rule and prior."""
    row = model.selected
    rule = rule_labels()[state.rule]
    scope = tr(f"regra {rule}, prior {state.prior}", f"rule {rule}, prior {state.prior}")
    if row.partial:
        scope += f", {tr(PARTIAL_TAG, PARTIAL_TAG_EN)}"
    purity = _phrase(tr("pureza de quasar", "quasar purity"), row.purity)
    completeness = _phrase(tr("completude de quasar", "quasar completeness"), row.completeness)
    return tr(f"Na {scope}: ", f"Under the {scope}: ") + f"{purity}; {completeness}."
