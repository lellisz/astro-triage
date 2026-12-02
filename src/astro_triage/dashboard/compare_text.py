"""Verdict words and the answer sentence of the Comparação page: the only place they are written."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from astro_triage.dashboard import fmt
from astro_triage.dashboard.data_dl import ClassVerdict, PairVerdict
from astro_triage.dashboard.html_system import NA
from astro_triage.dashboard.lang import tr
from astro_triage.evaluation import dl_compare

if TYPE_CHECKING:
    from astro_triage.dashboard.compare_model import CompareModel

STATE_WORD: Final[Mapping[ClassVerdict, str]] = {
    ClassVerdict.WIN: "melhor",
    ClassVerdict.TIE: "sem diferença detectável",
    ClassVerdict.WORSE: "pior (descritivo)",
    ClassVerdict.NA: NA,
}
STATE_WORD_EN: Final[Mapping[ClassVerdict, str]] = {
    ClassVerdict.WIN: "better",
    ClassVerdict.TIE: "no detectable difference",
    ClassVerdict.WORSE: "worse (descriptive)",
    ClassVerdict.NA: NA,
}
PAIR_WORD: Final[Mapping[PairVerdict, str]] = {
    PairVerdict.WIN: "vence o par, com vitória nas duas classes",
    PairVerdict.TIE: "sem vitória do par, fica o LightGBM",
}
PAIR_WORD_EN: Final[Mapping[PairVerdict, str]] = {
    PairVerdict.WIN: "wins the pair, with a win in both classes",
    PairVerdict.TIE: "no pair win, LightGBM stays",
}
POWER_PHRASE: Final = "falta de poder, não igualdade"
POWER_PHRASE_EN: Final = "lack of power, not evidence of equivalence"
NOT_CI_LABEL: Final = "não é IC"
NOT_CI_LABEL_EN: Final = "not a CI"
REFERENCE_NAME: Final = "LightGBM"
FIXED_NOTE: Final = (
    "ponto fixo da comparação com as redes; a barra de ajustes não o muda"
)
FIXED_NOTE_EN: Final = (
    "fixed point of the comparison with the networks; the settings bar does not change it"
)


def state_words() -> Mapping[ClassVerdict, str]:
    return tr(STATE_WORD, STATE_WORD_EN)


def pair_words() -> Mapping[PairVerdict, str]:
    return tr(PAIR_WORD, PAIR_WORD_EN)


def power_phrase() -> str:
    return tr(POWER_PHRASE, POWER_PHRASE_EN)


def not_ci_label() -> str:
    return tr(NOT_CI_LABEL, NOT_CI_LABEL_EN)


def fixed_point_line(label: str, prior: str, level: str) -> str:
    """The "Regra · prior" line of this page: the protocol point, whatever the sidebar says."""
    note = tr(FIXED_NOTE, FIXED_NOTE_EN)
    return f"{label}: {prior} · C* = {fmt.pt(float(level), 'level')} ({note})"


def fixed_point_simple(level: str) -> str:
    """The protocol point for the simple mode: no prior code and no "prior" (decision D-06)."""
    shown = fmt.pt(float(level), "level")
    return tr(
        f"Todos os modelos foram medidos no mesmo ponto: com {shown} dos quasares encontrados.",
        f"All models were measured at the same point: with {shown} of quasars found.",
    )


def _join(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])} {tr('e', 'and')} {names[-1]}"


def result_line(class_labels: list[str], pairs: list[tuple[str, PairVerdict]]) -> str:
    """The pair rule and the outcome of every pair, for the strip at the top of the page."""
    classes = tr(" e em ", " and in ").join(label.lower() for label in class_labels)
    rule = tr(
        f"Regra: uma rede vence o par só se for melhor em {classes}.",
        f"Rule: a network wins the pair only if it is better in {classes}.",
    )
    winners = [net for net, v in pairs if v is PairVerdict.WIN]
    others = [net for net, v in pairs if v is not PairVerdict.WIN]
    parts = []
    if winners:
        verb = tr("vence", "wins") if len(winners) == 1 else tr("vencem", "win")
        parts.append(f"{_join(winners)} {verb} {tr('o par', 'the pair')}")
    if others:
        parts.append(f"{_join(others)} {tr('sem vitória do par', 'without a pair win')}")
    if not winners:
        parts.append(tr(f"fica o {REFERENCE_NAME}", f"{REFERENCE_NAME} stays"))
    return f"{rule} {tr('Resultado', 'Result')}: {'; '.join(parts)}."


def purity_detail(mid: float, lo: float, hi: float) -> str:
    """Median of the seeds with the min-max range; the range is not a confidence interval."""
    seeds, median = fmt.pt(dl_compare.N_SEEDS, "count"), fmt.pt(mid, "pct", dec=2)
    span = fmt.pt_range(lo, hi, "pct", 2)
    return tr(
        f"mediana de {seeds} sementes {median}; mínimo a máximo {span} ({not_ci_label()})",
        f"median of {seeds} seeds {median}; minimum to maximum {span} ({not_ci_label()})",
    )


def answer(model: CompareModel) -> str:
    """One sentence with the verdict of each pair, from templates."""
    versus = tr("contra", "against")
    parts = [
        f"{net} {versus} {REFERENCE_NAME}: {pair_words()[verdict]}"
        for net, verdict in model.pairs
    ]
    return "; ".join(parts) + "."
