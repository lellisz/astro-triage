"""Verdict words and the answer sentence of the Comparação page: the only place they are written."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from astro_triage.dashboard import fmt
from astro_triage.dashboard.data_dl import ClassVerdict, PairVerdict
from astro_triage.dashboard.html_system import NA
from astro_triage.evaluation import dl_compare

if TYPE_CHECKING:
    from astro_triage.dashboard.compare_model import CompareModel

STATE_WORD: Final[Mapping[ClassVerdict, str]] = {
    ClassVerdict.WIN: "melhor",
    ClassVerdict.TIE: "sem diferença detectável",
    ClassVerdict.WORSE: "pior (descritivo)",
    ClassVerdict.NA: NA,
}
PAIR_WORD: Final[Mapping[PairVerdict, str]] = {
    PairVerdict.WIN: "vence o par, com vitória nas duas classes",
    PairVerdict.TIE: "sem vitória do par, fica o LightGBM",
}
POWER_PHRASE: Final = "falta de poder, não igualdade"
NOT_CI_LABEL: Final = "não é IC"
REFERENCE_NAME: Final = "LightGBM"
FIXED_NOTE: Final = (
    "ponto fixo da comparação com as redes; a barra de ajustes não o muda"
)


def fixed_point_line(label: str, prior: str, level: str) -> str:
    """The "Regra · prior" line of this page: the protocol point, whatever the sidebar says."""
    return f"{label}: {prior} · C* = {fmt.pt(float(level), 'level')} ({FIXED_NOTE})"


def fixed_point_simple(level: str) -> str:
    """The protocol point for the simple mode: no prior code and no "prior" (decision D-06)."""
    return (
        f"Todos os modelos foram medidos no mesmo ponto: com "
        f"{fmt.pt(float(level), 'level')} dos quasares encontrados."
    )


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} e {names[-1]}"


def result_line(class_labels: list[str], pairs: list[tuple[str, PairVerdict]]) -> str:
    """The pair rule and the outcome of every pair, for the strip at the top of the page."""
    classes = " e em ".join(label.lower() for label in class_labels)
    rule = f"Regra: uma rede vence o par só se for melhor em {classes}."
    winners = [net for net, v in pairs if v is PairVerdict.WIN]
    others = [net for net, v in pairs if v is not PairVerdict.WIN]
    parts = []
    if winners:
        parts.append(f"{_join(winners)} {'vence' if len(winners) == 1 else 'vencem'} o par")
    if others:
        parts.append(f"{_join(others)} sem vitória do par")
    if not winners:
        parts.append(f"fica o {REFERENCE_NAME}")
    return f"{rule} Resultado: {'; '.join(parts)}."


def purity_detail(mid: float, lo: float, hi: float) -> str:
    """Median of the seeds with the min-max range; the range is not a confidence interval."""
    return (
        f"mediana de {fmt.pt(dl_compare.N_SEEDS, 'count')} sementes "
        f"{fmt.pt(mid, 'pct', dec=2)}; "
        f"mínimo a máximo {fmt.pt_range(lo, hi, 'pct', 2)} ({NOT_CI_LABEL})"
    )


def answer(model: CompareModel) -> str:
    """One sentence with the verdict of each pair, from templates."""
    parts = [
        f"{net} contra {REFERENCE_NAME}: {PAIR_WORD[verdict]}"
        for net, verdict in model.pairs
    ]
    return "; ".join(parts) + "."
