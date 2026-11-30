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
    ClassVerdict.WIN: "vitória",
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
