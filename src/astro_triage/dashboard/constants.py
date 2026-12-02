"""Protocol constants shared by the dashboard text builders and the web exporter."""

from __future__ import annotations

from typing import Final

from astro_triage.dashboard import fmt
from astro_triage.dashboard.lang import tr

# ADR of the deep-learning comparison (docs/adr/0006-...).
ADR_NUMBER: Final = 6

# Fallback for the "primary_completeness" key of delta.json; ADR 0006 sec. 4.4 (F5) fixes C* = 0,80.
FIXED_COMPLETENESS: Final = 0.80

# Release the exporter opens by default (the full-sample evaluation).
DEFAULT_RELEASE_NAME: Final = "full_v0"

# Error rate above which a bar, point or sky region counts as "high" (highlight colour, "passes").
ERROR_HIGH: Final = 0.10

# One name per quasar purity, the same on every page (redesign item 2, decision D-19). The
# simple-mode texts carry no prior code, no "prior" and no English (decision D-06).
SKY_PURITY_NAME: Final = "Pureza no céu real"
SKY_PURITY_NAME_EN: Final = "Purity in the real sky"
SKY_CONDITION_SIMPLE: Final = "regra entregue · céu real"
SKY_CONDITION_SIMPLE_EN: Final = "shipped rule · real sky"
CONDITION_RULE: Final = {
    "as_shipped": "regra entregue",
    "prior_matched": "regra ajustada ao prior",
}
CONDITION_RULE_EN: Final = {
    "as_shipped": "shipped rule",
    "prior_matched": "prior-matched rule",
}
FIXED_CONDITION_RULE: Final = "ponto fixo"
FIXED_CONDITION_RULE_EN: Final = "fixed point"


def sky_purity_name() -> str:
    return tr(SKY_PURITY_NAME, SKY_PURITY_NAME_EN)


def purity_names(level: float) -> dict[str, str]:
    """Names of the sky purity and of the purities at fixed completeness (test, validation)."""
    shown = fmt.pt(level, "level")
    return {
        "sky": sky_purity_name(),
        "fixed_test": tr(
            f"Pureza com {shown} dos quasares encontrados",
            f"Purity with {shown} of quasars found",
        ),
        "fixed_val": tr(
            f"Pureza com {shown} dos quasares, na validação",
            f"Purity with {shown} of quasars, on validation",
        ),
    }


def matched_purity_name(prior: str) -> str:
    """Technical-mode name of the purity under the rule matched to ``prior``."""
    return tr(f"Pureza com prior {prior} ajustado", f"Purity matched to prior {prior}")


def condition_tech(rule: str, prior: str) -> str:
    return f"{tr(CONDITION_RULE, CONDITION_RULE_EN)[rule]} · {prior}"


def fixed_condition(level: float, prior: str) -> str:
    rule = tr(FIXED_CONDITION_RULE, FIXED_CONDITION_RULE_EN)
    return f"{rule} · {fmt.pt(level, 'level')} · {prior}"
