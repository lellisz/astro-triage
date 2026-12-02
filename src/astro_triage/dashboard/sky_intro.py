"""Opening texts of the sky page, in the current language; ``sky_text`` re-exports them."""

from __future__ import annotations

from typing import Final

from astro_triage.dashboard import fmt
from astro_triage.dashboard.lang import tr

TITLE: Final = "Onde o modelo erra, região por região"
TITLE_EN: Final = "Where the model fails, region by region"
POSITION_NOTE: Final = (
    "A posição de cada ponto é a do centro da região (uma posição sintética), "
    "não a de um objeto."
)
POSITION_NOTE_EN: Final = (
    "The position of each point is that of the centre of the region (a synthetic position), "
    "not that of an object."
)


def title() -> str:
    return tr(TITLE, TITLE_EN)


def position_note() -> str:
    return tr(POSITION_NOTE, POSITION_NOTE_EN)


def diverge_note(meta_regions: int | None, meta_objects: int | None) -> str:
    """Shown only when the artifact header and the per-region aggregate disagree."""
    na = "n/a"
    shown = [na if v is None else fmt.pt(v, "count") for v in (meta_regions, meta_objects)]
    return tr(
        f"O cabeçalho do artefato indica {shown[0]} regiões e {shown[1]} objetos; "
        "os cartões mostram a soma das regiões.",
        f"The artifact header states {shown[0]} regions and {shown[1]} objects; "
        "the cards show the sum of the regions.",
    )


def lead(n_regions: int) -> str:
    n = fmt.pt(n_regions, "count")
    return tr(
        f"{n} regiões do céu do teste, em coordenadas galácticas.",
        f"{n} sky regions of the test set, in galactic coordinates.",
    )
