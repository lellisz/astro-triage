"""Methodological caveats kept out of the pages, for the "Método" page.

Pure strings and data: no Streamlit, and no number is written here; every figure comes in as an
argument already formatted in the current language by the caller. A constant with an ``_EN``
twin is the Portuguese one.
"""

from __future__ import annotations

from astro_triage.dashboard.lang import tr

PRIOR_NOTE = (
    "As purezas de quasar valem num céu com o prior indicado (Delchambre+2023), uma premissa "
    "do classificador e não uma fração medida do céu. O acerto vale para a mistura do conjunto "
    "de teste, não para as proporções do céu."
)

INTERVAL_NOTE = "Compare o tamanho do intervalo antes de concluir: intervalos largos indicam poucos objetos."

MAP_NOTE = (
    "O mapa mostra onde estão os erros, mas não permite comparar regiões individuais."
)

PRIOR_NOTE_EN = (
    "Quasar purities hold in a sky with the stated prior (Delchambre+2023), an assumption of the "
    "classifier and not a measured fraction of the sky. Accuracy holds for the class mix of the "
    "test set, not for the proportions of the sky."
)

INTERVAL_NOTE_EN = (
    "Compare the width of the interval before concluding: wide intervals mean few objects."
)

MAP_NOTE_EN = "The map shows where the errors are, but does not allow comparing single regions."

NEIGHBOUR_NOTE_EN = (
    "Neighbouring regions are not independent: there is no exclusion margin between training and "
    "test (a decision of the sky split), so correlation on scales of degrees is measured, not "
    "removed."
)

COUNT_UNDER_BAND_NOTE_EN = "The number under each range is the total number of objects."

NEIGHBOUR_NOTE = (
    "Regiões vizinhas não são independentes: não há margem de exclusão entre treino e teste "
    "(decisão da divisão do céu), então a correlação em escala de graus é medida, não removida."
)

COUNT_UNDER_BAND_NOTE = "O número sob cada faixa é o total de objetos."

SCATTER_OFF_NOTE = (
    "A dispersão por objeto fica desligada por padrão: ligá-la envia ao navegador um ponto "
    "por objeto desenhado."
)


def prior_note() -> str:
    return tr(PRIOR_NOTE, PRIOR_NOTE_EN)


def neighbour_note() -> str:
    return tr(NEIGHBOUR_NOTE, NEIGHBOUR_NOTE_EN)


def sample_note(n_test: str, n_pixels: str, prior: str) -> str:
    """Test-set size and the prior behind the quasar purities (arguments pre-formatted)."""
    return tr(
        f"Medido em {n_test} objetos de teste que ficaram de fora do treino, em {n_pixels} "
        "regiões do céu que o modelo também nunca viu. O acerto vale para a mistura do conjunto "
        f"de teste; as purezas de quasar valem num céu com prior {prior} (Delchambre+2023), "
        "não nas proporções do teste.",
        f"Measured on {n_test} test objects left out of training, in {n_pixels} regions of the "
        "sky that the model also never saw. Accuracy holds for the class mix of the test set; "
        f"quasar purities hold in a sky with prior {prior} (Delchambre+2023), not in the "
        "proportions of the test.",
    )


def floor_note(min_objects: str, min_pixels: str) -> str:
    """Reporting floor of the evaluation, which is also the minimum shown on the sky map."""
    return tr(
        f"O piso de relato vale por célula ({min_objects} objetos em pelo menos {min_pixels} "
        "regiões) e abaixo dele a célula vira n/a; o mapa do céu usa o mesmo mínimo de objetos.",
        f"The reporting floor applies per cell ({min_objects} objects in at least {min_pixels} "
        "regions) and below the floor the cell becomes n/a; the sky map uses the same minimum "
        "number of objects.",
    )


def sky_scale_note(n_floor: str, by_rate: bool) -> str:
    """How the colour scale of the sky map is computed."""
    ends = (
        tr(
            "do tom mais escuro (menor taxa de erro) ao mais claro (maior)",
            "from the darkest shade (lowest error rate) to the lightest (highest)",
        )
        if by_rate
        else tr(
            "do tom mais escuro (menos objetos) ao mais claro (mais objetos)",
            "from the darkest shade (fewest objects) to the lightest (most objects)",
        )
    )
    return tr(
        f"Regiões de teste com ao menos {n_floor} objetos: {ends}, escala calculada só entre "
        "elas. O centro da Galáxia fica no meio da projeção.",
        f"Test regions with at least {n_floor} objects: {ends}, with the scale computed only "
        "among them. The Galactic centre is in the middle of the projection.",
    )


def bootstrap_note(n_boot: str) -> str:
    """Resampling used for the intervals of the Gaia DSC comparison."""
    return tr(
        f"Bootstrap em blocos de pixel do céu, {n_boot} repetições.",
        f"Block bootstrap over sky pixels, {n_boot} repetitions.",
    )
