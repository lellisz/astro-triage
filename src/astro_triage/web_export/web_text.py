"""Colour-neutral variant of the sky 'Como ler' sentence for the monochrome web front.

The Streamlit text (``sky_text.how``) names a colour; the web map is greyscale, so the
export words the same sentence by grey level instead.

Every text exists in Portuguese and English: functions choose with ``tr``; a constant has an
``_EN`` twin and a reader with the lower-case name.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import pandas as pd

from astro_triage.dashboard import compare_text as CT
from astro_triage.dashboard import constants as C
from astro_triage.dashboard import fmt
from astro_triage.dashboard.data_dl import ClassVerdict, PairVerdict
from astro_triage.dashboard.html_dl import class_label
from astro_triage.dashboard.kit_types import NA_WORD
from astro_triage.dashboard.lang import tr

KEY_TIE: Final = "no_detectable_difference"
KEY_WIN: Final = "network_wins"
KEY_NA: Final = "unavailable"
QUESTION: Final = (
    "As redes neurais superam o LightGBM ao classificar estrela, galáxia e quasar "
    "nos dados do Gaia DR3?"
)
QUESTION_EN: Final = (
    "Do neural networks beat LightGBM at classifying stars, galaxies and quasars "
    "in Gaia DR3 data?"
)
TITLES: Final[Mapping[str, str]] = {
    KEY_TIE: "Nenhuma rede venceu o LightGBM",
    KEY_WIN: "Vitória sobre o LightGBM",
    KEY_NA: "Comparação indisponível",
}
TITLES_EN: Final[Mapping[str, str]] = {
    KEY_TIE: "No network beat LightGBM",
    KEY_WIN: "A win over LightGBM",
    KEY_NA: "Comparison unavailable",
}
_PROTOCOL_STATE: Final[Mapping[str, str]] = {
    "Accepted": "aceito",
    "Proposed": "proposto, ainda não aceito",
}
_PROTOCOL_STATE_EN: Final[Mapping[str, str]] = {
    "Accepted": "accepted",
    "Proposed": "proposed, not yet accepted",
}
_PROTOCOL_UNKNOWN: Final = "situação não disponível"
_PROTOCOL_UNKNOWN_EN: Final = "status not available"
SUMMARY_PT: Final = (
    "Classificador de estrela, galáxia e quasar no Gaia DR3, com rótulos "
    "espectroscópicos do SDSS."
)
SUMMARY_EN: Final = (
    "Classifier of stars, galaxies and quasars in Gaia DR3, with spectroscopic labels "
    "from SDSS."
)
# Provenance of the purity cards; the validation purity has no interval in the artifact (D-10).
TEST_SOURCE: Final = "teste"
FIXED_VAL_SOURCE: Final = "validação · sem IC"
TEST_SOURCE_EN: Final = "test"
FIXED_VAL_SOURCE_EN: Final = "validation · no CI"
# Words of the class verdict inside the Overview paragraph (owner decision D-12: "melhor").
CELL_PHRASE: Final[Mapping[str, str]] = {
    ClassVerdict.WIN: "melhor que o LightGBM",
    ClassVerdict.TIE: "sem diferença detectável",
    ClassVerdict.WORSE: "pior (descritivo)",
    ClassVerdict.NA: "sem resultado, poucos objetos para relatar",
}
CELL_PHRASE_EN: Final[Mapping[str, str]] = {
    ClassVerdict.WIN: "better than LightGBM",
    ClassVerdict.TIE: "no detectable difference",
    ClassVerdict.WORSE: "worse (descriptive)",
    ClassVerdict.NA: "no result, too few objects to report",
}
UNDECIDED: Final = "os dados não bastam para decidir"
UNDECIDED_EN: Final = "the data are not enough to decide"
# The class whose result is always given net by net, with the difference.
DETAILED_CLASS: Final = "QSO"
ERROR_ROWS_NOTE: Final = (
    "As faixas listadas são pequenas (veja o n de cada uma); a taxa de todas as "
    "galáxias é calculada sobre o conjunto inteiro, por isso as duas não se contradizem."
)
ERROR_ROWS_NOTE_EN: Final = (
    "The ranges listed are small (see the n of each one); the rate of all galaxies is computed "
    "over the whole set, so the two do not contradict each other."
)


def question() -> str:
    return tr(QUESTION, QUESTION_EN)


def title_of(key: str) -> str:
    return tr(TITLES, TITLES_EN)[key]


def summary() -> str:
    return tr(SUMMARY_PT, SUMMARY_EN)


def fixed_val_source() -> str:
    return tr(FIXED_VAL_SOURCE, FIXED_VAL_SOURCE_EN)


def error_rows_note() -> str:
    return tr(ERROR_ROWS_NOTE, ERROR_ROWS_NOTE_EN)


def networks_absent() -> str:
    return tr(NETWORKS_ABSENT, NETWORKS_ABSENT_EN)


def star_z_note() -> str:
    return tr(STAR_Z_NOTE, STAR_Z_NOTE_EN)


def _undecided_words() -> str:
    return tr(UNDECIDED, UNDECIDED_EN)


def galaxy_power_note(power_phrase: str, nets: list[str]) -> str:
    """The single sentence of the Galáxias networks panel when a tie lacks power.

    ``nets`` are the labels of the networks whose tie lacks power, in page order.
    """
    return tr(
        f"Sem diferença detectável para {_join(nets)}. O intervalo é largo demais para "
        f"dizer que são iguais: {power_phrase}.",
        f"No detectable difference for {_join(nets)}. The interval is too wide to say they "
        f"are equal: {power_phrase}.",
    )


NETWORKS_ABSENT: Final = (
    "As redes neurais (MLP e FT-Transformer) não aparecem nesta página: desenhar a curva "
    "de calibração e a matriz delas exigiria reler as previsões do conjunto de teste, "
    "que já foi aberto uma vez. Aqui só há o LightGBM."
)
NETWORKS_ABSENT_EN: Final = (
    "The neural networks (MLP and FT-Transformer) do not appear on this page: drawing their "
    "calibration curve and matrix would require reading the test-set predictions again, "
    "and the test set has already been opened once. Only LightGBM is here."
)
STAR_Z_NOTE: Final = (
    "Estrelas ficam fora do gráfico por redshift: o z espectroscópico de uma estrela é uma "
    "velocidade radial perto de zero, não uma distância."
)
STAR_Z_NOTE_EN: Final = (
    "Stars are left out of the redshift chart: the spectroscopic z of a star is a radial "
    "velocity near zero, not a distance."
)


def charts_scope(n_test: int, model_label: str) -> str:
    """Model, fold and rule of every chart; says why these shares differ from Visão geral."""
    n = fmt.pt(n_test, "count")
    return tr(
        f"Todos os gráficos usam o modelo {model_label} no conjunto de teste "
        f"({n} objetos). A classe prevista é a de maior probabilidade "
        "calibrada; a regra de decisão e o prior das outras páginas não valem aqui. "
        "A diagonal da matriz é a completude da regra como entregue; a pureza difere da "
        "Visão geral porque lá ela é reponderada pelo prior do céu.",
        f"All charts use the {model_label} model on the test set "
        f"({n} objects). The predicted class is the one with the highest calibrated "
        "probability; the decision rule and the prior of the other pages do not apply here. "
        "The diagonal of the matrix is the completeness of the rule as shipped; purity "
        "differs from the Overview because there it is reweighted by the sky prior.",
    )


def dsc_population_text(n_rows: str) -> str:
    """The DSC comparison population in words; ``n_rows`` is already formatted."""
    return tr(
        f"Só os {n_rows} objetos do teste com as três probabilidades do Gaia DSC "
        "(allosmod); é uma população menor que a do resto da página.",
        f"Only the {n_rows} test objects with the three Gaia DSC probabilities "
        "(allosmod); it is a smaller population than that of the rest of the page.",
    )


def dsc_prior_text(prior: str) -> str:
    """The DSC prior regime: the class mix of the test, not the sky prior of the page."""
    return tr(f"prior {prior}: mistura do teste", f"prior {prior}: test mix")


def charts_floor_note(floor: int) -> str:
    """Floor rule: 1D charts keep the count, the confusion cells hide it too."""
    n = fmt.pt(floor, "count")
    return tr(
        f"Faixas e células com menos de {n} objetos não têm valor "
        "confiável e aparecem como n/a. Nos gráficos por faixa o n continua visível; "
        "nas células da matriz de confusão, não.",
        f"Ranges and cells with fewer than {n} objects have no reliable value and are shown "
        "as n/a. In the charts by range n stays visible; in the confusion matrix cells it "
        "does not.",
    )


def missing_g_note(counts: Mapping[str, int]) -> str:
    """Objects without a measured G that the by-magnitude charts leave out; "" if none."""
    shown = [
        f"{class_label(cls).lower()}: {fmt.pt(n, 'count')}" for cls, n in counts.items() if n
    ]
    if not shown:
        return ""
    lead = tr(
        "Objetos sem magnitude medida não entram nos gráficos por brilho (",
        "Objects without a measured magnitude are left out of the charts by brightness (",
    )
    return lead + "; ".join(shown) + ")."


def confidence_min_note(n_classes: int, first_band: str) -> str:
    """Why the first confidence band is wide, without a number for the lowest confidence.

    B-01 (2026-11-30): the artifact has no minimum-confidence value, so the note states the
    fact in words and only cites the band label read from the histogram.
    """
    return tr(
        f"Com {n_classes} classes, a confiança de uma previsão é a maior das {n_classes} "
        "probabilidades e não chega perto de zero; a primeira faixa "
        f"({first_band}) junta todas as previsões menos confiantes.",
        f"With {n_classes} classes, the confidence of a prediction is the largest of the "
        f"{n_classes} probabilities and does not get close to zero; the first range "
        f"({first_band}) gathers all the less confident predictions.",
    )


def _band_list(labels: list[str]) -> str:
    if len(labels) == 1:
        return labels[0]
    return f"{', '.join(labels[:-1])} {tr('e', 'and')} {labels[-1]}"


def bright_join_note(labels: list[str], group: str, group_n: str, floor: int) -> str:
    """Galaxy G bands below the floor here, and the Galáxias group that joins them (D-17)."""
    n = fmt.pt(floor, "count")
    return tr(
        f"Galáxia: as faixas de G {_band_list(labels)} ficam abaixo do piso de "
        f"{n} objetos e aparecem como n/a. A página Galáxias junta "
        f"essas galáxias no grupo {group} ({group_n} objetos).",
        f"Galaxy: the G ranges {_band_list(labels)} are below the floor of "
        f"{n} objects and are shown as n/a. The Galaxies page joins "
        f"these galaxies in the group {group} ({group_n} objects).",
    )


def bright_join_note_simple(labels: list[str], group: str, group_n: str) -> str:
    """Simple-mode wording of ``bright_join_note``: no floor jargon."""
    return tr(
        f"Galáxia: as faixas de G {_band_list(labels)} têm poucos objetos cada uma e "
        f"ficam sem valor. A página Galáxias junta essas galáxias no grupo {group} "
        f"({group_n} objetos).",
        f"Galaxy: the G ranges {_band_list(labels)} have few objects each and are left "
        f"without a value. The Galaxies page joins these galaxies in the group {group} "
        f"({group_n} objects).",
    )


def cmd_note(n_missing: int, n_outside: int, floor: int, n_test: int) -> str:
    """Floor rule of the colour-magnitude map and the two totals that are not on it."""
    share = ""
    if n_test > 0:
        pct = fmt.pt(n_outside / n_test, "pct", dec=1)
        share = tr(f" ({pct} do teste)", f" ({pct} of the test)")
    n_floor = fmt.pt(floor, "count")
    missing, outside = fmt.pt(n_missing, "count"), fmt.pt(n_outside, "count")
    return tr(
        f"Células com menos de {n_floor} objetos, vazias incluídas, não têm taxa "
        "confiável e aparecem hachuradas, sem valor. Ficam fora do mapa "
        f"{missing} objetos sem magnitude G ou sem cor BP-RP e "
        f"{outside}{share} fora da área desenhada.",
        f"Cells with fewer than {n_floor} objects, empty ones included, have no reliable rate "
        f"and are shown hatched, without a value. Left off the map are {missing} objects "
        f"without a G magnitude or a BP-RP colour and {outside}{share} outside the drawn area.",
    )


def _regions(n: int) -> str:
    word = tr("região", "region") if n == 1 else tr("regiões", "regions")
    return f"{fmt.pt(n, 'count')} {word}"


def how(by_rate: bool, n_hidden: int, floor: int, hidden_on_map: bool) -> str:
    """Same structure as ``sky_text.how``, with the colour reference replaced by grey level."""
    n_floor = fmt.pt(floor, "count")
    if not by_rate:
        base = tr(
            "quanto mais claro o ponto, mais objetos de teste a região tem. ",
            "the lighter the dot, the more test objects the region has. ",
        )
        no_ring = tr(
            "Anel vazio não aparece neste modo.", "Empty rings do not appear in this mode."
        )
        if hidden_on_map:
            return base + no_ring
        # Decision D-07: the count layer keeps SEC-02, so a region below the floor shows no n.
        return base + tr(
            f"Regiões com menos de {n_floor} objetos ficam no tom mais fraco, "
            f"com a contagem retida. {no_ring}",
            f"Regions with fewer than {n_floor} objects get the faintest shade, "
            f"with the count withheld. {no_ring}",
        )
    few = tr(
        f"{_regions(n_hidden)} com menos de {n_floor} objetos",
        f"{_regions(n_hidden)} with fewer than {n_floor} objects",
    )
    if not hidden_on_map:
        tail = tr(
            f"Anel vazio = {few}, sem taxa confiável.",
            f"Empty ring = {few}, with no reliable rate.",
        )
    elif n_hidden == 1:
        tail = tr(f"A {few} não aparece no mapa.", f"The {few} is not on the map.")
    else:
        tail = tr(f"As {few} não aparecem no mapa.", f"The {few} are not on the map.")
    lead = tr(
        "quanto mais claro o ponto, maior a taxa de erro da região.",
        "the lighter the dot, the higher the error rate of the region.",
    )
    return f"{lead} {tail}"


def below_note(floor: int) -> str:
    """KPI note under the count of regions below the floor, worded without the word floor."""
    n = fmt.pt(floor, "count")
    return tr(f"menos de {n} objetos", f"fewer than {n} objects")


def band_status(reportable: bool, min_pixels: int) -> str:
    """'Situação' cell of the latitude band table (technical mode only)."""
    if reportable:
        return tr("acima do piso", "above the floor")
    least = _regions(min_pixels)
    return tr(f"abaixo do piso (mínimo {least})", f"below the floor (minimum {least})")


def missing_note(by_g: pd.DataFrame) -> str:
    """Same structure as ``missing_note_text``, without the colour key (no web chart highlights a rate)."""
    gone = by_g[by_g["lo"].isna()]
    n = int(gone["n"].sum()) if len(gone) else 0
    if not n:
        return ""
    shown = fmt.pt(n, "count")
    return tr(
        f"Faltam {shown} galáxias sem magnitude medida, que não entram na parte de brilho.",
        f"{shown} galaxies without a measured magnitude are missing: they are not part of the "
        "brightness section.",
    )


def headline_lead(key: str, nets: list[str], winners: list[str]) -> str:
    """One sentence naming the networks of the pairs; no figure is written here."""
    if key == KEY_WIN:
        names = ", ".join(winners)
        return tr(
            f"Superou o LightGBM nas duas classes avaliadas: {names}.",
            f"Beat LightGBM in both evaluated classes: {names}.",
        )
    names = ", ".join(nets)
    return tr(
        f"Nenhuma rede ({names}) superou o LightGBM com esta amostra.",
        f"No network ({names}) beat LightGBM with this sample.",
    )


def headline_caveat(power_phrase: str, classes: list[str]) -> str:
    """Why a missing difference is not a tie, scoped to the underpowered classes.

    ``classes`` are the labels of the cells without power; empty keeps the unscoped sentence.
    """
    lowered = tr(" e ", " and ").join(c.lower() for c in classes)
    if not classes:
        scope = ""
    elif len(classes) == 1:
        scope = tr(f" na classe {lowered}", f" in the {lowered} class")
    else:
        scope = tr(f" nas classes {lowered}", f" in the {lowered} classes")
    return tr(
        f"Com esta amostra não dá para afirmar que as redes igualam o LightGBM{scope}: "
        f"o que há é {power_phrase}.",
        f"With this sample one cannot state that the networks equal LightGBM{scope}: "
        f"what there is is {power_phrase}.",
    )


def _join(words: list[str]) -> str:
    if len(words) == 1:
        return words[0]
    return f"{', '.join(words[:-1])} {tr('e', 'and')} {words[-1]}"


def _undecided(g: Mapping) -> bool:
    return ClassVerdict(g["state"]) is ClassVerdict.TIE and bool(g["underpowered"])


def _cell(g: Mapping) -> str:
    """One network in one class; the number is the exported ``diff.text``, never a new one."""
    state = ClassVerdict(g["state"])
    cell_phrase = tr(CELL_PHRASE, CELL_PHRASE_EN)[state]
    if state is ClassVerdict.NA:
        return f"{g['net']}, {cell_phrase}"
    phrase = (
        f"{cell_phrase}, {tr('mas', 'but')} {_undecided_words()}" if _undecided(g) else cell_phrase
    )
    return f"{g['net']}, {phrase} ({g['diff']['text']})"


def _class_sentence(cells: list[Mapping]) -> str:
    label = cells[0]["cls_label"].lower()
    if cells[0]["cls"] != DETAILED_CLASS and all(_undecided(g) for g in cells):
        return f"{tr('Em', 'In')} {label}, {_undecided_words()}."
    return f"{tr('Em', 'In')} {label}: " + "; ".join(_cell(g) for g in cells) + "."


def verdict_paragraph(grid: list[Mapping], pairs: list[Mapping]) -> str:
    """The pair rule, each class result and the pair outcome, from ``compare.grid``/``pairs``.

    Only a pair can win, so a network better in one class alone is said not to win: this is
    what reconciles a class marked better with a headline where no network won. Empty grid or
    pairs give "".
    """
    by_cls: dict[str, list[Mapping]] = {}
    for g in grid:
        by_cls.setdefault(g["cls"], []).append(g)
    if not by_cls or not pairs:
        return ""
    labels = [cells[0]["cls_label"].lower() for cells in by_cls.values()]
    parts = [
        tr(
            f"Uma rede só vence o LightGBM se for melhor em {' e também em '.join(labels)}; "
            "o veredito é do par (rede contra LightGBM), não de cada classe.",
            f"A network beats LightGBM only if it is better in {' and also in '.join(labels)}; "
            "the verdict belongs to the pair (network against LightGBM), not to each class.",
        ),
        *(_class_sentence(cells) for cells in by_cls.values()),
    ]
    winners = [p["net"] for p in pairs if PairVerdict(p["verdict"]) is PairVerdict.WIN]
    for p in pairs:
        if p["net"] in winners:
            continue
        better = [
            cells[0]["cls_label"].lower()
            for cells in by_cls.values()
            for g in cells
            if g["net"] == p["net"] and ClassVerdict(g["state"]) is ClassVerdict.WIN
        ]
        if better:
            parts.append(
                tr(
                    f"{p['net']} foi melhor só em {_join(better)}, o que não basta para "
                    "vencer o par.",
                    f"{p['net']} was better only in {_join(better)}, which is not enough to "
                    "win the pair.",
                )
            )
    if winners:
        verb = tr("vence", "beats") if len(winners) == 1 else tr("vencem", "beat")
        parts.append(
            tr(
                f"Resultado: {_join(winners)} {verb} o LightGBM no par.",
                f"Result: {_join(winners)} {verb} LightGBM in the pair.",
            )
        )
    else:
        parts.append(
            tr(
                "Resultado: nenhuma rede venceu o LightGBM no par.",
                "Result: no network beat LightGBM in the pair.",
            )
        )
    return " ".join(parts)


def why_purity_text(
    prior: str, completeness: str, level: str, purity: str, seeds: str
) -> str:
    """Why the QSO purity is low, for both modes (D-06); n/a if any formatted value is n/a.

    Every argument is the ``text`` of a value exported elsewhere: the sky share of quasars
    and the completeness of the shipped rule, then the level, the LightGBM median purity and
    the number of seeds of the network comparison. The sky share is an assumed prior, not a
    measurement, so it is worded as an estimate (REV-02); the last sentence keeps the
    fixed-point purity apart from the sky purity shown in the KPIs.
    """
    if NA_WORD in (prior, completeness, level, purity, seeds):
        return NA_WORD
    sky_name = C.sky_purity_name()
    return tr(
        f"Quasares são raros no céu: estima-se que só {prior} dos objetos sejam quasares. "
        f"A regra entregue encontra {completeness} deles, mas estrelas e galáxias são tão "
        "mais numerosas que mesmo uma fração pequena delas tomada por quasar pesa muito "
        "na conta. "
        f"No ponto usado na comparação com as redes, em que o LightGBM encontra {level} "
        f"dos quasares, a pureza dele é {purity} (mediana de {seeds} sementes). "
        "Essa é outra medida, com outro ponto de corte: não é a "
        f"“{sky_name}” da regra entregue nem a pureza de uma regra ajustada.",
        f"Quasars are rare on the sky: it is estimated that only {prior} of objects are "
        f"quasars. The shipped rule finds {completeness} of them, but stars and galaxies are "
        "so much more numerous that even a small fraction of them taken for quasars weighs "
        "heavily in the count. "
        f"At the point used in the comparison with the networks, where LightGBM finds {level} "
        f"of quasars, its purity is {purity} (median of {seeds} seeds). "
        "That is another measure, with another cut: it is neither the "
        f"“{sky_name}” of the shipped rule nor the purity of a matched rule.",
    )


def _protocol_state(status: str | None) -> str:
    states = tr(_PROTOCOL_STATE, _PROTOCOL_STATE_EN)
    return states.get(status or "", tr(_PROTOCOL_UNKNOWN, _PROTOCOL_UNKNOWN_EN))


def headline_protocol_text(status: str | None) -> str:
    """Provisional-result line of the Overview headline; same state words as
    ``protocol_state_text``, so a None or unknown status is never called proposed."""
    state = _protocol_state(status)
    return tr(
        f"Protocolo da comparação: {state}; o resultado é provisório.",
        f"Comparison protocol: {state}; the result is provisional.",
    )


def protocol_state_text(status: str | None, freeze: bool) -> str:
    """State of the comparison protocol and of the validation freeze (D-11).

    ``status`` is the status word of the protocol record, None when it is unreadable; a word
    other than Proposed or Accepted is not worded as either. The artifact only says whether
    the freeze exists, not when it was made (B-03), so no order in time is stated.
    """
    state = _protocol_state(status)
    protocol = tr(f"Protocolo da comparação: {state}.", f"Comparison protocol: {state}.")
    validation = (
        tr("Validação: congelada.", "Validation: frozen.")
        if freeze
        else tr("Validação: não consta como congelada.", "Validation: not recorded as frozen.")
    )
    return f"{protocol} {validation}"


def sky_purity_source(ci_text: str) -> str:
    """Provenance line of the sky purity card: the test set and the exported interval."""
    return f"{tr(TEST_SOURCE, TEST_SOURCE_EN)} · {ci_text}"


def fixed_test_source(seeds: str, range_text: str) -> str:
    """Provenance line of the fixed-point purity on the test: the seeds and their min-max."""
    return tr(
        f"{TEST_SOURCE} · mediana de {seeds} sementes · mín. a máx.: {range_text} "
        f"({CT.not_ci_label()})",
        f"{TEST_SOURCE_EN} · median of {seeds} seeds · min. to max.: {range_text} "
        f"({CT.not_ci_label()})",
    )


_FIXED_CUT = "um corte fixo, o mesmo em que as redes neurais foram comparadas ao LightGBM"
_FIXED_CUT_EN = "a fixed cut, the same one at which the neural networks were compared to LightGBM"
# Indexed by card count: (title word, text word, "why" word); one card compares nothing.
_COUNT_WORDS = (None, None, ("Duas", "duas", "dois"), ("Três", "três", "três"))
_COUNT_WORDS_EN = (None, None, ("Two", "two", "two"), ("Three", "three", "three"))


def purities_text(names: Mapping[str, str], prior: str, keys: list[str]) -> dict:
    """Title and "why" of the purity cards, naming only the cards in ``keys`` (in order);
    no number but the ones inside the names. One card (or none): no "why" panel."""
    counts = tr(_COUNT_WORDS, _COUNT_WORDS_EN)
    words = counts[len(keys)] if len(keys) < len(counts) else None
    if words is None:
        return {
            "title": tr("Pureza de quasar", "Quasar purity"),
            "why_title": None,
            "why_text": None,
        }
    title_word, word, why_word = words
    cut = tr(_FIXED_CUT, _FIXED_CUT_EN)
    shared = "fixed_test" in keys
    said = {
        "sky": tr(
            f"“{names['sky']}” é a da regra entregue no conjunto de teste, com o prior "
            f"{prior} do céu.",
            f"“{names['sky']}” is that of the shipped rule on the test set, with the sky "
            f"prior {prior}.",
        ),
        "fixed_test": tr(
            f"“{names['fixed_test']}” usa {cut}, e vale a mediana das sementes.",
            f"“{names['fixed_test']}” uses {cut}, and is the median of the seeds.",
        ),
        "fixed_val": tr(
            f"“{names['fixed_val']}” usa "
            + ("esse mesmo corte" if shared else f"{cut},")
            + " no conjunto de validação, não no de teste.",
            f"“{names['fixed_val']}” uses "
            + ("that same cut" if shared else f"{cut},")
            + " on the validation set, not on the test set.",
        ),
    }
    intro = tr(
        f"As {word} purezas medem coisas diferentes e não precisam coincidir.",
        f"The {word} purities measure different things and need not agree.",
    )
    return {
        "title": tr(f"{title_word} purezas de quasar", f"{title_word} quasar purities"),
        "why_title": tr(f"Por que {why_word} números", f"Why {why_word} numbers"),
        "why_text": " ".join([intro] + [said[k] for k in keys]),
    }


def contrast_text(
    accuracy: str,
    purity: str,
    *,
    purity_lower: bool = True,
    prior_text: str | None = None,
    prior: str | None = None,
) -> str:
    """Overall accuracy against QSO purity of the shipped rule; n/a if either is missing.

    ``purity_lower`` (decided by the caller from the two values) picks the connective, so the
    text never says "only" about a purity that is not below the accuracy. ``prior_text`` and
    ``prior`` name the sky the purity is reweighted to, because the accuracy is measured on
    the test mix: the two numbers describe different populations.
    """
    if NA_WORD in (accuracy, purity):
        return NA_WORD
    sky = (
        tr(
            f", num céu com {prior_text} de quasares (prior {prior})",
            f", in a sky with {prior_text} quasars (prior {prior})",
        )
        if prior_text and prior_text != NA_WORD and prior
        else ""
    )
    tail = tr(
        "dos objetos que o modelo chama de quasar são quasares na regra como entregue"
        f"{sky}; a acurácia vale para a mistura do teste.",
        "of the objects the model calls quasars are quasars under the rule as shipped"
        f"{sky}; accuracy holds for the test mix.",
    )
    if purity_lower:
        return tr(
            f"Acurácia {accuracy}, mas só {purity} {tail}",
            f"Accuracy {accuracy}, but only {purity} {tail}",
        )
    return tr(f"Acurácia {accuracy}; {purity} {tail}", f"Accuracy {accuracy}; {purity} {tail}")
