"""Colour-neutral variant of the sky 'Como ler' sentence for the monochrome web front.

The Streamlit text (``sky_text.how``) names a colour; the web map is greyscale, so the
export words the same sentence by grey level instead.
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

KEY_TIE: Final = "no_detectable_difference"
KEY_WIN: Final = "network_wins"
KEY_NA: Final = "unavailable"
QUESTION: Final = (
    "As redes neurais superam o LightGBM ao classificar estrela, galáxia e quasar "
    "nos dados do Gaia DR3?"
)
TITLES: Final[Mapping[str, str]] = {
    KEY_TIE: "Nenhuma rede venceu o LightGBM",
    KEY_WIN: "Vitória sobre o LightGBM",
    KEY_NA: "Comparação indisponível",
}
PROTOCOL_PROPOSED: Final = (
    "Protocolo da comparação: proposto, ainda não aceito; o resultado é provisório."
)
_PROTOCOL_STATE: Final[Mapping[str, str]] = {
    "Accepted": "aceito",
    "Proposed": "proposto, ainda não aceito",
}
_PROTOCOL_UNKNOWN: Final = "situação não disponível"
SUMMARY_PT: Final = (
    "Classificador de estrela, galáxia e quasar no Gaia DR3, com rótulos "
    "espectroscópicos do SDSS."
)
# Provenance of the purity cards; the validation purity has no interval in the artifact (D-10).
TEST_SOURCE: Final = "teste"
FIXED_VAL_SOURCE: Final = "validação · sem IC"
# Words of the class verdict inside the Overview paragraph (owner decision D-12: "melhor").
CELL_PHRASE: Final[Mapping[str, str]] = {
    ClassVerdict.WIN: "melhor que o LightGBM",
    ClassVerdict.TIE: "sem diferença detectável",
    ClassVerdict.WORSE: "pior (descritivo)",
    ClassVerdict.NA: "sem resultado, poucos objetos para relatar",
}
UNDECIDED: Final = "os dados não bastam para decidir"
# The class whose result is always given net by net, with the difference.
DETAILED_CLASS: Final = "QSO"
ERROR_ROWS_NOTE: Final = (
    "As faixas listadas são pequenas (veja o n de cada uma); a taxa de todas as "
    "galáxias é calculada sobre o conjunto inteiro, por isso as duas não se contradizem."
)


def galaxy_power_note(power_phrase: str, nets: list[str]) -> str:
    """The single sentence of the Galáxias networks panel when a tie lacks power.

    ``nets`` are the labels of the networks whose tie lacks power, in page order.
    """
    return (
        f"Sem diferença detectável para {_join(nets)}. O intervalo é largo demais para "
        f"dizer que são iguais: {power_phrase}."
    )


NETWORKS_ABSENT: Final = (
    "As redes neurais (MLP e FT-Transformer) não aparecem nesta página: desenhar a curva "
    "de calibração e a matriz delas exigiria reler as previsões do conjunto de teste, "
    "que já foi aberto uma vez. Aqui só há o LightGBM."
)
STAR_Z_NOTE: Final = (
    "Estrelas ficam fora do gráfico por redshift: o z espectroscópico de uma estrela é uma "
    "velocidade radial perto de zero, não uma distância."
)


def charts_scope(n_test: int, model_label: str) -> str:
    """Model, fold and rule of every chart; says why these shares differ from Visão geral."""
    return (
        f"Todos os gráficos usam o modelo {model_label} no conjunto de teste "
        f"({fmt.pt(n_test, 'count')} objetos). A classe prevista é a de maior probabilidade "
        "calibrada; a regra de decisão e o prior das outras páginas não valem aqui. "
        "A diagonal da matriz é a completude da regra como entregue; a pureza difere da "
        "Visão geral porque lá ela é reponderada pelo prior do céu."
    )


def dsc_population_text(n_rows: str) -> str:
    """The DSC comparison population in words; ``n_rows`` is already formatted."""
    return (
        f"Só os {n_rows} objetos do teste com as três probabilidades do Gaia DSC "
        "(allosmod); é uma população menor que a do resto da página."
    )


def dsc_prior_text(prior: str) -> str:
    """The DSC prior regime: the class mix of the test, not the sky prior of the page."""
    return f"prior {prior}: mistura do teste"


def charts_floor_note(floor: int) -> str:
    """Floor rule: 1D charts keep the count, the confusion cells hide it too."""
    return (
        f"Faixas e células com menos de {fmt.pt(floor, 'count')} objetos não têm valor "
        "confiável e aparecem como n/a. Nos gráficos por faixa o n continua visível; "
        "nas células da matriz de confusão, não."
    )


def missing_g_note(counts: Mapping[str, int]) -> str:
    """Objects without a measured G that the by-magnitude charts leave out; "" if none."""
    shown = [
        f"{class_label(cls).lower()}: {fmt.pt(n, 'count')}" for cls, n in counts.items() if n
    ]
    if not shown:
        return ""
    return (
        "Objetos sem magnitude medida não entram nos gráficos por brilho ("
        + "; ".join(shown)
        + ")."
    )


def confidence_min_note(n_classes: int, first_band: str) -> str:
    """Why the first confidence band is wide, without a number for the lowest confidence.

    B-01 (2026-11-30): the artifact has no minimum-confidence value, so the note states the
    fact in words and only cites the band label read from the histogram.
    """
    return (
        f"Com {n_classes} classes, a confiança de uma previsão é a maior das {n_classes} "
        "probabilidades e não chega perto de zero; a primeira faixa "
        f"({first_band}) junta todas as previsões menos confiantes."
    )


def _band_list(labels: list[str]) -> str:
    return labels[0] if len(labels) == 1 else f"{', '.join(labels[:-1])} e {labels[-1]}"


def bright_join_note(labels: list[str], group: str, group_n: str, floor: int) -> str:
    """Galaxy G bands below the floor here, and the Galáxias group that joins them (D-17)."""
    return (
        f"Galáxia: as faixas de G {_band_list(labels)} ficam abaixo do piso de "
        f"{fmt.pt(floor, 'count')} objetos e aparecem como n/a. A página Galáxias junta "
        f"essas galáxias no grupo {group} ({group_n} objetos)."
    )


def bright_join_note_simple(labels: list[str], group: str, group_n: str) -> str:
    """Simple-mode wording of ``bright_join_note``: no floor jargon."""
    return (
        f"Galáxia: as faixas de G {_band_list(labels)} têm poucos objetos cada uma e "
        f"ficam sem valor. A página Galáxias junta essas galáxias no grupo {group} "
        f"({group_n} objetos)."
    )


def cmd_note(n_missing: int, n_outside: int, floor: int, n_test: int) -> str:
    """Floor rule of the colour-magnitude map and the two totals that are not on it."""
    share = f" ({fmt.pt(n_outside / n_test, 'pct', dec=1)} do teste)" if n_test > 0 else ""
    return (
        f"Células com menos de {fmt.pt(floor, 'count')} objetos, vazias incluídas, não têm taxa "
        "confiável e aparecem hachuradas, sem valor. Ficam fora do mapa "
        f"{fmt.pt(n_missing, 'count')} objetos sem magnitude G ou sem cor BP-RP e "
        f"{fmt.pt(n_outside, 'count')}{share} fora da área desenhada."
    )


def _regions(n: int) -> str:
    return f"{fmt.pt(n, 'count')} {'região' if n == 1 else 'regiões'}"


def how(by_rate: bool, n_hidden: int, floor: int, hidden_on_map: bool) -> str:
    """Same structure as ``sky_text.how``, with the colour reference replaced by grey level."""
    if not by_rate:
        base = "quanto mais claro o ponto, mais objetos de teste a região tem. "
        if hidden_on_map:
            return base + "Anel vazio não aparece neste modo."
        # Decision D-07: the count layer keeps SEC-02, so a region below the floor shows no n.
        return (
            base
            + f"Regiões com menos de {fmt.pt(floor, 'count')} objetos ficam no tom mais fraco, "
            "com a contagem retida. Anel vazio não aparece neste modo."
        )
    few = f"{_regions(n_hidden)} com menos de {fmt.pt(floor, 'count')} objetos"
    if hidden_on_map:
        tail = f"A {few} não aparece no mapa." if n_hidden == 1 else f"As {few} não aparecem no mapa."
    else:
        tail = f"Anel vazio = {few}, sem taxa confiável."
    return f"quanto mais claro o ponto, maior a taxa de erro da região. {tail}"


def below_note(floor: int) -> str:
    """KPI note under the count of regions below the floor, worded without the word floor."""
    return f"menos de {fmt.pt(floor, 'count')} objetos"


def band_status(reportable: bool, min_pixels: int) -> str:
    """'Situação' cell of the latitude band table (technical mode only)."""
    if reportable:
        return "acima do piso"
    return f"abaixo do piso (mínimo {_regions(min_pixels)})"


def missing_note(by_g: pd.DataFrame) -> str:
    """Same structure as ``missing_note_text``, without the colour key (no web chart highlights a rate)."""
    gone = by_g[by_g["lo"].isna()]
    n = int(gone["n"].sum()) if len(gone) else 0
    if not n:
        return ""
    return (
        f"Faltam {fmt.pt(n, 'count')} galáxias sem magnitude medida, "
        "que não entram na parte de brilho."
    )


def headline_lead(key: str, nets: list[str], winners: list[str]) -> str:
    """One sentence naming the networks of the pairs; no figure is written here."""
    if key == KEY_WIN:
        return f"Superou o LightGBM nas duas classes avaliadas: {', '.join(winners)}."
    return f"Nenhuma rede ({', '.join(nets)}) superou o LightGBM com esta amostra."


def headline_caveat(power_phrase: str, classes: list[str]) -> str:
    """Why a missing difference is not a tie, scoped to the underpowered classes.

    ``classes`` are the labels of the cells without power; empty keeps the unscoped sentence.
    """
    if not classes:
        scope = ""
    elif len(classes) == 1:
        scope = f" na classe {classes[0].lower()}"
    else:
        scope = f" nas classes {' e '.join(c.lower() for c in classes)}"
    return (
        f"Com esta amostra não dá para afirmar que as redes igualam o LightGBM{scope}: "
        f"o que há é {power_phrase}."
    )


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} e {words[-1]}"


def _undecided(g: Mapping) -> bool:
    return ClassVerdict(g["state"]) is ClassVerdict.TIE and bool(g["underpowered"])


def _cell(g: Mapping) -> str:
    """One network in one class; the number is the exported ``diff.text``, never a new one."""
    state = ClassVerdict(g["state"])
    if state is ClassVerdict.NA:
        return f"{g['net']}, {CELL_PHRASE[state]}"
    phrase = f"{CELL_PHRASE[state]}, mas {UNDECIDED}" if _undecided(g) else CELL_PHRASE[state]
    return f"{g['net']}, {phrase} ({g['diff']['text']})"


def _class_sentence(cells: list[Mapping]) -> str:
    label = cells[0]["cls_label"].lower()
    if cells[0]["cls"] != DETAILED_CLASS and all(_undecided(g) for g in cells):
        return f"Em {label}, {UNDECIDED}."
    return f"Em {label}: " + "; ".join(_cell(g) for g in cells) + "."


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
        (
            f"Uma rede só vence o LightGBM se for melhor em {' e também em '.join(labels)}; "
            "o veredito é do par (rede contra LightGBM), não de cada classe."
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
                f"{p['net']} foi melhor só em {_join(better)}, o que não basta para vencer o par."
            )
    if winners:
        verb = "vence" if len(winners) == 1 else "vencem"
        parts.append(f"Resultado: {_join(winners)} {verb} o LightGBM no par.")
    else:
        parts.append("Resultado: nenhuma rede venceu o LightGBM no par.")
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
    return (
        f"Quasares são raros no céu: estima-se que só {prior} dos objetos sejam quasares. "
        f"A regra entregue encontra {completeness} deles, mas estrelas e galáxias são tão "
        "mais numerosas que mesmo uma fração pequena delas tomada por quasar pesa muito "
        "na conta. "
        f"No ponto usado na comparação com as redes, em que o LightGBM encontra {level} "
        f"dos quasares, a pureza dele é {purity} (mediana de {seeds} sementes). "
        "Essa é outra medida, com outro ponto de corte: não é a "
        f"“{C.SKY_PURITY_NAME}” da regra entregue nem a pureza de uma regra ajustada."
    )


def _protocol_state(status: str | None) -> str:
    return _PROTOCOL_STATE.get(status or "", _PROTOCOL_UNKNOWN)


def headline_protocol_text(status: str | None) -> str:
    """Provisional-result line of the Overview headline; same state words as
    ``protocol_state_text``, so a None or unknown status is never called proposed."""
    return f"Protocolo da comparação: {_protocol_state(status)}; o resultado é provisório."


def protocol_state_text(status: str | None, freeze: bool) -> str:
    """State of the comparison protocol and of the validation freeze (D-11).

    ``status`` is the status word of the protocol record, None when it is unreadable; a word
    other than Proposed or Accepted is not worded as either. The artifact only says whether
    the freeze exists, not when it was made (B-03), so no order in time is stated.
    """
    protocol = f"Protocolo da comparação: {_protocol_state(status)}."
    validation = "Validação: congelada." if freeze else "Validação: não consta como congelada."
    return f"{protocol} {validation}"


def sky_purity_source(ci_text: str) -> str:
    """Provenance line of the sky purity card: the test set and the exported interval."""
    return f"{TEST_SOURCE} · {ci_text}"


def fixed_test_source(seeds: str, range_text: str) -> str:
    """Provenance line of the fixed-point purity on the test: the seeds and their min-max."""
    return (
        f"{TEST_SOURCE} · mediana de {seeds} sementes · mín. a máx.: {range_text} "
        f"({CT.NOT_CI_LABEL})"
    )


_FIXED_CUT = "um corte fixo, o mesmo em que as redes neurais foram comparadas ao LightGBM"
# Indexed by card count: (title word, text word, "why" word); one card compares nothing.
_COUNT_WORDS = (None, None, ("Duas", "duas", "dois"), ("Três", "três", "três"))


def purities_text(names: Mapping[str, str], prior: str, keys: list[str]) -> dict:
    """Title and "why" of the purity cards, naming only the cards in ``keys`` (in order);
    no number but the ones inside the names. One card (or none): no "why" panel."""
    words = _COUNT_WORDS[len(keys)] if len(keys) < len(_COUNT_WORDS) else None
    if words is None:
        return {"title": "Pureza de quasar", "why_title": None, "why_text": None}
    title_word, word, why_word = words
    said = {
        "sky": f"“{names['sky']}” é a da regra entregue no conjunto de teste, com o prior "
        f"{prior} do céu.",
        "fixed_test": f"“{names['fixed_test']}” usa {_FIXED_CUT}, e vale a mediana das "
        "sementes.",
        "fixed_val": f"“{names['fixed_val']}” usa "
        + ("esse mesmo corte" if "fixed_test" in keys else f"{_FIXED_CUT},")
        + " no conjunto de validação, não no de teste.",
    }
    return {
        "title": f"{title_word} purezas de quasar",
        "why_title": f"Por que {why_word} números",
        "why_text": " ".join(
            [f"As {word} purezas medem coisas diferentes e não precisam coincidir."]
            + [said[k] for k in keys]
        ),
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
        f", num céu com {prior_text} de quasares (prior {prior})"
        if prior_text and prior_text != NA_WORD and prior
        else ""
    )
    tail = (
        "dos objetos que o modelo chama de quasar são quasares na regra como entregue"
        f"{sky}; a acurácia vale para a mistura do teste."
    )
    if purity_lower:
        return f"Acurácia {accuracy}, mas só {purity} {tail}"
    return f"Acurácia {accuracy}; {purity} {tail}"
