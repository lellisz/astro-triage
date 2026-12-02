"""Método page blocks as HTML (design kit). Pure: no streamlit; no number is written here.

The decision rule is the one text of ``verdict_rule`` (the same as on the Comparação page).
Deep-learning numbers are not written here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Final

from astro_triage.dashboard import fmt, lang
from astro_triage.dashboard import method_notes as notes
from astro_triage.dashboard import verdict_rule as VR
from astro_triage.dashboard.data_headline import pair_names
from astro_triage.dashboard.data_release import CLASSES
from astro_triage.dashboard.html_system import (
    NA,
    details,
    method_note,
    section,
    small_note,
)
from astro_triage.dashboard.lang import tr
from astro_triage.dashboard.limits_pt import omit_record_refs, translate

LEAD: Final = (
    "Um modelo de árvores aprende com objetos cujo tipo já é conhecido pelo espectro "
    "e é testado em objetos que nunca viu."
)
HINT: Final = (
    'Ligue o "Modo técnico" no topo para ver os termos, os detalhes do treino '
    "e as métricas completas."
)
METHOD_TEXT: Final = (
    "O modelo é um LightGBM. O classificador do próprio Gaia (DSC) serve de referência, "
    "e a verdade vem dos espectros do SDSS."
)
LEAD_EN: Final = (
    "A tree model learns from objects whose type is already known from the spectrum "
    "and is tested on objects it has never seen."
)
HINT_EN: Final = (
    'Turn on "Technical mode" at the top to see the terms, the training details '
    "and the full metrics."
)
METHOD_TEXT_EN: Final = (
    "The model is a LightGBM. Gaia's own classifier (DSC) serves as the reference, "
    "and the truth comes from SDSS spectra."
)
SOURCES_EN: Final = (
    "Gaia DR3: photometry, astrometry and the Gaia DSC probabilities.",
    "SDSS: spectra that provide the class labels.",
    "Gaia DSC (Delchambre+2023): reference classifier and origin of the P2 and P3 priors.",
    "Bailer-Jones+2019: origin of the P1 prior.",
)
SOURCES: Final = (
    "Gaia DR3: fotometria, astrometria e as probabilidades do Gaia DSC.",
    "SDSS: espectros que fornecem os rótulos de classe.",
    "Gaia DSC (Delchambre+2023): classificador de referência e origem dos priors P2 e P3.",
    "Bailer-Jones+2019: origem do prior P1.",
)
# Em ordem alfabética. Sem números nas definições: todo número do site vem do JSON exportado.
# Os únicos algarismos permitidos são os dos identificadores P1, P2, P3 e DR3 (ver o teste).
GLOSSARY: Final[tuple[tuple[str, str | None], ...]] = (
    ("Acurácia", "fração de todos os objetos que o modelo classificou certo, somando as três classes."),
    (
        "Aprendizado profundo (DL)",
        "família de modelos baseados em redes neurais com várias camadas.",
    ),
    (
        "Bootstrap",
        "sorteio repetido dos próprios dados de teste, usado para medir a incerteza de cada número.",
    ),
    (
        "Calibração",
        ("se o modelo diz ter certa confiança, ele acerta nessa mesma proporção; um modelo bem"
        " calibrado não exagera nem subestima a própria certeza."),
    ),
    ("Completude", "dos objetos de uma classe que existem, quantos o modelo acha."),
    (
        "Cor BP-RP",
        ("diferença de brilho entre a luz azul (BP) e a vermelha (RP) medida pelo Gaia;"
        " quanto maior, mais vermelho o objeto."),
    ),
    (
        "Crossmatch",
        "cruzamento de catálogos: achar o mesmo objeto no Gaia e no SDSS pela posição no céu.",
    ),
    (
        "Delta (δ)",
        ("margem que uma rede neural precisa superar para vencer o LightGBM; vem de quanto o"
        " próprio LightGBM varia quando é treinado com sementes diferentes."),
    ),
    (
        "Diferença (D)",
        ("quanto o resultado de uma rede neural fica acima ou abaixo do LightGBM; a rede só"
        " vence quando D passa da margem δ."),
    ),
    (
        "Espectro",
        "a medida detalhada da luz de um objeto, que revela o tipo dele com certeza.",
    ),
    (
        "FT-Transformer (FTT)",
        ("rede neural que adapta a arquitetura Transformer, a mesma dos modelos de linguagem,"
        " para dados em tabela."),
    ),
    (
        "Gaia DR3",
        ("terceira grande publicação de dados do satélite Gaia, da Agência Espacial Europeia;"
        " é de onde vêm as medidas de cada objeto."),
    ),
    (
        "Gaia DSC",
        ("classificador oficial do Gaia, que também separa estrelas, galáxias e quasares;"
        " serve de referência para comparar."),
    ),
    (
        "IC",
        "intervalo de confiança: a faixa em que o valor verdadeiro provavelmente está.",
    ),
    (
        "LightGBM (LGBM)",
        ("modelo de árvores de decisão treinadas em sequência, cada uma corrigindo os erros"
        " das anteriores; é o classificador principal deste projeto."),
    ),
    (
        "Magnitude G",
        "brilho do objeto medido pelo Gaia; quanto menor o número, mais brilhante o objeto.",
    ),
    (
        "Matriz de confusão",
        ("tabela que cruza o tipo real de cada objeto com a resposta do modelo, mostrando"
        " quem é confundido com quem."),
    ),
    (
        "MLP",
        ("perceptron multicamadas: rede neural simples em que cada neurônio se liga a todos"
        " os da camada seguinte."),
    ),
    (
        "P1, P2, P3",
        ("três estimativas publicadas da proporção de estrelas, quasares e galáxias no céu."
        " P1 vem de Bailer-Jones e colegas; P2, de Delchambre e colegas para o céu inteiro,"
        " é a condição principal do painel; P3, dos mesmos autores, vale só longe do plano"
        " da galáxia."),
    ),
    (
        "Piso de relato",
        "tamanho mínimo de uma célula para que seu valor seja publicado.",
    ),
    (
        "Poder estatístico",
        ("chance de um teste detectar uma diferença que existe de fato; com pouco poder,"
        " não detectar diferença não quer dizer que os modelos sejam iguais."),
    ),
    (
        "Ponto percentual (p.p.)",
        ("diferença entre duas porcentagens: ir de dez para doze por cento é subir dois"
        " pontos percentuais."),
    ),
    ("Prior", "proporção das classes que o classificador assume que existe no céu."),
    ("Pureza", "dos que o modelo aponta como de uma classe, quantos são dela."),
    (
        "Quasar",
        ("núcleo muito brilhante de uma galáxia distante, alimentado por um buraco negro"
        " gigante; de longe parece uma estrela."),
    ),
    (
        "Redshift",
        ("quanto a luz de um objeto chega esticada para o vermelho; quanto maior, mais"
        " longe está o objeto."),
    ),
    (
        "Regra de decisão",
        ("como o modelo transforma probabilidades em uma resposta. Como entregue usa o"
        " modelo do jeito que foi entregue; ajustada ao prior corrige as probabilidades"
        " para a proporção de classes escolhida."),
    ),
    (
        "SDSS",
        ("Sloan Digital Sky Survey, levantamento que mediu espectros; dá a resposta certa"
        " (o rótulo) usada para treinar e avaliar o modelo."),
    ),
    (
        "Semente",
        ("número que fixa os sorteios internos do treino; treinar com várias sementes mostra"
        " quanto o resultado varia por acaso."),
    ),
)
# Alphabetical in English. Same rules as above: no number in the definitions.
GLOSSARY_EN: Final[tuple[tuple[str, str | None], ...]] = (
    ("Accuracy", "share of all objects the model classified correctly, adding up the three classes."),
    (
        "Bootstrap",
        "repeated resampling of the test data itself, used to measure the uncertainty of each number.",
    ),
    (
        "BP-RP colour",
        ("difference in brightness between the blue light (BP) and the red light (RP) measured by"
        " Gaia; the larger it is, the redder the object."),
    ),
    (
        "Calibration",
        ("if the model states a certain confidence, it is right in that same proportion; a well"
        " calibrated model neither overstates nor understates its own certainty."),
    ),
    ("CI", "confidence interval: the range where the true value probably lies."),
    ("Completeness", "of the objects of a class that exist, how many the model finds."),
    (
        "Confusion matrix",
        ("table that crosses the true type of each object with the answer of the model, showing"
        " who is mistaken for whom."),
    ),
    (
        "Crossmatch",
        "matching of catalogues: finding the same object in Gaia and in SDSS by its position on the sky.",
    ),
    (
        "Decision rule",
        ("how the model turns probabilities into an answer. As shipped uses the model the way it"
        " was delivered; prior-matched corrects the probabilities to the chosen class"
        " proportions."),
    ),
    (
        "Deep learning (DL)",
        "family of models based on neural networks with several layers.",
    ),
    (
        "Delta (δ)",
        ("margin a neural network has to exceed to beat LightGBM; it comes from how much LightGBM"
        " itself varies when trained with different seeds."),
    ),
    (
        "Difference (D)",
        ("how far the result of a neural network is above or below LightGBM; the network only"
        " wins when D exceeds the margin δ."),
    ),
    (
        "FT-Transformer (FTT)",
        ("neural network that adapts the Transformer architecture, the one used by language"
        " models, to tabular data."),
    ),
    (
        "G magnitude",
        "brightness of the object measured by Gaia; the smaller the number, the brighter the object.",
    ),
    (
        "Gaia DR3",
        ("third large data release of the Gaia satellite of the European Space Agency; the"
        " measurements of each object come from it."),
    ),
    (
        "Gaia DSC",
        ("official Gaia classifier, which also separates stars, galaxies and quasars; it serves"
        " as the reference for comparison."),
    ),
    (
        "LightGBM (LGBM)",
        ("model of decision trees trained in sequence, each one correcting the errors of the"
        " previous ones; it is the main classifier of this project."),
    ),
    (
        "MLP",
        ("multilayer perceptron: simple neural network where each neuron connects to all those"
        " of the next layer."),
    ),
    (
        "P1, P2, P3",
        ("three published estimates of the proportion of stars, quasars and galaxies on the sky."
        " P1 comes from Bailer-Jones and colleagues; P2, from Delchambre and colleagues for the"
        " whole sky, is the main condition of the dashboard; P3, by the same authors, holds only"
        " away from the galactic plane."),
    ),
    (
        "Percentage point (pp)",
        "difference between two percentages: going from ten to twelve percent is a rise of two percentage points.",
    ),
    ("Prior", "class proportions the classifier assumes to exist on the sky."),
    ("Purity", "of those the model assigns to a class, how many belong to it."),
    (
        "Quasar",
        ("very bright core of a distant galaxy, powered by a giant black hole; from afar it looks"
        " like a star."),
    ),
    (
        "Redshift",
        "how much the light of an object arrives stretched towards the red; the larger it is, the farther the object.",
    ),
    ("Reporting floor", "minimum size of a cell for its value to be published."),
    (
        "SDSS",
        ("Sloan Digital Sky Survey, a survey that measured spectra; it gives the right answer"
        " (the label) used to train and evaluate the model."),
    ),
    (
        "Seed",
        ("number that fixes the internal random draws of training; training with several seeds"
        " shows how much the result varies by chance."),
    ),
    (
        "Spectrum",
        "the detailed measurement of the light of an object, which reveals its type with certainty.",
    ),
    (
        "Statistical power",
        ("chance that a test detects a difference that really exists; with little power, not"
        " detecting a difference does not mean the models are equal."),
    ),
)
READING_TITLE: Final = "Como ler os números"
GLOSSARY_TITLE: Final = "Glossário"
LIMITS_TITLE: Final = "Limitações da avaliação"
ORIGINAL_TITLE: Final = "Texto original (inglês, sem as citações internas)"
SOURCES_TITLE: Final = "Fontes"
RULE_TITLE: Final = "Regra de decisão"
THREE_LIMITS_TITLE: Final = "Três limitações"
LINKS_TITLE: Final = "Links"
REFERENCES_PATH: Final = Path(__file__).with_name("references.json")
HTTPS_PREFIX: Final = "https://"
UNTRANSLATED: Final = " (sem tradução)"
CROSSMATCH_PREFIX: Final = "Selection by crossmatch"


def mix_sentence(mix: Mapping[str, float]) -> str:
    parts = ", ".join(
        f"{pair_names()[c]} {fmt.pt_pct(mix.get(c, 0.0), 0)}" for c in CLASSES
    )
    return tr(
        "A amostra só tem objetos que o SDSS observou e que casam com o Gaia, então a "
        f"mistura do teste ({parts}) não é a do céu.",
        "The sample only has objects that SDSS observed and that match Gaia, so the class mix "
        f"of the test ({parts}) is not that of the sky.",
    )


def lead_html() -> str:
    return section("Método", LEAD)


def simple_html() -> str:
    return lead_html() + small_note(HINT)


def sources_line() -> str:
    """'Fontes: ...' with the source names (text before the colon of each entry)."""
    names = " · ".join(line.split(":")[0] for line in SOURCES)
    return small_note("Fontes: " + names)


def rule_html() -> str:
    """The decision rule; same renderer and same text as the Comparação page."""
    return section(RULE_TITLE, "", method_note(VR.rule_text()))


def crossmatch_limit(limitations: Sequence[str]) -> str:
    """'Selection by crossmatch' limitation from the artifact; n/a when absent.

    The artifact is in English: that language shows it as it is, without record citations.
    """
    for text in limitations:
        if text.startswith(CROSSMATCH_PREFIX):
            if lang.current() == lang.EN:
                return omit_record_refs(text)
            line, translated = translate(text)
            return line if translated else omit_record_refs(line) + UNTRANSLATED
    return NA


def three_limits_html(limitations: Sequence[str]) -> str:
    """Catalogue intersection, neighbouring regions and the assumed prior."""
    items = [crossmatch_limit(limitations), notes.NEIGHBOUR_NOTE, notes.PRIOR_NOTE]
    return section(THREE_LIMITS_TITLE, "", _list(items))


def glossary_html(entries: Sequence[tuple[str, str | None]] = GLOSSARY) -> str:
    """Term and definition; a term without a definition shows n/a (none is invented)."""
    return "".join(
        f"<div class='at-gl'><b>{escape(term)}</b><span>{escape((text or '').strip() or NA)}</span></div>"
        for term, text in entries
    )


def _list(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{escape(t)}</li>" for t in items) + "</ul>"


def method_html(mix: Mapping[str, float]) -> str:
    """How the model was built and tested: the method sentence and the test-mix caveat."""
    return f"<p class='hs-sen'>{escape(METHOD_TEXT)}</p>" + small_note(
        mix_sentence(mix)
    )


def usage_html(title: str, paragraphs: list[str]) -> str:
    return details(title, "".join(small_note(p) for p in paragraphs))


def reading_html(paragraphs: list[str]) -> str:
    return usage_html(READING_TITLE, paragraphs)


def glossary_details() -> str:
    return details(GLOSSARY_TITLE, glossary_html())


def _references() -> list[tuple[str, str, str]]:
    """(label, note, url) read from the data file; invalid entries are dropped, never raised.

    English reads the ``label_en`` and ``note_en`` keys of the same entry.
    """
    try:
        data = json.loads(REFERENCES_PATH.read_bytes())
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    refs = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        keys = (tr("label", "label_en"), tr("note", "note_en"), "url")
        label, note, url = (entry.get(k) for k in keys)
        if not (isinstance(label, str) and label.strip()):
            continue
        if not (isinstance(url, str) and url.startswith(HTTPS_PREFIX)):
            continue
        refs.append((label.strip(), note.strip() if isinstance(note, str) else "", url))
    return refs


def _link_item(label: str, note: str, url: str) -> str:
    anchor = (
        f'<a href="{escape(url, quote=True)}" target="_blank" '
        f'rel="noopener noreferrer">{escape(label)}</a>'
    )
    return f"<li>{anchor}{' — ' + escape(note) if note else ''}</li>"


def links_html() -> str:
    """References and links from ``references.json``; n/a when there is no valid entry."""
    refs = _references()
    if not refs:
        return section(LINKS_TITLE, "", small_note(NA))
    return section(
        LINKS_TITLE, "", "<ul>" + "".join(_link_item(*r) for r in refs) + "</ul>"
    )


def limitations_html(originals: list[str]) -> str:
    """Translated limitations; the original (English) text is a nested collapsed block."""
    shown = []
    for text in originals:
        line, translated = translate(text)
        shown.append(line if translated else omit_record_refs(line) + UNTRANSLATED)
    nested = details(ORIGINAL_TITLE, _list([omit_record_refs(t) for t in originals]))
    return details(LIMITS_TITLE, _list(shown) + nested)


def sources_html() -> str:
    return section(SOURCES_TITLE, body_html=_list(list(SOURCES)))
