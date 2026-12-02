"""The English export (``en/``) of the bilingual site: no Portuguese, en-US numbers, same values.

Checks run on the committed fixture (the drift guard keeps it equal to a fresh export) and on
synthetic variants that reach the verdict texts the fixture does not.
"""

from __future__ import annotations

import json
import re
from html import unescape
from pathlib import Path

import pytest
from test_web_export_parity import DOCS, FIXTURE_DIR, NAME, _dl_cell, build_release

from astro_triage.dashboard import fmt, html_method, lang, paths
from astro_triage.web_export import __main__ as export

EN_DIR = FIXTURE_DIR / "en"
SIMPLE_FIGURES = ("taxa-por-g-simples", "galaxia-erros-simples", "pureza-sistemas-simples")

# Accented letters, plus Portuguese words without accents that are not English words.
PORTUGUESE = re.compile(
    r"[ãõçáéíóúâêôà]|\b(?:de|da|dos|das|em|na|nas|nos|com|sem|para|por|pelo|pela|que|uma|um|ou|ao|"
    r"mais|menos|entre|cada|objetos|regra|entregue|teste|quasares|estrela|taxa|erro|erros|faixas?|"
    r"modelo|pureza|completude|sementes?|redes?|melhor|pior|vence|fica|piso|ganho|atributo|mediana|"
    r"barra|linha|anel|ponto|tracejado|conjunto|nenhuma?|sobre|quando|esta|esse|essa|IC)\b",
    re.IGNORECASE,
)
PT_FORMAT = re.compile(
    r"\d,(?!\d{3}(?!\d))\d"  # decimal comma (a thousands comma has three digits after it)
    r"|p\.p\."
    r"|\d%? a [−+\-]?\d"  # "a" between the ends of a range
)
SIMPLE_JARGON = re.compile(
    r"bootstrap|\bprior|macro F1|\bfloor\b|calibrat|temperature|redshift|\bP[123]\b|\bbands?\b",
    re.IGNORECASE,
)
# Digits glued to a letter are names ("F1", "P2", "DR3"), not values.
NUMBER = re.compile(r"(?<![A-Za-z\d.,])\d+(?:[.,]\d+)*")
# Text copied from the artifact or reordered by language: values are not compared leaf by leaf.
NOT_PAIRED = ("method.glossary", "method.limitations", "method.links", "galaxies.crossmatch_note")


def _leaves(node: object, path: str = ""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _leaves(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _leaves(v, f"{path}.{i}")
    else:
        yield path.lstrip("."), node


def _svg_texts(svg: str) -> list[str]:
    return [unescape(t) for _, t in re.findall(r"<(text|title|desc)\b[^>]*>([^<]*)</\1>", svg)]


def readable(folder: Path) -> list[tuple[str, str]]:
    """Every (where, text) a reader can get from an export folder: JSON values and SVG text."""
    out = []
    for file in [*sorted(folder.glob("*.json")), folder / "figures" / "figures.json"]:
        doc = json.loads(file.read_text(encoding="utf-8"))
        out += [(f"{file.name}:{p}", v) for p, v in _leaves(doc) if isinstance(v, str)]
    for file in sorted((folder / "figures").glob("*.svg")):
        out += [(file.name, t) for t in _svg_texts(file.read_text(encoding="utf-8"))]
    return out


def violations(texts: list[tuple[str, str]], pattern: re.Pattern) -> list[tuple[str, str, str]]:
    return [
        (where, m.group(0), t)
        for where, t in texts
        if not t.startswith("https://") and (m := pattern.search(t))
    ]


def _variant(tmp_path: Path, monkeypatch, *, win: bool, limitations=None, dl: bool = True) -> Path:
    """Export a synthetic release whose two pairs both win, or both tie without power."""
    root = build_release(tmp_path / "data", dl=dl)
    if dl:
        file = root / "dl" / "eval" / "results_dl.json"
        doc = json.loads(file.read_text(encoding="utf-8"))
        for pair in doc["compare"]["pairs"].values():
            cell = _dl_cell(win)
            if not win:
                cell["classes"]["GALAXY"]["ci"] = [-0.1, 0.1]
            pair["P2"]["0.80"] = cell
        file.write_text(json.dumps(doc), encoding="utf-8")
    if limitations is not None:
        file = root / "eval" / "results.json"
        doc = json.loads(file.read_text(encoding="utf-8"))
        doc["limitations"] = limitations
        file.write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "data"))
    assert export.main(["--release", NAME, "--out", str(tmp_path / "out")]) == 0
    return tmp_path / "out" / NAME


# ---------------------------------------------------------------- layout of the output
def test_english_fixture_mirrors_the_portuguese_names_and_figure_ids() -> None:
    def names(folder: Path) -> set[str]:
        return {p.name for p in folder.glob("*.json")} | {
            f"figures/{p.name}" for p in (folder / "figures").iterdir()
        }

    assert names(EN_DIR) == names(FIXTURE_DIR)
    assert {f"{d}.json" for d in DOCS} <= names(EN_DIR)
    manifests = [
        json.loads((f / "figures" / "figures.json").read_text(encoding="utf-8"))["figures"]
        for f in (FIXTURE_DIR, EN_DIR)
    ]
    assert manifests[0].keys() == manifests[1].keys()


@pytest.mark.parametrize("name", DOCS)
def test_english_has_the_same_keys_and_values(name: str) -> None:
    pt, en = (
        json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        for folder in (FIXTURE_DIR, EN_DIR)
    )
    a, b = (dict(_leaves(d, name)) for d in (pt, en))
    assert a.keys() == b.keys()
    for path, left in a.items():
        right = b[path]
        if path.endswith("generated_at") or path.startswith(NOT_PAIRED):
            continue
        assert type(left) is type(right), (path, left, right)
        if not isinstance(left, str):
            assert left == right, path
        elif left != right and name != "fmt_samples":
            assert _numbers_pt(left) == _numbers_en(right), (path, left, right)


def _numbers_pt(text: str) -> list[str]:
    return sorted(t.replace(".", "").replace(",", ".") for t in NUMBER.findall(text))


def _numbers_en(text: str) -> list[str]:
    return sorted(t.replace(",", "") for t in NUMBER.findall(text))


def test_english_figures_show_the_same_numbers() -> None:
    for file in sorted((FIXTURE_DIR / "figures").glob("*.svg")):
        english = EN_DIR / "figures" / file.name
        pt = " | ".join(_svg_texts(file.read_text(encoding="utf-8")))
        en = " | ".join(_svg_texts(english.read_text(encoding="utf-8")))
        assert _numbers_pt(pt) == _numbers_en(en), file.name


# ---------------------------------------------------------------- language and format
def test_english_fixture_has_no_portuguese_text_nor_format() -> None:
    texts = readable(EN_DIR)
    assert len(texts) > 500
    assert violations(texts, PORTUGUESE) == []
    assert violations(texts, PT_FORMAT) == []


@pytest.mark.parametrize(
    "planted",
    ["sem diferença detectável", "Taxa", "estrela", "IC 95%", "calibração"],
)
def test_portuguese_detector_flags_a_planted_term(tmp_path, planted) -> None:
    import shutil

    folder = tmp_path / "en"
    shutil.copytree(EN_DIR, folder)
    meta = folder / "meta.json"
    doc = json.loads(meta.read_text(encoding="utf-8"))
    doc["seal_text"] = f"PROVISIONAL {planted}"
    meta.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    svg = folder / "figures" / "calibracao.svg"
    text = svg.read_text(encoding="utf-8")
    assert ">Perfect calibration<" in text
    svg.write_text(text.replace(">Perfect calibration<", f">{planted}<"), encoding="utf-8")
    flagged = {where for where, _, _ in violations(readable(folder), PORTUGUESE)}
    assert flagged == {"meta.json:seal_text", "calibracao.svg"}


@pytest.mark.parametrize("planted", ["96,4%", "0,5 pp", "+1.00 p.p.", "1.0 a 2.0"])
def test_format_detector_flags_portuguese_numbers(planted) -> None:
    assert violations([("t", planted)], PT_FORMAT)


def test_format_detector_accepts_english_numbers() -> None:
    ok = ["12,345 objects", "96.4% to 98.0%", "−1.00 pp", "P1, P3", "n/a", "a 95% CI"]
    assert violations([("t", t) for t in ok], PT_FORMAT) == []


@pytest.mark.parametrize("win", [True, False], ids=["both-win", "tie-without-power"])
def test_other_verdicts_have_no_portuguese(tmp_path, monkeypatch, win) -> None:
    out = _variant(tmp_path, monkeypatch, win=win)
    texts = readable(out / "en")
    assert violations(texts, PORTUGUESE) == []
    assert violations(texts, PT_FORMAT) == []
    key = json.loads((out / "en" / "overview.json").read_text(encoding="utf-8"))["headline"]
    assert key["title"] == ("A win over LightGBM" if win else "No network beat LightGBM")


def test_release_without_dl_has_no_portuguese(tmp_path, monkeypatch) -> None:
    out = _variant(tmp_path, monkeypatch, win=False, dl=False)
    assert violations(readable(out / "en"), PORTUGUESE) == []


def test_unknown_verdict_token_gives_an_english_error(tmp_path, monkeypatch) -> None:
    root = build_release(tmp_path / "data")
    file = root / "dl" / "eval" / "results_dl.json"
    file.write_text(file.read_text(encoding="utf-8").replace("X wins", "zzz"), encoding="utf-8")
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "data"))
    assert export.main(["--release", NAME, "--out", str(tmp_path / "out")]) == 0
    doc = json.loads((tmp_path / "out" / NAME / "en" / "compare.json").read_text(encoding="utf-8"))
    assert doc["error_text"].startswith("unknown pair verdict in")
    assert violations(readable(tmp_path / "out" / NAME / "en"), PORTUGUESE) == []


def test_artifact_limitations_are_shown_as_they_are_without_record_citations(
    tmp_path, monkeypatch
) -> None:
    originals = [
        "Selection by crossmatch with SDSS favours bright objects.",
        "Sensitivity sweep S has point estimates only (no bootstrap), per ADR 0003.",
    ]
    wanted = [originals[0], "Sensitivity sweep S has point estimates only (no bootstrap)."]
    out = _variant(tmp_path, monkeypatch, win=True, limitations=originals)
    method = json.loads((out / "en" / "method.json").read_text(encoding="utf-8"))
    assert [item["text"] for item in method["limitations"]] == wanted
    galaxies = json.loads((out / "en" / "galaxies.json").read_text(encoding="utf-8"))
    assert galaxies["crossmatch_note"] == wanted[0]
    assert method["three_limits"][0] == wanted[0]
    assert not violations(readable(out / "en"), re.compile(r"\bADRs?\b"))


def test_simple_mode_english_has_no_jargon() -> None:
    def load(name: str) -> dict:
        return json.loads((EN_DIR / f"{name}.json").read_text(encoding="utf-8"))

    meta, compare, graficos = load("meta"), load("compare"), load("graficos")
    texts = [("names", v) for v in meta["purity_names"].values()]
    texts += [("condition", s["condition_simple"]) for s in meta["states"] if s["condition_simple"]]
    texts.append(("fixed_point", compare["fixed_point"]["text_simple"]))
    if graficos["error_by_g"]["bright_join"]:
        texts.append(("join", graficos["error_by_g"]["bright_join"]["text_simple"]))
    for fid in SIMPLE_FIGURES:
        svg = (EN_DIR / "figures" / f"{fid}.svg").read_text(encoding="utf-8")
        texts += [(fid, t) for t in _svg_texts(svg)]
    assert len(texts) > 20
    assert violations(texts, SIMPLE_JARGON) == []
    assert violations([("t", "purity at prior P2")], SIMPLE_JARGON)


def test_english_verdict_words_and_seal() -> None:
    meta = json.loads((EN_DIR / "meta.json").read_text(encoding="utf-8"))
    compare = json.loads((EN_DIR / "compare.json").read_text(encoding="utf-8"))
    assert meta["seal_text"] == f"PROVISIONAL · {NAME}"
    assert {p["text"] for p in compare["pairs"]} == {
        "no pair win, LightGBM stays",
        "wins the pair, with a win in both classes",
    }
    assert {g["word"] for g in compare["grid"]} <= {
        "better",
        "no detectable difference",
        "worse (descriptive)",
        "n/a",
    }


def test_english_glossary_matches_the_portuguese_one_in_size_and_has_no_new_digits() -> None:
    assert len(html_method.GLOSSARY_EN) == len(html_method.GLOSSARY)
    terms = [t for t, _ in html_method.GLOSSARY_EN]
    assert terms == sorted(terms, key=str.lower)
    for term, definition in html_method.GLOSSARY_EN:
        left = re.sub(r"P[123]|DR3", "", f"{term} {definition}")
        assert not re.search(r"\d", left), term


# ---------------------------------------------------------------- formatter and switch
def test_formatter_in_english_and_portuguese_default() -> None:
    with lang.use(lang.EN):
        assert fmt.pt(1234567, "count") == "1,234,567"
        assert fmt.pt(0.964, "pct") == "96.4%"
        assert fmt.pt(-0.0014, "pp") == "−0.14 pp"
        assert fmt.pt_margin(0.0005) == "0.05 pp"
        assert fmt.pt_range(0.0088, 0.0105, "pct", point=0.010) == "0.9% to 1.1%"
        assert fmt.pt_ci_label() == "95% CI"
        assert fmt.pt_int(1000) == "1,000" and fmt.pt_g(0.5) == "0.5"
        assert fmt.pt(None, "pct") == "n/a"
    assert fmt.pt(1234567, "count") == "1.234.567"
    assert fmt.pt_ci_label() == "IC 95%"


def test_language_is_restored_after_an_error_and_unknown_is_refused() -> None:
    with pytest.raises(RuntimeError), lang.use(lang.EN):
        raise RuntimeError
    assert lang.current() == lang.PT
    with pytest.raises(ValueError), lang.use("fr"):
        pass


# ---------------------------------------------------------------- publishing over a previous one
def test_a_previous_bilingual_export_is_replaced(tmp_path, monkeypatch) -> None:
    out = _variant(tmp_path, monkeypatch, win=True)
    assert export.main(["--release", NAME, "--out", str(tmp_path / "out")]) == 0
    assert (out / "en" / "figures" / "figures.json").is_file()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [NAME]
    assert lang.current() == lang.PT


@pytest.mark.parametrize("stray", ["en/notes.txt", "en/figures/sub/x", "en/en/meta.json"])
def test_a_foreign_file_inside_en_refuses_and_keeps_everything(tmp_path, monkeypatch, stray) -> None:
    out = _variant(tmp_path, monkeypatch, win=True)
    foreign = out / stray
    foreign.parent.mkdir(parents=True, exist_ok=True)
    foreign.write_text("mine", encoding="utf-8")
    before = sorted(p for p in out.rglob("*"))
    assert export.main(["--release", NAME, "--out", str(tmp_path / "out")]) == 1
    assert sorted(p for p in out.rglob("*")) == before
