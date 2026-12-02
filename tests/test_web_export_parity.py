"""Web export parity (ADR 0008 section 6): every exported value equals its source function.

The export is a reshaping of dashboard functions; these tests compare, with exact equality, the
JSON documents with the direct output of those functions, on a synthetic release (tmp_path) and,
when ``ASTRO_DATA_ROOT`` has it, on the real ``full_v0``. A drift guard regenerates the
synthetic export and compares it with the versioned fixture the Next.js build reads.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from astro_triage.dashboard import compare_model as CM
from astro_triage.dashboard import (
    constants,
    data_charts,
    data_galaxy_prior,
    data_headline,
    data_sky,
    fmt,
    method_model,
    overview_model,
    paths,
    sky_model,
    ui_state,
)
from astro_triage.dashboard import data as D
from astro_triage.dashboard import verdict_rule as VR
from astro_triage.dashboard.ui_state import UiState
from astro_triage.web_export import __main__ as export
from astro_triage.web_export import graficos, pages

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "web" / "test" / "fixtures" / "fixture_v0"
NAME = "fixture_v0"
DOCS = (
    "meta",
    "overview",
    "sky",
    "galaxies",
    "compare",
    "method",
    "fmt_samples",
    "graficos",
)
PIXELS = {100: 14, 101: 14, 102: 14, 103: 3}  # pixel -> test objects; 103 is below the floor
FLOOR = {"min_objects": 5, "min_pixels": 2}
CLASSES = ("STAR", "GALAXY", "QSO")
LIMITATIONS = [
    "Selection by crossmatch with SDSS favours bright objects.",
    "A second limitation, plain text.",
]
SIMPLE_FORBIDDEN = re.compile(r"\bP[123]\b|\bprior\b|\bbandas?\b", re.IGNORECASE)
RESULTS_DL_MD ="# DL\n\n## Limitations\n\n- Only one seed was run.\n- Second bullet.\n\n## End\n"


# ------------------------------------------------------------------ synthetic release
def _cell(point: float, half: float = 0.02) -> dict:
    return {"status": "ok", "point": point, "lo": point - half, "hi": point + half}


def _models(pur: float, com: float, gpur: float, gcom: float) -> dict:
    metrics = {
        "purity/QSO": _cell(pur),
        "completeness/QSO": _cell(com),
        "purity/GALAXY": _cell(gpur),
        "completeness/GALAXY": _cell(gcom),
        "macro_f1": _cell(0.6),
    }
    return {
        "lgbm_full": {"metrics": metrics, "detail": {"accuracy": 0.7251}},
        "lgbm_noind": {"metrics": {"macro_f1": _cell(0.55)}, "detail": {}},
        "dsc_allosmod": {"metrics": {"macro_f1": _cell(0.5)}, "detail": {}},
    }


def _results() -> dict:
    priors = {}
    for i, p in enumerate(("P1", "P2", "P3")):
        priors[p] = {
            "prior": {"QSO": (0.005, 0.0158, 0.05)[i]},
            "prior_source": f"source {p}",
            "n_rows": 1000 + i,
            "floor": {"GALAXY": {"n": 30 + i, "passes": True}},
            "variants": {
                "as_shipped": {"models": _models(0.30 + i / 100, 0.90, 0.40, 0.85)},
                "prior_matched": {"models": _models(0.40 + i / 10, 0.80, 0.50 + i / 10, 0.7)},
            },
        }
    c_sdsc = {
        "n_rows": 321,
        "priors": {
            "P0": {
                "variants": {
                    "prior_matched": {
                        "models": _models(0.5, 0.5, 0.5, 0.5),
                        "diffs": {
                            "lgbm_full - dsc_allosmod": {"macro_f1": _cell(0.1, 0.05)},
                            "lgbm_full - lgbm_noind": {"macro_f1": _cell(0.05, 0.05)},
                        },
                    }
                }
            }
        },
    }
    return {
        "meta": {
            "header": "PROVISIONAL synthetic",
            "floor": FLOOR,
            "n_boot": 100,
            "n_test": sum(PIXELS.values()),
            "n_test_pixels": len(PIXELS),
            "pi_src_combmod": {"STAR": 0.9, "GALAXY": 0.09, "QSO": 0.01},
            "n_by_class": {"STAR": 20, "GALAXY": 15, "QSO": 10},
        },
        "populations": {"a_all": {"n_rows": 999, "priors": priors}, "c_sdsc": c_sdsc},
        "limitations": LIMITATIONS,
    }


def _train_report() -> dict:
    def entry(model: str) -> dict:
        return {
            "model_id": model,
            "n_features": 12,
            "best_iteration": 77,
            "temperature": 1.25,
            "train_class_fractions": {"STAR": 0.5, "GALAXY": 0.3, "QSO": 0.2},
            "gain_top10": [
                {"feature": "f_a", "share": 0.4},
                {"feature": "f_b", "share": 0.6},
            ],
            "val_calibration_fitted_here": {"accuracy": 0.7, "macro_f1": 0.6},
        }

    return {
        "models": [entry(m) for m in D.MODELS],
        "n_per_fold": {"train": 10, "val": 6, "test": sum(PIXELS.values())},
    }


def _dl_cell(win_galaxy: bool) -> dict:
    qso = {
        "d": 0.1,
        "ci": [0.05, 0.15],
        "delta": 0.02,
        "class_verdict": "win",
        "purity_seed": {
            "lgbm_full": {"min": 0.3, "median": 0.4, "max": 0.5},
            "mlp_full": {"min": 0.35, "median": 0.45, "max": 0.55},
        },
    }
    galaxy = (
        {"d": 0.1, "ci": [0.05, 0.15], "delta": 0.02, "class_verdict": "win"}
        if win_galaxy
        else {"d": 0.001, "ci": [-0.01, 0.01], "delta": 0.02, "class_verdict": "tie"}
    )
    return {
        "role": "headline",
        "verdict": "X wins" if win_galaxy else "tie: LightGBM stays",
        "classes": {"QSO": qso, "GALAXY": galaxy},
    }


def _results_dl() -> dict:
    return {
        "compare": {
            "pairs": {
                "mlp_full-lgbm_full": {"P2": {"0.80": _dl_cell(False)}},
                "ftt_full-lgbm_full": {"P2": {"0.80": _dl_cell(True)}},
            }
        }
    }


def _bp_rp(sid: int) -> float:
    """Deterministic colour: three columns, a gap (NaN) and a value off the grid, no RNG."""
    if sid % 11 == 0:
        return float("nan")
    if sid % 13 == 0:
        return 3.2
    return 0.1 + 0.5 * ((sid // 2) % 3)


def build_release(base: Path, name: str = NAME, *, dl: bool = True) -> Path:
    """Write a complete synthetic release under ``base/interim/<name>``; return its root."""
    root = base / "interim" / name
    (root / "eval").mkdir(parents=True)
    rng = np.random.default_rng(20261025)
    rows = []
    sid = 0
    for hp, n_test in PIXELS.items():
        for fold, n in (("test", n_test), ("train", 2), ("val", 1)):
            for _ in range(n):
                sid += 1
                cls = CLASSES[sid % 3]
                z = {"STAR": 0.0, "GALAXY": 0.05 + sid / 100, "QSO": 0.6 + sid / 50}[cls]
                rows.append((sid, cls.lower(), z, hp, fold, 10.0 + hp % 7, 15.0 + sid))
    ids, cls_, z, hp, fold, lon, mag = zip(*rows, strict=True)
    labels = pd.DataFrame(
        {
            "source_id": ids,
            "sdss_class": cls_,
            "sdss_z": z,
            "healpix_l5": hp,
            "fold": fold,
            "ra": [r % 360 + 0.5 for r in lon],
            "dec": [(r % 80) - 40.0 for r in lon],
            "l": [(r * 37) % 360 for r in lon],
            "b": [((i * 13) % 140) - 70.0 for i, r in enumerate(lon)],
            "classprob_dsc_allosmod_star": rng.uniform(0, 1, len(ids)),
            "classprob_dsc_allosmod_galaxy": rng.uniform(0, 1, len(ids)),
            "classprob_dsc_allosmod_qso": rng.uniform(0, 1, len(ids)),
        }
    )
    labels.to_parquet(root / "labels.parquet")
    pd.DataFrame(
        {
            "source_id": ids,
            "phot_g_mean_mag": mag,
            "astrometric_params_solved": 31,
            "bp_rp": [_bp_rp(i) for i in ids],
        }
    ).to_parquet(root / "features.parquet")
    test_ids = [i for i, f in zip(ids, fold, strict=True) if f == "test"]
    for m in D.MODELS:
        p = rng.dirichlet([1.2, 1.0, 0.8], len(test_ids))
        frame = {"source_id": test_ids}
        for j, c in enumerate(("star", "galaxy", "qso")):
            frame[f"p_cal_{c}"] = p[:, j]
            frame[f"p_raw_{c}"] = p[:, j]
        pd.DataFrame(frame).to_parquet(root / f"predictions_{m}_v0.parquet")
    write = lambda p, obj: p.write_text(json.dumps(obj), encoding="utf-8")
    write(root / "eval" / "results.json", _results())
    write(root / "train_report.json", _train_report())
    if dl:
        (root / "dl" / "eval").mkdir(parents=True)
        write(root / "dl" / "eval" / "results_dl.json", _results_dl())
        (root / "dl" / "eval" / "results_dl.md").write_text(RESULTS_DL_MD, encoding="utf-8")
    return root


@pytest.fixture
def synthetic(tmp_path, monkeypatch) -> D.Release:
    build_release(tmp_path)
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    return export._load(NAME)


# ------------------------------------------------------------------ parity (acceptance 1, 2)
def _docs(rel: D.Release) -> dict:
    return export._documents(rel)


def _rows_by_state(doc: dict) -> dict:
    return {(r["rule"], r["prior"]): r for r in doc["rows"]}


def _no_digit_left(text: str, *allowed: str) -> bool:
    for part in allowed:
        text = text.replace(part, "")
    return re.search(r"\d", text) is None


def assert_purity_names(meta: dict, cmp_: dict) -> None:
    """B1 / D-19: purity names and conditions come from constants, numbers from ``fmt.pt``."""
    level, rule_prior = VR.RULE_COMPLETENESS, VR.RULE_PRIOR
    shown = fmt.pt(level, "level")
    names = meta["purity_names"]
    assert names == constants.purity_names(level)
    assert set(names) == {"sky", "fixed_test", "fixed_val"}
    assert len(set(names.values())) == len(names)
    assert shown in names["fixed_test"] and shown in names["fixed_val"]
    assert meta["fixed_condition"] == constants.fixed_condition(level, rule_prior)
    assert _no_digit_left(meta["fixed_condition"], shown, rule_prior)
    for s, (rule, prior) in zip(meta["states"], overview_model.ROW_ORDER, strict=True):
        shipped = rule is ui_state.Rule.SHIPPED
        assert s["condition_tech"] == constants.condition_tech(rule.value, prior)
        assert s["condition_tech"].endswith(f" · {prior}")
        assert s["purity_name"] == (
            names["sky"] if shipped else constants.matched_purity_name(prior)
        )
        assert prior in s["purity_name"] or shipped
        assert s["condition_simple"] == (constants.SKY_CONDITION_SIMPLE if shipped else None)
        assert _no_digit_left(s["condition_tech"] + s["purity_name"], prior)
    # The simple mode shows the names and the shipped condition: D-06 forbids the prior
    # codes, the word "prior" and the sky bands there.
    simple = [*names.values(), constants.SKY_CONDITION_SIMPLE]
    for text in simple:
        assert not SIMPLE_FORBIDDEN.search(text), text
        assert _no_digit_left(text, shown), text
    if cmp_["status"] == "ok":
        fp = cmp_["fixed_point"]
        assert fmt.pt(float(fp["level"]), "level") in names["fixed_test"]
        assert meta["fixed_condition"].endswith(f" · {fp['prior']}")


def assert_parity(rel: D.Release) -> None:
    """Exact equality of the exported values with the direct output of their source."""
    docs = export.clean(_docs(rel))
    meta, ov, sky, gal, cmp_, met = (
        docs[k] for k in ("meta", "overview", "sky", "galaxies", "compare", "method")
    )
    # meta.states == ROW_ORDER
    assert [(s["rule"], s["prior"]) for s in meta["states"]] == [
        (r.value, p) for r, p in overview_model.ROW_ORDER
    ]
    assert_purity_names(meta, docs["compare"])
    # overview.rows[i].purity == overview_model.build(...) of the same state
    shipped = data_headline.shipped_state(rel, pages.MODEL)
    matched = data_headline.prior_states(rel, pages.MODEL)
    defs = data_headline.accuracy_defs(rel, pages.MODEL)
    assert len(ov["rows"]) == len(overview_model.ROW_ORDER)
    for i, (rule, prior) in enumerate(overview_model.ROW_ORDER):
        want = overview_model.build(shipped, matched, defs, UiState(rule, prior, False))
        v = want.selected.purity
        got = ov["rows"][i]
        assert (got["rule"], got["prior"]) == (rule.value, prior)
        assert got["purity"]["point"] == v.point
        assert got["purity"]["lo"] == (None if v.ci is None else v.ci.lo)
        assert got["purity"]["hi"] == (None if v.ci is None else v.ci.hi)
        c = want.selected.completeness
        assert got["completeness"]["point"] == c.point
    # sky.regions == test_pixel_stats
    stats = data_sky.test_pixel_stats(rel, pages.MODEL, D.pixel_table(rel))
    floor = int(rel.meta["floor"]["min_objects"])
    assert len(sky["regions"]) == len(stats) > 0
    for got, (_, row) in zip(sky["regions"], stats.iterrows(), strict=True):
        assert got["below_floor"] == (int(row["n"]) < floor)
        if got["below_floor"]:
            assert got["hp"] is None and got["n"] is None
        else:
            assert got["hp"] == int(row["healpix_l5"])
            assert got["n"] == int(row["n"])
    reportable = stats[stats["n"] >= floor]
    top = data_sky.top_error_regions(stats, floor)
    assert [t["hp"] for t in sky["top_regions"]] == [int(h) for h in top["healpix_l5"]]
    assert {t["hp"] for t in sky["top_regions"]} <= {int(h) for h in reportable["healpix_l5"]}
    assert all(t["n"] >= floor for t in sky["top_regions"])
    # REV-02: with the below-floor regions hidden the count text must not describe them.
    assert "tom mais fraco" in sky["texts"]["how_count"]
    assert "tom mais" not in sky["texts"]["how_count_hidden"]
    assert sky["texts"]["how_count_hidden"].startswith(sky["texts"]["how_count"][:40])
    assert sky["cards"]["n_regions"]["value"] == sky_model.cards(stats, rel.meta).n_regions
    # galaxies.blocks == load_galaxy_prior_block
    for rule in ("as_shipped", "prior_matched"):
        block = data_galaxy_prior.load_galaxy_prior_block(rel, rule)
        assert len(gal["blocks"][rule]) == len(block.priors)
        for k, p in enumerate(block.priors):
            got = gal["blocks"][rule][k]
            assert got["prior"] == p.prior
            assert got["purity"]["point"] == (None if p.purity is None else p.purity.point)
            assert got["purity"]["lo"] == (None if p.purity is None else p.purity.lo)
            assert got["purity"]["hi"] == (None if p.purity is None else p.purity.hi)
    # compare.grid == compare_model.build(results)
    results = _results_dl_of(rel)
    if results is None:
        assert cmp_["status"] == "unavailable" and cmp_["grid"] is None
    else:
        grid = CM.build(results).grid
        assert cmp_["status"] == "ok" and len(cmp_["grid"]) == len(grid) > 0
        for k, g in enumerate(grid):
            assert cmp_["grid"][k]["state"] == g.state.value
            assert (cmp_["grid"][k]["cls"], cmp_["grid"][k]["net"]) == (g.cls, g.net)
    assert "Azul" not in gal["technical"]["missing_note"]
    nets = [n for n in gal["networks"].values() if n is not None]
    assert (gal["power_note"] is not None) == any(n["underpowered"] for n in nets)
    if results is not None:
        assert "power_note" not in cmp_
        assert [p["reference"] for p in cmp_["purity"]].count(True) == 1
        for p in cmp_["purity"]:
            assert (p["net"] is None) == p["reference"]
        assert all(g["cls_label"] for g in cmp_["grid"])
    # method.facts.n_test == method_facts(rel).n_test
    facts = method_model.method_facts(rel)
    assert met["facts"]["n_test"]["text"] == facts.n_test
    assert met["facts"]["n_test"]["value"] == rel.meta["n_test"]
    assert met["facts"]["n_boot"]["text"] == facts.n_boot
    assert_graficos_parity(rel, docs)


def _same_est(got: dict, point: float, lo: float, hi: float) -> None:
    assert (got["point"], got["lo"], got["hi"]) == (point, lo, hi)


def _assert_rows(rows: list[dict], table: pd.DataFrame, floor: int) -> None:
    placed = table[table["lo"].notna()]
    assert len(rows) == len(placed) > 0
    for got, (_, r) in zip(rows, placed.iterrows(), strict=True):
        assert got["label"] == r["label"]
        assert got["n"]["value"] == int(r["n"])
        assert got["below_floor"] == (int(r["n"]) < floor)
        if got["below_floor"]:
            assert got["errors"]["value"] is None and got["rate"]["point"] is None
        else:
            assert got["errors"]["value"] == int(r["errors"])
            _same_est(got["rate"], r["rate"], r["ci_lo"], r["ci_hi"])


def assert_cmd_parity(rel: D.Release, cmd: dict, floor: int) -> None:
    """The 252 cells of the map equal ``cmd_cells``; below the floor nothing but the flag."""
    grid = data_charts.cmd_cells(rel, graficos.MODEL)
    g_edges, c_edges = data_charts.cmd_edges()
    assert cmd["g_edges"] == g_edges.tolist() and cmd["c_edges"] == c_edges.tolist()
    assert len(cmd["g_edges"]) == 19 and len(cmd["c_edges"]) == 15
    assert len(cmd["cells"]) == len(grid.cells) == 252
    assert cmd["n_missing"]["value"] == grid.n_missing
    assert cmd["n_outside"]["value"] == grid.n_outside
    for t in (*cmd["g_ticks"], *cmd["c_ticks"]):
        assert t["text"] == fmt.pt(t["value"], "num", dec=0 if t in cmd["g_ticks"] else 1)
    reportable = []
    for got, (_, want) in zip(cmd["cells"], grid.cells.iterrows(), strict=True):
        assert (got["gi"], got["ci"]) == (want["gi"], want["ci"])
        assert got["below_floor"] == (int(want["n"]) < floor)
        if got["below_floor"]:
            assert got["n"]["value"] is None and got["errors"]["value"] is None
            assert (got["rate"]["point"], got["rate"]["lo"], got["rate"]["hi"]) == (None,) * 3
        else:
            reportable.append(got)
            assert got["n"]["value"] == int(want["n"])
            assert got["errors"]["value"] == int(want["errors"])
            _same_est(got["rate"], want["rate"], want["ci_lo"], want["ci_hi"])
    assert cmd["cap"]["count"] == max((c["n"]["value"] for c in reportable), default=None)
    assert cmd["cap"]["rate"] == max((c["rate"]["point"] for c in reportable), default=None)
    assert len(cmd["g_labels"]) == 18 and len(cmd["c_labels"]) == 14
    for i, label in enumerate(cmd["g_labels"]):
        assert label == fmt.pt_range(g_edges[i], g_edges[i + 1], "num", 1)
    for i, label in enumerate(cmd["c_labels"]):
        assert label == fmt.pt_range(c_edges[i], c_edges[i + 1], "num", 2)
    cap = cmd["cap"]
    assert cap["rate_text"] == (None if cap["rate"] is None else fmt.pt(cap["rate"], "pct"))
    assert cap["count_text"] == (None if cap["count"] is None else fmt.pt(cap["count"], "count"))
    assert (cap["rate_zero_text"], cap["count_zero_text"]) == ("0,0%", "0")
    assert int(grid.cells["n"].sum()) + grid.n_missing + grid.n_outside == len(rel.test)


def assert_graficos_parity(rel: D.Release, docs: dict) -> None:
    """Every bin, rate row and confusion cell of graficos.json equals ``data_charts``."""
    doc = docs["graficos"]
    floor = int(rel.meta["floor"]["min_objects"])
    model = graficos.MODEL
    assert doc["floor"] == floor and doc["ece"] is None
    assert_cmd_parity(rel, doc["cmd"], floor)
    for series in doc["calibration"]["series"]:
        frame = data_charts.calibration_bins(rel, model)[series["cls"]]
        assert len(series["bins"]) == len(frame) > 0
        for got, (_, r) in zip(series["bins"], frame.iterrows(), strict=True):
            assert got["n"]["value"] == int(r["n"])
            assert got["below_floor"] == (int(r["n"]) < floor)
            if got["below_floor"]:
                assert got["p_mean"]["value"] is None and got["freq"]["point"] is None
                assert got["raw_p_mean"] is None and got["raw_freq"] is None
            else:
                assert got["p_mean"]["value"] == r["mean_pred"]
                _same_est(got["freq"], r["observed"], r["ci_lo"], r["ci_hi"])
                assert got["raw_p_mean"] == r["raw_mean_pred"]
                assert got["raw_freq"] == r["raw_observed"]
    for key, by in (("error_by_g", "G"), ("error_by_z", "z")):
        tables = data_charts.error_by(rel, model, by)
        assert [s["cls"] for s in doc[key]["series"]] == list(tables)
        for series in doc[key]["series"]:
            table = tables[series["cls"]]
            _assert_rows(series["rows"], table, floor)
            gone = table[table["lo"].isna()]
            assert series["missing"]["value"] == int(gone["n"].sum())
    cells = data_charts.confusion_cells(rel, model)
    assert [r["true"] for r in doc["confusion"]["rows"]] == list(CLASSES)
    flat = [(r, c) for r in doc["confusion"]["rows"] for c in r["cells"]]
    assert len(flat) == len(cells) == 9
    for (row, got), (_, want) in zip(flat, cells.iterrows(), strict=True):
        assert (row["true"], got["pred"]) == (want["true"], want["pred"])
        assert row["n"]["value"] == int(want["row_n"])
        assert got["diagonal"] == (want["true"] == want["pred"])
        assert got["below_floor"] == (int(want["n"]) < floor)
        if got["below_floor"]:
            assert got["n"]["value"] is None and got["share"]["point"] is None
        else:
            assert got["n"]["value"] == int(want["n"])
            _same_est(got["share"], want["share"], want["ci_lo"], want["ci_hi"])
    # the same LightGBM reliability bins as overview.technical.calibration where n >= floor
    shown = docs["overview"]["technical"]["calibration"]
    for series in doc["calibration"]["series"]:
        old = shown[series["cls"]]
        assert len(old) == len(series["bins"])
        for want, got in zip(old, series["bins"], strict=True):
            assert want["n"] == got["n"]["value"]
            if not got["below_floor"]:
                assert want["p_mean"] == got["p_mean"]["value"]
                assert want["freq"] == got["freq"]["point"]
    # the GALAXY by-z rows are those of galaxies.technical.by_z (same function, same edges)
    galaxy_z = next(s for s in doc["error_by_z"]["series"] if s["cls"] == "GALAXY")
    old_z = docs["galaxies"]["technical"]["by_z"]
    assert len(old_z) == len(galaxy_z["rows"]) > 0
    for want, got in zip(old_z, galaxy_z["rows"], strict=True):
        assert (want["label"], want["n"]) == (got["label"], got["n"])
        if want["reportable"]:
            assert want["errors"] == got["errors"] and want["rate"] == got["rate"]


def _results_dl_of(rel: D.Release) -> dict | None:
    from astro_triage.dashboard import data_dl

    return data_dl.load_results_dl(rel)


def test_parity_on_synthetic_release(synthetic) -> None:
    assert_parity(synthetic)


def _dense_release() -> D.Release:
    """100 objects in one cell, 3 in another, 2 off the grid, 1 without colour (floor 5)."""
    g = [15.2] * 100 + [18.7] * 3 + [15.2, 21.5, 15.2]
    c = [0.6] * 100 + [1.4] * 3 + [3.6, 0.6, math.nan]
    err = ([True] * 20 + [False] * 80) + [True, False, False] + [False] * 3
    test = pd.DataFrame({"phot_g_mean_mag": g, "bp_rp": c, f"err_{graficos.MODEL}": err})
    results = {"meta": {"floor": FLOOR}}
    return D.Release("dense", ROOT, results, {}, pd.DataFrame(), test, 0)


def test_cmd_block_of_a_dense_release_matches_the_grid_and_hides_small_cells() -> None:
    rel = _dense_release()
    cmd = export.clean(graficos._cmd(rel, FLOOR["min_objects"]))
    assert_cmd_parity(rel, cmd, FLOOR["min_objects"])
    shown = [c for c in cmd["cells"] if not c["below_floor"]]
    assert len(shown) == 1 and shown[0]["n"]["value"] == 100
    assert shown[0]["errors"]["value"] == 20 and shown[0]["rate"]["point"] == 0.2
    assert (cmd["cap"]["rate"], cmd["cap"]["count"]) == (0.2, 100)
    assert (cmd["cap"]["rate_text"], cmd["cap"]["count_text"]) == ("20,0%", "100")
    assert (cmd["n_missing"]["value"], cmd["n_outside"]["value"]) == (1, 2)
    three = next(c for c in cmd["cells"] if (c["gi"], c["ci"]) == (13, 7))
    assert three["below_floor"] and three["n"]["value"] is None  # 3 objects, floor 5
    assert three["errors"]["value"] is None and three["rate"]["point"] is None
    assert "5" in cmd["note"]


def test_cmd_json_has_no_per_object_data_and_stays_small(synthetic) -> None:
    doc = export.clean(_docs(synthetic))["graficos"]
    forbidden = {"source_id", "ra", "dec", "l", "b", "healpix_l5", "hp"}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            assert not forbidden & set(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            assert len(node) <= 252
            for v in node:
                walk(v)

    walk(doc)
    assert len(json.dumps(doc["cmd"]).encode()) < 150 * 1024


def test_graficos_without_bp_rp_has_no_map(synthetic) -> None:
    rel = dataclasses.replace(synthetic, test=synthetic.test.drop(columns=["bp_rp"]))
    assert graficos.graficos(rel)["cmd"] is None


def test_parity_detects_a_changed_value(synthetic, monkeypatch) -> None:
    """Falsifier: if an exported number drifted, the parity check must fail."""
    real = pages.overview

    def drifted(rel, pixels):
        doc = real(rel, pixels)
        doc["rows"][0]["purity"]["point"] += 1e-9
        return doc

    monkeypatch.setattr(pages, "overview", drifted)
    with pytest.raises(AssertionError):
        assert_parity(synthetic)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["purity_names"].update(fixed_test="Pureza com 80% dos quasares"),
        lambda m: m["states"][1].update(condition_tech="regra ajustada ao prior · P2"),
        lambda m: m["states"][0].update(condition_simple="regra entregue · P2"),
        lambda m: m.update(fixed_condition="ponto fixo · 0,80 · P2"),
    ],
)
def test_parity_detects_a_changed_purity_name(synthetic, monkeypatch, mutate) -> None:
    """Falsifier: a hand-edited name or condition in meta must fail the parity check."""
    real = pages.meta

    def drifted(rel):
        doc = real(rel)
        mutate(doc)
        return doc

    monkeypatch.setattr(pages, "meta", drifted)
    with pytest.raises(AssertionError):
        assert_parity(synthetic)


def test_compare_without_dl_artifact_is_unavailable(tmp_path, monkeypatch) -> None:
    build_release(tmp_path, dl=False)
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    rel = export._load(NAME)
    assert_parity(rel)
    assert export.clean(pages.compare(rel))["status"] == "unavailable"


def test_parity_on_real_release(monkeypatch) -> None:
    root = os.environ.get("ASTRO_DATA_ROOT")
    path = Path(root or "") / "interim" / "full_v0" / "eval" / "results.json"
    if not root or not path.is_file():
        pytest.skip("ASTRO_DATA_ROOT sem interim/full_v0/eval/results.json")
    rel = D.load_release("full_v0", Path(root) / "interim")
    assert_parity(rel)


# ------------------------------------------------------------------ format parity (acceptance 3)
def test_fmt_samples_equal_the_formatters() -> None:
    samples = pages.fmt_samples()
    assert len(samples) > 20
    for item in samples:
        assert item["text"] == getattr(fmt, item["fn"])(*item["args"]), item


def test_fmt_samples_cover_every_pt_function_once_declared() -> None:
    assert {i["fn"] for i in pages.fmt_samples()} == {n for n, _ in pages.FMT_SAMPLES}


# ------------------------------------------------------------------ drift guard (acceptance 4)
def _strip_stamp(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k != "generated_at"}


def _same(a: object, b: object) -> bool:
    """Deep equality where floats get a tiny tolerance; text, counts and structure stay exact.

    Trig (galactic l/b) can differ in the last bit between Windows and Linux (CI), so the
    fixture committed from one platform must not be compared bit for bit on the other.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == pytest.approx(b, rel=1e-9, abs=1e-12)
    return a == b and type(a) is type(b)


def test_same_tolerates_float_noise_only() -> None:
    assert _same({"b": -29.90172457390475}, {"b": -29.90172457390474})
    assert not _same({"b": -29.9017}, {"b": -29.9018})
    assert not _same({"errors": 7}, {"errors": 8})
    assert not _same({"text": "50,0%"}, {"text": "50,1%"})
    assert not _same([1.0, 2.0], [1.0])
    assert not _same({"a": 1}, {"b": 1})


def test_versioned_fixture_matches_a_fresh_export(tmp_path, monkeypatch) -> None:
    """Regenerate with the exporter; any difference but ``generated_at`` is a stale fixture.

    Both languages: Portuguese at the top of the release folder, English under ``en/``.
    """
    build_release(tmp_path / "data")
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "data"))
    out = tmp_path / "out"
    assert export.main(["--release", NAME, "--out", str(out)]) == 0
    assert FIXTURE_DIR.is_dir(), "run the exporter on the synthetic release to create it"
    for sub in ("", "en"):
        fresh, versioned = out / NAME / sub, FIXTURE_DIR / sub
        names = sorted(f"{d}.json" for d in DOCS)
        assert sorted(p.name for p in fresh.glob("*.json")) == names
        assert sorted(p.name for p in versioned.glob("*.json")) == names
        for d in DOCS:
            a = json.loads((fresh / f"{d}.json").read_text(encoding="utf-8"))
            b = json.loads((versioned / f"{d}.json").read_text(encoding="utf-8"))
            if isinstance(a, dict):
                a, b = _strip_stamp(a), _strip_stamp(b)
            assert _same(a, b), f"{sub}/{d}.json differs from the versioned fixture"


# ------------------------------------------------------------------ digit-free source (extra)
def test_method_model_source_has_no_hand_written_digits() -> None:
    from test_dashboard_dl import _digit_literals

    assert list(_digit_literals(Path(method_model.__file__))) == []
