"""graficos.json ``confidence`` block and the ``bright_join`` citation of Galáxias (B9, D-09, D-17).

Expected values are counted here with plain pandas on a synthetic release whose confidences
and G magnitudes are set by hand; nothing is read back from the exporter's helpers.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from test_graficos_independent import FLOOR, MODEL, _release

from astro_triage.dashboard import data as D
from astro_triage.web_export import graficos as G

# (confidence, objects): below, at and above the floor, plus an empty band.
PLACED = ((0.45, FLOOR + 3), (0.55, FLOOR - 1), (0.65, FLOOR), (0.97, None))
LABELS = ["0–50%", "50–60%", "60–70%", "70–80%", "80–90%", "90–95%", "95–99%", "99–100%"]


def _confidence_release() -> D.Release:
    rel = _release(FLOOR)
    conf = np.full(len(rel.test), PLACED[-1][0])
    start = 0
    for value, n in PLACED[:-1]:
        conf[start : start + n] = value
        start += n
    rel.test[f"conf_{MODEL}"] = conf
    return rel


def _expected(rel: D.Release, lo: float, hi: float) -> tuple[int, int]:
    t = rel.test
    sel = (t[f"conf_{MODEL}"] >= lo) & (t[f"conf_{MODEL}"] < hi)
    return int(sel.sum()), int(t.loc[sel, f"err_{MODEL}"].sum())


def test_confidence_bands_follow_the_data_edges_with_no_33_band() -> None:
    doc = G.graficos(_confidence_release())
    bands = doc["confidence"]["bands"]
    assert [b["label"] for b in bands] == LABELS
    assert not any(b["label"].startswith("33") for b in bands)


def test_confidence_counts_shares_and_floor() -> None:
    rel = _confidence_release()
    bands = {b["label"]: b for b in G.graficos(rel)["confidence"]["bands"]}
    edges = {"0–50%": (0.0, 0.5), "50–60%": (0.5, 0.6), "60–70%": (0.6, 0.7), "95–99%": (0.95, 0.99)}
    for label, (lo, hi) in edges.items():
        n, wrong = _expected(rel, lo, hi)
        b = bands[label]
        assert b["n"]["value"] == n, label
        if n < FLOOR:
            assert b["below_floor"] is True, label
            for key in ("right", "wrong", "right_share", "wrong_share"):
                assert b[key]["value"] is None and b[key]["text"] == "n/a", (label, key)
            continue
        assert b["below_floor"] is False, label
        assert b["right"]["value"] == n - wrong and b["wrong"]["value"] == wrong, label
        assert b["wrong_share"]["value"] == pytest.approx(wrong / n, abs=1e-12), label
        assert b["right_share"]["value"] == pytest.approx(1 - wrong / n, abs=1e-12), label
        assert b["right_share"]["value"] + b["wrong_share"]["value"] == pytest.approx(1.0)
        assert b["wrong_share"]["text"].endswith("%")
    # the exact floor boundary: FLOOR objects are shown, FLOOR - 1 are hidden
    assert bands["60–70%"]["n"]["value"] == FLOOR and bands["60–70%"]["below_floor"] is False
    assert bands["50–60%"]["n"]["value"] == FLOOR - 1 and bands["50–60%"]["below_floor"] is True


def test_confidence_min_note_cites_the_first_band_without_a_derived_minimum() -> None:
    note = G.graficos(_confidence_release())["confidence"]["min_note"]
    assert "0–50%" in note and "3 classes" in note
    # B-01: no minimum-confidence number (33%) may be derived into the text
    assert "33" not in note and not re.search(r"\d+(,\d+)?%", note.replace("0–50%", ""))


def _bright_release(bright: tuple[int, int]) -> D.Release:
    """Galaxies: ``bright[0]`` at G = 14.5, ``bright[1]`` at G = 16.5, the rest at G = 19.5."""
    rel = _release(FLOOR)
    t = rel.test
    idx = t.index[t["true"] == "GALAXY"]
    a, b = bright
    t.loc[idx[:a], "phot_g_mean_mag"] = 14.5
    t.loc[idx[a : a + b], "phot_g_mean_mag"] = 16.5
    t.loc[idx[a + b :], "phot_g_mean_mag"] = 19.5
    return rel


def test_bright_join_cites_the_galaxies_group_for_the_hidden_bands() -> None:
    join = G.graficos(_bright_release((3, 4)))["error_by_g"]["bright_join"]
    assert join["cls"] == "GALAXY"
    assert join["labels"] == ["14 a 15", "16 a 17"]
    assert join["group_label"] == "G < 18,0"
    assert join["group_n"] == {"value": 7, "text": "7"}
    for key in ("text", "text_simple"):
        assert "G < 18" in join[key] and "(7 objetos)" in join[key] and "14 a 15 e 16 a 17" in join[key]
    assert "piso" in join["text"] and "piso" not in join["text_simple"]


def test_bright_join_is_null_when_the_group_is_below_the_floor_or_nothing_is_hidden() -> None:
    # 2 + 3 bright galaxies: the Galáxias group itself is below the floor, so nothing to cite
    assert G.graficos(_bright_release((2, 3)))["error_by_g"]["bright_join"] is None
    # the default release has every galaxy at G = 12.5: one band above the floor, none hidden
    assert G.graficos(_release(FLOOR))["error_by_g"]["bright_join"] is None
