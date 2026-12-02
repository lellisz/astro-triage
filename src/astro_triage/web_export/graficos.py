"""graficos.json: LightGBM reliability, error rates by G and z, confusion and confidence.

Reshapes ``dashboard.data_charts`` into the JSON of ADR 0008 (A1.8). The floor is applied here:
a bin or cell under it has null values, and in the confusion cells ``n`` is null too.
``ece`` stays null until its own task exists; ``cmd`` is null when the release has no BP-RP.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Final

import pandas as pd

from astro_triage.dashboard import data as D
from astro_triage.dashboard import data_charts, fmt
from astro_triage.dashboard.charts_base import model_names
from astro_triage.dashboard.data_release import CLASSES
from astro_triage.dashboard.html_dl import class_label
from astro_triage.dashboard.html_galaxies import BRIGHTEST, SMALL_RATE, extreme_bands
from astro_triage.web_export import web_text
from astro_triage.web_export.types import est, head, num

PAGE: Final = "graficos"
MODEL: Final = "lgbm_full"
Z_CLASSES: Final = ("GALAXY", "QSO")


def _finite(x: object) -> float | None:
    """``x`` as a float, or None when it is missing or not finite."""
    if x is None:
        return None
    value = float(x)  # type: ignore[arg-type]
    return value if math.isfinite(value) else None


def _rate(rate: float, lo: float, hi: float) -> dict:
    return est(rate, lo, hi)


def _cal_digits(*values: float) -> int:
    """Decimals that keep two significant digits of the smallest positive share.

    Calibration bins near zero would otherwise all print "0,0%"; from ``SMALL_RATE`` up the
    page rule of one decimal applies.
    """
    positive = [v for v in values if v is not None and math.isfinite(v) and v > 0]
    if not positive or min(positive) >= SMALL_RATE:
        return 1
    return max(2, 1 - math.floor(math.log10(min(positive) * 100)))


def _cal_bin(r: pd.Series, floor: int) -> dict:
    below = int(r["n"]) < floor
    if below:
        return {
            "p_mean": num(None),
            "freq": est(None, None, None),
            "n": num(int(r["n"])),
            "below_floor": True,
            "raw_p_mean": None,
            "raw_freq": None,
        }
    return {
        "p_mean": num(r["mean_pred"], kind="pct", digits=_cal_digits(r["mean_pred"])),
        "freq": est(
            r["observed"],
            r["ci_lo"],
            r["ci_hi"],
            digits=_cal_digits(r["observed"], r["ci_hi"]),
        ),
        "n": num(int(r["n"])),
        "below_floor": False,
        "raw_p_mean": _finite(r.get("raw_mean_pred")),
        "raw_freq": _finite(r.get("raw_observed")),
    }


def _calibration(rel: D.Release, floor: int) -> dict:
    series = [
        {
            "cls": cls,
            "label": class_label(cls),
            "bins": [_cal_bin(r, floor) for _, r in frame.iterrows()],
        }
        for cls, frame in data_charts.calibration_bins(rel, MODEL).items()
    ]
    return {
        "n_bins": data_charts.CALIBRATION_BINS,
        "networks_note": web_text.networks_absent(),
        "series": series,
    }


def _rate_row(r: pd.Series, floor: int) -> dict:
    below = int(r["n"]) < floor
    return {
        "label": str(r["label"]),
        "lo": _finite(r["lo"]),
        "hi": _finite(r["hi"]),
        "n": num(int(r["n"])),
        "errors": num(None if below else int(r["errors"])),
        "rate": est(None, None, None)
        if below
        else _rate(r["rate"], r["ci_lo"], r["ci_hi"]),
        "below_floor": below,
    }


def _rate_series(tables: dict[str, pd.DataFrame], floor: int) -> list[dict]:
    """One series per class: rows with a defined position, plus the "sem medida" count."""
    out = []
    for cls, table in tables.items():
        placed = table["lo"].notna()
        out.append(
            {
                "cls": cls,
                "label": class_label(cls),
                "rows": [_rate_row(r, floor) for _, r in table[placed].iterrows()],
                "missing": num(int(table.loc[~placed, "n"].sum())),
            }
        )
    return out


def _bright_join(rel: D.Release, series: list[dict], floor: int) -> dict | None:
    """The Galáxias grouping of the brightest galaxies, cited where the G bands here are below
    the floor; None when that group is itself below the floor or no band here is hidden.
    """
    table = D.error_rate_table(rel, MODEL, "GALAXY", "G", D.GALAXY_G_EDGES)
    band = dict(extreme_bands(table, table.iloc[:0], floor)).get(BRIGHTEST)
    if band is None:
        return None
    usable = table[(table["n"] > 0) & table["lo"].notna()]
    upper = _finite(usable.loc[usable["lo"].idxmin(), "hi"])
    galaxy = next((s for s in series if s["cls"] == "GALAXY"), None)
    if upper is None or galaxy is None:
        return None
    labels = [
        r["label"]
        for r in galaxy["rows"]
        if r["below_floor"] and r["n"]["value"] and r["hi"] is not None and r["hi"] <= upper
    ]
    if not labels:
        return None
    n = num(band.n)
    return {
        "cls": "GALAXY",
        "labels": labels,
        "group_label": band.name,
        "group_n": n,
        "text": web_text.bright_join_note(labels, band.name, n["text"], floor),
        "text_simple": web_text.bright_join_note_simple(labels, band.name, n["text"]),
    }


def _confidence_label(lo: float, hi: float) -> str:
    """Band label in percent, e.g. "0–50%"; the edges come from the histogram."""
    return f"{fmt.pt_g(round(lo * 100, 6))}–{fmt.pt_g(round(hi * 100, 6))}%"


def _confidence(rel: D.Release, floor: int) -> dict:
    """Hits and errors per confidence band, with each band's own shares for 100% bars.

    Below the floor the band keeps its n and hides the split, as the 1D rate rows do.
    """
    bands = []
    for r in D.confidence_histogram(rel, MODEL).itertuples(index=False):
        n, wrong = int(r.n), int(r.n_wrong)
        below = n < floor
        bands.append(
            {
                "label": _confidence_label(r.lo, r.hi),
                "n": num(n),
                "right": num(None if below else n - wrong),
                "wrong": num(None if below else wrong),
                "right_share": num(None if below else 1 - r.error_share, kind="pct"),
                "wrong_share": num(None if below else r.error_share, kind="pct"),
                "below_floor": below,
            }
        )
    return {
        "bands": bands,
        "min_note": web_text.confidence_min_note(len(CLASSES), bands[0]["label"]),
    }


def _confusion(rel: D.Release, floor: int) -> dict:
    cells = data_charts.confusion_cells(rel, MODEL)
    rows = []
    for true in CLASSES:
        sub = cells[cells["true"] == true]
        row_cells = []
        for r in sub.itertuples(index=False):
            below = int(r.n) < floor
            row_cells.append(
                {
                    "pred": str(r.pred),
                    "n": num(None if below else int(r.n)),
                    "share": est(None, None, None)
                    if below
                    else _rate(r.share, r.ci_lo, r.ci_hi),
                    "diagonal": r.pred == true,
                    "below_floor": below,
                }
            )
        rows.append({"true": true, "n": num(int(sub["row_n"].iloc[0])), "cells": row_cells})
    return {
        "classes": [{"cls": c, "label": class_label(c)} for c in CLASSES],
        "rows": rows,
    }


def _cmd(rel: D.Release, floor: int) -> dict:
    """Colour-magnitude map: all 252 cells, the floor applied; ticks at whole magnitudes."""
    grid = data_charts.cmd_cells(rel, MODEL)
    g_edges, c_edges = data_charts.cmd_edges()
    cells = []
    for r in grid.cells.itertuples(index=False):
        below = int(r.n) < floor
        cells.append(
            {
                "gi": int(r.gi),
                "ci": int(r.ci),
                "n": num(None if below else int(r.n)),
                "errors": num(None if below else int(r.errors)),
                "rate": est(None, None, None)
                if below
                else _rate(r.rate, r.ci_lo, r.ci_hi),
                "below_floor": below,
            }
        )
    shown = [c for c in cells if not c["below_floor"]]
    cap_rate = max((c["rate"]["point"] for c in shown), default=None)
    cap_count = max((c["n"]["value"] for c in shown), default=None)
    return {
        "g_edges": [float(e) for e in g_edges],
        "c_edges": [float(e) for e in c_edges],
        "g_labels": [fmt.pt_range(lo, hi, "num", 1) for lo, hi in pairwise(g_edges)],
        "c_labels": [fmt.pt_range(lo, hi, "num", 2) for lo, hi in pairwise(c_edges)],
        "g_ticks": [{"value": float(e), "text": fmt.pt(e, "num", dec=0)} for e in g_edges[::2]],
        "c_ticks": [{"value": float(e), "text": fmt.pt(e, "num", dec=1)} for e in c_edges[::2]],
        "cells": cells,
        "cap": {
            "rate": cap_rate,
            "count": cap_count,
            "rate_text": None
            if cap_rate is None
            else fmt.pt(cap_rate, "pct"),
            "count_text": None if cap_count is None else fmt.pt(cap_count, "count"),
            "rate_zero_text": fmt.pt(0, "pct"),
            "count_zero_text": fmt.pt(0, "count"),
        },
        "n_missing": num(grid.n_missing),
        "n_outside": num(grid.n_outside),
        "note": web_text.cmd_note(grid.n_missing, grid.n_outside, floor, len(rel.test)),
    }


def graficos(rel: D.Release) -> dict:
    """graficos.json of a release; every number comes from ``data_charts``."""
    floor = int(rel.meta["floor"]["min_objects"])
    by_g = _rate_series(data_charts.error_by(rel, MODEL, "G"), floor)
    by_z = _rate_series(data_charts.error_by(rel, MODEL, "z"), floor)
    model_label = model_names()[MODEL]
    return {
        **head(rel.name, PAGE),
        "floor": floor,
        "model_label": model_label,
        "scope_text": web_text.charts_scope(len(rel.test), model_label),
        "floor_text": web_text.charts_floor_note(floor),
        "calibration": _calibration(rel, floor),
        "error_by_g": {
            "missing_note": web_text.missing_g_note(
                {s["cls"]: s["missing"]["value"] for s in by_g}
            ),
            "series": by_g,
            "bright_join": _bright_join(rel, by_g, floor),
        },
        "error_by_z": {"star_note": web_text.star_z_note(), "series": by_z},
        "confusion": _confusion(rel, floor),
        "confidence": _confidence(rel, floor),
        "ece": None,
        "cmd": _cmd(rel, floor) if "bp_rp" in rel.test.columns else None,
    }
