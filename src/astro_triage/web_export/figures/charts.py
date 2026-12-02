"""One function per site figure. Every number comes from the exported page JSON."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from astro_triage.dashboard.fmt import pt, pt_ci_label, pt_margin, pt_range
from astro_triage.dashboard.lang import tr
from astro_triage.dashboard.verdict_rule import metric_prefix
from astro_triage.web_export.figures import FigureError
from astro_triage.web_export.figures.canvas import (
    ACCENT,
    BAND,
    BAND_ALPHA,
    LINE,
    SERIES,
    TEXT2,
    Y_TITLE_X,
    Canvas,
    M,
    W,
    decimals_for,
    left_pad,
    nice_ticks,
    place_labels,
    pt_dec,
    pt_pct,
    tw,
    wrap,
)

Pages = Mapping[str, Any]
NICE_TOPS: Final = (0.02, 0.04, 0.08, 0.1, 0.2, 0.4, 0.5, 0.8, 1.0)
PCT_TICKS: Final = (0, 0.25, 0.5, 0.75, 1)


@dataclass(frozen=True)
class Figure:
    id: str
    title: str
    caption: str
    aria_label: str
    svg: str


def _done(cv: Canvas, subtitle: str, desc: str, release: str) -> Figure:
    caption = ". ".join(s for s in (cv.title, subtitle, release) if s) + "."
    return Figure(cv.fid, cv.title, caption, f"{cv.title}: {desc}", cv.render(desc))


def _ci(t: str) -> str:
    return t.replace(f"{pt_ci_label()}: ", "")


def _rep(est: Mapping[str, Any], below_floor: bool = False) -> bool:
    return not below_floor and est["point"] is not None


def _top(values: list[float]) -> float:
    peak = max(values, default=0.0)
    return next((t for t in NICE_TOPS if t >= peak), 1.0)


# 1a ------------------------------------------------------------- calibration
def _cal_ok(s: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [b for b in s["bins"] if b["p_mean"]["value"] is not None and b["freq"]["point"] is not None]


def calibration(p: Pages) -> Figure:
    g, rel = p["graficos"], p["meta"]["release"]
    cal = g["calibration"]
    sub = f"{g['model_label']} · {tr('conjunto de teste', 'test set')}"
    cv = Canvas("calibracao", tr("Diagrama de confiabilidade", "Reliability diagram"), sub)
    # Deviation from the diagonal in p.p.: the three curves sit on the diagonal and only separate here.
    dev: list[list[tuple[float, float, float | None, float | None]]] = []
    for s in cal["series"]:
        rows = []
        for b in _cal_ok(s):
            pm, f = b["p_mean"]["value"], b["freq"]
            lo = None if f["lo"] is None else (f["lo"] - pm) * 100
            hi = None if f["hi"] is None else (f["hi"] - pm) * 100
            rows.append((pm, (f["point"] - pm) * 100, lo, hi))
        dev.append(rows)
    span = max((abs(v) for rows in dev for r in rows for v in r[1:] if v is not None), default=0.0) or 0.5
    rticks, rstep = nice_ticks(-span, span, 4)
    rdec = decimals_for(rstep)
    rlabels = [pt_dec(v, rdec, sign=True) for v in rticks]
    px = left_pad([pt_pct(t) for t in PCT_TICKS] + rlabels)
    ps = 360
    py = cv.y + 26

    def x_(v: float) -> float:
        return px + v * ps

    def y_(v: float) -> float:
        return py + (1 - v) * ps

    for t in PCT_TICKS:
        cv.line(x_(t), py, x_(t), py + ps, "grid")
        cv.line(px, y_(t), px + ps, y_(t), "grid")
        cv.text(x_(t), py + ps + 22, pt_pct(t), "tk", "middle")
        cv.text(px - 8, y_(t) + 5, pt_pct(t), "tk", "end")
    cv.line(px, py + ps, px + ps, py + ps, "axis")
    cv.line(px, py, px, py + ps, "axis")
    cv.line(x_(0), y_(0), x_(1), y_(1), "ref")
    cv.text(px + ps - 5, py + ps - 10, tr("Calibração perfeita", "Perfect calibration"), "n", "end")
    best: tuple[float, tuple[float, float] | None] = (0.0, None)
    for si, s in reversed(list(enumerate(cal["series"]))):
        k = si + 1
        ok = _cal_ok(s)
        for b in ok:
            if b["freq"]["lo"] is not None:
                x = x_(b["p_mean"]["value"])
                cv.line(x, y_(b["freq"]["lo"]), x, y_(b["freq"]["hi"]), f"ci{k}")
        raw = [(x_(b["raw_p_mean"]), y_(b["raw_freq"])) for b in ok
               if b["raw_p_mean"] is not None and b["raw_freq"] is not None]
        if len(raw) > 1:
            cv.poly(raw, f"raw{k}")
        cv.poly([(x_(b["p_mean"]["value"]), y_(b["freq"]["point"])) for b in ok], f"ln{k}")
        for b in ok:
            if b["raw_p_mean"] is None or b["raw_freq"] is None:
                continue
            d = abs(x_(b["raw_p_mean"]) - x_(b["p_mean"]["value"])) + abs(y_(b["raw_freq"]) - y_(b["freq"]["point"]))
            if d > best[0]:
                best = (d, (x_(b["raw_p_mean"]), y_(b["raw_freq"])))
    marks = []
    for s in cal["series"]:
        ok = _cal_ok(s)
        if not ok:  # series with no reportable bin: nothing to label
            continue
        b = min(ok, key=lambda b: abs(b["freq"]["point"] - 0.5))
        x, y = x_(b["p_mean"]["value"]), y_(b["freq"]["point"])
        cv.line(x - 2, y - 2, x - 9, y - 9, "lead")
        cv.text(x - 12, y - 29, s["label"], "nm", "end")
        pair = f"{b['p_mean']['text']} / {b['freq']['text']}"
        cv.text(x - 12, y - 12, pair, "val", "end")
        marks.append(f"{s['label']}: {pair} ({_ci(b['freq']['ci_text'])})")
    if best[1]:
        rx, ry = best[1]
        cv.line(rx + 3, ry - 3, rx + 40, ry - 26, "lead")
        cv.text(rx + 44, ry - 24, tr("antes do ajuste", "before adjustment"), "n")
    cv.vtext(Y_TITLE_X, py + ps / 2, tr("Frequência observada (%)", "Observed frequency (%)"), "s")

    # Residual panel on the same x scale.
    deviation = tr(
        "Desvio da diagonal: observada − prevista (p.p.)",
        "Deviation from the diagonal: observed − predicted (pp)",
    )
    cv.text(M, py + ps + 58, deviation, "s")
    rt, rh = py + ps + 74, 150
    rb = rt + rh

    def r_(v: float) -> float:
        return rt + (rticks[-1] - v) / (rticks[-1] - rticks[0]) * rh

    for v, lab in zip(rticks, rlabels, strict=True):
        cv.line(px, r_(v), px + ps, r_(v), "grid")
        cv.text(px - 8, r_(v) + 5, lab, "tk", "end")
    for t in PCT_TICKS:
        cv.line(x_(t), rt, x_(t), rb, "grid")
        cv.text(x_(t), rb + 22, pt_pct(t), "tk", "middle")
    cv.line(px, r_(0), px + ps, r_(0), "ref")
    cv.line(px, rb, px + ps, rb, "axis")
    cv.line(px, rt, px, rb, "axis")
    dodge = (-3, 0, 3)
    wanted, ends = [], {}
    for si, rows in reversed(list(enumerate(dev))):
        k = si + 1
        for pm, _, lo, hi in rows:
            if lo is not None and hi is not None:
                x = x_(pm) + dodge[si % 3]
                cv.line(x, r_(lo), x, r_(hi), f"ci{k}")
        if rows:
            cv.poly([(x_(pm), r_(d)) for pm, d, _, _ in rows], f"ln{k}")
            ends[si] = (x_(rows[-1][0]), r_(rows[-1][1]))
            wanted.append((si, r_(rows[-1][1]) + 5))
    pos = place_labels(wanted, 20, rt + 10, rb - 4)
    lx = px + ps + 12
    for si, (ex, ey) in ends.items():
        cv.line(ex + 3, ey, lx - 3, pos[si] - 5, "lead")
        cv.text(lx, pos[si], cal["series"][si]["label"], "nm")
    mean_label = tr("Probabilidade média prevista (%)", "Mean predicted probability (%)")
    cv.text(px + ps / 2, rb + 48, mean_label, "s", "middle")
    cv.y = rb + 48
    ns = [b["n"]["value"] for b in cal["series"][0]["bins"] if b["n"]["value"] is not None]
    span_note = tr("Nenhuma faixa com n", "No range with n")
    total = ""
    if ns:
        lo_n, hi_n = pt(min(ns), "count"), pt(max(ns), "count")
        span_note = tr(
            f"n = {lo_n} a {hi_n} objetos por faixa", f"n = {lo_n} to {hi_n} objects per range"
        )
        all_n = pt(sum(ns), "count")
        total = tr(f" · total {all_n} objetos no teste", f" · total {all_n} objects in the test set")
    cv.notes([
        span_note,
        f"{cal['n_bins']} {tr('faixas', 'ranges')}" + total,
        tr("Barras: IC 95% · valor: prevista / observada", "Bars: 95% CI · value: predicted / observed"),
        tr(
            "Tracejado fino: pontos antes do ajuste de temperatura",
            "Fine dashes: points before temperature scaling",
        ),
        tr(
            "Painel de baixo: a mesma curva menos a diagonal; acima de zero, a classe sai mais do que o previsto",
            "Lower panel: the same curve minus the diagonal; above zero, the class occurs more often than predicted",
        ),
    ])
    cv.source(g["model_label"], rel, _floor_per_range(g["floor"]))
    return _done(cv, sub, "; ".join(marks), rel)


def _floor_per_range(floor: int) -> str:
    n = pt(floor, "count")
    return tr(f"Piso de {n} objetos por faixa", f"Floor of {n} objects per range")


# 2 ---------------------------------------------------------------- rate by bin
def _rate(p: Pages, fid: str, title: str, sub: str, series: list[dict[str, Any]], xlabel: str,
          extra: list[str], simple: bool = False) -> Figure:
    g, rel = p["graficos"], p["meta"]["release"]
    cv = Canvas(fid, title, sub, simple=simple)
    rows0 = series[0]["rows"]

    def rep(r: Mapping[str, Any]) -> bool:
        return _rep(r["rate"], r["below_floor"])

    top = _top([r["rate"]["hi"] if not simple and r["rate"]["hi"] is not None else r["rate"]["point"]
                for s in series for r in s["rows"] if rep(r)])
    ticks, step = nice_ticks(0, top, 4)
    top = ticks[-1]
    dec = decimals_for(step * 100)
    px = left_pad([pt_pct(v, dec) for v in ticks])
    pw, ph = W - px - 150, 240
    py = cv.y + 30
    base = py + ph
    band = pw / len(rows0)

    def y_(v: float) -> float:
        return base - v / top * ph

    def xc(i: int) -> float:
        return px + band * (i + 0.5)

    for v in ticks:
        cv.line(px, y_(v), px + pw, y_(v), "grid")
        cv.text(px - 8, y_(v) + 5, pt_pct(v, dec), "tk", "end")
    cv.line(px, base, px + pw, base, "axis")
    cv.line(px, py, px, base, "axis")
    for i, r in enumerate(rows0):
        cv.line(xc(i), base, xc(i), base + 4, "axis")
        cv.vtext(xc(i), base + 10, r["label"], "tk", "end")
        if not simple and not any(rep(s["rows"][i]) for s in series):
            cv.vtext(xc(i), base - 6, "n/a", "tk", "start")
    wanted, ends = [], {}
    dodge = (-3, 0, 3) if len(series) > 1 else (0,)
    for si, s in enumerate(series):
        k = si + 1
        runs: list[list[tuple[int, Mapping[str, Any]]]] = []
        cur: list[tuple[int, Mapping[str, Any]]] = []
        for i, r in enumerate(s["rows"]):
            if rep(r):
                cur.append((i, r))
                if not simple and r["rate"]["lo"] is not None:
                    x = xc(i) + dodge[si]
                    cv.line(x, y_(r["rate"]["lo"]), x, y_(r["rate"]["hi"]), f"ci{k}")
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            pts = [(xc(i), y_(r["rate"]["point"])) for i, r in run]
            if len(pts) == 1:
                pts = [(pts[0][0] - 5, pts[0][1]), (pts[0][0] + 5, pts[0][1])]
            cv.poly(pts, f"ln{k}")
        good = [(i, r) for i, r in enumerate(s["rows"]) if rep(r)]
        if not good:
            continue
        li, lr = good[-1]
        mi, mr = max(good, key=lambda t: t[1]["rate"]["point"])
        if mi != li:
            cv.text(xc(mi), y_(mr["rate"]["point"]) - 9, mr["rate"]["text"], "val", "middle")
        ends[si] = (li, lr)
        wanted.append((si, y_(lr["rate"]["point"])))
    pos = place_labels(wanted, 38, py + 4, base - 18)
    lx = px + pw + 10
    for si, (li, lr) in ends.items():
        y = pos[si]
        cv.line(xc(li) + 3, y_(lr["rate"]["point"]), lx - 3, y - 5, "lead")
        cv.text(lx, y, series[si]["label"], "nm")
        cv.text(lx, y + 18, lr["rate"]["text"], "val")
    lab_h = max(tw(r["label"]) for r in rows0) + 12
    cv.text(px + pw / 2, base + lab_h + 24, xlabel, "s", "middle")
    cv.vtext(Y_TITLE_X, py + ph / 2, _error_axis(), "s")
    cv.y = base + lab_h + 24
    ns = [r["n"]["value"] for s in series for r in s["rows"] if rep(r)]
    span_note = tr(
        "Nenhuma faixa acima do piso: sem taxa nesta figura",
        "No range above the floor: no rate in this figure",
    )
    if ns:
        lo_n, hi_n = pt(min(ns), "count"), pt(max(ns), "count")
        span_note = tr(
            f"n por faixa com valor: {lo_n} a {hi_n} objetos",
            f"n per range with a value: {lo_n} to {hi_n} objects",
        )
    cv.notes([
        span_note,
        tr(
            "Barras verticais: IC 95% · linha interrompida: faixa abaixo do piso (n/a)",
            "Vertical bars: 95% CI · broken line: range below the floor (n/a)",
        ),
        *extra,
    ])
    cv.source(g["model_label"], rel, _floor_per_range(g["floor"]))
    desc = "; ".join(
        f"{s['label']}: " + ", ".join(
            f"{r['label']} {r['rate']['text']}" + ("" if simple else f" ({_ci(r['rate']['ci_text'])})")
            for r in s["rows"] if rep(r))
        for s in series
    )
    return _done(cv, sub, desc, rel)


def _error_axis() -> str:
    return tr("Taxa de erro (%)", "Error rate (%)")


def _g_axis() -> str:
    return tr("Magnitude G (mag)", "G magnitude (mag)")


def rate_by_g(p: Pages) -> Figure:
    g = p["graficos"]
    eg = g["error_by_g"]
    sub = f"{g['model_label']} · {tr('conjunto de teste · por classe', 'test set · by class')}"
    join = eg.get("bright_join")
    title = tr("Taxa de erro por faixa de magnitude G", "Error rate by G magnitude range")
    return _rate(p, "taxa-por-g", title, sub, eg["series"], _g_axis(),
                 [join["text"]] if join else [])


def rate_by_g_simple(p: Pages) -> Figure:
    # No arrow glyph in the axis title: the figure tests forbid "→" in every SVG.
    title = tr("Taxa de erro por brilho do objeto", "Error rate by object brightness")
    axis = tr("Magnitude G (do mais brilhante ao mais fraco)", "G magnitude (brightest to faintest)")
    return _rate(p, "taxa-por-g-simples", title, "", p["graficos"]["error_by_g"]["series"], axis,
                 [], simple=True)


def _rate_by_z(cls: str, fid: str) -> Callable[[Pages], Figure]:
    def build(p: Pages) -> Figure:
        g = p["graficos"]
        s = next(s for s in g["error_by_z"]["series"] if s["cls"] == cls)
        sub = f"{g['model_label']} · {tr('conjunto de teste', 'test set')} · {s['label']}"
        title = tr("Taxa de erro por faixa de redshift", "Error rate by redshift range")
        axis = tr("Redshift espectroscópico z (adimensional)", "Spectroscopic redshift z (dimensionless)")
        return _rate(p, fid, f"{title}: {s['label']}", sub, [s], axis, [])

    return build


# 4 ---------------------------------------------------------------- colour-magnitude map
def cmd_map(p: Pages) -> Figure:
    g, rel = p["graficos"], p["meta"]["release"]
    cmd = g["cmd"]
    n_test = p["overview"]["technical"]["data_box"]["n_test"]["value"]
    rows, cols = len(cmd["g_edges"]) - 1, len(cmd["c_edges"]) - 1
    cell_words = tr("célula de magnitude G por cor BP-RP", "cell of G magnitude by BP-RP colour")
    sub = f"{g['model_label']} · {cell_words}"
    title = tr("Taxa de erro no diagrama cor-magnitude", "Error rate on the colour-magnitude diagram")
    cv = Canvas("cmd-taxa", title, sub)
    px = left_pad([t["text"] for t in cmd["g_ticks"]])
    cwc = min(34.0, (W - px - M) / cols)
    chc = round(cwc * 0.7, 1)
    pw, ph = cols * cwc, rows * chc
    py = cv.y + 24
    base = py + ph
    g0, gn = cmd["g_edges"][0], cmd["g_edges"][-1]
    c0, cn = cmd["c_edges"][0], cmd["c_edges"][-1]
    cap = cmd["cap"]["rate"]
    rep = [c for c in cmd["cells"] if _rep(c["rate"], c["below_floor"])]
    for c in cmd["cells"]:
        x, y = px + c["ci"] * cwc, py + c["gi"] * chc
        if c in rep:
            t = min(max(c["rate"]["point"] / cap, 0), 1) if cap else 0
            cv.rect(x, y, cwc, chc, fill=SERIES[0], alpha=0.15 + 0.85 * t)
        else:
            cv.rect(x, y, cwc, chc, hatch=True)
    cv.line(px, base, px + pw, base, "axis")
    cv.line(px, py, px, base, "axis")
    for t in cmd["c_ticks"]:
        x = px + (t["value"] - c0) / (cn - c0) * pw
        cv.line(x, base, x, base + 5, "axis")
        cv.text(x, base + 22, t["text"], "tk", "middle")
    for t in cmd["g_ticks"]:
        y = py + (t["value"] - g0) / (gn - g0) * ph
        cv.line(px - 5, y, px, y, "axis")
        cv.text(px - 9, y + 5, t["text"], "tk", "end")
    cv.text(px + pw / 2, base + 46, tr("Cor BP-RP (mag)", "BP-RP colour (mag)"), "s", "middle")
    cv.vtext(Y_TITLE_X, py + ph / 2, _g_axis(), "s")
    out = cmd["n_outside"]
    if rep:
        mx = max(rep, key=lambda c: c["rate"]["point"])
        x, y = px + mx["ci"] * cwc, py + mx["gi"] * chc
        cv.rect(x, y, cwc, chc, edge=ACCENT, lw=2)
        lx = x + cwc / 2
        cv.line(lx, y + chc, lx, base + 62, "lead")
        head = f"{tr('Maior taxa', 'Highest rate')}: {mx['rate']['text']} · n = {mx['n']['text']}"
        tx = min(lx + 6, W - M - tw(head, bold=True))
        cv.text(tx, base + 72, head, "val")
        cv.text(tx, base + 92, mx["rate"]["ci_text"], "n")
        cv.text(tx, base + 112, f"G {cmd['g_labels'][mx['gi']]} · BP-RP {cmd['c_labels'][mx['ci']]}", "n")
        where = f"G {cmd['g_labels'][mx['gi']]}, BP-RP {cmd['c_labels'][mx['ci']]}"
        shown = f"{mx['rate']['text']} ({mx['rate']['ci_text']}, n = {mx['n']['text']})"
        desc = tr(
            f"maior taxa {shown} em {where}; {out['text']} objetos fora da área",
            f"highest rate {shown} at {where}; {out['text']} objects outside the area",
        )
    else:
        cv.text(M, base + 72, tr("Nenhuma célula acima do piso", "No cell above the floor"), "n")
        desc = tr(
            f"nenhuma célula acima do piso; {out['text']} objetos fora da área",
            f"no cell above the floor; {out['text']} objects outside the area",
        )
    yb = base + 144
    cv.text(M, yb, _error_axis(), "s")
    yb += 22
    cv.text(px - 8, yb + 5, cmd["cap"]["rate_zero_text"], "tk", "end")
    steps = 40
    for i in range(steps):
        cv.rect(px + 200 * i / steps, yb - 5, 200 / steps + 0.5, 10, fill=SERIES[0],
                alpha=0.15 + 0.85 * i / (steps - 1))
    cv.text(px + 208, yb + 5, (cmd["cap"]["rate_text"] or "n/a") + tr(" ou mais", " or more"), "tk")
    cv.y = yb
    ns = [c["n"]["value"] for c in rep]
    span_note = tr("Nenhuma célula com valor", "No cell with a value")
    if ns:
        lo_n, hi_n = pt(min(ns), "count"), pt(max(ns), "count")
        span_note = tr(
            f"n por célula com valor: {lo_n} a {hi_n} objetos ({len(rep)} células)",
            f"n per cell with a value: {lo_n} to {hi_n} objects ({len(rep)} cells)",
        )
    share = pt(out["value"] / n_test, "pct", dec=1)
    cv.notes([
        span_note,
        tr(
            f"Fora da área do diagrama: {out['text']} objetos ({share} do teste), sem taxa nesta figura",
            f"Outside the diagram area: {out['text']} objects ({share} of the test), no rate in this figure",
        ),
        cmd["note"],
    ])
    floor_n = pt(g["floor"], "count")
    floor_line = tr(f"Piso de {floor_n} objetos por célula", f"Floor of {floor_n} objects per cell")
    cv.source(g["model_label"], rel, floor_line)
    return _done(cv, sub, desc, rel)


# 5 ---------------------------------------------------------------- horizontal bars with CI
@dataclass(frozen=True)
class _Bar:
    name: str
    est: Mapping[str, Any]
    bold: bool = False
    partial: bool = False
    extra: str = ""


def _hbars(cv: Canvas, bars: list[_Bar], top: float, axis: str, simple: bool = False) -> None:
    pw, rh = W - 2 * M - 110, 56

    def x_(v: float) -> float:
        return M + min(max(v, 0), top) / top * pw

    y0 = cv.y + 26
    bottom = y0 + rh * len(bars)
    ticks, step = nice_ticks(0, top, 4)
    dec = decimals_for(step * 100)
    for t in ticks:
        cv.line(x_(t), y0, x_(t), bottom, "grid")
        cv.text(x_(t), bottom + 22, pt_pct(t, dec), "tk", "middle")
    cv.line(M, bottom, M + pw, bottom, "axis")
    for i, b in enumerate(bars):
        y = y0 + i * rh + 18
        cv.text(M, y, b.name + (f" · {b.extra}" if b.extra else ""), "nm" if b.bold else "s")
        if not simple:
            cv.text(W - M, y, _ci(b.est["ci_text"]), "s", "end")
        e = b.est
        if e["point"] is None:
            cv.text(M, y + 22, e["text"], "n")
            continue
        if b.bold:
            cv.rect(M - 4, y - 16, W - 2 * M + 8, rh - 4, edge=TEXT2, lw=1)
        if b.partial:
            cv.rect(M, y + 9, x_(e["point"]) - M, 14, edge=SERIES[1], lw=1.5, dashes=(4, 3))
        else:
            cv.rect(M, y + 9, x_(e["point"]) - M, 14, fill=SERIES[2])
        if not simple and e["lo"] is not None:
            cv.line(x_(e["lo"]), y + 16, x_(e["hi"]), y + 16, "cil")
        cv.line(x_(e["point"]), y + 6, x_(e["point"]), y + 26, "est")
        hi = e["hi"] if not simple and e["hi"] is not None else 0
        vx = max(x_(e["point"]), x_(hi)) + 8
        cv.text(vx, y + 21, e["text"], "val")
    cv.text(M + pw / 2, bottom + 46, axis, "s", "middle")
    cv.y = bottom + 46


def _quasar(pick: str, fid: str, title: str, axis: str) -> Callable[[Pages], Figure]:
    def build(p: Pages) -> Figure:
        o, meta, g = p["overview"], p["meta"], p["graficos"]
        rel = meta["release"]
        st = {(s["rule"], s["prior"]): s["label"] for s in meta["states"]}
        ds = meta["default_state"]
        sub = f"{g['model_label']} · {tr('conjunto de teste · por regra e prior', 'test set · by rule and prior')}"
        cv = Canvas(fid, title, sub)
        bars = [
            _Bar(st[(r["rule"], r["prior"])] + (tr(" (parcial)", " (partial)") if r["partial"] else ""), r[pick],
                 bold=(r["rule"], r["prior"]) == (ds["rule"], ds["prior"]), partial=r["partial"])
            for r in o["rows"]
        ]
        _hbars(cv, bars, 1.0, axis)
        n_test = o["technical"]["data_box"]["n_test"]["text"]
        boots = pt(meta["n_boot"], "count")
        default_label = st[(ds["rule"], ds["prior"])]
        cv.notes([
            tr(f"n = {n_test} objetos no teste", f"n = {n_test} objects in the test set"),
            tr(
                f"Traço sobre a barra: IC 95% (bootstrap, {boots} reamostragens)",
                f"Line over the bar: 95% CI (bootstrap, {boots} resamples)",
            ),
            tr(
                f"Contorno: estado padrão ({default_label}) · barra tracejada: parcial",
                f"Outline: default state ({default_label}) · dashed bar: partial",
            ),
        ])
        cv.source(g["model_label"], rel, None)
        desc = "; ".join(f"{b.name}: {b.est['text']}, {b.est['ci_text']}" for b in bars)
        return _done(cv, sub, desc, rel)

    return build


def _plain(est: Mapping[str, Any]) -> dict[str, Any]:
    """The estimate without its interval, for the simple figures."""
    return {**est, "lo": None, "hi": None, "ci_text": ""}


def galaxy_errors(p: Pages) -> Figure:
    ga, meta, g = p["galaxies"], p["meta"], p["graficos"]
    rel = meta["release"]
    rows = ga["error_rows"]
    rule = meta["rule_labels"]["as_shipped"]
    sub = f"{g['model_label']} · " + tr(
        f"classe de maior probabilidade (regra {rule})", f"highest-probability class (rule {rule})"
    )
    title = tr("Taxa de erro por grupo de galáxias", "Error rate by galaxy group")
    cv = Canvas("galaxia-erros", title, sub)
    bars = [_Bar(r["label"], r["rate"], extra=f"n = {r['n']['text']}") for r in rows]
    _hbars(cv, bars, _top([r["rate"]["hi"] or 0 for r in rows]), _error_axis())
    cv.notes([
        tr(
            "Traço sobre a barra: IC 95% · n: galáxias no grupo",
            "Line over the bar: 95% CI · n: galaxies in the group",
        ),
    ])
    cv.source(g["model_label"], rel, None)
    desc = "; ".join(f"{r['label']}: {r['rate']['text']}, {r['rate']['ci_text']}, n = {r['n']['text']}"
                     for r in rows)
    return _done(cv, sub, desc, rel)


def galaxy_errors_simple(p: Pages) -> Figure:
    rel = p["meta"]["release"]
    # Owner's decision (2026-11-27): the redshift bands stay in the technical figure only.
    # The order is fixed by galaxy_error_rows (all, brightest, nearest, farthest); the band labels
    # vary with the data, so the filter is by position.
    every = p["galaxies"]["error_rows"]
    if len(every) != 4:
        raise FigureError(f"galaxies.error_rows: esperadas 4 linhas, vieram {len(every)}")
    rows = every[:2]
    title = tr("Erro por grupo de galáxias", "Error by galaxy group")
    cv = Canvas("galaxia-erros-simples", title, "", simple=True)
    # The size goes after a comma: "·" is the source-line separator the simple figures never print.
    bars = [_Bar(", ".join(s for s in (r["label"], _galaxies_n(r)) if s), _plain(r["rate"])) for r in rows]
    _hbars(cv, bars, _top([r["rate"]["point"] or 0 for r in rows]), _error_axis(), simple=True)
    return _done(cv, "", "; ".join(", ".join(s for s in (f"{r['label']}: {r['rate']['text']}", _galaxies_n(r)) if s)
                                   for r in rows), rel)


def _galaxies_n(row: Mapping[str, Any]) -> str:
    """Group size in words for the simple figure; empty when the group is below the floor."""
    return "" if row["n"]["value"] is None else f"{row['n']['text']} {tr('galáxias', 'galaxies')}"


# 6, 10 ----------------------------------------------------------- interval rows
@dataclass(frozen=True)
class _Row:
    name: str
    lo: float
    hi: float
    point: float
    value: str
    detail: str
    band: float | None = None
    bold: bool = False


AXIS_OFF_ZERO: Final = "Eixo não começa em zero"
AXIS_OFF_ZERO_EN: Final = "Axis does not start at zero"


def _axis_off_zero() -> str:
    return tr(AXIS_OFF_ZERO, AXIS_OFF_ZERO_EN)


def _intervals(cv: Canvas, rows: list[_Row], fmt: Callable[[float, int], str], axis: str,
               zero: bool, pad_frac: float = 0.08) -> bool:
    """Draw one interval chart on its own axis; True when that axis leaves zero out (the warning is drawn)."""
    pxl = 24
    pw = W - pxl - M - 180
    bounds = [v for r in rows for v in (r.lo, r.hi)]
    bounds += [v for r in rows if r.band is not None for v in (-r.band, r.band)]
    if zero:
        bounds.append(0.0)
    lo, hi = min(bounds), max(bounds)
    # Zero-width span (no reportable row, or every interval at one value): pad around it instead.
    pad = (hi - lo) * pad_frac or max(abs(hi), 1.0) * pad_frac
    ticks, step = nice_ticks(lo - pad, hi + pad, 4)

    def x_(v: float) -> float:
        return pxl + (v - ticks[0]) / (ticks[-1] - ticks[0]) * pw

    dec = decimals_for(step)
    off_zero = not ticks[0] <= 0 <= ticks[-1]
    if off_zero:
        cv.y += LINE
        cv.text(M, cv.y, _axis_off_zero(), "s")
    top = cv.y + 16
    y = top
    placed = []
    for r in rows:
        y += 22
        for k, ln in enumerate(wrap(r.name, W - 2 * M, bold=r.bold)):
            if k:
                y += LINE
            cv.text(M, y, ln, "nm" if r.bold else "s")
        placed.append((r, y + 22))
        y += 48
    bottom = y + 8
    for t in ticks:
        cv.line(x_(t), top, x_(t), bottom, "grid")
        cv.text(x_(t), bottom + 22, fmt(t, dec), "tk", "middle")
    for r, iy in placed:
        if r.band is not None:
            cv.rect(x_(-r.band), iy - 12, x_(r.band) - x_(-r.band), 24, fill=BAND, alpha=BAND_ALPHA)
    if zero:
        cv.line(x_(0), top, x_(0), bottom, "ref")
    cv.line(pxl, bottom, pxl + pw, bottom, "axis")
    for r, iy in placed:
        cv.line(x_(r.lo), iy, x_(r.hi), iy, "rng")
        cv.line(x_(r.point), iy - 8, x_(r.point), iy + 8, "est")
        cv.text(pxl + pw + 10, iy + 5, r.value, "val")
        cv.text(pxl + pw + 10, iy + 25, r.detail, "s")
    cv.text(pxl + pw / 2, bottom + 46, axis, "s", "middle")
    cv.y = bottom + 46
    return off_zero


def dsc_diffs(p: Pages) -> Figure:
    o, rel = p["overview"], p["meta"]["release"]
    dsc = o["technical"]["dsc"]
    pop = dsc.get("population_text") or f"{tr('população', 'population')} {dsc['population']}"
    prior = dsc.get("prior_text") or f"prior {dsc['prior']}"
    sub = f"{pop} · {prior}"
    title = tr("Diferenças pareadas da medida F macro", "Paired differences in macro F1")
    cv = Canvas("dsc-diferencas", title, sub)
    rows = [
        _Row(f"{d['a']} − {d['b']}", d["est"]["lo"], d["est"]["hi"], d["est"]["point"],
             d["est"]["text"], _ci(d["est"]["ci_text"]))
        for d in dsc["paired_diffs"] if d["est"]["point"] is not None and d["est"]["lo"] is not None
    ]
    axis = tr("Diferença de F macro (escala 0 a 1)", "Macro F1 difference (scale 0 to 1)")
    off_zero = _intervals(cv, rows, lambda v, d: pt_dec(v, d, sign=True), axis, zero=True)
    n_rows = dsc["n_rows"]["text"]
    cv.notes([
        tr(f"n = {n_rows} objetos pareados", f"n = {n_rows} paired objects"),
        tr(
            "Traço horizontal: IC 95% pareado · traço vertical: estimativa",
            "Horizontal line: paired 95% CI · vertical mark: estimate",
        ),
        tr("Tracejado vertical: diferença zero", "Vertical dashes: zero difference"),
    ])
    cv.source(tr("LightGBM e Gaia DSC", "LightGBM and Gaia DSC"), rel, None)
    desc = "; ".join(f"{d['a']} − {d['b']}: {d['est']['text']}, {d['est']['ci_text']}" for d in dsc["paired_diffs"])
    return _done(cv, sub, f"{_axis_off_zero()}; {desc}" if off_zero else desc, rel)


def _three_models() -> str:
    return tr("LightGBM, MLP e FT-Transformer", "LightGBM, MLP and FT-Transformer")


def _purity_diff_axis() -> str:
    return tr("Diferença de pureza (p.p.)", "Purity difference (pp)")


def decision_id(cls: str) -> str:
    """Same rule as decisionFigureId in web/lib/figure-ids.ts."""
    return f"decisao-diferencas-{cls.lower()}"


def _decision(cls: str) -> Callable[[Pages], Figure]:
    def build(p: Pages) -> Figure:
        c, rel = p["compare"], p["meta"]["release"]
        cells = [gr for gr in c["grid"] if gr["cls"] == cls]
        cls_label = cells[0]["cls_label"]
        sub = c["fixed_point"]["text"]
        title = tr("Diferenças nas células da decisão", "Differences in the decision cells")
        cv = Canvas(decision_id(cls), f"{title}: {cls_label}", sub)
        rows = [
            _Row(f"{gr['net']} − LightGBM · {gr['word']}", gr["lo"] * 100, gr["hi"] * 100, gr["d"] * 100,
                 pt(gr["d"], "pp"), pt_range(gr["lo"], gr["hi"], "pp", point=gr["d"]), band=gr["delta"] * 100)
            for gr in cells
        ]
        off_zero = _intervals(cv, rows, lambda v, d: pt_dec(v, d, sign=True), _purity_diff_axis(),
                              zero=True)
        cv.y += 4
        shaded = tr("Faixa clara", "Shaded band")
        cv.text(M, cv.y + 22, f"{shaded}: ±δ = {pt_margin(cells[0]['delta'])}", "n")
        cv.y += 22
        metric = next((ln for ln in c["rule_lines"] if ln.startswith(metric_prefix())), None)
        cv.notes([
            tr(
                "Traço horizontal: IC 95% · traço vertical: diferença D · tracejado: zero",
                "Horizontal line: 95% CI · vertical mark: difference D · dashes: zero",
            ),
            *([metric] if metric else []),
        ])
        cv.source(_three_models(), rel, None)
        desc = "; ".join(f"{gr['net']} − LightGBM: {pt(gr['d'], 'pp')} ({pt_ci_label()} "
                         f"{pt_range(gr['lo'], gr['hi'], 'pp', point=gr['d'])}), "
                         f"δ {pt_margin(gr['delta'])}, {gr['word']}" for gr in cells)
        return _done(cv, sub, f"{_axis_off_zero()}; {desc}" if off_zero else desc, rel)

    return build


def galaxy_networks_present(p: Pages) -> bool:
    return any(n is not None for n in p["galaxies"]["networks"].values())


def galaxy_networks(p: Pages) -> Figure:
    nets = [n for n in p["galaxies"]["networks"].values() if n is not None]
    rel = p["meta"]["release"]
    sub = tr(
        "Pureza de galáxia · diferença de cada rede menos o LightGBM",
        "Galaxy purity · difference of each network minus LightGBM",
    )
    title = tr("Redes neurais contra o LightGBM", "Neural networks against LightGBM")
    cv = Canvas("galaxia-redes", title, sub)
    rows = [
        _Row(f"{n['label']} − LightGBM · {n['word']}", n["lo"] * 100, n["hi"] * 100, n["d"] * 100,
             n["diff"]["text"], _ci(n["diff"]["ci_text"]), band=n["delta"] * 100)
        for n in nets if None not in (n["d"], n["lo"], n["hi"], n["delta"])
    ]
    _intervals(cv, rows, lambda v, d: pt_dec(v, d, sign=True), _purity_diff_axis(), zero=True)
    shaded = tr("Faixa clara", "Shaded band")
    cv.notes([
        tr(
            "Traço horizontal: IC 95% · traço vertical: diferença · tracejado: zero",
            "Horizontal line: 95% CI · vertical mark: difference · dashes: zero",
        ),
        *dict.fromkeys(f"{shaded}: ±δ = {n['delta_text']}" for n in nets),
    ])
    cv.source(_three_models(), rel, None)
    desc = "; ".join(f"{n['label']} − LightGBM: {n['diff']['text']} ({n['diff']['ci_text']}), "
                     f"δ {n['delta_text']}, {n['word']}" for n in nets)
    return _done(cv, sub, desc, rel)


# 7 ---------------------------------------------------------------- feature gain
def _importance(index: int) -> Callable[[Pages], Figure]:
    def build(p: Pages) -> Figure:
        rel = p["meta"]["release"]
        m = p["overview"]["technical"]["models"][index]
        imp = m["importance"]
        sub = tr(
            "Participação de cada atributo no ganho total do modelo",
            "Share of each feature in the total gain of the model",
        )
        title = tr("Ganho por atributo", "Gain by feature")
        cv = Canvas(f"ganho-{m['model'].replace('_', '-')}", f"{title}: {m['label']}", sub)
        pw, rh = W - 2 * M - 90, 42
        ticks, step = nice_ticks(0, max(i["gain"]["value"] for i in imp), 3)

        def x_(v: float) -> float:
            return M + v / ticks[-1] * pw

        top = cv.y + 20
        bottom = top + rh * len(imp)
        for t in ticks:
            cv.line(x_(t), top, x_(t), bottom, "grid")
            cv.text(x_(t), bottom + 22, pt_pct(t, decimals_for(step * 100)), "tk", "middle")
        cv.line(M, bottom, M + pw, bottom, "axis")
        for i, r in enumerate(imp):
            y = top + i * rh + 16
            cv.text(M, y, r["feature"], "s")
            cv.rect(M, y + 7, x_(r["gain"]["value"]) - M, 12, fill=SERIES[0])
            cv.text(x_(r["gain"]["value"]) + 8, y + 18, r["gain"]["text"], "val")
        axis = tr("Ganho (% do ganho total)", "Gain (% of total gain)")
        cv.text(M + pw / 2, bottom + 46, axis, "s", "middle")
        cv.y = bottom + 46
        best = pt(m["best_iteration"], "count")
        temperature = m["temperature"]["text"]
        cv.notes([
            tr(
                f"{len(imp)} maiores de {m['n_features']} atributos · melhor iteração {best}",
                f"Top {len(imp)} of {m['n_features']} features · best iteration {best}",
            ),
            tr(
                "Sem IC: ganho do modelo treinado, não é estimativa amostral",
                "No CI: gain of the trained model, not a sample estimate",
            ),
            tr(f"Temperatura de calibração: {temperature}", f"Calibration temperature: {temperature}"),
        ])
        cv.source(m["label"], rel, None)
        return _done(cv, sub, "; ".join(f"{r['feature']}: {r['gain']['text']}" for r in imp), rel)

    return build


# 10 --------------------------------------------------------------- absolute purity
def purity_range(p: Pages) -> Figure:
    c, rel = p["compare"], p["meta"]["release"]
    pur = c["purity"]
    sub = tr("Linha: mín. a máx. (não é IC)", "Line: min. to max. (not a CI)")
    cv = Canvas("pureza-sistemas", p["meta"]["purity_names"]["fixed_test"], sub)
    rows = [
        _Row(r["label"] + (tr(" · referência", " · reference") if r["reference"] else ""),
             r["low"], r["high"], r["median"],
             pt(r["median"], "pct", dec=2), pt_range(r["low"], r["high"], "pct", dec=2), bold=r["reference"])
        for r in pur
    ]
    off_zero = _intervals(cv, rows, lambda v, d: pt_pct(v, max(d - 2, 0)),
                          _purity_axis(), zero=False, pad_frac=0.15)
    cv.notes([
        c["fixed_point"]["text"],
        tr(
            "Traço horizontal: mínimo a máximo entre sementes (não é IC) · traço vertical: mediana",
            "Horizontal line: minimum to maximum across seeds (not a CI) · vertical mark: median",
        ),
        *[f"{r['label']}: {r['detail_text']}" for r in pur],
    ])
    cv.source(_three_models(), rel, None)
    desc = "; ".join(f"{r['label']}: {r['detail_text']}" for r in pur)
    return _done(cv, sub, f"{_axis_off_zero()}; {desc}" if off_zero else desc, rel)


def _purity_axis() -> str:
    return tr("Pureza (%)", "Purity (%)")


def purity_simple(p: Pages) -> Figure:
    rel = p["meta"]["release"]
    pur = p["compare"]["purity"]
    name = p["meta"]["purity_names"]["fixed_test"]
    kinds = tr("modelo clássico e redes neurais", "classical model and neural networks")
    cv = Canvas("pureza-sistemas-simples", f"{name}: {kinds}", "", simple=True)
    # Same median text as the technical figure; bars start at zero, so no "axis does not start at zero" note.
    bars = [_Bar(r["label"], {"point": r["median"], "lo": None, "hi": None, "text": pt(r["median"], "pct", dec=2),
                              "ci_text": ""}) for r in pur]
    _hbars(cv, bars, 1.0, _purity_axis(), simple=True)
    return _done(cv, "", "; ".join(f"{b.name}: {b.est['text']}" for b in bars), rel)


def _models(p: Pages) -> list[Callable[[Pages], Figure]]:
    return [_importance(i) for i in range(len(p["overview"]["technical"]["models"]))]


def builders(p: Pages) -> list[Callable[[Pages], Figure]]:
    """Builders of every MUDAR figure (02-graficos-veredito.md), in page order."""
    zs = [_rate_by_z(s["cls"], f"taxa-por-z-{s['cls'].lower()}") for s in p["graficos"]["error_by_z"]["series"]]
    # Same rule as web/lib/figure-ids.ts: the compare figures exist only when compare.status is "ok".
    cmp_ok = p["compare"]["status"] == "ok"
    # Same rule as web/lib/figure-ids.ts: "cmd-taxa" exists only when graficos.cmd is not null.
    cmd_ok = p["graficos"]["cmd"] is not None
    # Same rule as web/lib/figure-ids.ts: one decision chart per class of compare.grid, in grid order.
    decisions = [_decision(cls) for cls in dict.fromkeys(gr["cls"] for gr in p["compare"]["grid"])] if cmp_ok else []
    # Same rule as web/lib/figure-ids.ts: "galaxia-redes" exists only when a network has a cell.
    nets_ok = galaxy_networks_present(p)
    return [
        calibration, rate_by_g, rate_by_g_simple, *zs,
        *([cmd_map] if cmd_ok else []),
        _quasar("purity", "quasar-pureza",
                tr("Pureza de quasar por regra e prior", "Quasar purity by rule and prior"),
                tr("Pureza de quasar (%)", "Quasar purity (%)")),
        _quasar("completeness", "quasar-completude",
                tr("Completude de quasar por regra e prior", "Quasar completeness by rule and prior"),
                tr("Completude de quasar (%)", "Quasar completeness (%)")),
        galaxy_errors, galaxy_errors_simple, *([galaxy_networks] if nets_ok else []), dsc_diffs,
        *decisions, *_models(p),
        *([purity_range, purity_simple] if cmp_ok else []),
    ]


__all__ = ["Figure", "Pages", "builders"]
