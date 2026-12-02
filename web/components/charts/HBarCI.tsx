import { useSyncExternalStore } from "react";
import { NA } from "@/components/kit/NA";
import { useFmt, useLabels } from "@/lib/lang";
import type { Est } from "@/lib/schema";
import styles from "./charts.module.css";

export type HBarCIRow = {
  key: string;
  label: string;
  est: Est;
  selected: boolean;
  partial: boolean;
};

type HBarCIProps = {
  id: string;
  title: string;
  rows: HBarCIRow[];
  axisMax?: number;
  partialTag: string;
  naLabel?: string;
};

// Geometria fixa: duas instancias lado a lado ficam alinhadas independentemente do conteudo.
const VIEW_W = 640;
const PLOT_X = 280;
const PLOT_W = 200;
const VALUE_X = 492;
const ROW_H = 44;
const BAR_H = 14;
const CAP = 6;
const MARKER_R = 6;
const AXIS_H = 32;
const TICK_FRACTIONS = [0, 0.25, 0.5, 0.75, 1];
// Na variante estreita os rotulos de 25 em 25 se encostam: uma marca a cada 50.
const NARROW_TICK_FRACTIONS = [0, 0.5, 1];

// Tela pequena: viewBox estreito (texto nunca abaixo do token) com o rotulo acima da barra.
const NARROW_W = 260;
const NARROW_QUERY = "(max-width: 640px)";
const WIDE = { width: VIEW_W, plotX: PLOT_X, plotW: PLOT_W, valueX: VALUE_X, rowH: ROW_H, naH: ROW_H };
const NARROW = { width: NARROW_W, plotX: 12, plotW: 164, valueX: 192, rowH: 64, naH: 32 };
const NARROW_BAR_Y = 48;
const NARROW_LABEL_Y = 14;
const NARROW_LINE_H = 18;

function subscribeNarrow(onChange: () => void): () => void {
  const query = window.matchMedia(NARROW_QUERY);
  query.addEventListener("change", onChange);
  return () => query.removeEventListener("change", onChange);
}

// O export estatico sai na versao larga; o cliente troca depois da hidratacao.
function useNarrow(): boolean {
  return useSyncExternalStore(
    subscribeNarrow,
    () => window.matchMedia(NARROW_QUERY).matches,
    () => false,
  );
}

// Rotulo livre quebrado em ate 2 linhas dentro da coluna de rotulo (0..PLOT_X); excesso vira reticencias.
const LABEL_CHARS = 32;
const LABEL_LINE_H = 16;

function wrapLabel(label: string): { lines: string[]; truncated: boolean } {
  const words = label.split(" ");
  const lines: string[] = [];
  let cur = "";
  let i = 0;
  for (; i < words.length; i++) {
    const next = cur ? `${cur} ${words[i]}` : words[i];
    if (next.length > LABEL_CHARS && cur) {
      if (lines.length === 1) break;
      lines.push(cur);
      cur = words[i];
    } else {
      cur = next;
    }
  }
  const truncated = i < words.length;
  if (truncated || cur.length > LABEL_CHARS) cur = `${cur.slice(0, LABEL_CHARS - 1)}…`;
  lines.push(cur);
  return { lines, truncated: truncated || cur.endsWith("…") };
}

export function HBarCI({ id, title, rows, axisMax = 1, partialTag, naLabel }: HBarCIProps) {
  const { chartLabels } = useLabels();
  const { ptPct } = useFmt();
  const narrow = useNarrow();
  const geo = narrow ? NARROW : WIDE;
  const plotH = rows.length * geo.rowH;
  const viewH = plotH + AXIS_H;
  const x = (v: number): number => geo.plotX + (Math.min(Math.max(v, 0), axisMax) / axisMax) * geo.plotW;
  const rowLabel = (r: HBarCIRow): string => (r.partial ? `${r.label} (${partialTag})` : r.label);
  const summary = rows
    .map((r) => `${rowLabel(r)}: ${r.est.point === null ? (naLabel ?? r.est.text) : `${r.est.text}, ${r.est.ci_text}`}`)
    .join("; ");
  const titleId = `${id}-title`;

  return (
    <figure className={styles.figure} id={id} aria-labelledby={titleId}>
      <figcaption id={titleId} className={styles.caption}>
        {title}
      </figcaption>
      <svg
        className={narrow ? `${styles.svg} ${styles.narrow}` : styles.svg}
        viewBox={`0 0 ${geo.width} ${viewH}`}
        role="img"
        aria-label={`${title}. ${summary}`}
      >
        {(narrow ? NARROW_TICK_FRACTIONS : TICK_FRACTIONS).map((f) => (
          <g key={f}>
            <line className={styles.grid} x1={x(f * axisMax)} x2={x(f * axisMax)} y1={0} y2={plotH} />
            <text className={styles.tick} x={x(f * axisMax)} y={plotH + 22} textAnchor="middle">
              {ptPct(f * axisMax, 0)}
            </text>
          </g>
        ))}
        <line className={styles.axis} x1={geo.plotX} x2={geo.plotX + geo.plotW} y1={plotH} y2={plotH} />
        {rows.map((r, i) => {
          const top = i * geo.rowH;
          const cy = top + (narrow ? NARROW_BAR_Y : ROW_H / 2);
          const { point, lo, hi } = r.est;
          const hasPoint = point !== null;
          const fullLabel = `${r.selected ? `${chartLabels.selectedGlyph} ` : ""}${rowLabel(r)}`;
          const wrapped = wrapLabel(fullLabel);
          const classes = [r.selected ? styles.selected : "", r.partial ? styles.partial : ""]
            .filter(Boolean)
            .join(" ");
          return (
            <g
              key={r.key}
              className={classes || undefined}
              data-row={r.key}
              data-partial={r.partial ? "true" : undefined}
              aria-current={r.selected ? "true" : undefined}
            >
              <text className={styles.label} dominantBaseline="central">
                {wrapped.lines.map((ln, k) => (
                  <tspan
                    key={k}
                    x={0}
                    y={
                      narrow
                        ? top + NARROW_LABEL_Y + k * NARROW_LINE_H
                        : cy + (k - (wrapped.lines.length - 1) / 2) * LABEL_LINE_H
                    }
                  >
                    {k < wrapped.lines.length - 1 ? `${ln} ` : ln}
                  </tspan>
                ))}
                {wrapped.truncated ? <title>{fullLabel}</title> : null}
              </text>
              {hasPoint ? (
                <>
                  <title>{`${r.est.text}. ${r.est.ci_text}`}</title>
                  <rect
                    className={styles.bar}
                    data-bar=""
                    x={geo.plotX}
                    y={cy - BAR_H / 2}
                    width={x(point) - geo.plotX}
                    height={BAR_H}
                  />
                  {lo !== null && hi !== null ? (
                    <g className={styles.ci} data-ci="">
                      <line x1={x(lo)} x2={x(hi)} y1={cy} y2={cy} />
                      <line x1={x(lo)} x2={x(lo)} y1={cy - CAP} y2={cy + CAP} />
                      <line x1={x(hi)} x2={x(hi)} y1={cy - CAP} y2={cy + CAP} />
                    </g>
                  ) : null}
                  <circle className={styles.marker} cx={x(point)} cy={cy} r={MARKER_R} />
                  <text className={styles.value} x={geo.valueX} y={cy} dominantBaseline="central">
                    {r.est.text}
                  </text>
                </>
              ) : (
                <foreignObject x={geo.valueX} y={cy - geo.naH / 2} width={geo.width - geo.valueX} height={geo.naH}>
                  <div className={styles.na}>
                    <NA text={r.est.text} />
                  </div>
                </foreignObject>
              )}
            </g>
          );
        })}
      </svg>
    </figure>
  );
}
