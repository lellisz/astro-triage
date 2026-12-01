// Ids das figuras de cada pagina, derivados do JSON da pagina com a mesma regra do export
// (astro_triage.web_export.figures.charts.builders). Sem disco: serve a pagina e a view.
import type { Compare, Galaxies, Graficos, Meta, Overview } from "./schema";

export const zFigureId = (cls: string): string => `taxa-por-z-${cls.toLowerCase()}`;
export const gainFigureId = (model: string): string => `ganho-${model.replace(/_/g, "-")}`;
export const quasarSummaryFigureId = (rule: string, prior: string): string =>
  `quasar-resumo-${rule}-${prior}`.replace(/_/g, "-").toLowerCase();

export function graficosFigureIds(g: Graficos): string[] {
  return [
    "calibracao",
    "taxa-por-g",
    "taxa-por-g-simples",
    ...g.error_by_z.series.map((s) => zFigureId(s.cls)),
    ...(g.cmd === null ? [] : ["cmd-taxa"]),
  ];
}

export function overviewFigureIds(technical: Overview["technical"], states: Meta["states"]): string[] {
  return [
    "quasar-pureza",
    "quasar-completude",
    ...states.map((s) => quasarSummaryFigureId(s.rule, s.prior)),
    "dsc-diferencas",
    ...technical.models.map((m) => gainFigureId(m.model)),
  ];
}

// "galaxia-redes" so existe com alguma rede, como em charts.galaxy_networks_present.
export const galaxiesFigureIds = (g: Galaxies): string[] => [
  "galaxia-erros",
  "galaxia-erros-simples",
  ...(Object.values(g.networks).some((n) => n !== null) ? ["galaxia-redes"] : []),
];

export const decisionFigureId = (cls: string): string => `decisao-diferencas-${cls.toLowerCase()}`;

// Uma figura de decisao por classe de compare.grid, na ordem do grid.
export const decisionFigureIds = (grid: { cls: string }[]): string[] =>
  Array.from(new Set(grid.map((g) => decisionFigureId(g.cls))));

export function compareFigureIds(c: Compare): string[] {
  return c.status === "ok" ? ["pureza-sistemas", "pureza-sistemas-simples", ...decisionFigureIds(c.grid)] : [];
}
