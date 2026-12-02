import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { GraficosView } from "@/components/pages/GraficosView";
import { cmdRange } from "@/components/charts/CmdMap";
import { graficosFigureIds, zFigureId } from "@/lib/figure-ids";
import { ptPct } from "@/lib/fmt";
import type { Graficos, Meta } from "@/lib/schema";
import { FIGS } from "./fixture-figures";

const nav = vi.hoisted(() => ({ search: "" }));
vi.mock("next/navigation", () => ({
  useSearchParams: () => new URLSearchParams([...new URLSearchParams(nav.search), ["lang", "pt"]]), // visao PT
  usePathname: () => "/graficos/",
  useRouter: () => ({ push: () => {}, replace: () => {}, prefetch: () => {} }),
}));

const FIX = fileURLToPath(new URL("./fixtures", import.meta.url));
const load = <T,>(name: string): T =>
  JSON.parse(readFileSync(path.join(FIX, "fixture_v0", `${name}.json`), "utf-8")) as T;
const meta = load<Meta>("meta");
const graficos = load<Graficos>("graficos");

const render = (search: string, data: Graficos = graficos): string => {
  nav.search = search;
  return renderToStaticMarkup(<GraficosView figures={FIGS} meta={meta} graficos={data} />);
};
const count = (html: string, needle: string) => html.split(needle).length - 1;
const decode = (s: string) =>
  s
    .replace(/&quot;/g, '"')
    .replace(/&#x27;|&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
const textOf = (html: string) => decode(html.replace(/<[^>]*>/g, " ").replace(/\s+/g, " "));
const labelsOf = (html: string) => [...html.matchAll(/aria-label="([^"]*)"/g)].map((m) => decode(m[1]));

const strings = (v: unknown, out: string[] = []): string[] => {
  if (typeof v === "string") out.push(v);
  else if (Array.isArray(v)) v.forEach((x) => strings(x, out));
  else if (v && typeof v === "object") Object.values(v).forEach((x) => strings(x, out));
  return out;
};
const NUMBER = /\d+(?:[.,]\d+)*%?/g;

describe("/graficos: modo simples", () => {
  const html = render("");

  it("uma figura matplotlib simples e a matriz em HTML, cada uma com alternativa em tabela", () => {
    const ids = [...html.matchAll(/data-figure="([^"]+)"/g)].map((m) => m[1]);
    expect(ids).toEqual(["taxa-por-g-simples"]);
    for (const id of ids) expect(graficosFigureIds(graficos)).toContain(id);
    expect(count(html, "<figure")).toBe(1);
    expect(count(html, "<details")).toBe(2);
    // 2 tabelas de "Ver os números" (sem o mapa cor-magnitude), a matriz e as barras de confiança
    expect(count(html, "<table")).toBe(4);
    expect(count(html, "<th scope=\"col\"")).toBeGreaterThan(8);
    expect(count(html, "Ver os números")).toBe(2);
    expect(count(html, 'role="img"')).toBeGreaterThanOrEqual(2);
  });

  it("no modo tecnico o by-z tem uma figura por classe, dentro da secao by-z", () => {
    const tech = render("tecnico=1");
    const section = tech.slice(tech.indexOf('id="graf-by-z"'), tech.indexOf('id="graf-confusion"'));
    expect(graficos.error_by_z.series.length).toBe(2);
    expect(count(section, "<figure")).toBe(graficos.error_by_z.series.length);
    for (const s of graficos.error_by_z.series) {
      expect(section).toContain(`data-figure="${zFigureId(s.cls)}"`);
    }
  });

  it("figuras com IC so no modo tecnico; o modo simples usa as versoes simples", () => {
    const tech = render("tecnico=1");
    for (const id of ["calibracao", "taxa-por-g"]) {
      const svg = FIGS[id].svg.slice(0, 200);
      expect(html, id).not.toContain(svg);
      expect(tech, id).toContain(svg);
    }
    for (const id of ["taxa-por-g-simples"]) {
      const svg = FIGS[id].svg.slice(0, 200);
      expect(html, id).toContain(svg);
      expect(tech, id).not.toContain(svg);
    }
    // a matriz de confusao virou tabela HTML nos dois modos (D-08)
    for (const id of ["confusao", "confusao-simples"]) {
      expect(html, id).not.toContain(`data-figure="${id}"`);
      expect(tech, id).not.toContain(`data-figure="${id}"`);
    }
  });

  it("sem curva crua no modo simples (raw continua so tecnico)", () => {
    expect(count(html, "data-cal-raw")).toBe(0);
  });

  it("textos de escopo, piso e notas vem do JSON (com jargao: so no modo tecnico)", () => {
    expect(textOf(html)).toContain(graficos.error_by_g.missing_note);
    const text = textOf(render("tecnico=1"));
    for (const t of [
      graficos.scope_text,
      graficos.floor_text,
      graficos.calibration.networks_note,
      graficos.error_by_g.missing_note,
      graficos.error_by_z.star_note,
    ]) {
      expect(text).toContain(t);
    }
  });

  it("nao ha secao de ECE; o mapa cor-magnitude nao aparece no modo simples", () => {
    expect(graficos.ece).toBeNull();
    expect(textOf(html)).not.toMatch(/\bECE\b/i);
    expect(textOf(html)).not.toContain("Mapa cor-magnitude");
    expect(textOf(html)).not.toContain(graficos.cmd!.note);
    expect(html).not.toContain('id="graf-cmd');
  });

  it("nenhum 'empate' nem 'ADR'", () => {
    const text = textOf(html);
    expect(text).not.toMatch(/empate/i);
    expect(text).not.toContain("ADR");
  });

  it("figuras rotuladas e tabelas reais", () => {
    // As figuras matplotlib nao repetem titulo e fonte numa <figcaption>: tudo esta no SVG.
    expect(count(html, "<figcaption")).toBe(0);
    expect(count(html, "<figure")).toBe(1);
    expect(count(html, "aria-labelledby")).toBeGreaterThanOrEqual(6);
    expect(html.match(/<table[^>]*aria-labelledby="/g)).toHaveLength(2);
  });
});

describe("/graficos: modo tecnico", () => {
  const html = render("tecnico=1");

  it("acrescenta colunas de n e intervalo", () => {
    expect(html).toContain("Intervalo de confiança");
    expect(html).toContain("Objetos");
  });

  it("as mesmas figuras, mais o mapa de contagem so no modo tecnico", () => {
    expect(count(html, "<figure")).toBe(6);
    expect(count(html, "<details")).toBe(5);
    expect(count(html, 'id="graf-cmd-count"')).toBe(1);
    expect(count(render(""), 'id="graf-cmd-count"')).toBe(0);
  });

  it("o mapa cor-magnitude existe no tecnico, com titulo e nota do JSON", () => {
    expect(count(html, 'id="graf-cmd"')).toBe(1);
    expect(textOf(html)).toContain("Mapa cor-magnitude");
    expect(textOf(html)).toContain(graficos.cmd!.note);
  });
});

describe("/graficos: nenhum numero formatado no front", () => {
  const allowed = new Set<string>();
  for (const s of strings(graficos)) for (const m of s.matchAll(NUMBER)) allowed.add(m[0].replace(/%$/, ""));

  for (const search of ["", "tecnico=1"]) {
    it(`todo algarismo no DOM e texto do JSON ou tick de fmt.ts (${search || "simples"})`, () => {
      const html = render(search);
      // O texto das figuras matplotlib e conferido numero a numero contra o JSON em
      // tests/test_web_figures.py (test_5), com deteccao de ticks por eixo e unidade.
      const noFigures = html.replace(/<figure[^>]*data-figure="[^"]*"[^>]*>[\s\S]*?<\/figure>/g, "");
      const dom = [textOf(noFigures), ...labelsOf(html)].join(" ");
      const unknown: string[] = [];
      for (const m of dom.matchAll(NUMBER)) {
        const token = m[0];
        if (allowed.has(token.replace(/%$/, ""))) continue;
        // tick de eixo: porcentagem que e a saida exata de ptPct
        const body = token.slice(0, -1);
        const digits = body.includes(",") ? body.split(",")[1].length : 0;
        if (token.endsWith("%") && ptPct(Number(body.replace(",", ".")) / 100, digits) === token) continue;
        unknown.push(token);
      }
      expect(unknown).toEqual([]);
    });
  }

  it("o codigo da view nao formata numero nem escreve algarismo em texto", () => {
    const src = readFileSync(fileURLToPath(new URL("../components/pages/GraficosView.tsx", import.meta.url)), "utf-8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/(^|[^:])\/\/.*$/gm, "$1");
    expect(src).not.toMatch(/toFixed|toLocaleString|Intl\.|ptPct|ptNum|ptInt|ptG\b/);
    expect(src.match(/"[^"\n]*\d[^"\n]*"/g) ?? []).toEqual([]);
    expect(src).not.toMatch(/#[0-9a-fA-F]{3,8}\b|\brgba?\(/);
  });
});

describe("/graficos: abaixo do piso mostra o texto NA do JSON", () => {
  it("linhas por faixa abaixo do piso usam rate.text, nao um valor", () => {
    const below = [...graficos.error_by_g.series, ...graficos.error_by_z.series].flatMap((s) =>
      s.rows.filter((r) => r.below_floor),
    );
    expect(below.length).toBeGreaterThan(0);
    const html = render("");

    for (const r of below) expect(r.rate.point).toBeNull();
    expect(textOf(html)).toContain(below[0].rate.text);
  });

  it("celula da matriz abaixo do piso mostra share.text sem sombreado nem numero", () => {
    const data = structuredClone(graficos);
    const cell = data.confusion.rows[0].cells[0];
    cell.below_floor = true;
    cell.share = { point: null, lo: null, hi: null, text: "SEM-VALOR", ci_text: "SEM-VALOR" };
    const html = render("", data);
    const section = html.slice(html.indexOf('id="graf-confusion"'), html.indexOf('id="graf-cmd"'));
    const table = section.slice(section.indexOf("<tbody"), section.indexOf("</tbody>"));
    expect(table).toContain("SEM-VALOR");
  });
});

describe("/graficos: barras de confiança", () => {
  const section = (html: string) => html.slice(html.indexOf('id="graf-confidence"'), html.indexOf('id="graf-cmd"'));
  const rowOf = (html: string, label: string) => {
    const from = section(html).indexOf(`data-band="${label}"`);
    return section(html).slice(from, section(html).indexOf("</tr>", from));
  };

  it("a largura de cada segmento é a fração do JSON, e o texto é o text do JSON", () => {
    const data = structuredClone(graficos);
    const band = data.confidence.bands[0];
    band.right_share = { value: 0.25, text: "R-TXT" };
    band.wrong_share = { value: 0.75, text: "W-TXT" };
    const row = rowOf(render("", data), band.label);
    expect(row).toMatch(/data-segment="right" style="--share:25%"/);
    expect(row).toMatch(/data-segment="wrong" style="--share:75%"/);
    expect(textOf(row)).toContain("R-TXT");
    expect(textOf(row)).toContain("W-TXT");
    expect(textOf(row)).not.toMatch(/25|75/);
  });

  it("uma linha por faixa, com th de linha e dois segmentos fora do piso", () => {
    const html = section(render(""));
    expect(count(html, "<th scope=\"row\"")).toBe(graficos.confidence.bands.length);
    const above = graficos.confidence.bands.filter((b) => !b.below_floor);
    expect(above.length).toBeGreaterThan(0);
    expect(count(html, 'data-segment="right"')).toBe(above.length);
    expect(count(html, 'data-segment="wrong"')).toBe(above.length);
  });

  it("faixa abaixo do piso: n/a sem segmentos, 'abaixo do piso' no técnico e 'poucos objetos' no simples", () => {
    const below = graficos.confidence.bands.find((b) => b.below_floor)!;
    expect(below).toBeDefined();
    const tech = rowOf(render("tecnico=1"), below.label);
    const simple = rowOf(render(""), below.label);
    for (const row of [tech, simple]) {
      expect(row).toContain("data-below-floor");
      expect(row).not.toContain("data-segment");
      expect(textOf(row)).toContain(below.wrong_share.text);
    }
    expect(textOf(tech)).toContain("abaixo do piso");
    expect(textOf(simple)).toContain("poucos objetos");
    expect(textOf(simple)).not.toContain("piso");
  });

  it("a nota da confiança mínima aparece nos dois modos", () => {
    expect(graficos.confidence.min_note.length).toBeGreaterThan(0);
    for (const search of ["", "tecnico=1"]) {
      expect(textOf(section(render(search)))).toContain(graficos.confidence.min_note);
    }
  });
});

describe("/graficos: galáxias brilhantes abaixo do piso no painel por G (item 5)", () => {
  // Texto do painel por G sem a figura matplotlib (a legenda dela fala do piso por conta propria).
  const panelOf = (html: string) => {
    const end = html.indexOf('id="graf-by-z"') > 0 ? html.indexOf('id="graf-by-z"') : html.indexOf('id="graf-confusion"');
    return html.slice(html.indexOf('id="graf-by-g"'), end).replace(/<figure[^>]*data-figure="[^"]*"[^>]*>[\s\S]*?<\/figure>/g, "");
  };
  const byG = (html: string) => textOf(panelOf(html));
  const callouts = (html: string) => count(panelOf(html), "<p class=");
  const withJoin = (): Graficos => {
    const data = structuredClone(graficos);
    data.error_by_g.bright_join = {
      cls: "GALAXY",
      labels: ["16 a 17", "17 a 18"],
      group_label: "G < 18",
      group_n: { value: 1, text: "1" },
      text: "NOTA-TECNICA",
      text_simple: "NOTA-SIMPLES",
    };
    return data;
  };

  it("bright_join presente marca só as linhas de galáxia listadas, com o motivo de cada modo", () => {
    const tech = byG(render("tecnico=1", withJoin()));
    const simple = byG(render("", withJoin()));
    for (const label of ["16 a 17", "17 a 18"]) {
      expect(tech).toContain(`Galáxia ${label} n/a abaixo do piso`);
      expect(simple).toContain(`Galáxia ${label} n/a poucos objetos`);
    }
    expect(tech.split("abaixo do piso").length - 1).toBe(2);
    expect(simple.split("poucos objetos").length - 1).toBe(2);
    expect(tech).not.toContain("Estrela 16 a 17 n/a abaixo do piso");
  });

  it("o texto da nota é text no técnico e text_simple no simples", () => {
    const tech = byG(render("tecnico=1", withJoin()));
    const simple = byG(render("", withJoin()));
    expect(tech).toContain("NOTA-TECNICA");
    expect(tech).not.toContain("NOTA-SIMPLES");
    expect(simple).toContain("NOTA-SIMPLES");
    expect(simple).not.toContain("NOTA-TECNICA");
  });

  it("bright_join null não marca nada nem mostra nota", () => {
    expect(graficos.error_by_g.bright_join).toBeNull();
    const tech = byG(render("tecnico=1"));
    const simple = byG(render(""));
    expect(tech).not.toContain("abaixo do piso");
    expect(simple).not.toContain("poucos objetos");
    // so a nota de faixas ausentes (se houver) fica como paragrafo; a do agrupamento some
    const base = graficos.error_by_g.missing_note ? 1 : 0;
    for (const search of ["", "tecnico=1"]) {
      expect(callouts(render(search))).toBe(base);
      expect(callouts(render(search, withJoin()))).toBe(base + 1);
    }
  });
});

describe("/graficos: mapa cor-magnitude", () => {
  const cmd = graficos.cmd!;

  it("a fixture traz as 252 celulas, todas abaixo do piso: figura cmd-taxa e legenda da hachura (tecnico)", () => {
    const html = render("tecnico=1");
    const section = html.slice(html.indexOf('id="graf-cmd"'));
    expect(cmd.cells).toHaveLength(252);
    expect(cmd.cells.every((c) => c.below_floor)).toBe(true);
    expect(section).toContain('data-figure="cmd-taxa"');
    expect(count(section, "data-figure=")).toBe(1); // the count map (React) is the other <figure>
    expect(textOf(section)).toContain("Célula hachurada");
  });

  const dense = (): Graficos => {
    const data = structuredClone(graficos);
    const c = data.cmd!;
    for (const [i, cell] of c.cells.slice(0, 3).entries()) {
      const rate = 0.1 * (i + 1);
      cell.below_floor = false;
      cell.n = { value: 50 * (i + 1), text: `N${i}` };
      cell.errors = { value: 5, text: `E${i}` };
      cell.rate = { point: rate, lo: rate / 2, hi: rate * 2, text: `R${i}`, ci_text: `CI${i}` };
    }
    c.cap = { ...c.cap, rate: 0.3, count: 150 };
    return data;
  };

  it("celulas com valor viram linhas da tabela", () => {
    const html = render("tecnico=1", dense());
    const section = html.slice(html.indexOf('id="graf-cmd"'));
    const table = section.slice(section.indexOf("<tbody"), section.indexOf("</tbody>"));
    expect(count(table, "<tr")).toBe(3);
    for (const i of [0, 1, 2]) expect(table).toContain(`R${i}`);
    const range = cmdRange(cmd, cmd.cells[0]);
    expect(table).toContain(range.g);
    expect(table).toContain(range.c);
    expect(render("", dense())).not.toContain('id="graf-cmd');
  });

  it("no modo tecnico o mapa de contagem usa n e a tabela ganha n e intervalo", () => {
    const html = render("tecnico=1", dense());
    const from = html.slice(html.indexOf('id="graf-cmd-count"'));
    expect(count(from.slice(0, from.indexOf("</figure>")), "data-point")).toBe(3);
    expect(from).toContain("N2");
    expect(html.slice(html.indexOf("<tbody", html.indexOf('id="graf-cmd"')))).toContain("CI0");
  });

  it("sem cmd no JSON a secao nao existe", () => {
    const data = structuredClone(graficos);
    data.cmd = null;
    const html = render("", data);
    expect(html).not.toContain('id="graf-cmd');
    expect(textOf(html)).not.toContain("Mapa cor-magnitude");
    expect(count(html, "<figure")).toBe(1);
    expect(count(render("tecnico=1", data), "<figure")).toBe(4);
  });

  it("nenhuma chave por objeto no JSON versionado e o tamanho e pequeno", () => {
    const text = JSON.stringify(graficos);
    expect(text).not.toMatch(/"(source_id|ra|dec|l|b|healpix_l5|hp)":/);
    expect(Buffer.byteLength(text)).toBeLessThan(150 * 1024);
  });
});
