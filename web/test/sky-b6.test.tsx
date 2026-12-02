// Tarefa B6 (Mapa do ceu): segmentado Taxa|Quantidade, SEC-02 na camada de contagem (D-07),
// legenda unica, coluna Situacao e largura relativa do mapa; D-06 restrito a /ceu no simples.
// Sem DOM (ambiente node): os hooks de estado sao trocados por uma versao minima e a arvore
// de componentes e expandida a mao, para acionar onChange/onMouseEnter e renderizar de novo.
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Fragment, Suspense, createElement, isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import SkyPage from "@/app/ceu/page";
import { SkyView } from "@/components/pages/SkyView";
import { MIN_OPACITY } from "@/components/sky/scale";
import { skyLabels, skyMapLabels } from "@/content/labels";
import type { Meta, Sky } from "@/lib/schema";

const nav = vi.hoisted(() => ({ search: "" }));
vi.mock("next/navigation", () => ({
  useSearchParams: () => new URLSearchParams([...new URLSearchParams(nav.search), ["lang", "pt"]]), // visao PT
  usePathname: () => "/ceu/",
  useRouter: () => ({ push: () => {}, replace: () => {}, prefetch: () => {} }),
}));

// Hooks minimos so quando h.on: o estado sobrevive entre expansoes (indice = ordem de chamada).
const h = vi.hoisted(() => ({ on: false, slots: [] as unknown[], i: 0 }));
vi.mock("react", async (orig) => {
  const actual = await orig<typeof import("react")>();
  const real = ((actual as unknown as { default?: typeof actual }).default ?? actual) as typeof actual;
  return {
    ...real,
    default: real,
    useState: (init: unknown) => {
      if (!h.on) return real.useState(init);
      const at = h.i++;
      if (!(at in h.slots)) h.slots[at] = typeof init === "function" ? (init as () => unknown)() : init;
      const set = (v: unknown) => {
        h.slots[at] = typeof v === "function" ? (v as (p: unknown) => unknown)(h.slots[at]) : v;
      };
      return [h.slots[at], set];
    },
    useId: () => (h.on ? "tid" : real.useId()),
    // Fora do React (expand) o contexto vale o padrao.
    useContext: (c: { _currentValue: unknown }) => (h.on ? c._currentValue : real.useContext(c as never)),
  };
});

const WEB = fileURLToPath(new URL("..", import.meta.url));
const FIX = path.join(WEB, "test", "fixtures");
const load = <T,>(name: string): T =>
  JSON.parse(readFileSync(path.join(FIX, "fixture_v0", `${name}.json`), "utf-8")) as T;
const meta = load<Meta>("meta");
const sky = load<Sky>("sky");
const below = sky.regions.filter((r) => r.below_floor);

beforeAll(() => {
  vi.stubEnv("ASTRO_RELEASE", "fixture_v0");
  vi.stubEnv("ASTRO_WEB_DATA", FIX);
});
afterAll(() => vi.unstubAllEnvs());
afterEach(() => {
  h.on = false;
  nav.search = "";
});

type El = ReactElement<Record<string, unknown>>;

// Expande componentes de funcao ate sobrarem so elementos de host (os handlers ficam nas props).
function expand(node: ReactNode): ReactNode {
  if (Array.isArray(node)) return node.map(expand);
  if (!isValidElement(node)) return node;
  const el = node as El;
  if (el.type === Fragment || el.type === Suspense) {
    return createElement(Fragment, { key: el.key }, expand(el.props.children as ReactNode));
  }
  const ctx = el.type as unknown as { $$typeof?: symbol; _currentValue: unknown };
  if (typeof el.type === "object" && ctx.$$typeof === Symbol.for("react.context")) {
    const previous = ctx._currentValue;
    ctx._currentValue = el.props.value;
    const inner = expand(el.props.children as ReactNode);
    ctx._currentValue = previous;
    return inner;
  }
  if (typeof el.type === "function") {
    return expand((el.type as (p: unknown) => ReactNode)(el.props));
  }
  if (typeof el.type !== "string") return el;
  const { children, ...rest } = el.props;
  return createElement(el.type, { ...rest, key: el.key }, expand(children as ReactNode));
}

function hosts(node: ReactNode, out: El[] = []): El[] {
  if (Array.isArray(node)) node.forEach((c) => hosts(c, out));
  else if (isValidElement(node)) {
    out.push(node as El);
    hosts((node as El).props.children as ReactNode, out);
  }
  return out;
}

// Monta a pagina (ou so a SkyView) com estado persistente; render() reexpande e serializa.
function mount(search: string, root: () => ReactNode = () => <SkyView meta={meta} sky={sky} />) {
  nav.search = search;
  h.on = true;
  h.slots = [];
  const render = () => {
    h.on = true;
    h.i = 0;
    const tree = expand(root());
    h.on = false;
    return { tree, els: hosts(tree), html: renderToStaticMarkup(<>{tree}</>) };
  };
  const radios = () => render().els.filter((e) => e.type === "input" && e.props.type === "radio");
  const pick = (mode: "rate" | "count") => {
    const r = radios().find((e) => e.props.value === mode)!;
    (r.props.onChange as (e: unknown) => void)({ target: { checked: true, value: mode } });
  };
  return { render, radios, pick };
}

const decode = (s: string) =>
  s
    .replace(/&quot;/g, '"')
    .replace(/&#x27;|&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&nbsp;|&#xa0;/gi, " ")
    .replace(/&amp;/g, "&");
// Texto lido (inclui title/desc do SVG, que o leitor de tela anuncia).
const textOf = (html: string) =>
  decode(html.replace(/<(script|style)\b[\s\S]*?<\/\1>/g, " ").replace(/<[^>]*>/g, " "))
    .replace(/\s+/g, " ")
    .trim();
const circles = (html: string) => html.match(/<circle\b[^>]*>/g) ?? [];
// So os marcadores de regiao (o icone de anel da legenda tem outro raio).
const mapCircles = (html: string) => circles(html).filter((c) => /\sr="0\.035"/.test(c));

describe("B6-1: segmentado Taxa | Quantidade e um grupo de radio que troca a camada", () => {
  it("dois radios nativos num fieldset com legenda, mesmo name, um so marcado", () => {
    const { render, radios } = mount("");
    const { html } = render();
    const rs = radios();
    expect(rs.map((r) => r.props.value)).toEqual(["rate", "count"]);
    const names = new Set(rs.map((r) => r.props.name));
    expect(names.size).toBe(1);
    expect([...names][0]).toEqual(expect.stringMatching(/\S/));
    expect(rs.map((r) => r.props.checked)).toEqual([true, false]);
    // pelo teclado: nada tira o radio da ordem de Tab nem o desabilita
    for (const r of rs) {
      expect(r.props.tabIndex).toBeUndefined();
      expect(r.props.disabled).toBeFalsy();
      expect(r.props.role).toBeUndefined();
    }
    const fs = html.match(/<fieldset\b[\s\S]*?<\/fieldset>/)![0];
    expect(fs).toMatch(new RegExp(`<legend[^>]*>${skyLabels.modeGroupLegend}</legend>`));
    expect(fs.match(/<input[^>]*type="radio"/g)).toHaveLength(2);
    // cada radio dentro do seu <label> com o texto do botao (clique no texto troca a camada)
    for (const t of [skyLabels.modeRateBtn, skyLabels.modeCountBtn]) {
      expect(fs).toMatch(new RegExp(`<label[^>]*><input[^>]*type="radio"[^>]*/><span>${t}</span></label>`));
    }
  });

  it("onChange troca a camada do mapa e a legenda, nos dois sentidos", () => {
    const { render, radios, pick } = mount("");
    const ring = (html: string) => mapCircles(html).filter((c) => c.includes('fill="none"')).length;
    let { html } = render();
    expect(ring(html)).toBe(below.length);
    expect(textOf(html)).toContain(`${skyMapLabels.legendTitle}: ${skyMapLabels.modeRate}`);
    expect(textOf(html)).toContain(sky.texts.how_rate);

    pick("count");
    ({ html } = render());
    expect(radios().map((r) => r.props.checked)).toEqual([false, true]);
    expect(ring(html)).toBe(0);
    expect(textOf(html)).toContain(`${skyMapLabels.legendTitle}: ${skyMapLabels.modeCount}`);
    expect(textOf(html)).toContain(sky.texts.how_count);
    expect(textOf(html)).not.toContain(sky.texts.how_rate);

    pick("rate");
    ({ html } = render());
    expect(radios().map((r) => r.props.checked)).toEqual([true, false]);
    expect(ring(html)).toBe(below.length);
    expect(textOf(html)).toContain(sky.texts.how_rate);
  });

  it("o radio escondido continua focavel e com foco visivel (setas e Tab do navegador)", () => {
    const css = readFileSync(path.join(WEB, "components", "pages", "sky.module.css"), "utf-8");
    const block = css.match(/\.mode input\s*\{([^}]*)\}/)![1];
    expect(block).not.toMatch(/display:\s*none|visibility:\s*hidden|pointer-events:\s*none/);
    expect(block).toMatch(/opacity:\s*0/);
    expect(css).toMatch(/\.mode:has\(input:focus-visible\)[^{]*\{[^}]*outline:\s*2px/);
  });
});

describe("B6-2: SEC-02 (D-07) no modo Quantidade, simples e tecnico", () => {
  for (const search of ["", "tecnico=1"]) {
    it(`${search || "simples"}: regiao abaixo do piso sem n, sem hp, no tom mais fraco`, () => {
      expect(below.length).toBeGreaterThan(0);
      const { render, pick } = mount(search);
      pick("count");
      let { html, els } = render();
      const marked = mapCircles(html).filter((c) => c.includes('data-below="true"'));
      expect(marked).toHaveLength(below.length);
      for (const c of marked) {
        expect(c).not.toMatch(/data-(hp|n)=/);
        expect(c).not.toContain('fill="none"');
        expect(Number(c.match(/fill-opacity="([^"]+)"/)![1])).toBe(MIN_OPACITY);
      }
      // os acima do piso ficam acima do tom minimo (o tom mais fraco identifica a retencao)
      for (const c of mapCircles(html).filter((x) => !x.includes('data-below="true"'))) {
        expect(Number(c.match(/fill-opacity="([^"]+)"/)![1])).toBeGreaterThan(MIN_OPACITY);
      }
      expect(textOf(html)).toContain("contagem retida");

      // passar o ponteiro sobre a regiao retida: o tooltip nao mostra objetos nem erros
      const dot = els.find((e) => e.type === "circle" && e.props["data-below"] === "true")!;
      (dot.props.onMouseEnter as () => void)();
      ({ html, els } = render());
      const tip = html.match(/<div[^>]*role="status"[\s\S]*?<\/div><\/div><\/div><\/div>/)![0];
      const value = (key: string) =>
        decode(tip.match(new RegExp(`${key}</span><span>([^<]*)</span>`))![1]);
      expect(value(skyMapLabels.objects)).toBe(skyMapLabels.notAvailable);
      expect(value(skyMapLabels.errors)).toBe(skyMapLabels.notAvailable);
      expect(value(skyMapLabels.rate)).not.toMatch(/\d/);
    });
  }
});

describe("B6-3: a legenda 'Como ler' aparece uma vez so em /ceu", () => {
  for (const search of ["", "tecnico=1"]) {
    for (const mode of ["rate", "count"] as const) {
      it(`${search || "simples"}, camada ${mode}`, () => {
        const { render, pick } = mount(search, () => SkyPage());
        pick(mode);
        const text = textOf(render().html);
        expect(text.split(skyMapLabels.howLabel).length - 1).toBe(1);
        expect(text.match(/como ler/giu) ?? []).toHaveLength(1);
      });
    }
  }
});

describe("B6-4: tabela de faixas com a coluna Situacao vinda de bands[].status_text", () => {
  it("tecnico: cabecalho termina em Situacao e cada linha traz o status_text da faixa", () => {
    const { render } = mount("tecnico=1");
    const { html } = render();
    const section = html.match(/<section[^>]*aria-labelledby="sky-bands"[\s\S]*?<\/section>/)![0];
    const ths = [...section.matchAll(/<th\b[^>]*>([\s\S]*?)<\/th>/g)].map((m) => textOf(m[1]));
    const col = ths.indexOf(skyLabels.colStatus);
    expect(col).toBeGreaterThanOrEqual(0);
    const rows = [...section.matchAll(/<tbody>([\s\S]*?)<\/tbody>/g)][0][1].match(/<tr>[\s\S]*?<\/tr>/g)!;
    expect(rows).toHaveLength(sky.bands.length);
    const cells = rows.map((r) => [...r.matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/g)].map((m) => textOf(m[1])));
    for (const c of cells) expect(c).toHaveLength(ths.length);
    expect(cells.map((c) => c[col])).toEqual(sky.bands.map((b) => b.status_text));
    // a fixture tem faixa acima e abaixo do piso: a coluna nao e constante
    expect(new Set(cells.map((c) => c[col])).size).toBeGreaterThan(1);
  });
});

describe("B6-5: o SVG do mapa tem largura relativa e nenhum min-width fixo", () => {
  const css = readFileSync(path.join(WEB, "components", "sky", "sky.module.css"), "utf-8").replace(
    /\/\*[\s\S]*?\*\//g,
    "",
  );
  const rule = (sel: string) => css.match(new RegExp(`(^|\\n)\\.${sel}\\s*\\{([^}]*)\\}`))?.[2] ?? null;

  it("CSS: .svg com width 100%; .scroll, .wrap e .svg sem min-width diferente de 0", () => {
    expect(rule("svg")).toMatch(/(^|;|\n)\s*width:\s*100%/);
    for (const sel of ["scroll", "wrap", "svg"]) {
      const body = rule(sel);
      expect(body, sel).not.toBeNull();
      for (const m of body!.matchAll(/min-width:\s*([^;]+);/g)) expect(m[1].trim(), sel).toBe("0");
      expect(body!, sel).not.toMatch(/(^|[^-])width:\s*\d+(\.\d+)?(px|rem|em)/);
    }
  });

  it("markup: o <svg> do mapa nao tem width/height/style fixos e usa a classe .svg", () => {
    const { html } = mount("").render();
    const svg = html.match(/<svg\b[^>]*aria-label="[^"]*Mollweide[^"]*"[^>]*>/)![0];
    expect(svg).toMatch(/class="[^"]*_svg_/);
    expect(svg).toMatch(/viewBox="/);
    expect(svg).not.toMatch(/\s(width|height|style)=/);
    // nenhum ancestral do mapa no proprio componente fixa largura inline
    const wrap = html.match(/<div\b[^>]*><div\b[^>]*>(?=<svg\b[^>]*aria-label="[^"]*Mollweide)/)![0];
    expect(wrap).not.toMatch(/style=/);
    // O conteiner nao rola: nao entra na ordem de Tab nem vira landmark.
    expect(wrap).not.toMatch(/\s(tabindex|role)=/);
  });
});

describe("D-06 em /ceu (modo simples): sem piso, bandas, P1/P2/P3 e ingles", () => {
  // So estes quatro termos: a lista JARGON global (com IC) fica para a B12.
  const TERMS: [string, RegExp][] = [
    ["piso", /piso/giu],
    ["bandas", /(?<![\p{L}\p{N}])bandas?(?![\p{L}\p{N}])/giu],
    ["P1/P2/P3", /(?<![\p{L}\p{N}])P[123](?![\p{L}\p{N}])/gu],
    [
      "ingles",
      /(?<![\p{L}\p{N}])(the|and|of|with|from|is|are|below|above|floor|rate|count|map|sky|regions?|errors?|objects?|hidden|legend|how to read|not available)(?![\p{L}\p{N}])/giu,
    ],
  ];
  const scan = (text: string) =>
    TERMS.flatMap(([term, re]) =>
      [...text.matchAll(re)].map((m) => `${term}: ...${text.slice(Math.max(0, m.index! - 40), m.index! + 40)}...`),
    );
  const ariaOf = (html: string) => [...html.matchAll(/aria-label="([^"]*)"/g)].map((m) => decode(m[1])).join(" ");

  it("o detector acha cada termo plantado e nao acusa portugues comum", () => {
    expect(scan("abaixo do piso; as bandas A-C; resultado P3; the error rate").length).toBe(6);
    expect(scan("Regiões com poucos objetos; mapa do céu; taxa de erro; contagem; Pisa")).toEqual([]);
    expect(scan("P4 e XP1 e P12")).toEqual([]);
  });

  for (const search of ["", "tecnico=0"]) {
    for (const mode of ["rate", "count"] as const) {
      it(`/ceu${search ? `?${search}` : ""}, camada ${mode}: texto e rotulos acessiveis limpos`, () => {
        const { render, pick } = mount(search, () => SkyPage());
        pick(mode);
        const { html } = render();
        expect(html).not.toMatch(/\blang="en"/);
        const text = `${textOf(html)} ${ariaOf(html)}`;
        expect(text.length).toBeGreaterThan(200);
        expect(scan(text).join("\n")).toBe("");
      });
    }
  }
});
