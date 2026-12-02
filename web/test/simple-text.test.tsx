// Texto visivel do modo simples: sem jargao nas 4 paginas, aviso provisorio presente,
// e o modo tecnico (?tecnico=1) congelado por snapshot (estado de 09bf63f).
// Renderiza as paginas reais (app/**/page.tsx, com PageHeader e selo) dentro do Shell,
// lendo a fixture fixture_v0 pelo mesmo leitor do build (lib/data, lib/figures).
import { fileURLToPath } from "node:url";
import { renderToStaticMarkup } from "react-dom/server";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import ComparePage from "@/app/comparacao-dl/page";
import GalaxiesPage from "@/app/galaxias/page";
import GraficosPage from "@/app/graficos/page";
import OverviewPage from "@/app/page";
import SkyPage from "@/app/ceu/page";
import GlossaryPage from "@/app/glossario/page";
import MethodPage from "@/app/metodo/page";
import { Shell } from "@/components/shell/Shell";
import { compareLabels, footer, methodLabels, pages } from "@/content/labels";
import { loadPage } from "@/lib/data";

const nav = vi.hoisted(() => ({ search: "", path: "/" }));
vi.mock("next/navigation", () => ({
  useSearchParams: () => new URLSearchParams([...new URLSearchParams(nav.search), ["lang", "pt"]]), // visao PT
  usePathname: () => nav.path,
  useRouter: () => ({ push: () => {}, replace: () => {}, prefetch: () => {} }),
}));

const FIX = fileURLToPath(new URL("./fixtures", import.meta.url));
beforeAll(() => {
  vi.stubEnv("ASTRO_RELEASE", "fixture_v0");
  vi.stubEnv("ASTRO_WEB_DATA", FIX);
});
afterAll(() => vi.unstubAllEnvs());

const PAGES = {
  "/": OverviewPage,
  "/graficos": GraficosPage,
  "/galaxias": GalaxiesPage,
  "/comparacao-dl": ComparePage,
} as const;
// As 3 rotas que a Fase B acrescentou ao modo simples (D-06 cobre as 7).
const MORE_PAGES = {
  "/ceu": SkyPage,
  "/metodo": MethodPage,
  "/glossario": GlossaryPage,
} as const;
const ALL_PAGES = { ...PAGES, ...MORE_PAGES } as const;
type Route = keyof typeof ALL_PAGES;
const ROUTES = Object.keys(PAGES) as (keyof typeof PAGES)[];
const ALL_ROUTES = Object.keys(ALL_PAGES) as Route[];

const decode = (s: string) =>
  s
    .replace(/&quot;/g, '"')
    .replace(/&#x27;|&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&nbsp;|&#xa0;/gi, " ")
    .replace(/&amp;/g, "&");

// Texto visivel: tira figuras matplotlib (<figure data-figure>), svg, script e style,
// depois remove todas as tags (atributos somem junto) e decodifica entidades.
const visibleText = (html: string) =>
  decode(
    html
      .replace(/<figure\b[^>]*\bdata-figure=[\s\S]*?<\/figure>/g, " ")
      .replace(/<(svg|script|style)\b[\s\S]*?<\/\1>/g, " ")
      .replace(/<[^>]*>/g, " "),
  )
    .replace(/\s+/g, " ")
    .trim();

const renderHtml = (route: Route, search: string, withShell = true) => {
  nav.search = search;
  nav.path = route === "/" ? "/" : `${route}/`;
  try {
    const Page = ALL_PAGES[route];
    const body = <Page />;
    return renderToStaticMarkup(withShell ? <Shell meta={loadPage("meta")}>{body}</Shell> : body);
  } finally {
    nav.search = "";
    nav.path = "/";
  }
};

// Termos de jargao (sem caixa). Fronteira unicode-aware para prior.
// Decisao D-06, opcao (a) (2026-11-30): o modo simples libera IC, intervalo, p.p., regra,
// semente e δ; nada alem disso.
const JARGON: [string, RegExp][] = [
  ["bootstrap", /bootstrap/giu],
  ["prior", /(?<![\p{L}\p{N}])prior/giu],
  ["F macro", /F macro/giu],
  ["piso", /piso/giu],
  ["calibra", /calibra/giu],
  ["temperatura", /temperatura/giu],
  ["redshift", /redshift/giu],
];

type Hit = { page: string; term: string; snippet: string };
const scanJargon = (page: string, text: string): Hit[] => {
  const hits: Hit[] = [];
  for (const [term, re] of JARGON) {
    for (const m of text.matchAll(re)) {
      const i = m.index ?? 0;
      const snippet = text.slice(Math.max(0, i - 50), i + m[0].length + 50);
      hits.push({ page, term, snippet: `...${snippet}...` });
    }
  }
  return hits;
};
const fmtHits = (hits: Hit[]) =>
  hits.map((h, n) => `${n + 1}. [${h.page}] "${h.term}": ${h.snippet}`).join("\n");

describe("criterio 1: modo simples sem jargao no texto visivel", () => {
  it("o extrator exclui figuras e atributos e o detector acha jargao plantado", () => {
    const html =
      '<div title="intervalo regra"><p>ok</p><figure data-figure="x"><figcaption>IC 95%</figcaption></figure>' +
      "<p>com bootstrap e IC</p></div>";
    const text = visibleText(html);
    expect(text).toBe("ok com bootstrap e IC");
    expect(scanJargon("t", text).map((h) => h.term)).toEqual(["bootstrap"]);
    // D-06 (a): os termos liberados nao contam
    expect(scanJargon("t", "IC 95% intervalo +1,00 p.p. regra sementes δ")).toEqual([]);
    // fronteira: palavras que contem as letras mas nao o termo
    expect(scanJargon("t", "público lógica técnica anterior Pisos")).toEqual([
      { page: "t", term: "piso", snippet: "...público lógica técnica anterior Pisos..." },
    ]);
    // \bprior e prefixo: "prioridade" conta (como pedido no criterio)
    expect(scanJargon("t", "prioridade").map((h) => h.term)).toEqual(["prior"]);
    // sem caixa
    expect(scanJargon("t", "Calibração; PRIOR; Redshift").map((h) => h.term)).toEqual([
      "prior",
      "calibra",
      "redshift",
    ]);
  });

  it("shell (cabecalho, controles e rodape) no modo simples", () => {
    nav.search = "";
    const text = visibleText(renderToStaticMarkup(<Shell meta={loadPage("meta")}>{null}</Shell>));
    const hits = scanJargon("shell", text);
    expect(fmtHits(hits), "jargao no shell (pagina, termo, trecho)").toBe("");
  });

  for (const route of ROUTES) {
    for (const search of ["", "tecnico=0"]) {
      it(`${route}${search ? `?${search}` : ""}: conteudo da pagina sem jargao`, () => {
        const text = visibleText(renderHtml(route, search, false));
        expect(text.length).toBeGreaterThan(100);
        const hits = scanJargon(route, text);
        expect(fmtHits(hits), `jargao em ${route} (pagina, termo, trecho)`).toBe("");
      });
    }
  }
});

describe("criterio 2: aviso de resultados provisorios nas 4 paginas (modo simples)", () => {
  // lido sob demanda: o env da fixture so existe depois do beforeAll
  const meta = {
    get seal() {
      return loadPage("meta").seal_text;
    },
  };
  const hasNotice = (text: string, seal: string) =>
    text.includes(footer.note) && /provis[óo]ri/i.test(seal) && text.includes(seal);

  for (const route of ROUTES) {
    it(`${route}: selo do cabecalho e nota do rodape visiveis`, () => {
      const text = visibleText(renderHtml(route, ""));
      expect(meta.seal).toMatch(/provis[óo]ri/i);
      expect(text).toContain(meta.seal);
      expect(text).toContain(footer.note);
      expect(text).toMatch(/Resultados provisórios/);
      expect(hasNotice(text, meta.seal)).toBe(true);
    });
  }

  it("mutacao: texto sem o aviso (selo ou nota removidos) e detectado", () => {
    const text = visibleText(renderHtml("/graficos", ""));
    expect(hasNotice(text.split(footer.note).join(""), meta.seal)).toBe(false);
    expect(hasNotice(text.split(meta.seal).join(""), meta.seal)).toBe(false);
    // selo sem a palavra provisorio tambem e rejeitado
    expect(hasNotice(text, "fixture_v0")).toBe(false);
  });
});

describe("criterio 3: modo tecnico congelado (snapshot do texto visivel, sem figuras)", () => {
  for (const route of ROUTES) {
    it(`${route}?tecnico=1`, () => {
      const text = visibleText(renderHtml(route, "tecnico=1"));
      expect(text.length).toBeGreaterThan(200);
      expect(text).toMatchSnapshot();
    });
  }
});

// D-06 (opcao a, 2026-11-30) e D-14: texto que nao pode aparecer no modo simples das 7 rotas.
// Liberado no simples, e so isto, alem do portugues comum: IC, intervalo, p.p., regra, semente, δ.
// Fronteira unicode-aware: "P2" conta, "MP2"/"P23"/"P2a" nao.
const B = "(?<![\\p{L}\\p{N}_])";
const E = "(?![\\p{L}\\p{N}_])";
// Palavras funcionais e termos do projeto em ingles que nao sao palavras do portugues
// ("for", "a", "as", "no", "quasar" ficam fora porque existem em portugues).
const ENGLISH = [
  "the", "and", "of", "is", "are", "with", "from", "this", "that", "which", "than", "by", "was",
  "were", "has", "have", "will", "only", "between", "not", "seed", "seeds", "test", "validation",
  "accuracy", "purity", "baseline", "network", "networks", "galaxy", "galaxies", "star", "stars",
  "bright", "objects", "favours", "favors",
];
const FORBIDDEN: [string, RegExp][] = [
  ["P1/P2/P3", new RegExp(`${B}P[123]${E}`, "gu")],
  ["freeze", /freeze/giu],
  ["Congelamento", /congelamento/giu],
  ["results_dl", /results_dl/giu],
  ["piso", /piso/giu],
  ["bandas", /bandas/giu],
  ["Texto original", /texto original/giu],
  ["ingles", new RegExp(`${B}(?:${ENGLISH.join("|")})${E}`, "giu")],
];

// Texto que o leitor recebe: o visivel, o <title>/<desc> de todo SVG (inclusive os do
// matplotlib) e todo aria-label.
const readableText = (html: string): string => {
  const svgText = [...html.matchAll(/<(title|desc)\b[^>]*>([\s\S]*?)<\/\1>/g)].map((m) => m[2]);
  const aria = [...html.matchAll(/\baria-label="([^"]*)"/g)].map((m) => m[1]);
  return [visibleText(html), ...svgText.map((t) => visibleText(t)), ...aria.map(decode)]
    .join(" ‖ ")
    .replace(/\s+/g, " ")
    .trim();
};

// Decisao do owner (2026-12-01): so a pagina /glossario, que define estes termos, pode
// mostra-los. Vale so para ela; as outras 6 rotas seguem estritas.
const GLOSSARY_ALLOWED = ["P1", "P2", "P3", "piso"];

// Jargao (lista JARGON) entra junto, exceto no glossario, cuja funcao e explicar esses termos.
// `allowed` descarta so os achados cujo trecho casado e um desses termos (sem caixa).
const scanForbidden = (
  page: string,
  text: string,
  withJargon = true,
  allowed: readonly string[] = [],
): Hit[] => {
  const skip = allowed.map((t) => t.toLowerCase());
  const hits: Hit[] = [];
  // "piso" ja esta em FORBIDDEN (vale tambem no glossario); nao conta duas vezes.
  const jargon = JARGON.filter(([t]) => t !== "piso");
  for (const [term, re] of withJargon ? [...FORBIDDEN, ...jargon] : FORBIDDEN) {
    for (const m of text.matchAll(re)) {
      if (skip.includes(m[0].toLowerCase())) continue;
      const i = m.index ?? 0;
      const snippet = text.slice(Math.max(0, i - 50), i + m[0].length + 50);
      hits.push({ page, term: `${term}: ${m[0]}`, snippet: `...${snippet}...` });
    }
  }
  return hits;
};

describe("D-06: as 7 rotas do modo simples sem texto proibido nem ingles", () => {
  it("o detector acha cada termo plantado e respeita a lista liberada", () => {
    const planted = [
      "como entregue · P2",
      "P1, P3",
      "freeze",
      "Congelamento da validação",
      "results_dl",
      "Piso de relato",
      "bandas A e B",
      "Texto original",
      "Selection by crossmatch with SDSS favours bright objects.",
      "only one seed",
      "the test set",
    ];
    for (const t of planted) expect(scanForbidden("t", t).length, t).toBeGreaterThan(0);
    // liberados (D-06 a) e portugues comum que parece ingles
    const allowed =
      "IC 95% intervalo +1,00 p.p. regra sementes semente δ. Uma rede só vence se for melhor em quasar; " +
      "MP2 P23 P2a teste testes as redes no céu a pureza objetos estrelas galáxias";
    expect(fmtHits(scanForbidden("t", allowed))).toBe("");
    // lista do glossario: libera so P1-P3 e piso; o resto segue proibido
    expect(
      scanForbidden("t", "P1, P2 e P3; Piso de relato", false, GLOSSARY_ALLOWED),
    ).toEqual([]);
    expect(
      scanForbidden("t", "P2 freeze results_dl bandas Texto original the", false, GLOSSARY_ALLOWED).map(
        (h) => h.term,
      ),
    ).toEqual([
      "freeze: freeze",
      "results_dl: results_dl",
      "bandas: bandas",
      "Texto original: Texto original",
      "ingles: the",
    ]);
  });

  it("o extrator le title/desc de SVG e aria-label, alem do texto visivel", () => {
    const html =
      "<p>ok</p><svg><title>freeze</title><desc>results_dl</desc></svg>" +
      '<figure data-figure="x" aria-label="banda P3"><svg><title>the map</title></svg></figure>' +
      '<div aria-label="Congelamento">x</div>';
    const terms = scanForbidden("t", readableText(html)).map((h) => h.term);
    expect(terms).toEqual([
      "P1/P2/P3: P3",
      "freeze: freeze",
      "Congelamento: Congelamento",
      "results_dl: results_dl",
      "ingles: the",
    ]);
  });

  for (const route of ALL_ROUTES) {
    for (const search of ["", "tecnico=0"]) {
      it(`${route}${search ? `?${search}` : ""}: sem lang="en", P1-3, freeze, piso, bandas, ingles`, () => {
        const html = renderHtml(route, search);
        expect(html).not.toMatch(/lang="en"/);
        const text = readableText(html);
        expect(text.length).toBeGreaterThan(100);
        const glossary = route === "/glossario";
        const hits = scanForbidden(route, text, !glossary, glossary ? GLOSSARY_ALLOWED : []);
        expect(fmtHits(hits), `texto proibido em ${route} (pagina, termo, trecho)`).toBe("");
      });
    }
  }
});

describe("Visao geral simples: texto proibido e ordem do DOM (B4)", () => {
  for (const search of ["", "tecnico=0"]) {
    it(`/${search ? `?${search}` : ""}: sem lang="en" nem texto interno`, () => {
      const html = renderHtml("/", search);
      expect(html).not.toContain('lang="en"');
      const text = visibleText(html);
      for (const word of ["P3", "freeze", "results_dl", "Congelamento", "Texto original"]) {
        expect(text, word).not.toContain(word);
      }
    });
  }

  // Abaixo de 640 px as colunas empilham na ordem do DOM: resposta, KPIs, explicacao, mapa, tabelas.
  it("ordem do DOM: resposta, KPIs, explicacao, mapa, tabelas", () => {
    const html = renderHtml("/", "", false);
    const at = (marker: string) => {
      const i = html.indexOf(marker);
      expect(i, marker).toBeGreaterThan(-1);
      return i;
    };
    const order = [
      at('id="ov-headline-title"'),
      at('role="group" aria-labelledby'),
      at('id="ov-why"'),
      at('id="ov-sky"'),
      at('id="ov-numbers"'),
    ];
    expect(order).toEqual([...order].sort((a, b) => a - b));
  });
});

describe("Glossario: render da pagina", () => {
  const slug = (term: string) =>
    term
      .normalize("NFD")
      .replace(/[̀-ͯ]/g, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");

  it("titulo e cada termo do export com a definicao, na ordem, com ancora unica", () => {
    const html = renderHtml("/glossario", "", false);
    const entries = loadPage("method").glossary;
    expect(entries.length).toBeGreaterThan(3);
    expect(visibleText(html)).toContain(pages.glossary.title);
    const re = /<div id="([^"]*)"[^>]*><dt[^>]*>([\s\S]*?)<\/dt><dd[^>]*>([\s\S]*?)<\/dd><\/div>/g;
    const pairs = [...html.matchAll(re)].map((m) => ({
      id: m[1],
      term: decode(m[2]),
      definition: decode(m[3]),
    }));
    expect(pairs).toEqual(
      entries.map((e) => ({
        id: slug(e.term),
        term: e.term,
        definition: e.definition ?? methodLabels.notAvailable,
      })),
    );
    expect(new Set(pairs.map((p) => p.id)).size).toBe(pairs.length);
    // ancora sem acento nem pontuacao (valores literais, nao recalculados)
    expect(pairs.find((p) => p.term === "Calibração")?.id).toBe("calibracao");
    expect(pairs.find((p) => p.term === "Aprendizado profundo (DL)")?.id).toBe("aprendizado-profundo-dl");
  });
});

describe("Comparacao tecnica: faixa, segmentado, Resultado e so entao as abas", () => {
  it("ordem do DOM e o link de volta ao simples dentro do Resultado", () => {
    const html = renderHtml("/comparacao-dl", "tecnico=1", false);
    const compare = loadPage("compare");
    if (compare.status !== "ok") throw new Error("fixture de comparacao sem status ok");
    const at = (marker: string) => {
      const i = html.indexOf(marker);
      expect(i, marker).toBeGreaterThan(-1);
      return i;
    };
    const strip = at(compare.result_text);
    const tablist = at('role="tablist"');
    const result = at('id="cmp-result"');
    const panel = at('role="tabpanel"');
    expect([strip, tablist, result, panel]).toEqual([strip, tablist, result, panel].sort((a, b) => a - b));
    // a faixa aparece uma vez so
    expect(html.split(compare.result_text).length - 1).toBe(1);
    // o link de volta aparece uma vez, entre o titulo do Resultado e a primeira aba
    expect(html.split(`>${compareLabels.simpleLink}<`).length - 1).toBe(1);
    const back = at(`>${compareLabels.simpleLink}<`);
    expect(back).toBeGreaterThan(result);
    expect(back).toBeLessThan(panel);
  });
});
