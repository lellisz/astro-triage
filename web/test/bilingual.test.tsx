// Visao padrao (sem ?lang) e links antigos com ?lang=pt: as 7 paginas em portugues. Com ?lang=en,
// ingles sem texto de interface em portugues e sem jargao no modo simples.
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
import { loadPage } from "@/lib/data";
import { readState, withState } from "@/lib/ui-state";

const nav = vi.hoisted(() => ({ search: "", path: "/" }));
vi.mock("next/navigation", () => ({
  useSearchParams: () => new URLSearchParams(nav.search),
  usePathname: () => nav.path,
  useRouter: () => ({ push: () => {}, replace: () => {}, prefetch: () => {} }),
}));

beforeAll(() => {
  vi.stubEnv("ASTRO_RELEASE", "fixture_v0");
  vi.stubEnv("ASTRO_WEB_DATA", fileURLToPath(new URL("./fixtures", import.meta.url)));
});
afterAll(() => vi.unstubAllEnvs());

const PAGES = {
  "/": OverviewPage,
  "/ceu/": SkyPage,
  "/galaxias/": GalaxiesPage,
  "/comparacao-dl/": ComparePage,
  "/graficos/": GraficosPage,
  "/metodo/": MethodPage,
  "/glossario/": GlossaryPage,
} as const;
type Route = keyof typeof PAGES;
const ROUTES = Object.keys(PAGES) as Route[];

function render(route: Route, search: string): string {
  nav.path = route;
  nav.search = search;
  const Page = PAGES[route];
  return renderToStaticMarkup(
    <Shell meta={loadPage("meta")} metaEn={loadPage("meta", "en")}>
      <Page />
    </Shell>,
  );
}

// Texto visivel, texto dos SVG (inclusive das figuras) e aria-label. As rotas (href) ficam fora.
function readable(html: string): string {
  const aria = [...html.matchAll(/\baria-label="([^"]*)"/g)].map((m) => m[1]);
  return [html.replace(/<(script|style)\b[\s\S]*?<\/\1>/g, " ").replace(/<[^>]*>/g, " "), ...aria].join(" ‖ ");
}

// Letra acentuada tipica ou palavra portuguesa que nao existe em ingles.
const B = "(?<![\\p{L}\\p{N}_])";
const E = "(?![\\p{L}\\p{N}_])";
const PT_WORDS = [
  "de", "da", "dos", "das", "em", "com", "sem", "para", "por", "que", "uma", "os", "na", "nas",
  "objetos", "erro", "erros", "taxa", "mapa", "classe", "regra", "modo", "ver", "dados", "teste",
  "pureza", "completude", "estrela", "redes", "intervalo", "piso", "faixa", "como", "mais",
];
const PORTUGUESE = new RegExp(`[ãõçáéíóúâêô]|${B}(?:${PT_WORDS.join("|")})${E}`, "giu");
const findPortuguese = (text: string): string[] =>
  [...text.matchAll(PORTUGUESE)].map((m) => text.slice(Math.max(0, m.index - 40), m.index + 40));

const JARGON_EN =
  /bootstrap|(?<![\p{L}\p{N}])prior|macro F|floor|calibrat|temperature|redshift|(?<![\p{L}\p{N}_])P[123](?![\p{L}\p{N}_])|freeze|results_dl/giu;

describe("idioma: portugues por padrao, ingles com ?lang=en", () => {
  it("o detector acha o termo plantado", () => {
    expect(findPortuguese(readable("<p>Error rate</p>"))).toEqual([]);
    for (const planted of ["<p>Taxa</p>", '<div aria-label="Gráfico">x</div>', "<svg><title>objetos</title></svg>"]) {
      expect(findPortuguese(readable(planted)).length, planted).toBeGreaterThan(0);
    }
    const page = render("/", "lang=en").replace("</main>", "<p>termo plantado de teste</p></main>");
    expect(findPortuguese(readable(page)).length).toBeGreaterThan(0);
    expect("the Prior floor".match(JARGON_EN)).toEqual(["Prior", "floor"]);
  });

  for (const route of ROUTES) {
    for (const search of ["lang=en", "lang=en&tecnico=1"]) {
      it(`${route}?${search}: nenhum texto em portugues`, () => {
        const html = render(route, search);
        expect(html).toMatch(/<button[^>]*aria-label="Switch to Portuguese"[^>]*>PT<\/button>/);
        expect(findPortuguese(readable(html)), "texto em portugues").toStrictEqual([]);
      });
    }

    // O glossario existe para explicar os termos, como na visao PT.
    it.skipIf(route === "/glossario/")(`${route}: modo simples sem jargao em ingles`, () => {
      const html = render(route, "lang=en").replace(/<figure\b[^>]*\bdata-figure=[\s\S]*?<\/figure>/g, " ");
      expect(readable(html).match(JARGON_EN) ?? []).toEqual([]);
    });

    it(`${route}?lang=en: botao para o portugues e links que mantem o idioma`, () => {
      const html = render(route, "lang=en");
      expect(html).toContain("Overview");
      expect(html).not.toContain("Mudar para inglês");
      expect(html).toMatch(/href="\/ceu\/?\?[^"]*lang=en/);
    });

    for (const search of ["", "tecnico=1", "lang=pt"]) {
      it(`${route}${search ? `?${search}` : ""}: portugues, botao EN e links sem lang`, () => {
        const html = render(route, search);
        expect(html).toMatch(/<button[^>]*aria-label="Mudar para inglês"[^>]*>EN<\/button>/);
        expect(html).toContain("Visão geral");
        expect(html).not.toContain("Switch to Portuguese");
        expect(html).toMatch(/href="\/ceu\/?(\?[^"]*)?"/);
        expect(html).not.toMatch(/href="[^"]*lang=/);
      });
    }
  }

  it("lang so entra na URL quando e en", () => {
    const meta = loadPage("meta");
    const pt = readState(new URLSearchParams("tecnico=1&lang=pt"), meta);
    const en = readState(new URLSearchParams("tecnico=1&lang=en"), meta);
    expect(withState("/ceu/?lang=en", pt, meta.release)).not.toContain("lang=");
    expect(withState("/ceu/", en, meta.release)).toContain("lang=en");
    expect(withState("/ceu/", en, meta.release)).toContain("tecnico=1");
  });
});
