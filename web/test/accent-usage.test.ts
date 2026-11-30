// Emenda 3 (REV-06): --accent so marca valor medido e --cell-hit so a diagonal da
// matriz. Todo seletor de CSS que usa um dos dois precisa estar na lista permitida.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const WEB = path.join(__dirname, "..");
const SKIP = new Set(["node_modules", ".next", "out"]);

// "<arquivo relativo a web/> <seletor>". Entrada nova so com o papel declarado:
// valor medido (estimativa pontual e seu rotulo) ou diagonal da matriz.
const ALLOWED = new Set<string>([
  // valor medido da matriz de confusao (fracao da linha, fora da diagonal)
  "components/charts/graficos.module.css .share",
  // fundo da diagonal de acertos da matriz de confusao
  "components/charts/graficos.module.css .diagonal",
  // segmento de erros das barras de confianca (fracao medida da faixa)
  "components/charts/graficos.module.css .confWrong",
]);

function walkModules(dir: string): string[] {
  const res: string[] = [];
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (SKIP.has(e.name)) continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) res.push(...walkModules(p));
    else if (e.name.endsWith(".module.css")) res.push(p);
  }
  return res;
}

const HUED = /var\(\s*--(accent|cell-hit)(?![\w-])/;

// Blocos mais internos "seletor { declaracoes }": dentro de @media/@supports o
// seletor capturado e o da regra, nao o da at-rule.
function huedSelectors(css: string): string[] {
  const code = css.replace(/\/\*[\s\S]*?\*\//g, "");
  const hits: string[] = [];
  for (const m of code.matchAll(/([^{};]+)\{([^{}]*)\}/g)) {
    if (HUED.test(m[2])) hits.push(m[1].replace(/\s+/g, " ").trim());
  }
  return hits;
}

const rel = (f: string) => path.relative(WEB, f).split(path.sep).join("/");
const files = [...walkModules(WEB), path.join(WEB, "app", "globals.css")];

describe("uso de --accent e --cell-hit restrito a lista permitida", () => {
  it("ha arquivos para varrer (modulos e globals.css)", () => {
    expect(files.filter((f) => f.endsWith(".module.css")).length).toBeGreaterThan(5);
    expect(fs.existsSync(path.join(WEB, "app", "globals.css"))).toBe(true);
  });

  it("nenhum seletor fora da lista usa --accent ou --cell-hit", () => {
    const found = files.flatMap((f) => huedSelectors(fs.readFileSync(f, "utf8")).map((s) => `${rel(f)} ${s}`));
    expect(found.filter((k) => !ALLOWED.has(k))).toEqual([]);
  });

  it("toda entrada da lista ainda existe (lista sem sobra)", () => {
    const found = new Set(files.flatMap((f) => huedSelectors(fs.readFileSync(f, "utf8")).map((s) => `${rel(f)} ${s}`)));
    expect([...ALLOWED].filter((k) => !found.has(k))).toEqual([]);
  });

  it("o detector pega o uso real, inclusive em @media e com fallback (teste do teste)", () => {
    const css = `
      .ok { color: var(--text); }
      /* .comentado { color: var(--accent); } */
      .valor { color: var(--accent); }
      @media (min-width: 40rem) { .a, .b { background: var( --cell-hit , black); } }
      .quase { color: var(--accent-2); }
    `;
    expect(huedSelectors(css)).toEqual([".valor", ".a, .b"]);
  });
});
