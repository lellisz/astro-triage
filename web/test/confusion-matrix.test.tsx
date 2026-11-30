import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ConfusionMatrix } from "@/components/charts/ConfusionMatrix";
import styles from "@/components/charts/graficos.module.css";
import { graficosLabels as L } from "@/content/labels";
import type { Graficos } from "@/lib/schema";

// Matriz de confusao em HTML sobre a fixture fixture_v0: celulas, piso, diagonal e escopo dos cabecalhos.
const FIX = fileURLToPath(new URL("./fixtures", import.meta.url));
const graficos = JSON.parse(readFileSync(path.join(FIX, "fixture_v0", "graficos.json"), "utf-8")) as Graficos;
const conf = graficos.confusion;

const html = renderToStaticMarkup(
  <ConfusionMatrix
    id="cm"
    caption={L.confusionCaption}
    confusion={conf}
    trueLabel={L.confusionTrue}
    predLabel={L.confusionPred}
    nPrefix={L.confusionNPrefix}
    belowFloorReason={L.confusionBelowFloor}
  />,
);

const decode = (s: string) =>
  s
    .replace(/&quot;/g, '"')
    .replace(/&#x27;|&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
const textOf = (fragment: string) => decode(fragment.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ")).trim();

// Cada <td data-cell=...>: abertura (atributos) e conteudo ate o </td>.
type CellHtml = { key: string; open: string; body: string };
const cells: CellHtml[] = [...html.matchAll(/<td([^>]*data-cell="([^"]+)"[^>]*)>([\s\S]*?)<\/td>/g)].map((m) => ({
  key: m[2],
  open: m[1],
  body: m[3],
}));
const cellOf = (key: string): CellHtml => {
  const c = cells.find((x) => x.key === key);
  if (!c) throw new Error(`celula ${key} ausente`);
  return c;
};
const classesOf = (open: string): string[] => (/class="([^"]*)"/.exec(open)?.[1] ?? "").split(/\s+/).filter(Boolean);

const jsonCells = conf.rows.flatMap((r) => r.cells.map((c) => ({ key: `${r.true}-${c.pred}`, c })));

describe("ConfusionMatrix (fixture_v0)", () => {
  it("a fixture cobre os dois ramos: ha celula abaixo do piso e celula normal, na diagonal e fora dela", () => {
    expect(jsonCells).toHaveLength(9);
    expect(jsonCells.some(({ c }) => c.below_floor)).toBe(true);
    expect(jsonCells.some(({ c }) => !c.below_floor)).toBe(true);
    expect(jsonCells.filter(({ c }) => c.diagonal)).toHaveLength(3);
  });

  it("renderiza 9 celulas de dados, uma por par (verdadeira, prevista) do JSON", () => {
    expect(cells).toHaveLength(9);
    expect(cells.map((c) => c.key).sort()).toEqual(jsonCells.map((j) => j.key).sort());
  });

  it("celula abaixo do piso mostra n/a e o motivo, sem 'n = '", () => {
    const below = jsonCells.filter(({ c }) => c.below_floor);
    expect(below.length).toBeGreaterThan(0);
    for (const { key } of below) {
      const t = textOf(cellOf(key).body);
      expect(t, key).toContain("n/a");
      expect(t, key).toContain(L.confusionBelowFloor);
      expect(t, key).not.toContain(L.confusionNPrefix.trim());
      expect(cellOf(key).body, key).not.toContain(L.confusionNPrefix);
    }
  });

  it("celula normal mostra share.text e 'n = ' + n.text do JSON, sem motivo de piso", () => {
    const normal = jsonCells.filter(({ c }) => !c.below_floor);
    expect(normal.length).toBeGreaterThan(0);
    for (const { key, c } of normal) {
      const t = textOf(cellOf(key).body);
      expect(t, key).toBe(`${c.share.text} ${L.confusionNPrefix}${c.n.text}`);
      expect(t, key).not.toContain(L.confusionBelowFloor);
    }
  });

  it("toda sequencia com digito no texto da matriz e igual a um text do JSON", () => {
    const texts = new Set<string>();
    for (const r of conf.rows) {
      texts.add(r.n.text);
      for (const c of r.cells) {
        texts.add(c.share.text);
        texts.add(c.n.text);
        texts.add(c.share.ci_text);
      }
    }
    const tokens = textOf(html).match(/\S*\d\S*/g) ?? [];
    expect(tokens.length).toBeGreaterThan(0);
    for (const tok of tokens) expect(texts.has(tok), tok).toBe(true);
  });

  it("as 3 celulas da diagonal tem a classe de diagonal; as de fora nao", () => {
    expect(typeof styles.diagonal).toBe("string");
    expect(styles.diagonal.length).toBeGreaterThan(0);
    expect(styles.diagonal).not.toBe(styles.cell);
    let onDiagonal = 0;
    for (const { key, c } of jsonCells) {
      const [t, p] = key.split("-");
      expect(c.diagonal, key).toBe(t === p);
      const cls = classesOf(cellOf(key).open);
      expect(cls, key).toContain(styles.cell);
      if (c.diagonal) {
        onDiagonal += 1;
        expect(cls, key).toContain(styles.diagonal);
      } else {
        expect(cls, key).not.toContain(styles.diagonal);
      }
    }
    expect(onDiagonal).toBe(3);
  });

  it("cabecalhos: th scope=col nas classes previstas e th scope=row nas verdadeiras", () => {
    const thead = html.split("<thead>")[1].split("</thead>")[0];
    const tbody = html.split("<tbody>")[1].split("</tbody>")[0];
    const colThs = [...thead.matchAll(/<th scope="col">([\s\S]*?)<\/th>/g)].map((m) => textOf(m[1]));
    for (const c of conf.classes) expect(colThs, c.cls).toContain(c.label);
    expect(thead).not.toContain('scope="row"');

    const rowThs = [...tbody.matchAll(/<th scope="row">([\s\S]*?)<\/th>/g)].map((m) => textOf(m[1]));
    expect(rowThs).toHaveLength(conf.rows.length);
    conf.rows.forEach((r, i) => {
      const label = conf.classes.find((c) => c.cls === r.true)?.label ?? r.true;
      expect(rowThs[i]).toBe(`${label} ${L.confusionNPrefix}${r.n.text}`);
    });
    expect(tbody).not.toContain('scope="col"');
    // Os rotulos das classes previstas nao viram cabecalho de linha.
    expect([...tbody.matchAll(/<th /g)]).toHaveLength(conf.rows.length);
  });
});
