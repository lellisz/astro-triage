// Regressao dos MINOR da revisao de layout: papeis ARIA da tabela empilhada no markup e
// marcas do eixo da variante estreita do HBarCI.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { HBarCI, type HBarCIRow } from "@/components/charts/HBarCI";
import { DataTable } from "@/components/kit/DataTable";
import { ptPct } from "@/lib/fmt";

// O render estatico usa sempre o snapshot do servidor (largo): a chave forca o estreito.
const media = vi.hoisted(() => ({ narrow: false }));
vi.mock("react", async (orig) => {
  const actual = await orig<typeof import("react")>();
  const real = ((actual as unknown as { default?: typeof actual }).default ?? actual) as typeof actual;
  return { ...real, default: real, useSyncExternalStore: () => media.narrow };
});

const columns = [
  { key: "a", label: "A" },
  { key: "b", label: "B", numeric: true },
];
const rows = [
  { a: "x", b: "1" },
  { a: "y", b: { na: "motivo" } },
];
const openTags = (html: string, tag: string) => [...html.matchAll(new RegExp(`<${tag}(?=[ >])[^>]*>`, "g"))].map((m) => m[0]);

describe("DataTable: papeis ARIA", () => {
  const stacked = renderToStaticMarkup(<DataTable caption="C" columns={columns} rows={rows} stacked />);
  const plain = renderToStaticMarkup(<DataTable caption="C" columns={columns} rows={rows} />);

  it.each([
    ["table", "table", 1],
    ["thead", "rowgroup", 1],
    ["tbody", "rowgroup", 1],
    ["tr", "row", 3],
    ["th", "columnheader", 2],
    ["td", "cell", 4],
  ] as const)("empilhada: todo <%s> sai do servidor com role=%s", (tag, role, n) => {
    const tags = openTags(stacked, tag);
    expect(tags).toHaveLength(n);
    for (const t of tags) expect(t).toContain(`role="${role}"`);
  });

  it("nao empilhada: nenhum elemento da tabela ganha role", () => {
    const table = plain.match(/<table[\s\S]*<\/table>/)![0];
    expect(openTags(table, "td")).toHaveLength(4);
    expect(table).not.toMatch(/\srole=/);
  });
});

describe("HBarCI: marcas do eixo", () => {
  const est = { point: 0.5, lo: 0.4, hi: 0.6, text: "50%", ci_text: "IC" };
  const bars: HBarCIRow[] = [{ key: "k", label: "L", est, selected: false, partial: false }];
  const ticks = (narrow: boolean) => {
    media.narrow = narrow;
    const html = renderToStaticMarkup(<HBarCI id="h" title="T" rows={bars} partialTag="p" />);
    media.narrow = false;
    return [...html.matchAll(/text-anchor="middle">([^<]*)<\/text>/g)].map((m) => m[1]);
  };

  it("larga: de 25 em 25", () => {
    expect(ticks(false)).toEqual([0, 0.25, 0.5, 0.75, 1].map((v) => ptPct(v, 0)));
  });

  it("estreita: 0, 50 e 100", () => {
    expect(ticks(true)).toEqual([0, 0.5, 1].map((v) => ptPct(v, 0)));
  });
});
