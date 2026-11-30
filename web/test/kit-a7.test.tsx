import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { DataTable } from "@/components/kit/DataTable";
import { Details } from "@/components/kit/Details";
import { Kpi } from "@/components/kit/Kpi";
import { Panel } from "@/components/kit/Panel";
import styles from "@/components/kit/kit.module.css";
import { kitLabels } from "@/content/labels";

// A7: kit redesenhado. Render estatico, mesmo padrao de components.test.tsx.

describe("A7 Kpi: sub obrigatoria", () => {
  it("Kpi sem sub nao compila (tsc --noEmit falha se sub virar opcional)", () => {
    // Se `sub` deixar de ser obrigatoria, esta diretiva fica sem erro e o tsc
    // acusa TS2578 (Unused '@ts-expect-error' directive).
    // @ts-expect-error sub e obrigatoria: procedencia (IC ou n) nunca vazia
    const semSub = <Kpi label="Pureza" text="12,3%" />;
    expect(semSub).toBeTruthy();
  });

  it("renderiza o sub informado", () => {
    const html = renderToStaticMarkup(<Kpi label="Pureza" text="12,3%" sub="IC 95%: 11,0% a 13,6%" />);
    expect(html).toContain("IC 95%: 11,0% a 13,6%");
    expect(html).toContain(`class="${styles.kpiSub}"`);
  });
});

describe("A7 Details: details/summary nativos", () => {
  const body = "Conteudo escondido";
  const fechado = renderToStaticMarkup(
    <Details>
      <p>{body}</p>
    </Details>,
  );
  const aberto = renderToStaticMarkup(
    <Details open>
      <p>{body}</p>
    </Details>,
  );

  it("rotulo padrao vem de kitLabels.details e e 'Ver detalhes'", () => {
    expect(kitLabels.details).toBe("Ver detalhes");
    expect(fechado).toMatch(new RegExp(`<summary[^>]*>${kitLabels.details}</summary>`));
  });

  it("raiz e <details> e o primeiro filho e <summary>", () => {
    expect(fechado).toMatch(/^<details[^>]*><summary[^>]*>/);
    expect(count(fechado, /<summary/g)).toBe(1);
  });

  it("alternar open mostra o conteudo: atributo open so quando aberto, corpo dentro de details", () => {
    const openTag = (html: string) => (html.match(/^<details[^>]*>/) ?? [""])[0];
    expect(openTag(fechado)).not.toMatch(/\sopen(=|\s|>)/);
    expect(openTag(aberto)).toMatch(/\sopen(=|\s|>)/);
    for (const html of [fechado, aberto]) {
      const inner = html.slice(html.indexOf("</summary>"), html.lastIndexOf("</details>"));
      expect(inner).toContain(body);
    }
  });

  it("aceita rotulo proprio sem perder o summary", () => {
    const html = renderToStaticMarkup(<Details summary="Como medimos">x</Details>);
    expect(html).toMatch(/<summary[^>]*>Como medimos<\/summary>/);
    expect(html).not.toContain(kitLabels.details);
  });
});

describe("A7 DataTable: cabecalho, n/a com motivo e numeros a direita", () => {
  const html = renderToStaticMarkup(
    <DataTable
      caption="Faixas"
      columns={[
        { key: "faixa", label: "Faixa" },
        { key: "n", label: "n", numeric: true },
        { key: "taxa", label: "Taxa", numeric: true },
      ]}
      rows={[
        { faixa: "G < 18", n: "1.234", taxa: "12,3%" },
        { faixa: "G > 20", n: "7", taxa: { na: "abaixo do piso" } },
      ]}
    />,
  );
  const rowsHtml = html.split("<tr>").slice(1);
  const tds = (row: string) => row.match(/<td[^>]*>[\s\S]*?<\/td>/g) ?? [];

  it("todo cabecalho e th com scope=col", () => {
    const ths = html.match(/<th\b[^>]*>/g) ?? [];
    expect(ths).toHaveLength(3);
    for (const th of ths) expect(th).toContain('scope="col"');
    expect(html).not.toMatch(/<td[^>]*scope=/);
  });

  it("celula { na } mostra n/a e o motivo, sem numero", () => {
    const naCell = tds(rowsHtml[2])[2];
    expect(naCell).toContain(kitLabels.na);
    expect(naCell).toContain("abaixo do piso");
    const text = naCell.replace(/<[^>]+>/g, "");
    expect(text).not.toMatch(/\d/);
  });

  it("colunas numericas (th e td) levam a classe num; a de texto nao", () => {
    expect(styles.num).toBeTruthy();
    const numClass = new RegExp(`class="[^"]*\\b${styles.num}\\b`);
    const ths = html.match(/<th\b[^>]*>/g) ?? [];
    expect(ths[0]).not.toMatch(numClass);
    expect(ths[1]).toMatch(numClass);
    expect(ths[2]).toMatch(numClass);
    for (const row of rowsHtml.slice(1)) {
      const cells = tds(row);
      expect(cells[0]).not.toMatch(numClass);
      expect(cells[1]).toMatch(numClass);
      expect(cells[2]).toMatch(numClass);
    }
  });

  it("a classe num alinha a direita com tabular-nums no CSS", () => {
    const css = readFileSync(
      fileURLToPath(new URL("../components/kit/kit.module.css", import.meta.url)),
      "utf-8",
    );
    const rule = css.match(/\.table \.num\s*\{([^}]*)\}/);
    expect(rule).not.toBeNull();
    expect(rule![1]).toMatch(/text-align:\s*right/);
    expect(rule![1]).toMatch(/font-variant-numeric:\s*tabular-nums/);
  });
});

describe("A7 Panel: titulo em h2", () => {
  it("o titulo e h2 com o id usado em aria-labelledby", () => {
    const html = renderToStaticMarkup(<Panel id="p1" title="Resultado" />);
    expect(html).toMatch(/<section[^>]*aria-labelledby="p1"/);
    expect(html).toMatch(/<h2 id="p1"[^>]*>Resultado<\/h2>/);
    expect(html).not.toMatch(/<h[13456]\b/);
  });
});

function count(html: string, re: RegExp) {
  return (html.match(re) ?? []).length;
}
