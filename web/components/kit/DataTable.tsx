import { Fragment, useId } from "react";
import { kitLabels } from "@/content/labels";
import styles from "./kit.module.css";

// secondary: no layout empilhado, a coluna vem depois das outras.
export type DataColumn = { key: string; label: string; numeric?: boolean; secondary?: boolean };

// Celula sem valor confiavel: { na: motivo } mostra "n/a" seguido do motivo.
// Lista de textos: uma linha por item, sem juntar nem formatar no front.
export type DataCell = string | readonly string[] | { na: string };

type DataTableProps = {
  caption: string;
  columns: readonly DataColumn[];
  rows: readonly Record<string, DataCell>[];
  labelledBy?: string;
  // Em tela pequena cada linha vira um bloco, sem rolagem horizontal.
  stacked?: boolean;
};

const isLines = (value: DataCell): value is readonly string[] => Array.isArray(value);

function Cell({ value }: { value: DataCell | undefined }) {
  if (value === undefined || typeof value === "string") return value ?? null;
  if (isLines(value)) {
    return value.map((line, i) => (
      <Fragment key={i}>
        {i > 0 ? <br /> : null}
        {line}
      </Fragment>
    ));
  }
  return (
    <>
      <span className={styles.na}>{kitLabels.na}</span> <span className={styles.naReason}>{value.na}</span>
    </>
  );
}

// Mudar o display da tabela pode apagar a semantica nativa em alguns navegadores: os papeis
// explicitos a repoem. As linhas sao estaticas, entao basta aplicar na montagem.
const TABLE_ROLES = [
  ["thead, tbody", "rowgroup"],
  ["tr", "row"],
  ["th", "columnheader"],
  ["td", "cell"],
] as const;

function restoreTableRoles(table: HTMLTableElement | null): void {
  if (!table) return;
  table.setAttribute("role", "table");
  for (const [selector, role] of TABLE_ROLES) {
    table.querySelectorAll(selector).forEach((el) => el.setAttribute("role", role));
  }
}

export function DataTable({ caption, columns, rows, labelledBy, stacked }: DataTableProps) {
  const captionId = useId();
  const cellClass = (c: DataColumn) =>
    [c.numeric ? styles.num : "", stacked && c.secondary ? styles.secondary : ""].filter(Boolean).join(" ") ||
    undefined;
  return (
    <div className={styles.tableBlock}>
      {labelledBy ? null : (
        <p id={captionId} className={styles.caption}>
          {caption}
        </p>
      )}
      <div
        className={styles.tableWrap}
        role="region"
        tabIndex={0}
        aria-label={`${kitLabels.tableRegion}: ${caption}`}
      >
        <table
          ref={stacked ? restoreTableRoles : undefined}
          className={stacked ? `${styles.table} ${styles.stacked}` : styles.table}
          aria-labelledby={labelledBy ?? captionId}
        >
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c.key} scope="col" className={cellClass(c)}>
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={i}>
                {columns.map((c) => (
                  <td key={c.key} className={cellClass(c)}>
                    <Cell value={row[c.key]} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
