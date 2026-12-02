import { Fragment, useId } from "react";
import { useLabels } from "@/lib/lang";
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
  const kitLabels = useLabels().kitLabels;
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

export function DataTable({ caption, columns, rows, labelledBy, stacked }: DataTableProps) {
  const kitLabels = useLabels().kitLabels;
  const captionId = useId();
  // Mudar o display da tabela empilhada pode apagar a semantica nativa em alguns navegadores:
  // os papeis explicitos a repoem.
  const role = (name: string) => (stacked ? name : undefined);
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
          className={stacked ? `${styles.table} ${styles.stacked}` : styles.table}
          aria-labelledby={labelledBy ?? captionId}
          role={role("table")}
        >
          <thead role={role("rowgroup")}>
            <tr role={role("row")}>
              {columns.map((c) => (
                <th key={c.key} scope="col" className={cellClass(c)} role={role("columnheader")}>
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody role={role("rowgroup")}>
            {rows.map((row, i) => (
              <tr key={i} role={role("row")}>
                {columns.map((c) => (
                  <td key={c.key} className={cellClass(c)} role={role("cell")}>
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
