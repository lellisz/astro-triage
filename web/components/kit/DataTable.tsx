import { Fragment, useId } from "react";
import { kitLabels } from "@/content/labels";
import styles from "./kit.module.css";

export type DataColumn = { key: string; label: string; numeric?: boolean };

// Celula sem valor confiavel: { na: motivo } mostra "n/a" seguido do motivo.
// Lista de textos: uma linha por item, sem juntar nem formatar no front.
export type DataCell = string | readonly string[] | { na: string };

type DataTableProps = {
  caption: string;
  columns: readonly DataColumn[];
  rows: readonly Record<string, DataCell>[];
  labelledBy?: string;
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

export function DataTable({ caption, columns, rows, labelledBy }: DataTableProps) {
  const captionId = useId();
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
        <table className={styles.table} aria-labelledby={labelledBy ?? captionId}>
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c.key} scope="col" className={c.numeric ? styles.num : undefined}>
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, i) => (
              <tr key={i}>
                {columns.map((c) => (
                  <td key={c.key} className={c.numeric ? styles.num : undefined}>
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
