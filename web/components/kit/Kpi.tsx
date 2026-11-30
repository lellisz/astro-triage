import { useId } from "react";
import styles from "./kit.module.css";

type KpiProps = {
  label: string;
  text: string;
  // Procedencia obrigatoria: o IC ou o n de onde o valor veio, nunca vazio.
  sub: string;
  note?: string;
  compact?: boolean;
};

export function Kpi({ label, text, sub, note, compact = false }: KpiProps) {
  const labelId = useId();
  return (
    <div className={styles.kpi} role="group" aria-labelledby={labelId}>
      <p id={labelId} className={styles.kpiLabel}>
        {label}
      </p>
      <p className={compact ? `${styles.kpiValue} ${styles.kpiValueCompact}` : styles.kpiValue}>{text}</p>
      <p className={styles.kpiSub}>{sub}</p>
      {note ? <p className={styles.kpiNote}>{note}</p> : null}
    </div>
  );
}
