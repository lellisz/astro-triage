import type { ReactNode } from "react";
import { kitLabels } from "@/content/labels";
import styles from "./kit.module.css";

type DetailsProps = {
  summary?: string;
  className?: string;
  id?: string;
  open?: boolean;
  children: ReactNode;
};

// <details>/<summary> nativo: abre e fecha por teclado (Enter/Espaco) sem JS.
export function Details({ summary = kitLabels.details, className, id, open, children }: DetailsProps) {
  return (
    <details className={className ? `${styles.details} ${className}` : styles.details} id={id} open={open}>
      <summary className={styles.detailsSummary}>{summary}</summary>
      <div className={styles.detailsBody}>{children}</div>
    </details>
  );
}
