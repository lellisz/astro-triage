import type { ReactNode } from "react";
import { useLabels } from "@/lib/lang";
import styles from "./kit.module.css";

type DetailsProps = {
  summary?: string;
  className?: string;
  id?: string;
  open?: boolean;
  children: ReactNode;
};

// <details>/<summary> nativo: abre e fecha por teclado (Enter/Espaco) sem JS.
export function Details({ summary, className, id, open, children }: DetailsProps) {
  const { kitLabels } = useLabels();
  return (
    <details className={className ? `${styles.details} ${className}` : styles.details} id={id} open={open}>
      <summary className={styles.detailsSummary}>{summary ?? kitLabels.details}</summary>
      <div className={styles.detailsBody}>{children}</div>
    </details>
  );
}
