import { NA } from "@/components/kit/NA";
import { useLabels } from "@/lib/lang";
import type { Graficos } from "@/lib/schema";
import styles from "./graficos.module.css";

type ConfusionMatrixProps = {
  id: string;
  caption: string;
  confusion: Graficos["confusion"];
  trueLabel: string;
  predLabel: string;
  nPrefix: string;
  belowFloorReason: string;
};

// Todo texto com digito vem pronto do JSON (share.text, n.text); o componente so monta a tabela.
export function ConfusionMatrix({ id, caption, confusion, trueLabel, predLabel, nPrefix, belowFloorReason }: ConfusionMatrixProps) {
  const kitLabels = useLabels().kitLabels;
  const { classes, rows } = confusion;
  const labelOf = (cls: string): string => classes.find((c) => c.cls === cls)?.label ?? cls;

  return (
    <div className={styles.tableWrap} role="region" tabIndex={0} aria-label={`${kitLabels.tableRegion}: ${caption}`}>
      <table id={id} className={styles.matrix}>
        <caption>{caption}</caption>
        <colgroup />
        <colgroup span={classes.length} />
        <thead>
          <tr>
            <td />
            <th scope="colgroup" colSpan={classes.length}>
              {predLabel}
            </th>
          </tr>
          <tr>
            <th scope="col">{trueLabel}</th>
            {classes.map((c) => (
              <th key={c.cls} scope="col">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.true}>
              <th scope="row">
                {labelOf(r.true)}
                <span className={styles.rowN}>
                  {nPrefix}
                  {r.n.text}
                </span>
              </th>
              {r.cells.map((c) => (
                <td
                  key={c.pred}
                  className={c.diagonal ? `${styles.cell} ${styles.diagonal}` : styles.cell}
                  data-cell={`${r.true}-${c.pred}`}
                  data-diagonal={c.diagonal ? "" : undefined}
                >
                  {c.below_floor || c.share.point === null ? (
                    <span className={styles.reason}>
                      <NA text={c.share.text} /> {belowFloorReason}
                    </span>
                  ) : (
                    <>
                      <span className={styles.share}>{c.share.text}</span>
                      <span className={styles.count}>
                        {nPrefix}
                        {c.n.text}
                      </span>
                    </>
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
