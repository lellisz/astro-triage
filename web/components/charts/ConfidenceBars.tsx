import type { CSSProperties } from "react";
import { NA } from "@/components/kit/NA";
import { useLabels } from "@/lib/lang";
import type { Graficos } from "@/lib/schema";
import styles from "./graficos.module.css";

type ConfidenceBarsProps = {
  id: string;
  caption: string;
  confidence: Graficos["confidence"];
  bandLabel: string;
  splitLabel: string;
  rightLabel: string;
  wrongLabel: string;
  nPrefix: string;
  belowFloorReason: string;
  showCounts: boolean;
};

// A largura de cada segmento e a propria fracao do JSON; so muda de escala (0-1 para %).
const width = (share: number): CSSProperties => ({ "--share": `${share * 100}%` }) as CSSProperties;

// Todo texto visivel vem pronto do JSON (label, n.text, *_share.text, right/wrong.text).
export function ConfidenceBars({
  id,
  caption,
  confidence,
  bandLabel,
  splitLabel,
  rightLabel,
  wrongLabel,
  nPrefix,
  belowFloorReason,
  showCounts,
}: ConfidenceBarsProps) {
  const kitLabels = useLabels().kitLabels;
  return (
    <div className={styles.tableWrap} role="region" tabIndex={0} aria-label={`${kitLabels.tableRegion}: ${caption}`}>
      <table id={id} className={styles.matrix}>
        <caption>{caption}</caption>
        <thead>
          <tr>
            <th scope="col">{bandLabel}</th>
            <th scope="col">{splitLabel}</th>
          </tr>
        </thead>
        <tbody>
          {confidence.bands.map((b) => (
            <tr key={b.label} data-band={b.label} data-below-floor={b.below_floor ? "" : undefined}>
              <th scope="row">
                {b.label}
                <span className={styles.rowN}>
                  {nPrefix}
                  {b.n.text}
                </span>
              </th>
              <td className={styles.confCell}>
                {b.below_floor || b.right_share.value === null || b.wrong_share.value === null ? (
                  <span className={styles.reason}>
                    <NA text={b.wrong_share.text} /> {belowFloorReason}
                  </span>
                ) : (
                  <>
                    <span className={styles.confBar} aria-hidden="true">
                      <span className={styles.confRight} data-segment="right" style={width(b.right_share.value)} />
                      <span className={styles.confWrong} data-segment="wrong" style={width(b.wrong_share.value)} />
                    </span>
                    <span className={styles.confText}>
                      <span>
                        {rightLabel} {b.right_share.text}
                        {showCounts ? ` (${nPrefix}${b.right.text})` : null}
                      </span>
                      <span className={styles.confWrongText}>
                        {wrongLabel} {b.wrong_share.text}
                        {showCounts ? ` (${nPrefix}${b.wrong.text})` : null}
                      </span>
                    </span>
                  </>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className={styles.confNote}>{confidence.min_note}</p>
    </div>
  );
}
