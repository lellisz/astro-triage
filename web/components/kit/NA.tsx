import { useLabels } from "@/lib/lang";
import styles from "./kit.module.css";

type NAProps = { text: string };

export function NA({ text }: NAProps) {
  const kitLabels = useLabels().kitLabels;
  return (
    <span className={styles.na} aria-label={kitLabels.notAvailable} role="img">
      {text}
    </span>
  );
}
