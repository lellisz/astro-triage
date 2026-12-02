"use client";

import type { CSSProperties } from "react";
import type { SkyRegion } from "@/lib/schema";
import { formatters } from "@/lib/fmt";
import { useLang } from "@/lib/lang";
import type { Lang } from "@/lib/ui-state";
import type { SkyMapLabels } from "@/content/labels";
import styles from "./sky.module.css";

export type RegionTooltipProps = {
  region: SkyRegion;
  bandLabel: string;
  labels: SkyMapLabels;
  leftPct: number;
  topPct: number;
};

export function regionDescription(
  region: SkyRegion,
  bandLabel: string,
  labels: SkyMapLabels,
  lang: Lang = "pt",
): string {
  const { ptInt, ptPct } = formatters(lang);
  const errors = region.errors === null ? labels.notAvailable : ptInt(region.errors);
  const rate =
    region.below_floor || region.rate === null
      ? `${labels.notAvailable} (${labels.belowFloor})`
      : ptPct(region.rate, 1);
  const objects = region.n === null ? labels.notAvailable : ptInt(region.n);
  return `${labels.band}: ${bandLabel}. ${labels.objects}: ${objects}. ${labels.errors}: ${errors}. ${labels.rate}: ${rate}.`;
}

export function RegionTooltip({ region, bandLabel, labels, leftPct, topPct }: RegionTooltipProps) {
  const { ptInt, ptPct } = formatters(useLang());
  const rate =
    region.below_floor || region.rate === null
      ? `${labels.notAvailable} (${labels.belowFloor})`
      : ptPct(region.rate, 1);
  return (
    <div
      className={styles.tooltip}
      role="status"
      aria-label={labels.tooltipRegion}
      style={{ "--tip-x": `${leftPct}%`, top: `${topPct}%` } as CSSProperties}
    >
      <div className={styles.tooltipRow}>
        <span className={styles.tooltipKey}>{labels.band}</span>
        <span>{bandLabel}</span>
      </div>
      <div className={styles.tooltipRow}>
        <span className={styles.tooltipKey}>{labels.objects}</span>
        <span>{region.n === null ? labels.notAvailable : ptInt(region.n)}</span>
      </div>
      <div className={styles.tooltipRow}>
        <span className={styles.tooltipKey}>{labels.errors}</span>
        <span>{region.errors === null ? labels.notAvailable : ptInt(region.errors)}</span>
      </div>
      <div className={styles.tooltipRow}>
        <span className={styles.tooltipKey}>{labels.rate}</span>
        <span>{rate}</span>
      </div>
    </div>
  );
}
