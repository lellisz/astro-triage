import type { Lang } from "@/lib/ui-state";
import * as pt from "./labels";
import * as en from "./labels.en";

export type Labels = Omit<typeof pt, "siteTagline"> & { siteTagline: string };

const LABELS: Record<Lang, Labels> = { pt, en };

export const labelsFor = (lang: Lang): Labels => LABELS[lang];
