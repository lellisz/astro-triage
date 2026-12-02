import { CompareView } from "@/components/pages/CompareView";
import { PageHeader } from "@/components/shell/PageHeader";
import { labelsFor } from "@/content";
import { loadPage } from "@/lib/data";
import { Bilingual } from "@/lib/lang";
import type { Lang } from "@/lib/ui-state";
import { compareFigureIds } from "@/lib/figure-ids";
import { loadFigures } from "@/lib/figures";

function screen(lang: Lang) {
  const meta = loadPage("meta", lang);
  const compare = loadPage("compare", lang);
  const { eyebrow, title, lead } = labelsFor(lang).pages.compare;
  return (
    <>
      <PageHeader eyebrow={eyebrow} title={title} lead={lead} showStateChip={false} meta={meta} />
      <CompareView meta={meta} compare={compare} figures={loadFigures(compareFigureIds(compare), lang)} />
    </>
  );
}

export default function CompareDlPage() {
  return <Bilingual en={screen("en")} pt={screen("pt")} />;
}
