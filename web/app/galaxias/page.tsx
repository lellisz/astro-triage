import { GalaxiesView } from "@/components/pages/GalaxiesView";
import { PageHeader } from "@/components/shell/PageHeader";
import { labelsFor } from "@/content";
import { loadPage } from "@/lib/data";
import { Bilingual } from "@/lib/lang";
import type { Lang } from "@/lib/ui-state";
import { galaxiesFigureIds } from "@/lib/figure-ids";
import { loadFigures } from "@/lib/figures";

function screen(lang: Lang) {
  const meta = loadPage("meta", lang);
  const galaxies = loadPage("galaxies", lang);
  const { eyebrow, title, lead, leadSimple } = labelsFor(lang).pages.galaxies;
  return (
    <>
      <PageHeader eyebrow={eyebrow} title={title} lead={lead} leadSimple={leadSimple} showStateChip meta={meta} />
      <GalaxiesView meta={meta} galaxies={galaxies} figures={loadFigures(galaxiesFigureIds(galaxies), lang)} />
    </>
  );
}

export default function GalaxiesPage() {
  return <Bilingual en={screen("en")} pt={screen("pt")} />;
}
