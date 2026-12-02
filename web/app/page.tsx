import { OverviewView } from "@/components/pages/OverviewView";
import { PageHeader } from "@/components/shell/PageHeader";
import { labelsFor } from "@/content";
import { loadPage } from "@/lib/data";
import { Bilingual } from "@/lib/lang";
import type { Lang } from "@/lib/ui-state";
import { overviewFigureIds } from "@/lib/figure-ids";
import { loadFigures } from "@/lib/figures";

function screen(lang: Lang) {
  const meta = loadPage("meta", lang);
  const overview = loadPage("overview", lang);
  const sky = loadPage("sky", lang);
  const { eyebrow, title } = labelsFor(lang).pages.overview;
  return (
    <>
      <PageHeader eyebrow={eyebrow} title={title} lead={overview.headline.summary_pt} showStateChip meta={meta} />
      <OverviewView
        meta={meta}
        headline={overview.headline}
        whyPurity={overview.why_purity}
        purities={overview.purities}
        protocol={overview.protocol}
        rows={overview.rows}
        accuracyNote={overview.accuracy_note}
        technical={overview.technical}
        sky={sky}
        figures={loadFigures(overviewFigureIds(overview.technical), lang)}
      />
    </>
  );
}

export default function OverviewPage() {
  return <Bilingual en={screen("en")} pt={screen("pt")} />;
}
