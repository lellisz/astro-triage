import { OverviewView } from "@/components/pages/OverviewView";
import { PageHeader } from "@/components/shell/PageHeader";
import { pages } from "@/content/labels";
import { loadPage } from "@/lib/data";
import { overviewFigureIds } from "@/lib/figure-ids";
import { loadFigures } from "@/lib/figures";

export default function OverviewPage() {
  const meta = loadPage("meta");
  const overview = loadPage("overview");
  const sky = loadPage("sky");
  const { eyebrow, title } = pages.overview;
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
        figures={loadFigures(overviewFigureIds(overview.technical))}
      />
    </>
  );
}
