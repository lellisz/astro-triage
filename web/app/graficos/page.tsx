import { GraficosView } from "@/components/pages/GraficosView";
import { PageHeader } from "@/components/shell/PageHeader";
import { labelsFor } from "@/content";
import { loadPage } from "@/lib/data";
import { Bilingual } from "@/lib/lang";
import type { Lang } from "@/lib/ui-state";
import { graficosFigureIds } from "@/lib/figure-ids";
import { loadFigures } from "@/lib/figures";

function screen(lang: Lang) {
  const meta = loadPage("meta", lang);
  const graficos = loadPage("graficos", lang);
  const { eyebrow, title, lead, leadSimple } = labelsFor(lang).pages.charts;
  return (
    <>
      <PageHeader eyebrow={eyebrow} title={title} lead={lead} leadSimple={leadSimple} showStateChip={false} meta={meta} />
      <GraficosView meta={meta} graficos={graficos} figures={loadFigures(graficosFigureIds(graficos), lang)} />
    </>
  );
}

export default function GraficosPage() {
  return <Bilingual en={screen("en")} pt={screen("pt")} />;
}
