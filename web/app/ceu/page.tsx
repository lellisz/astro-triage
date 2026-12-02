import { SkyView } from "@/components/pages/SkyView";
import { PageHeader } from "@/components/shell/PageHeader";
import { labelsFor } from "@/content";
import { loadPage } from "@/lib/data";
import { Bilingual } from "@/lib/lang";
import type { Lang } from "@/lib/ui-state";

function screen(lang: Lang) {
  const meta = loadPage("meta", lang);
  const sky = loadPage("sky", lang);
  return (
    <>
      <PageHeader
        eyebrow={labelsFor(lang).pages.sky.eyebrow}
        title={sky.texts.title}
        lead={sky.texts.lead}
        showStateChip={false}
        meta={meta}
      />
      <SkyView meta={meta} sky={sky} />
    </>
  );
}

export default function SkyPage() {
  return <Bilingual en={screen("en")} pt={screen("pt")} />;
}
