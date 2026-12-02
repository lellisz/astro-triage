"use client";

import Link from "next/link";
import { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { MplFigure } from "@/components/charts/MplFigure";
import { DataTable } from "@/components/kit/DataTable";
import { Details } from "@/components/kit/Details";
import { Kpi } from "@/components/kit/Kpi";
import { Panel } from "@/components/kit/Panel";
import { SkyThumb } from "@/components/sky/SkyThumb";
import { OverviewTechnical } from "./OverviewTechnical";
import { useLabels } from "@/lib/lang";
import type { Figures } from "@/lib/figures";
import type { Meta, Overview, OverviewHeadline, Sky, WhyPurity } from "@/lib/schema";
import { readState, withState, type UiState } from "@/lib/ui-state";
import overviewStyles from "./overview.module.css";
import styles from "./page.module.css";

type Props = {
  meta: Meta;
  headline?: OverviewHeadline;
  whyPurity?: WhyPurity | null;
  purities?: Overview["purities"];
  protocol?: string;
  rows: Overview["rows"];
  accuracyNote: string;
  technical: Overview["technical"];
  sky?: Sky;
  figures: Figures;
};

// Card de destaque: pergunta, resposta e o paragrafo dos vereditos; o resto fica em "Ver detalhes".
function Headline({ h, state }: { h: OverviewHeadline; state: UiState }) {
  const unavailable = h.key === "unavailable";
  const o = overviewStyles;
  return (
    <section className={o.headline} aria-labelledby="ov-headline-title" data-key={h.key}>
      <p className={o.question}>{h.question}</p>
      <h2 id="ov-headline-title" className={o.title}>
        {h.title}
      </h2>
      {h.verdict_text ? <p className={o.lead}>{h.verdict_text}</p> : null}
      <Details>
        {h.protocol_text ? <p className={o.caveat}>{h.protocol_text}</p> : null}
        <p className={o.lead}>{h.lead}</p>
        {h.caveat ? <p className={o.caveat}>{h.caveat}</p> : null}
        {unavailable ? null : (
          <ul className={o.pairs}>
            {h.pairs.map((p) => (
              <li key={p.net}>
                <strong>{p.net}</strong>: {p.text}
              </li>
            ))}
          </ul>
        )}
        {state.tech && !unavailable ? <p className={o.contrastText}>{h.contrast.text}</p> : null}
      </Details>
    </section>
  );
}

function Body({ props, state }: { props: Props; state: UiState }) {
  const { meta, headline, whyPurity, purities, protocol, rows, accuracyNote, technical, sky, figures } = props;
  const { chartLabels, overviewLabels: L, routes } = useLabels();
  const numbersColumns = [
    { key: "label", label: L.numbersLabel },
    { key: "value", label: L.numbersValue, numeric: true },
  ] as const;
  const row = rows.find((r) => r.rule === state.rule && r.prior === state.prior);
  const partialRow = rows.find((r) => r.partial && r.partial_notice);
  // The static figures draw every row alike; name the chosen one with the same label as the SVG.
  const selected = meta.states.find((s) => s.rule === state.rule && s.prior === state.prior);
  const shortcuts = routes.filter((r) => r.href !== "/");
  const box = technical.data_box;
  const numbersRows = [
    { label: L.nTest, value: box.n_test.text },
    { label: L.nPixels, value: box.n_pixels.text },
    { label: L.nPairs, value: box.n_pairs.text },
  ];

  return (
    <div className={styles.stack}>
      <div className={overviewStyles.grid}>
        <div className={overviewStyles.main}>
          {headline ? <Headline h={headline} state={state} /> : null}
          {row ? (
            <div className={overviewStyles.kpis}>
              <Kpi
                label={L.accuracy}
                text={
                  row.accuracy.value === null && row.accuracy_na_reason === "not_test_mix"
                    ? L.accuracyNA
                    : row.accuracy.text
                }
                sub={`${L.nTest}: ${box.n_test.text}`}
              />
              <Kpi label={L.completeness} text={row.completeness.text} sub={row.completeness.ci_text} />
              <Kpi
                label={selected?.purity_name ?? meta.purity_names.sky}
                text={row.purity.text}
                sub={row.purity.ci_text}
              />
            </div>
          ) : (
            <p className={styles.callout}>{L.unavailable}</p>
          )}
          {whyPurity ? (
            <Panel id="ov-why" title={L.whyTitle}>
              <p className={overviewStyles.whyText}>{whyPurity.text}</p>
            </Panel>
          ) : null}
          {state.tech && row ? (
            <div className={overviewStyles.context}>
              <p className={overviewStyles.answer}>{row.answer_text}</p>
              <p className={overviewStyles.note}>{accuracyNote}</p>
              {row.partial_notice ? <p className={styles.callout}>{row.partial_notice}</p> : null}
            </div>
          ) : null}
          {state.tech ? (
            <Panel id="ov-bars" title={L.barsTitle} subtitle={L.barsSub}>
              <div
                className={`${overviewStyles.charts} ${overviewStyles.scroll}`}
                role="region"
                aria-label={L.chartsRegion}
                tabIndex={0}
              >
                <MplFigure id="quasar-pureza" figures={figures} />
                <MplFigure id="quasar-completude" figures={figures} />
              </div>
              {selected ? (
                <p className={overviewStyles.partialNote} data-selected-row="">
                  {L.selectedRow}: <strong>{selected.label}</strong>
                </p>
              ) : null}
              {partialRow?.partial_notice ? (
                <p className={overviewStyles.partialNote}>
                  {chartLabels.partialTag}: {partialRow.partial_notice}
                </p>
              ) : null}
            </Panel>
          ) : null}
        </div>
        <div className={overviewStyles.side}>
          {sky ? (
            <Panel id="ov-sky" title={L.skyTitle} subtitle={L.skySub}>
              <SkyThumb
                graticule={sky.graticule}
                regions={sky.regions}
                colorCap={sky.color_cap}
                aria={L.skyAria}
                caption={L.skyCaption}
              />
            </Panel>
          ) : null}
          <Panel id="ov-numbers" title={L.numbersTitle}>
            <DataTable caption={L.numbersTitle} labelledBy="ov-numbers" columns={numbersColumns} rows={numbersRows} />
          </Panel>
          <Panel id="ov-links" title={L.shortcutsTitle} subtitle={state.tech ? L.shortcutsSub : L.shortcutsSubSimple}>
            <ul className={overviewStyles.shortcuts}>
              {shortcuts.map((r) => (
                <li key={r.href}>
                  <Link className={overviewStyles.shortcut} href={withState(r.href, state, meta.release)}>
                    {r.label}
                  </Link>
                </li>
              ))}
            </ul>
          </Panel>
        </div>
      </div>

      {state.tech ? (
        <OverviewTechnical technical={technical} figures={figures} purities={purities} protocol={protocol} />
      ) : null}
    </div>
  );
}

function WithUrlState(props: Props) {
  return <Body props={props} state={readState(useSearchParams(), props.meta)} />;
}

export function OverviewView(props: Props) {
  return (
    <Suspense fallback={<Body props={props} state={props.meta.default_state} />}>
      <WithUrlState {...props} />
    </Suspense>
  );
}
