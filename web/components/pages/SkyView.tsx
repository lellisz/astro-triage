"use client";

import { Suspense, useId, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Kpi } from "@/components/kit/Kpi";
import { Panel } from "@/components/kit/Panel";
import { DataTable, type DataColumn } from "@/components/kit/DataTable";
import { MapLegend } from "@/components/sky/MapLegend";
import { MollweideMap, isSaturated, type MapMode } from "@/components/sky/MollweideMap";
import type { Meta, Sky } from "@/lib/schema";
import { useFmt, useLabels } from "@/lib/lang";
import { readState } from "@/lib/ui-state";
import skyStyles from "./sky.module.css";
import styles from "./page.module.css";

type Props = { meta: Meta; sky: Sky };

function Body({ props, tech }: { props: Props; tech: boolean }) {
  const { methodLabels, skyLabels: L, skyMapLabels, skyMapLabelsSimple } = useLabels();
  const { ptCiLabel, ptInt } = useFmt();
  const topColumns: readonly DataColumn[] = [
    { key: "position", label: L.colPosition },
    { key: "n", label: L.colObjects, numeric: true },
    { key: "errors", label: L.colErrors, numeric: true },
    { key: "rate", label: L.colRate, numeric: true },
    { key: "ci", label: `${ptCiLabel()} ${L.colRateCiMethod}` },
  ];

  const bandColumns: readonly DataColumn[] = [
    { key: "band", label: L.colBand },
    { key: "pixels", label: L.colPixels, numeric: true },
    { key: "n", label: L.colObjects, numeric: true },
    { key: "errors", label: L.colErrors, numeric: true },
    { key: "rate", label: L.colRate, numeric: true },
    { key: "ci", label: `${ptCiLabel()} ${L.colRateCiMethod}` },
    { key: "status", label: L.colStatus },
  ];

  const MODES: readonly { mode: MapMode; label: string }[] = [
    { mode: "rate", label: L.modeRateBtn },
    { mode: "count", label: L.modeCountBtn },
  ];
  const { cards, texts, regions, graticule, color_cap: colorCap, bands, top_regions: top } = props.sky;
  const [mode, setMode] = useState<MapMode>("rate");
  const [hide, setHide] = useState(false);
  const radioName = useId();
  const mapLabels = tech ? skyMapLabels : skyMapLabelsSimple;
  const belowLabel = tech ? L.below : L.belowSimple;
  const maxRateLabel = tech ? L.maxRate : L.maxRateSimple;
  const hideBelow = tech && hide;
  const cap = mode === "rate" ? colorCap.rate : colorCap.count;
  const howText =
    mode === "count"
      ? hideBelow
        ? texts.how_count_hidden
        : texts.how_count
      : hideBelow
        ? texts.how_rate_hidden
        : texts.how_rate;
  // Procedencia: contagens nao tem IC nem n proprio; a maior taxa usa o IC dela.
  const countSub = methodLabels.factCount;
  const summary = `${texts.lead} ${belowLabel}: ${cards.n_below.text}. ${maxRateLabel}: ${cards.max_rate.text}.`;

  const topRows = top.map((r) => ({
    position: r.position_text,
    n: ptInt(r.n),
    errors: ptInt(r.errors),
    rate: r.rate.text,
    ci: r.rate.ci_text,
  }));
  const bandRows = bands.map((b) => ({
    band: b.label,
    pixels: ptInt(b.n_pixels),
    n: ptInt(b.n),
    errors: ptInt(b.errors),
    rate: b.rate.text,
    ci: b.rate.ci_text,
    status: b.status_text,
  }));

  return (
    <div className={styles.stack}>
      <div className={skyStyles.context}>
        <p className={skyStyles.note}>{texts.map_lead}</p>
      </div>
      <div className={skyStyles.kpis}>
        <Kpi label={L.regions} text={cards.n_regions.text} sub={countSub} compact />
        <Kpi label={L.objects} text={cards.n_objects.text} sub={countSub} compact />
        <Kpi label={belowLabel} text={cards.n_below.text} sub={cards.below_note} compact />
        <Kpi label={maxRateLabel} text={cards.max_rate.text} sub={cards.max_rate.ci_text || L.rateSource} compact />
      </div>
      {cards.diverge_note ? <p className={styles.callout}>{cards.diverge_note}</p> : null}

      <Panel id="sky-map" title={L.mapTitle}>
        <div className={skyStyles.toolbar} role="group" aria-label={L.toolbarAria}>
          {/* Radios nativos: setas trocam a opcao e Tab entra no grupo uma vez so. */}
          <fieldset className={skyStyles.modes}>
            <legend className={skyStyles.srOnly}>{L.modeGroupLegend}</legend>
            {MODES.map((m) => (
              <label key={m.mode} className={skyStyles.mode}>
                <input
                  type="radio"
                  name={radioName}
                  value={m.mode}
                  checked={mode === m.mode}
                  onChange={() => setMode(m.mode)}
                />
                <span>{m.label}</span>
              </label>
            ))}
          </fieldset>
          {tech ? (
            <label className={skyStyles.check}>
              <input type="checkbox" checked={hide} onChange={(e) => setHide(e.target.checked)} />
              {L.hideBelow}
            </label>
          ) : null}
        </div>
        <MollweideMap
          regions={regions}
          graticule={graticule}
          colorCap={colorCap}
          bands={bands}
          mode={mode}
          hideBelow={hideBelow}
          labels={mapLabels}
          summary={summary}
        />
        <MapLegend
          mode={mode}
          colorCap={colorCap}
          saturated={isSaturated(regions, mode, cap, hideBelow)}
          howText={howText}
          hideBelow={hideBelow}
          labels={mapLabels}
        />
        <div className={skyStyles.notes}>
          <p>{texts.position_note}</p>
          <p>{texts.neighbour_note}</p>
          <p>{texts.spread_note}</p>
        </div>
      </Panel>

      {tech ? (
        <div className={skyStyles.tables}>
          <Panel id="sky-top" title={L.topTitle}>
            <DataTable caption={L.topTitle} labelledBy="sky-top" columns={topColumns} rows={topRows} />
          </Panel>
          <Panel id="sky-bands" title={L.bandsTitle}>
            <DataTable caption={L.bandsTitle} labelledBy="sky-bands" columns={bandColumns} rows={bandRows} />
          </Panel>
        </div>
      ) : null}
    </div>
  );
}

function WithUrlState(props: Props) {
  return <Body props={props} tech={readState(useSearchParams(), props.meta).tech} />;
}

export function SkyView(props: Props) {
  return (
    <Suspense fallback={<Body props={props} tech={props.meta.default_state.tech} />}>
      <WithUrlState {...props} />
    </Suspense>
  );
}
