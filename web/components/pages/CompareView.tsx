"use client";

import Link from "next/link";
import { Suspense, type ReactNode } from "react";
import { useSearchParams } from "next/navigation";
import { MplFigure } from "@/components/charts/MplFigure";
import { DataTable, type DataColumn } from "@/components/kit/DataTable";
import { Details } from "@/components/kit/Details";
import { Panel } from "@/components/kit/Panel";
import { Tabs, type TabItem } from "@/components/kit/Tabs";
import { compareHref } from "@/content/labels";
import { useLabels } from "@/lib/lang";
import { decisionFigureId } from "@/lib/figure-ids";
import type { Figures } from "@/lib/figures";
import type { Compare, Meta } from "@/lib/schema";
import { readState, withState, type UiState } from "@/lib/ui-state";
import cmp from "./compare.module.css";
import o from "./overview.module.css";
import styles from "./page.module.css";

type Ok = Extract<Compare, { status: "ok" }>;
type Unavailable = Exclude<Compare, { status: "ok" }>;

function Scroller({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className={cmp.scroll} role="region" aria-label={label} tabIndex={0}>
      {children}
    </div>
  );
}

function Models({ c, tech, purityName }: { c: Ok; tech: boolean; purityName: string }) {
  const L = useLabels().compareLabels;
  const ordered = [...c.purity].sort((a, b) => Number(b.reference) - Number(a.reference));
  return (
    <Panel id="cmp-models" title={L.modelsTitle} subtitle={L.modelsSub(purityName)}>
      <ul className={cmp.cards}>
        {ordered.map((p) => {
          const pair = p.net === null ? undefined : c.pairs.find((x) => x.net === p.net);
          return (
            <li key={p.system} className={p.reference ? cmp.cardRef : cmp.card} data-system={p.system}>
              <h3 className={cmp.cardTitle}>{p.label}</h3>
              {p.reference ? <p className={cmp.tag}>{L.referenceTag}</p> : null}
              {tech ? <p>{p.detail_text}</p> : null}
              {p.reference ? (
                <p className={styles.muted}>{L.referenceNote}</p>
              ) : (
                <p className={cmp.verdictLine}>
                  <span className={styles.muted}>{L.pairVerdict}: </span>
                  <strong>{pair ? pair.text : L.pairMissing}</strong>
                </p>
              )}
            </li>
          );
        })}
      </ul>
    </Panel>
  );
}

function gridClasses(c: Ok): { cls: string; label: string }[] {
  const classes: { cls: string; label: string }[] = [];
  for (const g of c.grid) {
    if (!classes.some((k) => k.cls === g.cls)) classes.push({ cls: g.cls, label: g.cls_label });
  }
  return classes;
}

function Verdicts({ c }: { c: Ok }) {
  const L = useLabels().compareLabels;
  const verdictColumns: readonly DataColumn[] = [
    { key: "cls", label: L.colClass },
    { key: "net", label: L.colNet },
    { key: "word", label: L.colVerdict },
    { key: "diff", label: L.colDiff, numeric: true },
  ];
  return (
    <>
      <h3 className={cmp.subTitle}>{L.pairs}</h3>
      <ul className={cmp.pairs}>
        {c.pairs.map((pair) => (
          <li key={pair.net} className={cmp.pair}>
            <strong>{pair.net}</strong>
            <span>{pair.text}</span>
          </li>
        ))}
      </ul>
      <DataTable
        caption={L.byClass}
        columns={verdictColumns}
        rows={c.grid.map((g) => ({
          cls: g.cls_label,
          net: g.net,
          word: g.word,
          diff: [g.diff.text, g.diff.ci_text],
        }))}
      />
    </>
  );
}

function Purity({ c, figures, name }: { c: Ok; figures: Figures; name: string }) {
  const L = useLabels().compareLabels;
  return (
    <>
      <h3 className={cmp.subTitle}>{name}</h3>
      <p className={styles.muted}>{c.fixed_point.text}</p>
      <p className={styles.callout}>
        {L.purityRange} <strong>({L.notCi})</strong>
      </p>
      <Scroller label={L.purityRegion(name)}>
        <MplFigure id="pureza-sistemas" figures={figures} />
      </Scroller>
      <ul className={cmp.details}>
        {c.purity.map((p) => (
          <li key={p.system}>
            <strong>{p.label}</strong>: {p.detail_text}
          </li>
        ))}
      </ul>
    </>
  );
}

function Diffs({ c, figures }: { c: Ok; figures: Figures }) {
  const L = useLabels().compareLabels;
  const descriptiveColumns: readonly DataColumn[] = [
    { key: "pair", label: L.colPair },
    { key: "role", label: L.colRole, secondary: true },
    { key: "cls", label: L.colClass },
    { key: "diff", label: L.colDiff, numeric: true },
    { key: "ci", label: L.colCi, secondary: true },
  ];
  return (
    <>
      <h3 className={cmp.subTitle}>{L.diffsTitle}</h3>
      <p className={styles.muted}>{L.diffsHint}</p>
      {gridClasses(c).map((k) => (
        <Scroller key={k.cls} label={L.diffsRegion(k.label)}>
          <MplFigure id={decisionFigureId(k.cls)} figures={figures} />
        </Scroller>
      ))}
      {c.descriptive.length > 0 ? (
        <DataTable
          caption={L.descriptiveChart}
          columns={descriptiveColumns}
          stacked
          rows={c.descriptive.map((d) => ({
            pair: d.pair,
            role: d.role,
            cls: d.cls,
            diff: d.diff.text,
            ci: d.diff.ci_text,
          }))}
        />
      ) : (
        <p className={styles.muted}>{L.noDescriptive}</p>
      )}
    </>
  );
}

function Notes({ c }: { c: Ok }) {
  const L = useLabels().compareLabels;
  return (
    <>
      <h3 className={cmp.subTitle}>{L.methodTitle}</h3>
      <h4 className={cmp.minorTitle}>{L.rules}</h4>
      <ul className={cmp.list}>
        {c.rule_lines.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
      <h4 className={cmp.minorTitle}>{L.reasons}</h4>
      <p>{c.reasons_text}</p>
      {c.limitations && c.limitations.length > 0 ? (
        <Details summary={L.limitations}>
          <ul className={cmp.list}>
            {c.limitations.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </Details>
      ) : (
        <p className={styles.muted}>{L.limitationsNone}</p>
      )}
    </>
  );
}

function Available({
  c,
  figures,
  tech,
  techHref,
  simpleHref,
  purityName,
}: {
  c: Ok;
  figures: Figures;
  tech: boolean;
  techHref: string;
  simpleHref: string;
  purityName: string;
}) {
  const L = useLabels().compareLabels;
  const { overviewLabels } = useLabels();
  // "regra" e liberada no modo simples (D-06, opcao a): a faixa aparece nos dois modos.
  const strip = <p className={cmp.strip}>{c.result_text}</p>;
  const tabs: TabItem[] = [
    { key: "vereditos", label: L.tabVerdicts, content: <Verdicts c={c} /> },
    { key: "pureza", label: purityName, content: <Purity c={c} figures={figures} name={purityName} /> },
    { key: "diferencas", label: L.tabDiffs, content: <Diffs c={c} figures={figures} /> },
    { key: "metodo", label: L.tabMethod, content: <Notes c={c} /> },
  ];
  const result = (
    <Panel id="cmp-result" title={L.result}>
      <p className={styles.answer}>{c.answer_text}</p>
      <p>{c.protocol_state_text}</p>
      {tech ? (
        <>
          <p className={styles.muted}>{c.fixed_point.text}</p>
          <Link className={o.techLink} href={simpleHref} aria-label={L.simpleLinkAria}>
            {L.simpleLink}
          </Link>
        </>
      ) : null}
    </Panel>
  );
  return (
    <div className={styles.stack}>
      {/* Tecnico: faixa e segmentado no topo, o Resultado antes do conteudo das abas. */}
      {tech ? (
        <Tabs label={L.tabsLabel} tabs={tabs} lead={strip} between={result} />
      ) : (
        <>
          {strip}
          {result}
        </>
      )}
      <Models c={c} tech={tech} purityName={purityName} />
      {/* Modo simples: sem as abas (IC, sementes, diferencas pareadas); fica a figura simples,
          e o link para o modo tecnico. */}
      {tech ? null : (
        <Panel id="cmp-purity" title={purityName}>
          <p className={styles.muted}>{c.fixed_point.text_simple}</p>
          <Scroller label={L.purityRegion(purityName)}>
            <MplFigure id="pureza-sistemas-simples" figures={figures} />
          </Scroller>
          <Link className={o.techLink} href={techHref} aria-label={overviewLabels.techLinkAria}>
            {overviewLabels.techLink}
          </Link>
        </Panel>
      )}
    </div>
  );
}

function Missing({ c }: { c: Unavailable }) {
  const L = useLabels().compareLabels;
  return (
    <Panel id="cmp-unavailable" title={L.unavailable}>
      <p className={styles.muted}>{L.unavailableHint}</p>
      {c.error_text ? (
        <p className={styles.callout} role="status">
          {c.error_text}
        </p>
      ) : null}
    </Panel>
  );
}

type Props = { meta: Meta; compare: Compare; figures: Figures };

function Body({ props, state }: { props: Props; state: UiState }) {
  const { compare, figures, meta } = props;
  const techHref = withState(compareHref, { ...state, tech: true }, meta.release);
  const simpleHref = withState(compareHref, { ...state, tech: false }, meta.release);
  return compare.status === "ok" ? (
    <Available
      c={compare}
      figures={figures}
      tech={state.tech}
      techHref={techHref}
      simpleHref={simpleHref}
      purityName={meta.purity_names.fixed_test}
    />
  ) : (
    <Missing c={compare} />
  );
}

function WithUrlState(props: Props) {
  return <Body props={props} state={readState(useSearchParams(), props.meta)} />;
}

export function CompareView(props: Props) {
  return (
    <Suspense fallback={<Body props={props} state={props.meta.default_state} />}>
      <WithUrlState {...props} />
    </Suspense>
  );
}
