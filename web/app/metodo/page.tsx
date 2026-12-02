import Link from "next/link";
import { Fragment } from "react";
import { Kpi } from "@/components/kit/Kpi";
import { MethodView, SimpleNotice, TechOnly } from "@/components/pages/MethodView";
import { PageHeader } from "@/components/shell/PageHeader";
import { labelsFor, type Labels } from "@/content";
import { glossaryHref } from "@/content/labels";
import { loadPage } from "@/lib/data";
import { Bilingual } from "@/lib/lang";
import { langHref, type Lang } from "@/lib/ui-state";
import type { Cls, Method, Num } from "@/lib/schema";
import styles from "@/components/pages/method.module.css";

const FACT_KEYS = [
  "n_test",
  "n_pixels",
  "prior_qso",
  "min_objects",
  "min_pixels",
  "n_boot",
  "completeness",
] as const satisfies readonly (keyof Method["facts"])[];

const CLASS_KEYS = ["STAR", "GALAXY", "QSO"] as const satisfies readonly Cls[];

function isHttps(url: string): boolean {
  try {
    return new URL(url).protocol === "https:";
  } catch {
    return false;
  }
}

type Text = Labels["methodLabels"];

const shown = (n: Num, text: Text): string => (n.value === null ? text.notAvailable : n.text);

// Fatos sem IC nem n proprio: a procedencia e o tipo do fato (contagem ou parametro).
const SIMPLE_FACT_KEYS: ReadonlyArray<(typeof FACT_KEYS)[number]> = ["n_test", "n_pixels"];

function factSub(key: (typeof FACT_KEYS)[number], text: Text): string {
  return SIMPLE_FACT_KEYS.includes(key) ? text.factCount : text.factFixed;
}

function screen(lang: Lang) {
  const meta = loadPage("meta", lang);
  const method = loadPage("method", lang);
  const { methodLabels: text, pages } = labelsFor(lang);
  const labels = pages.method;
  const links = method.links.filter((link) => isHttps(link.url));

  return (
    <div className={styles.page}>
      <PageHeader
        eyebrow={labels.eyebrow}
        title={labels.title}
        lead={method.lead}
        showStateChip
        meta={meta}
      />

      <section className={styles.panel} aria-labelledby="como">
        <h2 id="como" className={styles.panelTitle}>
          {text.how}
        </h2>
        <p>{method.method_text}</p>
        <p className={styles.muted}>{method.mix_text}</p>
        <SimpleNotice meta={meta} text={method.simple} />
      </section>

      <section className={styles.panel} aria-labelledby="fatos">
        <h2 id="fatos" className={styles.panelTitle}>
          {text.factsTitle}
        </h2>
        <div className={styles.kpis}>
          {FACT_KEYS.map((key) => {
            const kpi = (
              <Kpi label={text.facts[key]} text={shown(method.facts[key], text)} sub={factSub(key, text)} compact />
            );
            // Modo simples: so as contagens; os parametros fixos (prior, piso, bootstrap) sao tecnicos.
            return SIMPLE_FACT_KEYS.includes(key) ? (
              <Fragment key={key}>{kpi}</Fragment>
            ) : (
              <TechOnly key={key} meta={meta}>
                {kpi}
              </TechOnly>
            );
          })}
        </div>
      </section>

      <section className={styles.panel} aria-labelledby="mistura">
        <h2 id="mistura" className={styles.panelTitle}>
          {text.mixTitle}
        </h2>
        <div className={styles.kpis}>
          {CLASS_KEYS.map((cls) => (
            <Kpi
              key={cls}
              label={text.classes[cls]}
              text={shown(method.mix[cls], text)}
              sub={`${text.facts.n_test}: ${shown(method.facts.n_test, text)}`}
            />
          ))}
        </div>
      </section>

      {method.three_limits.length > 0 ? (
        <TechOnly meta={meta}>
          <section className={styles.panel} aria-labelledby="tres-limites">
            <h2 id="tres-limites" className={styles.panelTitle}>
              {text.limits}
            </h2>
            <ul className={styles.list}>
              {method.three_limits.map((item, i) => (
                <li key={`${i}-${item}`}>{item}</li>
              ))}
            </ul>
          </section>
        </TechOnly>
      ) : null}

      <TechOnly meta={meta}>
        <MethodView
          meta={meta}
          technical={{
            reading: method.reading,
            usage: method.usage,
            rule_lines: method.rule_lines,
            limitations: method.limitations,
          }}
        />
      </TechOnly>

      <section className={styles.panel} aria-labelledby="glossario">
        <h2 id="glossario" className={styles.panelTitle}>
          {text.glossary}
        </h2>
        <p>
          {text.glossaryLead} <Link href={langHref(glossaryHref, lang)}>{text.glossaryLink}</Link>.
        </p>
      </section>

      {links.length > 0 ? (
        <section className={styles.panel} aria-labelledby="links">
          <h2 id="links" className={styles.panelTitle}>
            {text.links}
          </h2>
          <ul className={styles.links}>
            {links.map((link) => (
              <li key={link.url} className={styles.linkItem}>
                <a className={styles.link} href={link.url} target="_blank" rel="noopener noreferrer">
                  {link.label}
                </a>
                <TechOnly meta={meta}>
                  <span className={styles.muted}>{link.note}</span>
                </TechOnly>
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      {/* As fontes nomeiam os priors (P1-P3): so no modo tecnico. */}
      <TechOnly meta={meta}>
        <section className={styles.panel} aria-labelledby="fontes">
          <h2 id="fontes" className={styles.panelTitle}>
            {text.sources}
          </h2>
          <ul className={styles.list}>
            {method.sources.map((source) => (
              <li key={source}>{source}</li>
            ))}
          </ul>
        </section>
      </TechOnly>
    </div>
  );
}

export default function MethodPage() {
  return <Bilingual en={screen("en")} pt={screen("pt")} />;
}
