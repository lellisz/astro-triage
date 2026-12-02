"use client";

import { useSearchParams } from "next/navigation";
import { Suspense, type ReactNode } from "react";
import { Details } from "@/components/kit/Details";
import { useLabels } from "@/lib/lang";
import type { Meta, Method } from "@/lib/schema";
import { readState } from "@/lib/ui-state";
import styles from "./method.module.css";

export type TechnicalMethod = Pick<Method, "reading" | "usage" | "rule_lines" | "limitations">;

type Props = { meta: Meta; technical: TechnicalMethod };

type DisclosureProps = { id: string; title: string; open: boolean; children: ReactNode };

function Disclosure({ id, title, open, children }: DisclosureProps) {
  return (
    <Details summary={title} open={open} id={id}>
      {children}
    </Details>
  );
}

function Items({ items }: { items: string[] }) {
  return (
    <ul className={styles.list}>
      {items.map((item, i) => (
        <li key={`${i}-${item}`}>{item}</li>
      ))}
    </ul>
  );
}

function Technical({ technical, open }: { technical: TechnicalMethod; open: boolean }) {
  const text = useLabels().methodLabels;
  const { reading, usage, rule_lines: rules, limitations } = technical;
  // Um bloco "Texto original" por secao, com todos os originais: um por item repetia o titulo.
  const originals = limitations.filter((l) => l.original !== l.text).map((l) => l.original);
  return (
    <section className={styles.panel} aria-labelledby="detalhes">
      <h2 id="detalhes" className={styles.panelTitle}>
        {text.details}
      </h2>
      {reading.length > 0 ? (
        <Disclosure id="leitura" title={text.reading} open={open}>
          <Items items={reading} />
        </Disclosure>
      ) : null}
      {usage.length > 0 ? (
        <Disclosure id="uso" title={text.usage} open={open}>
          <Items items={usage} />
        </Disclosure>
      ) : null}
      {rules.length > 0 ? (
        <Disclosure id="regras" title={text.rules} open={open}>
          <Items items={rules} />
        </Disclosure>
      ) : null}
      {limitations.length > 0 ? (
        <Disclosure id="limitacoes" title={text.limitations} open={open}>
          <Items items={limitations.map((item) => item.text)} />
          {originals.length > 0 ? (
            <Details summary={text.original} className={styles.nested}>
              <ul className={`${styles.list} ${styles.muted}`}>
                {originals.map((item, i) => (
                  <li key={`${i}-${item}`}>{item}</li>
                ))}
              </ul>
            </Details>
          ) : null}
        </Disclosure>
      ) : null}
    </section>
  );
}

// A frase do modo simples so vale fora do modo tecnico (como no Streamlit). O
// estado vem da URL, entao o filtro e feito aqui, no cliente.
function SimpleNoticeWithState({ meta, text: notice }: { meta: Meta; text: string }) {
  const params = useSearchParams();
  return readState(params, meta).tech ? null : <p className={styles.notice}>{notice}</p>;
}

export function SimpleNotice({ meta, text: notice }: { meta: Meta; text: string }) {
  return (
    <Suspense
      fallback={meta.default_state.tech ? null : <p className={styles.notice}>{notice}</p>}
    >
      <SimpleNoticeWithState meta={meta} text={notice} />
    </Suspense>
  );
}

function TechOnlyWithState({ meta, children }: { meta: Meta; children: ReactNode }) {
  return readState(useSearchParams(), meta).tech ? <>{children}</> : null;
}

// Modo simples (D-06, D-14): fichas de parametros, limites em ingles, detalhes tecnicos
// (com o "Texto original") e notas que nomeiam os priors so aparecem no modo tecnico.
// O modo tecnico e decidido no navegador e exige JavaScript (decisao do owner, 2026-12-01).
export function TechOnly({ meta, children }: { meta: Meta; children: ReactNode }) {
  return (
    <Suspense fallback={meta.default_state.tech ? <>{children}</> : null}>
      <TechOnlyWithState meta={meta}>{children}</TechOnlyWithState>
    </Suspense>
  );
}

function WithState({ meta, technical }: Props) {
  const params = useSearchParams();
  return <Technical technical={technical} open={readState(params, meta).tech} />;
}

export function MethodView({ meta, technical }: Props) {
  return (
    <Suspense fallback={<Technical technical={technical} open={meta.default_state.tech} />}>
      <WithState meta={meta} technical={technical} />
    </Suspense>
  );
}
