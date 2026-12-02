"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { chartsHref, compareHref, glossaryHref, skyHref } from "@/content/labels";
import { useLabels } from "@/lib/lang";
import type { Meta, Prior, Rule } from "@/lib/schema";
import { readState, withState, type UiState } from "@/lib/ui-state";
import styles from "./StateControls.module.css";

type Props = { meta: Meta; hideRuleAndPrior?: boolean };

function trimSlash(path: string): string {
  return path.length > 1 ? path.replace(/\/+$/, "") : path;
}

function priorsFor(meta: Meta, rule: Rule): Prior[] {
  return meta.states.filter((s) => s.rule === rule).map((s) => s.prior);
}

function priorAfterRuleChange(meta: Meta, current: Prior, rule: Rule): Prior {
  const allowed = priorsFor(meta, rule);
  if (allowed.includes(current)) return current;
  return allowed.includes(meta.shipped_prior) ? meta.shipped_prior : (allowed[0] ?? current);
}

function Controls({
  meta,
  state,
  hideRuleAndPrior,
  onChange,
}: {
  meta: Meta;
  state: UiState;
  hideRuleAndPrior: boolean;
  onChange?: (next: UiState) => void;
}) {
  const { controls } = useLabels();
  const disabled = onChange === undefined;
  const rules = Object.keys(meta.rule_labels) as Rule[];
  const priors = priorsFor(meta, state.rule);
  const emit = (next: UiState) => onChange?.(next);

  return (
    <div className={styles.row}>
      {/* Modo simples: sem regra e prior; readState sempre devolve o default_state. */}
      {hideRuleAndPrior || !state.tech ? null : (
        <>
          <fieldset className={styles.group} disabled={disabled}>
            <legend className={styles.legend}>{controls.rule}</legend>
            {rules.map((rule) => (
              <label key={rule} className={styles.option}>
                <input
                  type="radio"
                  name="regra"
                  value={rule}
                  checked={state.rule === rule}
                  onChange={() =>
                    emit({
                      ...state,
                      rule,
                      prior: priorAfterRuleChange(meta, state.prior, rule),
                    })
                  }
                />
                <span>{meta.rule_labels[rule]}</span>
              </label>
            ))}
          </fieldset>
          <fieldset className={styles.group} disabled={disabled}>
            <legend className={styles.legend}>{controls.prior}</legend>
            {priors.map((prior) => (
              <label key={prior} className={styles.option}>
                <input
                  type="radio"
                  name="prior"
                  value={prior}
                  checked={state.prior === prior}
                  onChange={() => emit({ ...state, prior })}
                />
                <span>{prior}</span>
              </label>
            ))}
            {priors.length < 2 ? <span className={styles.hint}>{controls.priorFixed}</span> : null}
          </fieldset>
        </>
      )}
      <label className={styles.option}>
        <input
          type="checkbox"
          checked={state.tech}
          disabled={disabled}
          onChange={(event) => emit({ ...state, tech: event.target.checked })}
        />
        <span>{controls.tech}</span>
      </label>
    </div>
  );
}

function hidesRuleAndPrior(pathname: string, forced: boolean | undefined): boolean {
  if (forced !== undefined) return forced;
  const here = trimSlash(pathname);
  // O glossario nao depende de regra nem prior: os seletores nao teriam efeito ali.
  return [compareHref, chartsHref, skyHref, glossaryHref].some((href) => here === trimSlash(href));
}

function ControlsWithState({ meta, hideRuleAndPrior }: Props) {
  const params = useSearchParams();
  const pathname = usePathname();
  const router = useRouter();
  return (
    <Controls
      meta={meta}
      state={readState(params, meta)}
      hideRuleAndPrior={hidesRuleAndPrior(pathname, hideRuleAndPrior)}
      onChange={(next) => router.replace(withState(pathname, next, meta.release), { scroll: false })}
    />
  );
}

export function StateControls({ meta, hideRuleAndPrior }: Props) {
  const pathname = usePathname();
  const { acessibilidade, controls } = useLabels();
  // Comparacao nao usa regra e prior (como no Streamlit), e a barra inteira sai:
  // o modo tecnico dela e alcancado pelo link "Ver detalhes tecnicos" do modo simples.
  if (trimSlash(pathname) === trimSlash(compareHref)) return null;
  return (
    <section className={styles.bar} aria-label={acessibilidade.settingsRegion}>
      <h2 className={styles.title}>{controls.settings}</h2>
      <Suspense
        fallback={
          <Controls
            meta={meta}
            state={meta.default_state}
            hideRuleAndPrior={hidesRuleAndPrior(pathname, hideRuleAndPrior)}
          />
        }
      >
        <ControlsWithState meta={meta} hideRuleAndPrior={hideRuleAndPrior} />
      </Suspense>
    </section>
  );
}

function chipLabel(meta: Meta, state: UiState, techShort: string): string {
  const found = meta.states.find((s) => s.rule === state.rule && s.prior === state.prior);
  const base = found?.label ?? "";
  return state.tech ? `${base} · ${techShort}` : base;
}

// Modo simples (D-06): o rotulo do estado nomeia o prior (P1-P3), entao o chip some.
function Chip({ meta, state }: { meta: Meta; state: UiState }) {
  const { controls } = useLabels();
  return state.tech ? (
    <span className={styles.chip} aria-label={controls.currentState}>
      {chipLabel(meta, state, controls.techShort)}
    </span>
  ) : null;
}

function ChipWithState({ meta }: { meta: Meta }) {
  const params = useSearchParams();
  return <Chip meta={meta} state={readState(params, meta)} />;
}

export function StateChip({ meta }: { meta: Meta }) {
  return (
    <span className={styles.chipWrap}>
      <Suspense fallback={<Chip meta={meta} state={meta.default_state} />}>
        <ChipWithState meta={meta} />
      </Suspense>
    </span>
  );
}
