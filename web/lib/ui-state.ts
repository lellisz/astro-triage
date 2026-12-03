import type { Meta, Prior, Rule } from "./schema";

export type Lang = "en" | "pt";

// lang so existe quando e "en": portugues e o padrao e as URLs sem o parametro nao mudam.
export type UiState = { rule: Rule; prior: Prior; tech: boolean; lang?: "en" };

export const HTML_LANG: Record<Lang, string> = { en: "en", pt: "pt-BR" };

export function langOf(params: URLSearchParams): Lang {
  return params.get("lang") === "en" ? "en" : "pt";
}

export function langHref(href: string, lang: Lang): string {
  return lang === "en" ? `${href}?lang=en` : href;
}

export function readState(params: URLSearchParams, meta: Meta): UiState {
  const tech = params.get("tecnico") === "1";
  // Decisao do owner (2026-11-27): o modo simples nao tem seletor de regra e prior, entao sempre
  // mostra a condicao padrao; a escolha feita no modo tecnico nao vaza para o simples.
  const found = tech
    ? meta.states.find((s) => s.rule === params.get("regra") && s.prior === params.get("prior"))
    : undefined;
  const { rule, prior } = found ?? meta.default_state;
  return langOf(params) === "en" ? { rule, prior, tech, lang: "en" } : { rule, prior, tech };
}

// release e apenas eco de leitura: readState nunca o le.
export function withState(href: string, s: UiState, release: string): string {
  const hashAt = href.indexOf("#");
  const hash = hashAt === -1 ? "" : href.slice(hashAt);
  const beforeHash = hashAt === -1 ? href : href.slice(0, hashAt);
  const queryAt = beforeHash.indexOf("?");
  const base = queryAt === -1 ? beforeHash : beforeHash.slice(0, queryAt);
  const query = new URLSearchParams(queryAt === -1 ? "" : beforeHash.slice(queryAt + 1));
  query.set("regra", s.rule);
  query.set("prior", s.prior);
  query.set("tecnico", s.tech ? "1" : "0");
  query.set("release", release);
  if (s.lang === "en") query.set("lang", "en");
  else query.delete("lang");
  return `${base}?${query.toString()}${hash}`;
}
