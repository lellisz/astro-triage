"use client";

// Idioma da arvore. A pagina exportada traz as duas versoes prontas e so uma vai para o DOM
// (os SVGs dos dois idiomas repetem ids internos).
import { useSearchParams } from "next/navigation";
import { createContext, Suspense, useContext, type ReactNode } from "react";
import { labelsFor } from "@/content";
import { formatters } from "./fmt";
import { langOf, type Lang } from "./ui-state";

// O padrao so vale para componente renderizado sozinho; no site todo componente esta sob um provider.
const LangContext = createContext<Lang>("pt");

export const LangProvider = LangContext.Provider;
export const useLang = (): Lang => useContext(LangContext);
export const useLabels = () => labelsFor(useLang());
export const useFmt = () => formatters(useLang());

type Both = { en: ReactNode; pt: ReactNode };

function FromUrl({ en, pt }: Both) {
  const lang = langOf(useSearchParams());
  return <LangProvider value={lang}>{lang === "pt" ? pt : en}</LangProvider>;
}

export function Bilingual({ en, pt }: Both) {
  return (
    <Suspense fallback={<LangProvider value="pt">{pt}</LangProvider>}>
      <FromUrl en={en} pt={pt} />
    </Suspense>
  );
}
