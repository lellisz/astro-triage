"use client";

import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, type ReactNode } from "react";
import { LangProvider, useLabels } from "@/lib/lang";
import type { Meta } from "@/lib/schema";
import { HTML_LANG, langOf, type Lang } from "@/lib/ui-state";
import { LangButton } from "./LangButton";
import { StateControls } from "./StateControls";
import { TopNav } from "./TopNav";
import styles from "./Shell.module.css";

// meta e a versao PT; metaEn, a de <release>/en/.
type Props = { meta: Meta; metaEn?: Meta; children: ReactNode; hideRuleAndPrior?: boolean };

function Frame({ meta, children, hideRuleAndPrior }: Omit<Props, "metaEn">) {
  const { acessibilidade, footer, siteName, siteTagline } = useLabels();
  return (
    <div className={styles.app}>
      <a className={styles.skip} href="#conteudo">
        {acessibilidade.skipToContent}
      </a>
      <header className={styles.topbar}>
        <div className={styles.brand}>
          <span className={styles.name}>{siteName}</span>
          <span className={styles.tagline}>{siteTagline}</span>
        </div>
        <TopNav meta={meta} />
        <LangButton />
      </header>
      <StateControls meta={meta} hideRuleAndPrior={hideRuleAndPrior} />
      <main id="conteudo" className={styles.main}>
        {children}
      </main>
      <footer className={styles.footer}>
        <span>
          {footer.release}: {meta.release}
        </span>
        <span>{footer.note}</span>
      </footer>
    </div>
  );
}

function InLang({ lang, meta, metaEn = meta, ...rest }: Props & { lang: Lang }) {
  return (
    <LangProvider value={lang}>
      <Frame meta={lang === "pt" ? meta : metaEn} {...rest} />
    </LangProvider>
  );
}

function FromUrl(props: Props) {
  const lang = langOf(useSearchParams());
  // O <html> sai do build em portugues; o idioma da URL so e conhecido no navegador.
  useEffect(() => {
    document.documentElement.lang = HTML_LANG[lang];
  }, [lang]);
  return <InLang lang={lang} {...props} />;
}

export function Shell(props: Props) {
  return (
    <Suspense fallback={<InLang lang="pt" {...props} />}>
      <FromUrl {...props} />
    </Suspense>
  );
}
