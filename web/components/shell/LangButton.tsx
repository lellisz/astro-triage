"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { useLabels, useLang } from "@/lib/lang";
import styles from "./Shell.module.css";

function Toggle({ onClick }: { onClick?: () => void }) {
  const { languageLabels: text } = useLabels();
  return (
    <button type="button" className={styles.lang} onClick={onClick} disabled={!onClick} aria-label={text.switchTo}>
      {text.other}
    </button>
  );
}

// Troca so o parametro lang; regra, prior e modo tecnico ficam como estao na URL.
function FromUrl() {
  const params = useSearchParams();
  const pathname = usePathname();
  const router = useRouter();
  const lang = useLang();

  const toggle = () => {
    const query = new URLSearchParams(params.toString());
    if (lang === "pt") query.delete("lang");
    else query.set("lang", "pt");
    const search = query.toString();
    router.replace(search ? `${pathname}?${search}` : pathname, { scroll: false });
  };

  return <Toggle onClick={toggle} />;
}

// O fallback poe o botao no HTML exportado.
export function LangButton() {
  return (
    <Suspense fallback={<Toggle />}>
      <FromUrl />
    </Suspense>
  );
}
