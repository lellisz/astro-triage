"""Language of the exported texts and numbers: Portuguese (default) or English.

The site is bilingual (owner's decision of 2026-12-02). Portuguese is the default here, so
every existing caller keeps its output; the web exporter builds a second set of pages inside
``use("en")``. Texts are chosen at call time with ``tr(pt, en)``: never bind its result to a
module-level constant, which would freeze the language of the import.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final, TypeVar

PT: Final = "pt"
EN: Final = "en"
LANGS: Final = (PT, EN)

_LANG: ContextVar[str] = ContextVar("astro_triage_lang", default=PT)
T = TypeVar("T")


def current() -> str:
    return _LANG.get()


@contextmanager
def use(lang: str) -> Iterator[None]:
    """Run a block in ``lang``; the previous language comes back even on error."""
    if lang not in LANGS:
        raise ValueError(f"idioma desconhecido: {lang}")
    token = _LANG.set(lang)
    try:
        yield
    finally:
        _LANG.reset(token)


def tr(pt: T, en: T) -> T:
    """``en`` inside ``use("en")``, else ``pt``."""
    return en if _LANG.get() == EN else pt
