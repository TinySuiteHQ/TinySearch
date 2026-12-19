"""When reading a page moves on to the next step of the fetch path.

``scrape_urls`` reads a page in steps, each tried only when the one before
did not give a readable page: a plain HTTP fetch (``scrape_http_first``), the
main browser, the fallback browser (``browser_fallback_url``) and the fallback
fetcher (``scrape_fallback_fetcher_url``). One rule decides every move between
the browser steps and beyond: the page answered one of ESCALATION_STATUSES,
or it has fewer visible words than ``scrape_fallback_min_words``.

The browser tools use the status half only: a ``browser_navigate`` that gets
one of these statuses moves its session to the fallback browser.
"""

from __future__ import annotations

import re
from typing import Any

# Forbidden, too many requests, temporarily unavailable: answers after which
# another step may still read the page, unlike "not found" (404) or "gone" (410).
ESCALATION_STATUSES = frozenset({403, 429, 503})
# Not found and gone: the answer about the page, however short. No step moves on.
FINAL_STATUSES = frozenset({404, 410})


def page_status(page: dict[str, Any]) -> int | None:
    metadata = page.get("metadata") or {}
    try:
        return int(metadata.get("status"))
    except (TypeError, ValueError):
        return None


# Page text is an accessibility outline ("- heading "Title" [level=1]",
# "- paragraph: text", "- /url: /path"). Its role prefixes, attribute markers,
# and property lines are structure, not words a reader sees.
_OUTLINE_PROPERTY_LINE_RE = re.compile(r"^\s*-\s+/\w+:.*$", re.MULTILINE)
_OUTLINE_ROLE_PREFIX_RE = re.compile(r"^\s*-\s+[a-z]+\b:?", re.MULTILINE)
_OUTLINE_ATTRIBUTE_RE = re.compile(r"\[[a-z-]+(?:=[^\]]*)?\]")
_WORD_RE = re.compile(r"[^\W_]+")


def visible_word_count(text: str) -> int:
    """Count the words a reader would see, ignoring outline markup."""
    text = _OUTLINE_PROPERTY_LINE_RE.sub(" ", text)
    text = _OUTLINE_ROLE_PREFIX_RE.sub(" ", text)
    text = _OUTLINE_ATTRIBUTE_RE.sub(" ", text)
    return len(_WORD_RE.findall(text))


def page_needs_next_step(page: dict[str, Any], *, min_words: int = 0) -> bool:
    """True when the page answered an escalation status or has too little text.

    `min_words` = 0 accepts any non-empty page; a positive value also treats
    pages with fewer visible words as not yet read (e.g. a short holding page
    shown before the real content).
    """
    status = page_status(page)
    if status in ESCALATION_STATUSES:
        return True
    if status in FINAL_STATUSES:
        return False
    text = str(page.get("markdown_raw") or "")
    if not text.strip():
        return True
    return min_words > 0 and visible_word_count(text) < min_words
