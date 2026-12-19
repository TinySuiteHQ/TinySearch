"""Optional second fetch path for pages the built-in browser could not read.

When the earlier steps of the fetch path leave a page that needs the next
step (see fetch_escalation), the scrape pipeline can ask an operator-run
fetch service for the page. TinySearch defines the contract; what runs behind it -- a separate
rendering service, a hosted fetch API, or anything else that speaks it -- is
the operator's choice.

Contract: ``POST <scrape_fallback_fetcher_url>`` with the JSON body
``{"url": "<page url>", "timeout_seconds": <float>}``. A 2xx answer carries
``{"html": "<page html>", "final_url"?: "<url after redirects>",
"status"?: <upstream HTTP status>}``. Any other answer is a failed fallback.

The returned HTML is rendered with JavaScript off and only its stylesheets
allowed to load (each checked like a page fetch), so the fetch service can
supply page content but never code that runs here.
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable
from typing import Any

from tinysearch.services.fetch_escalation import (
    ESCALATION_STATUSES,
    page_needs_next_step,
    page_status,  # noqa: F401 - kept importable from here
    visible_word_count,  # noqa: F401 - kept importable from here
)
from tinysearch.services.site_crawl_service import render_html_text


# The statuses and the rule moved to fetch_escalation; these names stay for callers.
FALLBACK_TRIGGER_STATUSES = ESCALATION_STATUSES
page_needs_fallback = page_needs_next_step

# A rendered page is a few MB at most; anything far beyond that is not one.
_MAX_FALLBACK_RESPONSE_BYTES = 20 * 1024 * 1024
# Headroom on top of the service's own deadline for the HTTP round trip.
_TRANSPORT_GRACE_SECONDS = 5.0

FallbackFetchFn = Callable[..., Awaitable[dict[str, Any]]]


class FallbackFetchError(Exception):
    """The fallback fetch service could not supply the page."""


def request_fallback_html(
    fetcher_url: str, url: str, timeout_seconds: float
) -> dict[str, Any]:
    """Blocking call to the fetch service; returns {html, final_url, status}."""
    body = json.dumps({"url": url, "timeout_seconds": timeout_seconds}).encode()
    request = urllib.request.Request(
        fetcher_url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(
            request, timeout=timeout_seconds + _TRANSPORT_GRACE_SECONDS
        ) as response:
            raw = response.read(_MAX_FALLBACK_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise FallbackFetchError(f"fallback fetcher answered HTTP {exc.code}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise FallbackFetchError(f"fallback fetcher unreachable: {exc}") from exc
    if len(raw) > _MAX_FALLBACK_RESPONSE_BYTES:
        raise FallbackFetchError("fallback fetcher response too large")
    try:
        answer = json.loads(raw)
    except ValueError as exc:
        raise FallbackFetchError("fallback fetcher returned invalid JSON") from exc
    if not isinstance(answer, dict) or not isinstance(answer.get("html"), str):
        raise FallbackFetchError("fallback fetcher response has no html string")

    final_url = answer.get("final_url")
    status = answer.get("status")
    return {
        "html": answer["html"],
        "final_url": final_url if isinstance(final_url, str) and final_url else url,
        "status": status if isinstance(status, int) else None,
    }


async def fetch_page_via_fallback(
    *,
    url: str,
    fetcher_url: str,
    timeout_seconds: float,
    crawler: Any | None = None,
) -> dict[str, Any]:
    """Fetch through the service, then extract text like a direct render."""
    answer = await asyncio.to_thread(
        request_fallback_html, fetcher_url, url, timeout_seconds
    )
    rendered = await render_html_text(answer["html"], crawler=crawler, url=answer["final_url"])
    return {
        "final_url": answer["final_url"],
        "html": answer["html"],
        "markdown_raw": str(rendered.get("markdown_raw") or ""),
        "metadata": {"title": rendered.get("title") or "", "status": answer["status"]},
    }
