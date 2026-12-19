"""Addresses of browsers TinySearch connects to rather than launches.

Two settings name such a browser: ``browser_url`` (the main browser, in place
of TinySearch's own Chromium) and ``browser_fallback_url`` (a second browser
for pages that need the next step, see fetch_escalation). Each address speaks
one of two protocols, named by a prefix on its scheme:

- ``cdp+http://``, ``cdp+https://``, ``cdp+ws://``, ``cdp+wss://``: the Chrome
  DevTools Protocol, served by Chromium-based browsers.
- ``playwright+ws://``, ``playwright+wss://``: Playwright's own protocol, as
  served by ``playwright launch-server`` for Chromium or Firefox.

An address without a prefix keeps the protocol its setting has always used:
CDP for ``browser_url``, Playwright for ``browser_fallback_url``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

Protocol = Literal["cdp", "playwright"]

_SCHEMES: dict[Protocol, frozenset[str]] = {
    "cdp": frozenset({"http", "https", "ws", "wss"}),
    "playwright": frozenset({"ws", "wss"}),
}


@dataclass(frozen=True)
class BrowserEndpoint:
    protocol: Protocol
    url: str
    """The address to connect to, without the protocol prefix."""

    def display(self) -> str:
        """Scheme, host and port only: the path or query may carry a token."""
        return display_endpoint(self.url)


def parse_browser_endpoint(
    raw: str | None, *, setting: str, default_protocol: Protocol
) -> BrowserEndpoint | None:
    """The endpoint a setting names, or None when it is empty.

    Raises ValueError naming ``setting`` when the address is not one of the
    forms above.
    """
    text = str(raw or "").strip()
    if not text:
        return None
    protocol: Protocol = default_protocol
    url = text
    scheme, sep, rest = text.partition("://")
    if sep and "+" in scheme:
        prefix, _, inner_scheme = scheme.partition("+")
        if prefix.lower() not in _SCHEMES:
            raise ValueError(
                f"tinysearch config {setting} protocol prefix must be cdp+ or playwright+"
            )
        protocol = prefix.lower()  # type: ignore[assignment]
        url = f"{inner_scheme}://{rest}"
    parsed = urlsplit(url)
    allowed = _SCHEMES[protocol]
    if parsed.scheme.lower() not in allowed:
        raise ValueError(
            f"tinysearch config {setting} with the {protocol} protocol must use "
            + ", ".join(sorted(allowed))
        )
    if not parsed.hostname:
        raise ValueError(f"tinysearch config {setting} must include a hostname")
    return BrowserEndpoint(protocol=protocol, url=url)


def main_browser_endpoint(config: Any) -> BrowserEndpoint | None:
    """The configured ``browser_url``, or None for TinySearch's own Chromium."""
    return parse_browser_endpoint(
        config.get("browser_url"), setting="browser_url", default_protocol="cdp"
    )


def fallback_browser_endpoint(config: Any) -> BrowserEndpoint | None:
    """The configured ``browser_fallback_url``, or None when there is none."""
    return parse_browser_endpoint(
        config.get("browser_fallback_url"),
        setting="browser_fallback_url",
        default_protocol="playwright",
    )


def display_endpoint(url: str) -> str:
    """Scheme, host and port of an address, for messages and logs."""
    parsed = urlsplit(url)
    host = parsed.hostname or "unknown-host"
    if ":" in host:
        host = f"[{host}]"
    try:
        port = f":{parsed.port}" if parsed.port is not None else ""
    except ValueError:
        port = ""
    return f"{parsed.scheme}://{host}{port}"


async def connect(playwright: Any, endpoint: BrowserEndpoint, *, timeout_ms: float) -> Any:
    """Connect an async Playwright to ``endpoint``; the browser stays the remote side's."""
    if endpoint.protocol == "cdp":
        return await playwright.chromium.connect_over_cdp(endpoint.url, timeout=timeout_ms)
    # A browser served over Playwright's protocol answers to any engine name,
    # so the remote side may run Chromium or Firefox.
    return await playwright.chromium.connect(endpoint.url, timeout=timeout_ms)


def connect_sync(playwright: Any, endpoint: BrowserEndpoint, *, timeout_ms: float) -> Any:
    """``connect`` for Playwright's sync API (used by ``tinysearch doctor``)."""
    if endpoint.protocol == "cdp":
        return playwright.chromium.connect_over_cdp(endpoint.url, timeout=timeout_ms)
    return playwright.chromium.connect(endpoint.url, timeout=timeout_ms)
