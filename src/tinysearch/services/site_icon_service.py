"""Site icons for the pages a result names, for a client to show beside its links.

With ``site_icons`` on, search, scrape_urls and the browser tools return each
site's icon in the result's ``_meta`` (``tinysearch/site_icons``), keyed by
host. It is for the person reading the links, never for the model: a client
that does not know the key ignores it.

An icon is fetched once per host and kept (a found one for a day, a site
without one for an hour). Each fetch goes through the same checks as a plain
page fetch: every redirect hop through ``assert_url_is_fetchable``, the
configured proxies, a size cap. Only bytes that are an image, by their own
first bytes, are returned.

A result never waits for an icon. scrape_urls and browser_navigate start
fetching the icons of the pages they were asked for as they begin, so they
are usually ready by the time the pages are; a result carries what is ready
and leaves the rest to finish for the next result that names the site.
"""

from __future__ import annotations

import asyncio
import base64
import re
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from tinysearch.services.http_fetch_service import _next_proxy_url, _user_agent
from tinysearch.services.url_safety_service import assert_url_is_fetchable

META_KEY = "tinysearch/site_icons"
ICON_MAX_BYTES = 64 * 1024
PAGE_MAX_BYTES = 512 * 1024
FETCH_TIMEOUT_SECONDS = 4.0
MAX_REDIRECTS = 3
MAX_HOSTS = 24
FOUND_TTL_SECONDS = 24 * 3600.0
MISSING_TTL_SECONDS = 3600.0
CACHE_SIZE = 1000
_CONCURRENCY = 8


def icon_host(url: str) -> str:
    """The host an icon is kept under: lowercase, without a leading ``www.``."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return ""
    if parsed.scheme not in ("http", "https"):
        return ""
    host = (parsed.hostname or "").lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def image_type(data: bytes) -> str | None:
    """What the bytes are, from their first bytes, never the server's word."""
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\x00\x00\x01\x00"):
        return "image/x-icon"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    head = data[:512].decode("utf-8", "ignore").lstrip("﻿").lstrip()
    if re.match(r"(<\?xml[^>]*>\s*)?(<!--.*?-->\s*)*<svg[\s>]", head, re.I | re.S):
        return "image/svg+xml"
    return None


class _IconLinks(HTMLParser):
    """The icons a page's head points at, scored: icon over shortcut icon over apple-touch-icon."""

    def __init__(self) -> None:
        super().__init__()
        self.found: list[tuple[float, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "link":
            return
        values = {name.lower(): (value or "") for name, value in attrs}
        rel = values.get("rel", "").lower().split()
        href = values.get("href", "").strip()
        if not href or "mask-icon" in rel:
            return
        if "icon" in rel:
            score = 2.0 if "shortcut" in rel else 3.0
        elif "apple-touch-icon" in rel or "apple-touch-icon-precomposed" in rel:
            score = 1.0
        else:
            return
        sizes, kind = values.get("sizes", ""), values.get("type", "")
        if re.search(r"\b(16x16|32x32|48x48)\b", sizes) or "png" in kind or re.search(r"\.png(\?|$)", href, re.I):
            score += 0.5
        self.found.append((score, href))


def icon_links(html: str, base_url: str) -> list[str]:
    """The icon URLs a page links to, best first."""
    parser = _IconLinks()
    try:
        parser.feed(html)
    except Exception:  # noqa: BLE001 - a broken page just has no links
        pass
    ordered = sorted(parser.found, key=lambda item: -item[0])
    return [urljoin(base_url, href) for _score, href in ordered]


async def _get(url: str, config: Mapping[str, Any], *, limit: int, accept: str,
               transport: httpx.AsyncBaseTransport | None = None) -> tuple[int, str, bytes]:
    """One checked GET: every hop through the URL-safety check, the body capped at ``limit``."""
    blocked = list(config.get("blocked_domains") or [])
    current = url
    for _hop in range(MAX_REDIRECTS + 1):
        current = await asyncio.to_thread(assert_url_is_fetchable, current, blocked)
        options: dict[str, Any] = {
            "follow_redirects": False,
            "timeout": FETCH_TIMEOUT_SECONDS,
            "headers": {"User-Agent": _user_agent(), "Accept": accept},
        }
        if transport is not None:
            options["transport"] = transport
        else:
            proxy = _next_proxy_url(config, current)
            if proxy:
                options["proxy"] = proxy
        async with httpx.AsyncClient(**options) as client:
            async with client.stream("GET", current) as response:
                location = response.headers.get("location")
                if response.is_redirect and location:
                    current = urljoin(current, location)
                    continue
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > limit:
                        raise ValueError("too large")
                return response.status_code, str(response.url), bytes(body)
    raise ValueError("too many redirects")


def _data_url(url: str) -> bytes | None:
    match = re.match(r"data:([^;,]*)(;base64)?,(.*)", url, re.S)
    if not match:
        return None
    try:
        if match.group(2):
            return base64.b64decode(match.group(3), validate=False)
        from urllib.parse import unquote_to_bytes

        return unquote_to_bytes(match.group(3))
    except ValueError:
        return None


async def _icon_at(url: str, config: Mapping[str, Any], transport: httpx.AsyncBaseTransport | None) -> dict[str, str] | None:
    if url.startswith("data:"):
        data = _data_url(url)
    else:
        try:
            status, _final, data = await _get(url, config, limit=ICON_MAX_BYTES, accept="image/*", transport=transport)
        except Exception:  # noqa: BLE001 - no icon there
            return None
        if status != 200:
            return None
    if not data or len(data) > ICON_MAX_BYTES:
        return None
    mime = image_type(data)
    return {"mimeType": mime, "data": base64.b64encode(data).decode("ascii")} if mime else None


async def find_icon(host: str, config: Mapping[str, Any], *,
                    transport: httpx.AsyncBaseTransport | None = None) -> dict[str, str] | None:
    """The site's icon: /favicon.ico, else what its front page links to (on the bare host, then www.)."""
    for name in (host, f"www.{host}"):
        root = f"https://{name}/"
        icon = await _icon_at(urljoin(root, "/favicon.ico"), config, transport)
        if icon:
            return icon
        try:
            status, final_url, body = await _get(root, config, limit=PAGE_MAX_BYTES, accept="text/html", transport=transport)
        except Exception:  # noqa: BLE001 - try the next name
            continue
        if status != 200:
            continue
        for link in icon_links(body.decode("utf-8", "ignore"), final_url)[:3]:
            icon = await _icon_at(link, config, transport)
            if icon:
                return icon
    return None


class SiteIcons:
    """Icons by host, fetched once and kept; asks for the same host at once share one fetch."""

    def __init__(self, find=find_icon, clock=time.monotonic) -> None:
        self._find = find
        self._clock = clock
        self._kept: OrderedDict[str, tuple[float, dict[str, str] | None]] = OrderedDict()
        self._pending: dict[str, asyncio.Task] = {}
        self._limit = asyncio.Semaphore(_CONCURRENCY)

    def _cached(self, host: str) -> tuple[bool, dict[str, str] | None]:
        kept = self._kept.get(host)
        if kept is None:
            return False, None
        at, icon = kept
        if self._clock() - at > (FOUND_TTL_SECONDS if icon else MISSING_TTL_SECONDS):
            del self._kept[host]
            return False, None
        return True, icon

    async def _fetch(self, host: str, config: Mapping[str, Any]) -> dict[str, str] | None:
        async with self._limit:
            try:
                icon = await self._find(host, config)
            except Exception:  # noqa: BLE001 - a site without an icon is not an error
                icon = None
        self._kept[host] = (self._clock(), icon)
        self._kept.move_to_end(host)
        while len(self._kept) > CACHE_SIZE:
            self._kept.popitem(last=False)
        return icon

    def prefetch(self, urls: Iterable[str], config: Mapping[str, Any]) -> list[str]:
        """Start fetching these pages' sites' icons, without waiting; returns the hosts."""
        hosts: list[str] = []
        for url in urls:
            host = icon_host(url)
            if host and host not in hosts:
                hosts.append(host)
        hosts = hosts[:MAX_HOSTS]
        for host in hosts:
            known, _icon = self._cached(host)
            if known or host in self._pending:
                continue
            task = asyncio.create_task(self._fetch(host, config))
            self._pending[host] = task
            task.add_done_callback(lambda _t, h=host: self._pending.pop(h, None))
        return hosts

    def icons(self, urls: Iterable[str], config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
        """The icons ready now for these pages' sites, by host; the rest start fetching for next time."""
        found: dict[str, dict[str, str]] = {}
        for host in self.prefetch(urls, config):
            known, icon = self._cached(host)
            if known and icon:
                found[host] = icon
        return found


_shared: SiteIcons | None = None


def shared() -> SiteIcons:
    global _shared
    if _shared is None:
        _shared = SiteIcons()
    return _shared


def prefetch_site_icons(urls: Iterable[str], config: Mapping[str, Any]) -> None:
    """At the start of a call: begin fetching the icons it will name, alongside its own work."""
    if config.get("site_icons"):
        shared().prefetch(urls, config)


def site_icons_meta(urls: Iterable[str], config: Mapping[str, Any]) -> dict[str, Any] | None:
    """The ``_meta`` to add to a result, or None when site_icons is off or none is ready."""
    if not config.get("site_icons"):
        return None
    icons = shared().icons(urls, config)
    return {META_KEY: icons} if icons else None
