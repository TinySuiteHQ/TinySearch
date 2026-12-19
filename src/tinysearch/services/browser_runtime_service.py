"""Shared Playwright runtime and browser-context configuration."""

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import sys
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from tinysearch.paths import private_file
from tinysearch.services.browser_endpoint import (
    connect,
    display_endpoint,
    fallback_browser_endpoint,
    main_browser_endpoint,
)
from tinysearch.services.fetch_escalation import ESCALATION_STATUSES

# Connection.cleanup() (playwright._impl._connection) cancels its internal
# `_init_task` without awaiting or clearing the reference, so the Task (and
# the TargetClosedError future it captured) survive until a later garbage
# collection pass. Python's C-accelerated Task/Future __del__ writes that
# warning straight to sys.stderr rather than through asyncio's exception
# handler (confirmed: neither a loop exception handler nor a patched
# `call_exception_handler` ever sees it), so it can't be filtered any other
# way. It's cosmetic -- results are correct whenever it fires -- and
# internal to the `playwright` package; match on its exact, stable markers
# so nothing else written to stderr is ever affected.
_BENIGN_STDERR_MARKERS = (
    ("Task was destroyed but it is pending!", "Connection.run"),
    ("Future exception was never retrieved", "TargetClosedError"),
)
_shutdown_noise_filter_installed = False


class _StderrNoiseFilter:
    def __init__(self, target: Any) -> None:
        self._target = target

    def write(self, data: str) -> int:
        for markers in _BENIGN_STDERR_MARKERS:
            if all(marker in data for marker in markers):
                return len(data)
        return self._target.write(data)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


def _ensure_shutdown_noise_filtered() -> None:
    global _shutdown_noise_filter_installed
    if _shutdown_noise_filter_installed:
        return
    sys.stderr = _StderrNoiseFilter(sys.stderr)
    _shutdown_noise_filter_installed = True


_SHARED = object()

# Statuses that send a page load to the fallback browser. 404 and 410 never do.
REFUSED_STATUSES = ESCALATION_STATUSES
FALLBACK_CONNECT_TIMEOUT_MS = 15_000
# The main browser at browser_url: Playwright's own default connect timeout.
MAIN_CONNECT_TIMEOUT_MS = 30_000
# How long a page in the fallback browser may take to load another document
# after a first answer with one of those statuses.
FALLBACK_SETTLE_SECONDS = 15.0


class FallbackBrowserError(RuntimeError):
    """The fallback browser (browser_fallback_url) could not be reached."""


def refused(response: Any) -> bool:
    """Whether a page load's main response has one of REFUSED_STATUSES."""
    return getattr(response, "status", None) in REFUSED_STATUSES


async def settle_refused(page: Any, response: Any, seconds: float = FALLBACK_SETTLE_SECONDS) -> Any:
    """The response a page ends on, giving a first answer with one of REFUSED_STATUSES time to be replaced.

    A page can answer with one of those statuses and load another document by
    itself a moment later. This waits, up to ``seconds``, for
    the main frame's next document with another status, for the page to
    switch to it (its answer arrives a moment before), and for it to load.
    Changes to the address alone (history updates) do not count. Without such
    a document the first answer stands.
    """
    if not refused(response):
        return response

    loop = asyncio.get_running_loop()
    switched = loop.create_future()
    answer: list[Any] = []

    def on_response(candidate: Any) -> None:
        with suppress(Exception):
            if (
                not answer
                and candidate.request.is_navigation_request()
                and candidate.frame == page.main_frame
                and candidate.status not in REFUSED_STATUSES
            ):
                answer.append(candidate)

    def on_navigated(frame: Any) -> None:
        if answer and frame == page.main_frame and not switched.done():
            switched.set_result(None)

    page.on("response", on_response)
    page.on("framenavigated", on_navigated)
    try:
        await asyncio.wait_for(switched, seconds)
    except (TimeoutError, asyncio.TimeoutError):
        return response
    finally:
        page.remove_listener("response", on_response)
        page.remove_listener("framenavigated", on_navigated)
    with suppress(Exception):
        await page.wait_for_load_state("domcontentloaded", timeout=seconds * 1000)
    return answer[0]


def fallback_endpoint(url: str) -> str:
    """Scheme, host and port of a browser address, for messages: its path may hold a token."""
    return display_endpoint(url)


def _fallback_connect_error(url: str, exc: Exception) -> str:
    message = f"fallback browser at {display_endpoint(url)} could not be reached ({type(exc).__name__})"
    if "version" in str(exc).lower():
        try:
            from importlib.metadata import version

            ours = version("playwright")
        except Exception:
            ours = "the same version"
        message += f"; it must run Playwright {ours}, the version TinySearch uses"
    return message


def storage_state_for(config: Mapping[str, Any], principal: str | None) -> Path | None:
    """The saved cookies and local storage a browser for ``principal`` may use.

    A server that does not tell callers apart keeps the one configured file,
    as before. One that does (a trusted identity is configured) never shares
    it: each caller gets their own file next to it, named by a salted hash,
    and a caller with no identity -- or a browser shared by every caller,
    such as the page fetcher's -- gets none. Otherwise one person's logins
    would be loaded into everyone else's browser.
    """
    raw = str(config.get("browser_storage_state_path") or "").strip()
    if not raw:
        return None
    path = Path(raw)
    from tinysearch.services.management_service import LOCAL_PRINCIPAL, multi_tenant

    if not multi_tenant() or principal == LOCAL_PRINCIPAL:
        return path
    if principal is None:
        return None
    digest = hashlib.sha256(f"{_storage_salt(path)}:{principal}".encode()).hexdigest()[:32]
    return path.with_name(f"{path.stem}.{digest}{path.suffix or '.json'}")


def _storage_salt(path: Path) -> str:
    """A random salt kept beside the storage files, so their names reveal no one."""
    salt_path = path.with_name(f".{path.name}.salt")
    try:
        salt = salt_path.read_text(encoding="utf-8").strip()
        if salt:
            return salt
    except FileNotFoundError:
        pass
    salt_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    salt = secrets.token_hex(16)
    try:
        fd = os.open(salt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:  # another call created it first
        return salt_path.read_text(encoding="utf-8").strip()
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(salt)
    return salt


class PlaywrightRuntime:
    """Own one Playwright driver/browser and create isolated contexts on demand."""

    def __init__(self, config: Mapping[str, Any] | None = None, *, storage_state: Path | None | object = _SHARED) -> None:
        self._config = dict(config or {})
        # Unless told whose browser this is, it is shared: storage_state_for(None).
        self._storage_state = storage_state_for(self._config, None) if storage_state is _SHARED else storage_state
        self._playwright: Any = None
        self._browser: Any = None
        self._owns_browser = True
        self._next_proxy_index = 0
        # The fallback browser (browser_fallback_url), connected on first use.
        self._fallback_browser: Any = None
        self._fallback_lock = asyncio.Lock()

    @property
    def started(self) -> bool:
        return self._browser is not None

    @property
    def has_fallback(self) -> bool:
        """Whether a fallback browser is configured for pages the local one is refused."""
        return bool(str(self._config.get("browser_fallback_url") or "").strip())

    async def _fallback(self) -> Any:
        """The connected fallback browser, connecting (or reconnecting) when needed."""
        async with self._fallback_lock:
            browser = self._fallback_browser
            if browser is not None and browser.is_connected():
                return browser
            await self.start()
            endpoint = fallback_browser_endpoint(self._config)
            if endpoint is None:
                raise FallbackBrowserError("no fallback browser is configured")
            try:
                self._fallback_browser = await connect(
                    self._playwright, endpoint, timeout_ms=FALLBACK_CONNECT_TIMEOUT_MS
                )
            except Exception as exc:
                raise FallbackBrowserError(_fallback_connect_error(endpoint.url, exc)) from exc
            return self._fallback_browser

    def storage_state_path(self) -> Path | None:
        return self._storage_state  # type: ignore[return-value]

    def _next_proxy(self) -> dict[str, str] | None:
        """Pick the next configured proxy, round-robin, for rotation across contexts."""
        from tinysearch.services.http_fetch_service import configured_proxies

        proxies = configured_proxies(self._config)
        if not proxies:
            return None
        proxy = proxies[self._next_proxy_index % len(proxies)]
        self._next_proxy_index += 1
        return proxy

    async def start(self) -> None:
        if self.started:
            return

        _ensure_shutdown_noise_filtered()
        from playwright.async_api import async_playwright

        self._playwright = await async_playwright().start()
        endpoint = main_browser_endpoint(self._config)
        if endpoint is not None:
            # The operator's browser (browser_url), over CDP or Playwright's protocol.
            self._browser = await connect(
                self._playwright, endpoint, timeout_ms=MAIN_CONNECT_TIMEOUT_MS
            )
            self._owns_browser = False
        else:
            self._browser = await self._playwright.chromium.launch(headless=True)
            self._owns_browser = True

    async def new_context(
        self,
        *,
        apply_action_timeout: bool = False,
        java_script_enabled: bool = True,
        fallback: bool = False,
    ) -> Any:
        """A fresh context in the local browser, or with ``fallback`` in the fallback browser.

        A fallback context starts empty: the saved session file and the
        proxies are for the local browser, and the fallback browser has its own.
        """
        await self.start()
        if self._browser is None:
            raise RuntimeError("Playwright browser failed to start")

        options: dict[str, Any] = {"locale": "en-US"}
        if not java_script_enabled:
            options["java_script_enabled"] = False
        if fallback:
            browser = await self._fallback()
        else:
            browser = self._browser
            state = self.storage_state_path()
            if state is not None and state.is_file():
                options["storage_state"] = str(state)
            proxy = self._next_proxy()
            if proxy is not None:
                options["proxy"] = proxy

        context = await browser.new_context(**options)
        if apply_action_timeout:
            context.set_default_timeout(
                float(self._config.get("browser_action_timeout_seconds") or 10.0) * 1000
            )
        return context

    async def persist_storage_state(self, context: Any | None) -> None:
        """Persist cookies/local storage for an interactive context when configured."""
        state = self.storage_state_path()
        if state is None or context is None:
            return
        try:
            # Cookies can be logins: owner-only before and after Playwright writes them.
            private_file(state)
            await context.storage_state(path=str(state))
            private_file(state)
        except Exception:
            # Storage persistence is an optimization, never a reason to fail a
            # browser operation or graceful shutdown.
            pass

    async def close(self) -> None:
        fallback, self._fallback_browser = self._fallback_browser, None
        if fallback is not None:
            # A connected browser is not ours: close() only disconnects.
            with suppress(Exception):
                await fallback.close()
        browser, self._browser = self._browser, None
        playwright, self._playwright = self._playwright, None
        owns_browser, self._owns_browser = self._owns_browser, True

        if browser is not None and owns_browser:
            with suppress(Exception):
                await browser.close()
        if playwright is not None:
            with suppress(Exception):
                await playwright.stop()
