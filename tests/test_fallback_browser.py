"""The fallback browser (browser_fallback_url): config, runtime, scrape and the browser tools."""

from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from tinysearch.config import normalize_config
from tinysearch.services import browser_tool_service as bt
from tinysearch.services.browser_runtime_service import (
    FallbackBrowserError,
    PlaywrightRuntime,
    settle_refused,
)
from tinysearch.services.site_crawl_service import DirectPlaywrightCrawler

FALLBACK = "ws://fallback:3000/secret-path"


class ConfigTests(unittest.TestCase):
    def test_off_by_default(self) -> None:
        self.assertEqual(normalize_config()["browser_fallback_url"], "")

    def test_accepts_ws_and_wss(self) -> None:
        for url in ("ws://fallback:3000/x", "wss://browser.example/x"):
            self.assertEqual(normalize_config({"browser_fallback_url": f" {url} "})["browser_fallback_url"], url)

    def test_accepts_a_cdp_endpoint_by_prefix(self) -> None:
        for url in ("cdp+http://chrome:9222", "cdp+wss://chrome.example/devtools/browser/x"):
            self.assertEqual(normalize_config({"browser_fallback_url": url})["browser_fallback_url"], url)

    def test_rejects_other_schemes_and_missing_hosts(self) -> None:
        for url in ("http://fallback:3000", "fallback:3000", "ws:///path", "playwright+http://fallback:3000"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                normalize_config({"browser_fallback_url": url})

    def test_environment_sets_it(self) -> None:
        from tinysearch.services.tinysearch_config_service import load_tinysearch_config

        with patch.dict(os.environ, {"TINYSEARCH_BROWSER_FALLBACK_URL": FALLBACK}):
            self.assertEqual(load_tinysearch_config()["browser_fallback_url"], FALLBACK)

    def test_it_cannot_be_set_over_http(self) -> None:
        from tinysearch.servers.fastapi_server import _OPERATOR_MANAGED_CONFIG_FIELDS

        self.assertIn("browser_fallback_url", _OPERATOR_MANAGED_CONFIG_FIELDS)


def _runtime_with_fallback(remote: MagicMock, config: dict | None = None) -> tuple[PlaywrightRuntime, MagicMock]:
    runtime = PlaywrightRuntime({"browser_fallback_url": FALLBACK, **(config or {})})
    driver = MagicMock()
    driver.chromium.connect = AsyncMock(return_value=remote)
    driver.chromium.connect_over_cdp = AsyncMock(return_value=remote)
    driver.stop = AsyncMock()
    runtime._playwright = driver
    runtime._browser = MagicMock(new_context=AsyncMock(), close=AsyncMock())
    return runtime, driver


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_fallback_context_connects_once_and_starts_empty(self) -> None:
        remote = MagicMock(is_connected=MagicMock(return_value=True), close=AsyncMock())
        remote.new_context = AsyncMock(side_effect=lambda **_: MagicMock())
        runtime, driver = _runtime_with_fallback(
            remote, {"browser_proxy_server": "http://proxy:8080", "browser_storage_state_path": "/x/state.json"}
        )

        self.assertTrue(runtime.has_fallback)
        await runtime.new_context(fallback=True)
        await runtime.new_context(fallback=True)

        driver.chromium.connect.assert_awaited_once_with(FALLBACK, timeout=15_000)
        driver.chromium.connect_over_cdp.assert_not_awaited()
        # No saved session and no proxy: those belong to the local browser.
        self.assertEqual(remote.new_context.await_args.kwargs, {"locale": "en-US"})
        runtime._browser.new_context.assert_not_awaited()

        await runtime.close()
        remote.close.assert_awaited_once()

    async def test_a_dropped_connection_reconnects(self) -> None:
        remote = MagicMock(is_connected=MagicMock(return_value=False), new_context=AsyncMock())
        runtime, driver = _runtime_with_fallback(remote)
        await runtime.new_context(fallback=True)
        await runtime.new_context(fallback=True)
        self.assertEqual(driver.chromium.connect.await_count, 2)

    async def test_a_cdp_fallback_connects_over_cdp(self) -> None:
        remote = MagicMock(is_connected=MagicMock(return_value=True), new_context=AsyncMock())
        runtime, driver = _runtime_with_fallback(remote, {"browser_fallback_url": "cdp+http://chrome:9222"})
        await runtime.new_context(fallback=True)
        driver.chromium.connect_over_cdp.assert_awaited_once_with("http://chrome:9222", timeout=15_000)
        driver.chromium.connect.assert_not_awaited()

    async def test_an_unreachable_fallback_names_only_host_and_port(self) -> None:
        runtime, driver = _runtime_with_fallback(MagicMock())
        driver.chromium.connect = AsyncMock(side_effect=RuntimeError("Playwright version mismatch: 1.61 vs 1.64"))
        with self.assertRaises(FallbackBrowserError) as raised:
            await runtime.new_context(fallback=True)
        message = str(raised.exception)
        self.assertIn("fallback:3000", message)
        self.assertNotIn("secret-path", message)
        self.assertIn("must run Playwright", message)

    def test_off_without_the_setting(self) -> None:
        self.assertFalse(PlaywrightRuntime({}).has_fallback)


def _response(status: int) -> MagicMock:
    return MagicMock(status=status)


class _SettlingPage:
    """A page that, once watched, emits the given events: ("response", status, main) or ("navigated", main)."""

    def __init__(self, *events: tuple) -> None:
        self.main_frame = object()
        self._events = events
        self._handlers: dict[str, list] = {}
        self.wait_for_load_state = AsyncMock()

    def on(self, event: str, handler) -> None:
        self._handlers.setdefault(event, []).append(handler)
        if event == "framenavigated":
            asyncio.get_running_loop().call_soon(self._emit)

    def remove_listener(self, event: str, handler) -> None:
        self._handlers[event].remove(handler)

    def _emit(self) -> None:
        for kind, *rest in self._events:
            if kind == "response":
                status, main = rest
                candidate = _response(status)
                candidate.request.is_navigation_request.return_value = True
                candidate.frame = self.main_frame if main else object()
                for handler in list(self._handlers.get("response", [])):
                    handler(candidate)
            else:
                (main,) = rest
                for handler in list(self._handlers.get("framenavigated", [])):
                    handler(self.main_frame if main else object())


class SettleTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_refused_answer_waits_until_the_page_switches_to_a_served_document(self) -> None:
        # An address change, another refusal and a framed document are passed
        # over; the served document counts once the main frame switches to it.
        page = _SettlingPage(
            ("navigated", True), ("response", 403, True), ("response", 200, False),
            ("response", 200, True), ("navigated", False), ("navigated", True),
        )
        settled = await settle_refused(page, _response(403), seconds=1)
        self.assertEqual(settled.status, 200)
        page.wait_for_load_state.assert_awaited_once()
        self.assertEqual(page._handlers, {"response": [], "framenavigated": []})

    async def test_an_answer_the_page_never_switches_to_does_not_count(self) -> None:
        first = _response(403)
        page = _SettlingPage(("response", 200, True))
        self.assertIs(await settle_refused(page, first, seconds=0.2), first)
        page.wait_for_load_state.assert_not_awaited()

    async def test_without_a_new_document_the_answer_stands(self) -> None:
        first = _response(403)
        self.assertIs(await settle_refused(_SettlingPage(("navigated", True)), first, seconds=0.2), first)

    async def test_a_served_page_never_waits(self) -> None:
        page = _SettlingPage()
        first = _response(200)
        self.assertIs(await settle_refused(page, first), first)
        self.assertEqual(page._handlers, {})


def _context_for(status: int, text: str) -> MagicMock:
    page = _SettlingPage()
    page.url = "https://site.example/"
    page.goto = AsyncMock(return_value=_response(status))
    page.content = AsyncMock(return_value=f"<p>{text}</p>")
    page.title = AsyncMock(return_value=text)
    page.text = text
    page.wait_for_load_state = AsyncMock()
    context = MagicMock(route=AsyncMock(), close=AsyncMock())
    context.new_page = AsyncMock(return_value=page)
    return context


class ScrapeTests(unittest.IsolatedAsyncioTestCase):
    async def _arun(
        self, contexts: dict[bool, MagicMock], *, has_fallback: bool = True, min_words: int = 0
    ) -> tuple[dict, MagicMock]:
        crawler = DirectPlaywrightCrawler({"scrape_settle_seconds": 0, "scrape_fallback_min_words": min_words})
        crawler._runtime = MagicMock(has_fallback=has_fallback)

        async def new_context(*, fallback: bool = False, **_: object) -> MagicMock:
            if isinstance(contexts[fallback], Exception):
                raise contexts[fallback]
            return contexts[fallback]

        crawler._runtime.new_context = AsyncMock(side_effect=new_context)
        with patch(
            "tinysearch.services.site_crawl_service._accessibility_text",
            new=AsyncMock(side_effect=lambda page: page.text),
        ):
            result = await crawler.arun(url="https://site.example/")
        return result, crawler._runtime.new_context

    async def test_a_refused_page_is_read_in_the_fallback_browser(self) -> None:
        local, remote = _context_for(403, "error page"), _context_for(200, "the page")
        result, new_context = await self._arun({False: local, True: remote})
        self.assertEqual(result["metadata"], {"title": "the page", "status": 200})
        self.assertEqual([c.kwargs.get("fallback") for c in new_context.await_args_list], [False, True])
        local.close.assert_awaited_once()
        remote.close.assert_awaited_once()

    async def test_a_served_page_never_touches_the_fallback(self) -> None:
        result, new_context = await self._arun({False: _context_for(200, "the page"), True: None})
        self.assertEqual(result["metadata"]["status"], 200)
        new_context.assert_awaited_once()

    async def test_a_missing_page_is_not_retried(self) -> None:
        result, new_context = await self._arun({False: _context_for(404, "missing"), True: None})
        self.assertEqual(result["metadata"]["status"], 404)
        new_context.assert_awaited_once()

    async def test_an_unreachable_fallback_leaves_the_local_answer(self) -> None:
        result, _ = await self._arun({False: _context_for(403, "error page"), True: FallbackBrowserError("down")})
        self.assertEqual(result["metadata"]["status"], 403)

    async def test_a_short_page_is_read_in_the_fallback_browser(self) -> None:
        full = "the whole article " * 20
        result, new_context = await self._arun(
            {False: _context_for(200, "one moment"), True: _context_for(200, full)}, min_words=30
        )
        self.assertEqual(result["markdown_raw"], full)
        self.assertEqual(new_context.await_count, 2)

    async def test_a_short_page_stays_when_the_fallback_reads_no_more(self) -> None:
        result, new_context = await self._arun(
            {False: _context_for(200, "one moment"), True: _context_for(200, "still short")}, min_words=30
        )
        self.assertEqual(result["markdown_raw"], "one moment")
        self.assertEqual(new_context.await_count, 2)

    async def test_a_short_not_found_page_is_final(self) -> None:
        result, new_context = await self._arun({False: _context_for(404, "missing"), True: None}, min_words=30)
        self.assertEqual(result["metadata"]["status"], 404)
        new_context.assert_awaited_once()

    async def test_without_a_fallback_nothing_changes(self) -> None:
        result, new_context = await self._arun({False: _context_for(403, "error page"), True: None}, has_fallback=False)
        self.assertEqual(result["metadata"]["status"], 403)
        new_context.assert_awaited_once()


def _tool_page(status: int, url: str) -> MagicMock:
    page = _SettlingPage()
    page.url = url
    page.goto = AsyncMock(return_value=_response(status))
    page.is_closed = MagicMock(return_value=False)
    return page


class BrowserToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        for registry in (bt._sessions, bt._live, bt._shared_sessions):
            self.addCleanup(registry.clear)
            registry.clear()

    def _session(self, local_status: int, *, fallback_error: Exception | None = None):
        session = bt.BrowserSession(normalize_config({"browser_fallback_url": FALLBACK}))
        local_page = _tool_page(local_status, "local")
        local = MagicMock(close=AsyncMock(), cookies=AsyncMock(return_value=[{"name": "signed_in"}]))
        local.new_page = AsyncMock(return_value=local_page)
        remote_page = _tool_page(200, "remote")
        remote = MagicMock(close=AsyncMock(), add_cookies=AsyncMock())
        remote.new_page = AsyncMock(return_value=remote_page)

        async def new_context(*, fallback: bool = False, **_: object) -> MagicMock:
            if fallback:
                if fallback_error:
                    raise fallback_error
                return remote
            return local

        session._runtime = MagicMock(
            has_fallback=True,
            new_context=AsyncMock(side_effect=new_context),
            persist_storage_state=AsyncMock(),
            close=AsyncMock(),
        )
        session._observation = AsyncMock(side_effect=lambda *a, **k: f"page: {session._page.url}")
        return session, local, remote

    async def test_a_refused_navigate_moves_the_session_and_later_actions_follow(self) -> None:
        session, local, remote = self._session(403)
        self.assertEqual(await session.navigate("https://site.example/"), "page: remote")
        self.assertTrue(session.on_fallback)
        remote.add_cookies.assert_awaited_once_with([{"name": "signed_in"}])
        local.close.assert_awaited_once()
        # Later calls run in the same fallback page.
        self.assertEqual(await session.look(), "page: remote")
        await session.navigate("https://site.example/next")
        self.assertEqual(session._runtime.new_context.await_count, 2)

    async def test_a_served_navigate_stays_local(self) -> None:
        session, _, remote = self._session(200)
        self.assertEqual(await session.navigate("https://site.example/"), "page: local")
        self.assertFalse(session.on_fallback)
        remote.new_page.assert_not_awaited()

    async def test_a_short_page_never_moves_a_session(self) -> None:
        # The browser tools move on status only; a short page is the agent's to read.
        session, _, remote = self._session(200)
        session._config["scrape_fallback_min_words"] = 1_000
        self.assertEqual(await session.navigate("https://site.example/"), "page: local")
        self.assertFalse(session.on_fallback)
        remote.new_page.assert_not_awaited()

    async def test_an_unreachable_fallback_keeps_the_local_page(self) -> None:
        session, local, _ = self._session(403, fallback_error=FallbackBrowserError("down"))
        self.assertEqual(await session.navigate("https://site.example/"), "page: local")
        self.assertFalse(session.on_fallback)
        local.close.assert_not_awaited()

    async def test_the_fallback_browsers_cookies_are_never_saved(self) -> None:
        session, local, remote = self._session(403)
        await session.navigate("https://site.example/")
        # The local session was saved once, on the way out.
        session._runtime.persist_storage_state.assert_awaited_once_with(local)
        await session.close()
        session._runtime.persist_storage_state.assert_awaited_once_with(local)
        self.assertFalse(session.on_fallback)

    async def test_a_remembered_host_is_not_gated_when_a_fallback_is_set(self) -> None:
        url = "https://refused.example/"
        bt.SHARED_REFUSED_HOSTS.remember(url, 403, ttl_seconds=60)
        self.addCleanup(bt.SHARED_REFUSED_HOSTS.clear)

        with self.assertRaises(bt.BrowserHostRefusedError):
            await bt.call_tool_view("navigate", normalize_config(), url=url)

        config = normalize_config({"browser_fallback_url": FALLBACK})
        session = bt.get_session(config)
        session.navigate = AsyncMock(return_value="served")
        with patch.object(bt.BrowserSession, "schedule_idle_shutdown"):
            view = await bt.call_tool_view("navigate", config, url=url)
        self.assertEqual(view.text, "served")


if __name__ == "__main__":
    unittest.main()


class SessionStartTests(unittest.IsolatedAsyncioTestCase):
    """A browser session installs a missing Chromium first, as scrape_urls does."""

    def _session(self, **config: object) -> bt.BrowserSession:
        session = bt.BrowserSession(normalize_config(config))
        context = MagicMock(new_page=AsyncMock(return_value=MagicMock()))
        session._runtime = MagicMock(new_context=AsyncMock(return_value=context))
        return session

    async def test_start_installs_chromium_when_missing(self) -> None:
        session = self._session()
        with patch("tinysearch.services.browser_bundle_service.ensure_chromium_sync") as ensure:
            await session.start()
        ensure.assert_called_once_with()
        session._runtime.new_context.assert_awaited_once()

    async def test_with_an_external_browser_nothing_is_installed(self) -> None:
        session = self._session(browser_url="http://browser:9222")
        with patch("tinysearch.services.browser_bundle_service.ensure_chromium_sync") as ensure:
            await session.start()
        ensure.assert_not_called()
