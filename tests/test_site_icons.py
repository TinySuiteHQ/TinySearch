import asyncio
import base64
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from tinysearch.config import normalize_config
from tinysearch.services import site_icon_service as si

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
ICO = b"\x00\x00\x01\x00" + b"\x00" * 20


def _public(url, _blocked):
    return url


class HelperTests(unittest.TestCase):
    def test_icon_host(self):
        self.assertEqual(si.icon_host("https://WWW.Example.com:8443/a?b"), "example.com")
        self.assertEqual(si.icon_host("http://news.example.org/"), "news.example.org")
        self.assertEqual(si.icon_host("ftp://example.com/"), "")
        self.assertEqual(si.icon_host("not a url"), "")

    def test_image_type_trusts_the_bytes_only(self):
        self.assertEqual(si.image_type(PNG), "image/png")
        self.assertEqual(si.image_type(ICO), "image/x-icon")
        self.assertEqual(si.image_type(b"GIF89a..."), "image/gif")
        self.assertEqual(si.image_type(b"\xff\xd8\xff\xe0..."), "image/jpeg")
        self.assertEqual(si.image_type(b"RIFF\x00\x00\x00\x00WEBPVP8 "), "image/webp")
        self.assertEqual(si.image_type(b'<?xml version="1.0"?>\n<svg xmlns="x"></svg>'), "image/svg+xml")
        self.assertIsNone(si.image_type(b"<!doctype html><html>"))
        self.assertIsNone(si.image_type(b""))

    def test_icon_links_best_first(self):
        html = """<head>
          <link rel="apple-touch-icon" href="/touch.png">
          <link rel="mask-icon" href="/mask.svg">
          <link rel="shortcut icon" href="/old.ico">
          <link rel="icon" type="image/png" sizes="32x32" href="/icon-32.png">
          <link rel="stylesheet" href="/a.css">
        </head>"""
        self.assertEqual(si.icon_links(html, "https://example.com/news/"), [
            "https://example.com/icon-32.png", "https://example.com/old.ico", "https://example.com/touch.png",
        ])


class FindIconTests(unittest.IsolatedAsyncioTestCase):
    async def _find(self, routes, host="example.com", blocked=_public):
        asked = []

        def handler(request: httpx.Request) -> httpx.Response:
            asked.append(str(request.url))
            return routes(str(request.url))

        with patch.object(si, "assert_url_is_fetchable", side_effect=blocked):
            icon = await si.find_icon(host, normalize_config({}), transport=httpx.MockTransport(handler))
        return icon, asked

    async def test_favicon_ico(self):
        icon, asked = await self._find(lambda url: httpx.Response(200, content=ICO) if url.endswith("/favicon.ico") else httpx.Response(404))
        self.assertEqual(icon, {"mimeType": "image/x-icon", "data": base64.b64encode(ICO).decode()})
        self.assertEqual(asked, ["https://example.com/favicon.ico"])

    async def test_front_page_link_after_a_redirect(self):
        def routes(url):
            if url == "https://example.com/":
                return httpx.Response(301, headers={"location": "https://www.example.com/home"})
            if url == "https://www.example.com/home":
                return httpx.Response(200, text='<link rel="icon" href="/i.png">')
            if url == "https://www.example.com/i.png":
                return httpx.Response(200, content=PNG)
            return httpx.Response(404, text="nope")
        icon, _ = await self._find(routes)
        self.assertEqual(icon["mimeType"], "image/png")

    async def test_a_page_that_is_not_an_image_is_no_icon(self):
        icon, asked = await self._find(lambda url: httpx.Response(200, text="<html>not an icon</html>"))
        self.assertIsNone(icon)
        self.assertIn("https://www.example.com/favicon.ico", asked)

    async def test_every_hop_is_checked(self):
        def refuse_internal(url, _blocked):
            if "internal" in url:
                raise ValueError("private address")
            return url

        def routes(url):
            if url.endswith("/favicon.ico"):
                return httpx.Response(302, headers={"location": "https://internal.test/x.ico"})
            return httpx.Response(404)
        icon, asked = await self._find(routes, blocked=refuse_internal)
        self.assertIsNone(icon)
        self.assertFalse([u for u in asked if "internal" in u])

    async def test_oversized_icon_is_dropped(self):
        big = b"\x89PNG" + b"\x00" * (si.ICON_MAX_BYTES + 10)
        icon, _ = await self._find(lambda url: httpx.Response(200, content=big) if url.endswith(".ico") else httpx.Response(404))
        self.assertIsNone(icon)


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_never_waits_and_keeps_what_it_fetched(self):
        now = [0.0]
        calls = []
        release = asyncio.Event()

        async def find(host, _config):
            calls.append(host)
            if host == "slow.org":
                await release.wait()
            return None if host == "none.net" else {"mimeType": "image/png", "data": host}

        icons = si.SiteIcons(find=find, clock=lambda: now[0])
        urls = ["https://www.a.com/x", "https://a.com/y", "https://none.net/", "https://slow.org/"]
        self.assertEqual(icons.icons(urls, {}), {}, "nothing is waited for")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(icons.icons(urls, {}), {"a.com": {"mimeType": "image/png", "data": "a.com"}})
        release.set()
        await asyncio.sleep(0.01)
        self.assertEqual(set(icons.icons(urls, {})), {"a.com", "slow.org"})
        self.assertEqual(sorted(calls), ["a.com", "none.net", "slow.org"], "each host fetched once")
        now[0] = si.MISSING_TTL_SECONDS + 1
        icons.icons(urls, {})
        await asyncio.sleep(0.01)
        self.assertEqual(calls.count("none.net"), 2, "a missing icon is asked again after an hour")
        self.assertEqual(calls.count("a.com"), 1, "a found one is kept for a day")

    async def test_off_by_default(self):
        with patch.object(si, "shared") as shared:
            self.assertIsNone(si.site_icons_meta(["https://a.com/"], normalize_config({})))
            si.prefetch_site_icons(["https://a.com/"], normalize_config({}))
        shared.assert_not_called()


class ToolResultTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_and_scrape_carry_icons_in_meta(self):
        from tests.test_mcp_scrape_tool import _fn
        from tinysearch.servers import mcp_server

        config = normalize_config({"site_icons": True})
        icon = {"mimeType": "image/png", "data": "AA=="}
        fake = MagicMock(return_value={"a.com": icon})
        search = {"items": [{"query": "q", "status": "ok", "results": [{"title": "A", "url": "https://a.com/1", "preview": ""}]}],
                  "stats": {"search_item_count": 1, "backend_attempt_count": 1}}
        scrape = {"operation": "scrape_batch", "results": [
            {"status": "ok", "url": "https://a.com/start", "result": {"query": "", "sources": [{"title": "A", "url": "https://a.com/end", "chunks": [], "links": []}]}},
            {"status": "error", "url": "https://b.org/", "error": {"message": "no"}},
        ]}
        with patch.object(mcp_server, "load_tinysearch_config", return_value=config), \
             patch.object(si.SiteIcons, "icons", fake), \
             patch.object(si.SiteIcons, "prefetch", MagicMock()) as prefetch, \
             patch("tinysearch.core.search", AsyncMock(return_value=search)), \
             patch("tinysearch.core.scrape_urls", AsyncMock(return_value=scrape)):
            found = await _fn(mcp_server.search_tool)(items=[{"query": "q"}])
            read = await _fn(mcp_server.scrape_urls_tool)(items=[{"url": "https://a.com/start"}, {"url": "https://b.org/"}])
        self.assertEqual(found.meta, {si.META_KEY: {"a.com": icon}})
        self.assertEqual(found.structuredContent, {"result": found.content[0].text})
        self.assertEqual(read.meta, {si.META_KEY: {"a.com": icon}})
        self.assertEqual(list(fake.call_args_list[0].args[0]), ["https://a.com/1"])
        self.assertEqual(list(fake.call_args_list[1].args[0]), ["https://a.com/end"])
        # The scrape started on the icons of the pages it was asked for before reading them.
        self.assertEqual(prefetch.call_args.args[0], ["https://a.com/start", "https://b.org/"])

    async def test_off_means_no_meta(self):
        from tests.test_mcp_scrape_tool import _fn
        from tinysearch.servers import mcp_server

        scrape = {"operation": "scrape_batch", "results": []}
        with patch.object(mcp_server, "load_tinysearch_config", return_value=normalize_config({})), \
             patch("tinysearch.core.scrape_urls", AsyncMock(return_value=scrape)):
            read = await _fn(mcp_server.scrape_urls_tool)(items=[{"url": "https://a.com/"}])
        self.assertIsNone(read.meta)


if __name__ == "__main__":
    unittest.main()
