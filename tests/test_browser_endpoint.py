"""Browser addresses: protocol prefixes, each setting's default protocol, and connecting."""

from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock

from tinysearch.services.browser_endpoint import (
    BrowserEndpoint,
    connect,
    display_endpoint,
    fallback_browser_endpoint,
    main_browser_endpoint,
    parse_browser_endpoint,
)


class ParseTests(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIsNone(main_browser_endpoint({"browser_url": "  "}))
        self.assertIsNone(fallback_browser_endpoint({}))

    def test_prefixes_name_the_protocol(self) -> None:
        cases = {
            "cdp+http://b:9222": ("cdp", "http://b:9222"),
            "cdp+wss://b/devtools/browser/x": ("cdp", "wss://b/devtools/browser/x"),
            "playwright+ws://b:3000/path": ("playwright", "ws://b:3000/path"),
            "PLAYWRIGHT+WSS://b/path": ("playwright", "WSS://b/path"),
        }
        for raw, (protocol, url) in cases.items():
            for parse in (main_browser_endpoint, fallback_browser_endpoint):
                with self.subTest(raw=raw, parse=parse.__name__):
                    key = "browser_url" if parse is main_browser_endpoint else "browser_fallback_url"
                    self.assertEqual(parse({key: raw}), BrowserEndpoint(protocol, url))

    def test_a_plain_address_keeps_its_settings_protocol(self) -> None:
        self.assertEqual(main_browser_endpoint({"browser_url": "ws://b:9222"}).protocol, "cdp")
        self.assertEqual(fallback_browser_endpoint({"browser_fallback_url": "ws://b:3000"}).protocol, "playwright")

    def test_rejects_what_it_cannot_connect_to(self) -> None:
        for raw in ("ftp://b", "playwright+http://b:3000", "webdriver+ws://b", "ws:///path", "b:9222"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "browser_url"):
                parse_browser_endpoint(raw, setting="browser_url", default_protocol="cdp")

    def test_display_omits_credentials_path_and_query(self) -> None:
        self.assertEqual(
            display_endpoint("wss://user:secret@example.test:9443/devtools/browser/id?token=value"),
            "wss://example.test:9443",
        )
        endpoint = BrowserEndpoint("playwright", "ws://[::1]:3000/secret")
        self.assertEqual(endpoint.display(), "ws://[::1]:3000")


class ConnectTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_protocol_uses_its_own_connect(self) -> None:
        driver = MagicMock()
        driver.chromium.connect_over_cdp = AsyncMock(return_value="cdp browser")
        driver.chromium.connect = AsyncMock(return_value="playwright browser")

        self.assertEqual(
            await connect(driver, BrowserEndpoint("cdp", "http://b:9222"), timeout_ms=5),
            "cdp browser",
        )
        self.assertEqual(
            await connect(driver, BrowserEndpoint("playwright", "ws://b:3000/x"), timeout_ms=5),
            "playwright browser",
        )
        driver.chromium.connect_over_cdp.assert_awaited_once_with("http://b:9222", timeout=5)
        driver.chromium.connect.assert_awaited_once_with("ws://b:3000/x", timeout=5)


if __name__ == "__main__":
    unittest.main()
