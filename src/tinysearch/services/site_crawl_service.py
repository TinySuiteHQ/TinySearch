import asyncio
import json
import re
import sys
import tempfile
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from docx import Document
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from tinysearch.services.browser_runtime_service import (
    FallbackBrowserError,
    PlaywrightRuntime,
    REFUSED_STATUSES,
    settle_refused,
)
from tinysearch.services.snapshot_text_service import clean_snapshot
from tinysearch.services.text_chunking_service import chunk_text
from tinysearch.services.url_safety_service import assert_url_is_fetchable
from tinysearch.services.token_counter_service import (
    decode_tokens,
    encode_tokens,
    token_count,
)
from tinysearch.telemetry import span_scope

def ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _truncate_to_max_tokens(
    text: str,
    max_return_tokens: int | None,
    encoding_name: str,
) -> str:
    if max_return_tokens is None:
        return text
    tokens = encode_tokens(text, encoding_name)
    if len(tokens) <= max_return_tokens:
        return text
    return decode_tokens(tokens[:max_return_tokens], encoding_name)


_BLOCKED_SCRAPE_RESOURCE_TYPES = frozenset({"image", "media", "font"})


async def _route_scrape_request(route: Any) -> None:
    """Skip bytes that cannot contribute to text retrieval."""
    if route.request.resource_type in _BLOCKED_SCRAPE_RESOURCE_TYPES:
        await route.abort()
        return
    await route.continue_()


async def _abort_every_request(route: Any) -> None:
    """Keep supplied HTML offline: it renders as-is, fetching nothing."""
    await route.abort()


# How long supplied HTML may wait for its stylesheets before it is read as-is.
_STYLESHEET_WAIT_MS = 5_000


def _stylesheet_route(*, html: str, blocked_domains: list[str]) -> Any:
    """Route for rendering supplied HTML at its real URL with stylesheets only.

    The first navigation is answered with the supplied HTML, so relative links
    resolve against the page's own URL. Stylesheets load so that whatever the
    site hides with CSS (closed dialogs, the mobile copy of a desktop table)
    stays hidden. Each stylesheet URL must pass the same URL-safety and
    blocked-domain checks as a page fetch. Every other request, including any
    further navigation, is aborted; JavaScript is off in this context.
    """
    served = False
    verdicts: dict[str, bool] = {}

    def fetchable(url: str) -> bool:
        try:
            assert_url_is_fetchable(url, blocked_domains)
        except Exception:
            return False
        return True

    async def route(route: Any) -> None:
        nonlocal served
        request = route.request
        if not served and request.is_navigation_request():
            served = True
            await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=html)
            return
        if request.resource_type == "stylesheet":
            url = request.url
            if url not in verdicts:
                verdicts[url] = await asyncio.to_thread(fetchable, url)
            if verdicts[url]:
                await route.continue_()
                return
        await route.abort()

    return route


_ARIA_REF_OR_CURSOR_RE = re.compile(r"\s*\[(?:ref=[^\]]+|cursor=[^\]]+)\]")


def _strip_interaction_markers(snapshot: str) -> str:
    """Drop `[ref=eNN]`/`[cursor=...]` markers from an ARIA snapshot.

    These only resolve against the interactive browser-tool session
    (see browser_tool_service._validate_ref); the scrape path's context is
    closed right after extraction, so its refs can never be dereferenced and
    are pure token overhead here (~10-15% of snapshot text on real pages).
    """
    return _ARIA_REF_OR_CURSOR_RE.sub("", snapshot)


# How many times a page that moves on to another document while it is being
# read (a redirect run by its own script) is waited for and read again.
_READ_RETRIES = 2
_READ_RETRY_WAIT_MS = 5000


async def _read_settled_page(page: Any) -> tuple[str, str]:
    """The page's HTML and reading text, once it stays on one document long enough to read."""
    for _ in range(_READ_RETRIES):
        try:
            return await page.content(), await _accessibility_text(page)
        except Exception as exc:  # noqa: BLE001 - Playwright raises its own Error type
            if "navigating" not in str(exc):
                raise
            with suppress(Exception):
                await page.wait_for_load_state("load", timeout=_READ_RETRY_WAIT_MS)
    return await page.content(), await _accessibility_text(page)


async def _accessibility_text(page: Any) -> str:
    """Return the page's accessibility text as plain reading text, with visible-text fallback."""
    body = page.locator("body")
    try:
        snapshot = await body.aria_snapshot(mode="ai")
    except (AttributeError, TypeError):
        snapshot = ""
    if snapshot and snapshot.strip():
        return clean_snapshot(_strip_interaction_markers(snapshot.strip()))
    return (await body.inner_text()).strip()


# A plain response with fewer readable words than this is treated as a page
# that still needed its scripts (a loading screen), whatever the configured
# fallback minimum is.
_PLAIN_TIER_MIN_WORDS = 30
# Below this many readable words, a plain page whose HTML is at least this
# share inline script goes to the browser (see `_try_plain_tier`).
_SCRIPT_BUILT_MAX_WORDS = 300
_SCRIPT_BUILT_MIN_SHARE = 0.20
# A page that shows under this share of the words in its HTML hides the rest
# until its scripts run (for example, CSS that hides custom elements until
# they are defined).
_HIDDEN_TEXT_MAX_SHARE = 0.30
# A page whose inline scripts hold sentences with at least this many distinct
# words the page doesn't show (and at least as many as the words it shows)
# carries its content as script data, which only its scripts turn into the page.
_SCRIPT_CONTENT_MIN_UNSHOWN_WORDS = 200
# Answers to a plain request that a full page load would only repeat.
_FINAL_PLAIN_STATUSES = frozenset({404, 410, 429})

# Domains whose pages recently needed the browser, so their next pages skip
# the plain fetch. In memory only, bounded, and short-lived.
_NEEDS_BROWSER_TTL_SECONDS = 600.0
_NEEDS_BROWSER_MAX_DOMAINS = 512
_needs_browser: dict[str, float] = {}


def _domain(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def _remember_needs_browser(url: str) -> None:
    domain = _domain(url)
    if not domain:
        return
    _needs_browser.pop(domain, None)
    _needs_browser[domain] = time.monotonic() + _NEEDS_BROWSER_TTL_SECONDS
    while len(_needs_browser) > _NEEDS_BROWSER_MAX_DOMAINS:
        _needs_browser.pop(next(iter(_needs_browser)))


def _says_domain_needs_browser(reason: str) -> bool:
    """Whether one page's escalation says the rest of its site will need the browser too.

    A missing page or a PDF link says nothing about the site; a script-built
    page, or one that only serves its page to a full browser load, does.
    """
    if reason == "not_html":
        return False
    if reason.startswith("status_"):
        return reason in {"status_401", "status_403", "status_503"}
    return True


def _recently_needed_browser(url: str) -> bool:
    domain = _domain(url)
    expires = _needs_browser.get(domain)
    if expires is None:
        return False
    if expires < time.monotonic():
        _needs_browser.pop(domain, None)
        return False
    return True


# Hosts a saved browser session (``browser_storage_state_path``) holds cookies
# or local storage for, keyed by file and its modification time. None means
# the file exists but couldn't be read, so every host counts as signed in.
_session_hosts_cache: dict[str, tuple[int, frozenset[str] | None]] = {}


def _session_hosts(path: Path) -> frozenset[str] | None:
    try:
        modified = path.stat().st_mtime_ns
    except FileNotFoundError:
        return frozenset()
    except OSError:
        return None
    cached = _session_hosts_cache.get(str(path))
    if cached is not None and cached[0] == modified:
        return cached[1]
    hosts: frozenset[str] | None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        found: set[str] = set()
        for cookie in state.get("cookies") or []:
            domain = str(cookie.get("domain") or "").strip().lower().lstrip(".")
            if domain:
                found.add(domain)
        for origin in state.get("origins") or []:
            host = (urlparse(str(origin.get("origin") or "")).hostname or "").lower()
            if host:
                found.add(host)
        hosts = frozenset(found)
    except (OSError, ValueError, AttributeError, TypeError):
        hosts = None
    _session_hosts_cache[str(path)] = (modified, hosts)
    return hosts


def _has_saved_session(url: str, storage_state: Path | None) -> bool:
    """Whether the browser holds a saved session for this URL's site."""
    if storage_state is None:
        return False
    hosts = _session_hosts(storage_state)
    if hosts is None:
        return True
    host = _domain(url)
    return any(host == domain or host.endswith(f".{domain}") for domain in hosts)


def _browser_read_less(result: Mapping[str, Any], plain_page: Mapping[str, Any]) -> str:
    """Why the browser's page is worse than the readable plain page, or ''."""
    from tinysearch.services.fetch_escalation import visible_word_count

    status = (result.get("metadata") or {}).get("status")
    if isinstance(status, int) and status >= 400:
        return f"status_{status}"
    browser_words = visible_word_count(str(result.get("markdown_raw") or ""))
    if browser_words < visible_word_count(str(plain_page.get("markdown_raw") or "")):
        return "less_text"
    return ""


def _plain_page_after_browser(
    plain_page: dict[str, Any], url: str, reason: str, outcome: str
) -> dict[str, Any]:
    """The readable plain page, served after the browser load did worse.

    The domain is no longer marked as needing the browser: for this site the
    plain fetch is the one that reads pages.
    """
    _needs_browser.pop(_domain(url), None)
    metadata = dict(plain_page.get("metadata") or {})
    metadata["escalation_reason"] = reason
    metadata["browser_outcome"] = outcome
    return {**plain_page, "metadata": metadata}


class DirectPlaywrightCrawler:
    """Reusable renderer exposing only the crawler contract TinySearch needs."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self._config = dict(config or {})
        self._runtime = PlaywrightRuntime(config)

    async def _settle(self, page: Any) -> None:
        """Give content loaded after the HTML a moment to arrive, within a cap."""
        seconds = float(self._config.get("scrape_settle_seconds", 2.5) or 0)
        if seconds > 0:
            with suppress(Exception):
                await page.wait_for_load_state("networkidle", timeout=seconds * 1000)

    async def start(self) -> None:
        await self._runtime.start()

    async def close(self) -> None:
        await self._runtime.close()

    async def __aenter__(self) -> "DirectPlaywrightCrawler":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def fetch(self, *, url: str) -> dict[str, Any]:
        """Read a page the cheapest way that works: plain HTTP, then a full page load.

        The plain tier is skipped when it is off (``scrape_http_first``), when
        TinySearch reads pages through the operator's own browser
        (``browser_url``), when the browser holds a saved session for the
        page's site (sessions live in the browser), or when this domain needed
        the browser recently. Its HTML is read with the same
        extractor as a full load (``render_html``: JavaScript off, stylesheets
        only), so the output looks the same whichever tier served it. The
        result's ``metadata`` names the tier and why it escalated, if it did.

        A plain page that was readable but may be incomplete (its scripts hold
        or reveal more) is kept while the browser loads the page. When the
        browser load fails or reads less, the plain page is returned, with
        ``browser_outcome`` saying why.
        """
        reason = self._plain_tier_skip_reason(url)
        readable_plain: dict[str, Any] | None = None
        if reason is None:
            page, reason, readable_plain = await self._try_plain_tier(url)
            if page is not None:
                return page
            if _says_domain_needs_browser(reason):
                _remember_needs_browser(url)
        try:
            result = await self.arun(url=url)
        except Exception as exc:
            from tinysearch.services.http_fetch_service import DocumentResponse

            if readable_plain is None or isinstance(exc, DocumentResponse):
                raise
            return _plain_page_after_browser(readable_plain, url, reason, f"error:{type(exc).__name__}")
        if readable_plain is not None:
            outcome = _browser_read_less(result, readable_plain)
            if outcome:
                return _plain_page_after_browser(readable_plain, url, reason, outcome)
        metadata = dict(result.get("metadata") or {})
        metadata["fetch_tier"] = "browser"
        if reason:
            metadata["escalation_reason"] = reason
        result["metadata"] = metadata
        return result

    def _plain_tier_skip_reason(self, url: str) -> str | None:
        if not self._config.get("scrape_http_first"):
            return ""  # off: not an escalation, so no reason is recorded
        if str(self._config.get("browser_url") or "").strip():
            return "own_browser"
        if _has_saved_session(url, self._runtime.storage_state_path()):
            return "signed_in"
        if _recently_needed_browser(url):
            return "domain_hint"
        return None

    async def _try_plain_tier(
        self, url: str
    ) -> tuple[dict[str, Any] | None, str, dict[str, Any] | None]:
        """The page from a plain fetch, or None and why the browser is needed.

        The third value is the plain page when it was readable but escalated
        because it may be incomplete, for use if the browser load reads less.
        """
        from tinysearch.services.fetch_escalation import page_needs_next_step, visible_word_count
        from tinysearch.services.http_fetch_service import (
            DOCUMENT_CONTENT_TYPES,
            DocumentResponse,
            PlainFetchError,
            fetch_plain,
            plain_response_needs_browser,
            prose_words,
            script_prose_words,
            script_share,
            static_text_words,
        )
        from tinysearch.services.url_safety_service import BlockedUrlError, InvalidUrlError

        try:
            plain = await fetch_plain(url, config=self._config)
        except (InvalidUrlError, BlockedUrlError):
            raise  # a refused hop is refused for the browser too
        except (PlainFetchError, httpx.HTTPError) as exc:
            return None, f"plain_fetch_failed:{type(exc).__name__}", None
        if plain["status"] < 400 and plain["content_type"] in DOCUMENT_CONTENT_TYPES:
            raise DocumentResponse(plain["final_url"])
        if plain["status"] in _FINAL_PLAIN_STATUSES:
            # Not found, gone, or asked for fewer requests: that is the answer.
            # Loading the page again in the browser would only ask twice.
            return {
                "url": plain["final_url"],
                "redirected_url": plain["final_url"],
                "html": plain["html"],
                "markdown_raw": "",
                "metadata": {"title": "", "status": plain["status"], "fetch_tier": "http"},
            }, "", None
        reason = plain_response_needs_browser(plain["status"], plain["content_type"], plain["html"])
        if reason:
            return None, reason, None
        rendered = await self.render_html(html=plain["html"], url=plain["final_url"])
        page = {
            "url": plain["final_url"],
            "redirected_url": plain["final_url"],
            "html": plain["html"],
            "markdown_raw": str(rendered.get("markdown_raw") or ""),
            "metadata": {
                "title": rendered.get("title") or "",
                "status": plain["status"],
                "fetch_tier": "http",
            },
        }
        min_words = max(int(self._config.get("scrape_fallback_min_words") or 0), _PLAIN_TIER_MIN_WORDS)
        if page_needs_next_step(page, min_words=min_words):
            return None, "too_little_text", None
        # A short page whose HTML is largely script is usually an app that
        # builds its content in the browser, with only menus and a footer in
        # the HTML itself.
        shown_words = visible_word_count(page["markdown_raw"])
        if (
            shown_words < _SCRIPT_BUILT_MAX_WORDS
            and script_share(plain["html"]) >= _SCRIPT_BUILT_MIN_SHARE
        ):
            return None, "script_built_page", page
        if shown_words < _HIDDEN_TEXT_MAX_SHARE * static_text_words(plain["html"]):
            return None, "hidden_text", page
        shown = prose_words(page["markdown_raw"])
        unshown = len(script_prose_words(plain["html"]) - shown)
        if unshown >= max(_SCRIPT_CONTENT_MIN_UNSHOWN_WORDS, len(shown)):
            return None, "script_content", page
        return page, "", None

    async def arun(self, *, url: str, config: Any = None) -> dict[str, Any]:
        """Load the page in the browser and read it.

        When a fallback browser is configured and the load needs the next
        step (see fetch_escalation: a 403, 429 or 503, or fewer than
        ``scrape_fallback_min_words`` words), the page is loaded there too.
        After a status, the fallback browser's page is used; after a short
        page, it is used when it reads as a full page. Otherwise, or if the
        fallback browser can't be reached, the first load stands, for the
        caller's own next steps to handle.
        """
        del config
        from tinysearch.services.fetch_escalation import page_needs_next_step

        result = await self._load(url, fallback=False)
        min_words = int(self._config.get("scrape_fallback_min_words") or 0)
        if not self._runtime.has_fallback or not page_needs_next_step(result, min_words=min_words):
            return result
        try:
            fallback_result = await self._load(url, fallback=True)
        except FallbackBrowserError:
            return result
        if result["metadata"].get("status") in REFUSED_STATUSES:
            return fallback_result
        if not page_needs_next_step(fallback_result, min_words=min_words):
            return fallback_result
        return result

    async def _load(self, url: str, *, fallback: bool) -> dict[str, Any]:
        context = await self._runtime.new_context(fallback=fallback)
        try:
            await context.route("**/*", _route_scrape_request)
            page = await context.new_page()
            try:
                response = await page.goto(url, wait_until="domcontentloaded")
            except Exception as exc:
                if "Download is starting" in str(exc):
                    from tinysearch.services.http_fetch_service import DocumentResponse

                    raise DocumentResponse(url) from exc
                raise
            if fallback:
                response = await settle_refused(page, response)
            await self._settle(page)
            html, text = await _read_settled_page(page)
            try:
                title = await page.title()
            except Exception:
                title = ""
            return {
                "url": page.url or url,
                "redirected_url": page.url or url,
                "html": html,
                "markdown_raw": text,
                "metadata": {
                    "title": title,
                    "status": getattr(response, "status", None) if response else None,
                },
            }
        finally:
            await context.close()

    async def render_html(self, *, html: str, url: str | None = None) -> dict[str, Any]:
        """Extract text from HTML fetched elsewhere, the same way `arun` does.

        The HTML came from an outside service, so it renders with JavaScript
        off. Given the page's URL, it renders at that URL and loads only its
        stylesheets (see `_stylesheet_route`), so CSS-hidden content stays
        hidden. Without a URL, or if the URL is not fetchable, every request is
        aborted and the HTML renders exactly as supplied.
        """
        blocked_domains = list(self._config.get("blocked_domains") or [])
        if url:
            try:
                await asyncio.to_thread(assert_url_is_fetchable, url, blocked_domains)
            except Exception:
                url = None
        context = await self._runtime.new_context(java_script_enabled=False)
        try:
            page = await context.new_page()
            if url:
                await context.route("**/*", _stylesheet_route(html=html, blocked_domains=blocked_domains))
                with suppress(Exception):
                    # A slow stylesheet only means the page is read without it.
                    await page.goto(url, wait_until="load", timeout=_STYLESHEET_WAIT_MS)
            else:
                await context.route("**/*", _abort_every_request)
                await page.set_content(html, wait_until="domcontentloaded")
            text = await _accessibility_text(page)
            try:
                title = await page.title()
            except Exception:
                title = ""
            return {"markdown_raw": text, "title": title}
        finally:
            await context.close()


async def render_html_text(
    html: str, *, crawler: Any | None = None, url: str | None = None
) -> dict[str, Any]:
    """Render supplied HTML (see `render_html`) on the shared crawler, or a short-lived one."""
    if crawler is not None:
        return await crawler.render_html(html=html, url=url)
    async with create_browser_crawler() as owned_crawler:
        return await owned_crawler.render_html(html=html, url=url)


def create_browser_crawler(config: Mapping[str, Any] | None = None) -> DirectPlaywrightCrawler:
    """Construct the reusable direct-Playwright renderer used by scrape."""
    return DirectPlaywrightCrawler(config)


class BrowserCrawlerSession:
    """Lazily reuse one direct Playwright browser across server requests."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._crawler: DirectPlaywrightCrawler | None = None
        self._active_leases = 0
        self._idle_task: asyncio.Task[None] | None = None
        self._idle_seconds = 300.0

    @property
    def started(self) -> bool:
        return self._crawler is not None

    def _cancel_idle_task(self) -> None:
        task, self._idle_task = self._idle_task, None
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _close_crawler(self, crawler: DirectPlaywrightCrawler | None) -> None:
        if crawler is None:
            return
        with suppress(Exception):
            await crawler.close()

    async def _close_after_idle(self) -> None:
        try:
            await asyncio.sleep(self._idle_seconds)
            async with self._lock:
                if self._active_leases:
                    return
                crawler, self._crawler = self._crawler, None
                self._idle_task = None
            await self._close_crawler(crawler)
        except asyncio.CancelledError:
            return

    @asynccontextmanager
    async def lease(self, config: Mapping[str, Any]):
        async with self._lock:
            self._cancel_idle_task()
            self._idle_seconds = float(
                config.get("browser_idle_shutdown_seconds") or 300.0
            )
            if self._crawler is None:
                crawler = create_browser_crawler(config)
                try:
                    await crawler.start()
                except Exception:
                    await self._close_crawler(crawler)
                    raise
                self._crawler = crawler
            self._active_leases += 1
            crawler = self._crawler
        try:
            yield crawler
        finally:
            async with self._lock:
                self._active_leases = max(0, self._active_leases - 1)
                if self._active_leases == 0 and self._crawler is not None:
                    self._idle_task = asyncio.create_task(self._close_after_idle())

    async def close(self) -> None:
        task = self._idle_task
        self._cancel_idle_task()
        if task is not None and task is not asyncio.current_task():
            with suppress(asyncio.CancelledError):
                await task
        async with self._lock:
            crawler, self._crawler = self._crawler, None
            self._active_leases = 0
        await self._close_crawler(crawler)


def url_path_suffix(url: str) -> str:
    return urlparse(url).path.lower().rsplit(".", 1)[-1] if "." in urlparse(url).path else ""


def is_document_url(url: str) -> bool:
    return url_path_suffix(url) in {"pdf", "docx", "doc"}


def _extract_pdf_text(data: bytes) -> str:
    with tempfile.SpooledTemporaryFile(max_size=20 * 1024 * 1024) as tmp:
        tmp.write(data)
        tmp.seek(0)
        reader = PdfReader(tmp)
        pages: list[str] = []
        try:
            title = str((reader.metadata.title if reader.metadata else None) or "").strip()
        except Exception:
            title = ""
        if _is_real_title(title):
            pages.append(f"# {title}")
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"## Page {idx}\n\n{text}")
        return "\n\n".join(pages).strip()


# A title field that holds the name of the file the document was made from
# ("report_final.indd", "Microsoft Word - notes.docx") or an editor's default.
_FILE_NAME_TITLE_RE = re.compile(
    r"\.(?:docx?|pdf|indd|qxd|qxp|tex|rtf|odt|pages|pptx?|key|txt|html?)$", re.IGNORECASE
)
_DEFAULT_TITLES = frozenset({"untitled", "untitled document", "document", "title", "slide 1"})


def _is_real_title(title: str) -> bool:
    """Whether a document's title field names the document, not its source file."""
    return bool(title) and not _FILE_NAME_TITLE_RE.search(title) and title.casefold() not in _DEFAULT_TITLES


def _extract_docx_text(data: bytes) -> str:
    with tempfile.SpooledTemporaryFile(max_size=20 * 1024 * 1024) as tmp:
        tmp.write(data)
        tmp.seek(0)
        document = Document(tmp)
        parts: list[str] = []
        title = str(document.core_properties.title or "").strip()
        if _is_real_title(title):
            parts.append(f"# {title}")
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if text:
                parts.append(text)
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n\n".join(parts).strip()


_DOCUMENT_TITLE_MAX_CHARS = 160


def document_title(text: str) -> str:
    """A document's title: its own, set as a leading ``# `` line, or its first line of text.

    A first line that wraps onto the next carries on while the next line starts
    in lowercase, so "Measuring short-form factuality in" / "large language
    models" reads as one title and the author line after it does not join.
    """
    lines = [" ".join(line.split()) for line in text.splitlines()]
    for index, line in enumerate(lines):
        if not line or line.startswith("## Page "):
            continue
        if line.startswith("# "):
            return line[2:].strip()[:_DOCUMENT_TITLE_MAX_CHARS]
        for following in lines[index + 1:]:
            if not following[:1].islower() or len(line) >= _DOCUMENT_TITLE_MAX_CHARS:
                break
            line = f"{line} {following}"
        return line[:_DOCUMENT_TITLE_MAX_CHARS]
    return ""


def document_type(url: str, content_type: str, data: bytes) -> str | None:
    """'pdf', 'docx', or None: from the URL's suffix, then the Content-Type, then the bytes."""
    from tinysearch.services.http_fetch_service import DOCUMENT_CONTENT_TYPES

    suffix = url_path_suffix(url)
    if suffix in {"pdf", "docx"}:
        return suffix
    if content_type in DOCUMENT_CONTENT_TYPES:
        return DOCUMENT_CONTENT_TYPES[content_type]
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"PK") and b"word/" in data[:65536]:
        return "docx"
    return None


def extract_document_text(
    url: str,
    *,
    timeout_seconds: float = 30.0,
    config: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Download a PDF or DOCX (every redirect checked, size capped) and extract its text."""
    from tinysearch.services.http_fetch_service import download_document

    if url_path_suffix(url) == "doc":
        raise ValueError("legacy .doc files are not supported; use PDF or DOCX")
    download = download_document(url, config=config or {}, timeout=timeout_seconds)
    kind = document_type(download["final_url"], download["content_type"], download["body"])
    if kind == "pdf":
        return _extract_pdf_text(download["body"]), "pdf"
    if kind == "docx":
        return _extract_docx_text(download["body"]), "docx"
    raise ValueError(f"unsupported document type: {download['content_type'] or 'unknown'}")


def _tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_./:#-]+", text.lower())


def rank_chunks_bm25(
    query: str,
    chunks: list[dict],
    top_k: int = 5,
) -> list[dict]:
    if not query or not chunks:
        return []

    corpus = [_tokenize_for_bm25(chunk["text"]) for chunk in chunks]
    bm25 = BM25Okapi(corpus)
    query_tokens = _tokenize_for_bm25(query)
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(zip(chunks, scores), key=lambda item: item[1], reverse=True)

    return [
        {
            "chunk_id": chunk["chunk_id"],
            "heading": chunk["heading"],
            "score": float(score),
            "tokens": chunk["tokens"],
            "text": chunk["text"],
        }
        for chunk, score in ranked[:top_k]
    ]


def _result_field(result: Any, key: str, default: Any = "") -> Any:
    if isinstance(result, Mapping):
        return result.get(key, default)
    return getattr(result, key, default)


async def fetch_html_for_query(
    url: str,
    user_query: str | None,
    *,
    crawler: Any | None = None,
) -> dict[str, Any]:
    """Fetch a page (plain HTTP or a full load, see `DirectPlaywrightCrawler.fetch`).

    Returns accessibility text plus full HTML.
    """
    del user_query
    ensure_utf8_stdio()

    with span_scope(
        "tinysearch.browser",
        operation="browser",
    ) as browser_telemetry:
        if crawler is not None:
            result = await crawler.fetch(url=url)
        else:
            async with create_browser_crawler() as owned_crawler:
                result = await owned_crawler.fetch(url=url)
        metadata_obj = _result_field(result, "metadata", {})
        metadata = dict(metadata_obj) if isinstance(metadata_obj, Mapping) else {}
        tier = str(metadata.get("fetch_tier") or "browser")
        browser_telemetry.complete(
            attributes={
                "tinysearch.browser.used": tier == "browser",
                "tinysearch.fetch.tier": tier,
                "tinysearch.fetch.escalation_reason": str(metadata.get("escalation_reason") or ""),
            }
        )

    final_url = (
        _result_field(result, "redirected_url", None)
        or _result_field(result, "url", None)
        or url
    )

    return {
        "final_url": str(final_url),
        "html": str(_result_field(result, "html", "") or ""),
        "markdown_raw": str(_result_field(result, "markdown_raw", "") or ""),
        "metadata": metadata,
    }


async def crawl(
    url: str,
    max_return_tokens: int = 100000,
    encoding_name: str = "o200k_base",
    *,
    user_query: str | None = None,
    crawler: Any | None = None,
) -> dict:
    page = await fetch_html_for_query(
        url,
        user_query,
        crawler=crawler,
    )
    markdown_raw = _truncate_to_max_tokens(
        page["markdown_raw"], max_return_tokens, encoding_name
    )
    markdown_body, markdown_source = markdown_raw.strip(), "raw"
    return {
        "url": page["final_url"],
        "max_return_tokens": max_return_tokens,
        "html": page["html"],
        "markdown_raw": markdown_raw,
        "markdown": markdown_body,
        "markdown_source": markdown_source,
        "tokens_raw": token_count(markdown_raw, encoding_name),
    }


async def crawl_search(
    url: str,
    user_query: str,
    top_k: int = 5,
    max_chunk_tokens: int = 500,
    overlap_tokens: int = 80,
    max_return_tokens: int | None = None,
    encoding_name: str = "o200k_base",
) -> dict:
    """Legacy helper: fetch once, then run TinySearch local BM25 over chunks."""
    ensure_utf8_stdio()

    if is_document_url(url):
        markdown_raw, document_type = await asyncio.to_thread(extract_document_text, url)
        html = ""
    else:
        page = await fetch_html_for_query(
            url=url,
            user_query=user_query,
        )
        markdown_raw = page["markdown_raw"]
        html = page["html"]
        document_type = None

    chunks = chunk_text(
        text=markdown_raw,
        max_chunk_tokens=max_chunk_tokens,
        overlap_tokens=overlap_tokens,
        encoding_name=encoding_name,
    )
    ranked_chunks = rank_chunks_bm25(query=user_query, chunks=chunks, top_k=top_k)

    if max_return_tokens is not None:
        for chunk in ranked_chunks:
            tokens = encode_tokens(chunk["text"], encoding_name)
            if len(tokens) > max_return_tokens:
                chunk["text"] = decode_tokens(tokens[:max_return_tokens], encoding_name)
                chunk["tokens"] = max_return_tokens

    result = {
        "url": url,
        "query": user_query,
        "html": html,
        "markdown_raw": markdown_raw,
        "tokens_raw": token_count(markdown_raw, encoding_name),
        "chunks_total": len(chunks),
        "chunks": chunks,
        "ranked_chunks": ranked_chunks,
    }
    if document_type is not None:
        result["document_type"] = document_type
    return result
