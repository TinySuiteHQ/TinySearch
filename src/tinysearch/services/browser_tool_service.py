"""Browser automation implemented directly on Playwright's Python API.

TinySearch uses Playwright directly for both scraping and browser automation,
so the tools below are thin adapters over the same browser API and installed
Chromium runtime as the scrape pipeline. Interactive sessions remain isolated
from concurrent scrape contexts.

What makes this workable is Playwright's own accessibility snapshot. It
labels every node with a stable `[ref=eNN]`, and the `aria-ref=` selector
engine turns one of those labels back into a real locator. So a model reads
a compact tree, names a node, and TinySearch clicks it with genuine CDP
input events -- trusted, auto-waiting, and framework-agnostic. Nothing here
synthesizes DOM events or invents CSS selectors.

Token cost is controlled structurally rather than by truncation: the
snapshot's `depth` produces a shallower *valid* tree instead of a string cut
in half. On a large page that is the difference between ~600 and ~33,000
characters.

Sessions are isolated and seeded from an optional storage-state file, so a
cookie banner accepted once is not paid for on every later navigation while
no browser profile lock is taken.

`aria_snapshot(mode="ai")` is a recent and historically unstable API -- the
parameter was `ref: bool` in Playwright 1.52, absent in 1.54-1.58, and
became `mode`/`depth` in 1.59. `ensure_supported()` therefore checks for it
explicitly rather than failing later with an opaque TypeError.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import re
import time
import weakref
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from tinysearch.services.blocked_host_cache import SHARED_REFUSED_HOSTS
from tinysearch.services.browser_runtime_service import (
    FallbackBrowserError,
    PlaywrightRuntime,
    refused,
    settle_refused,
    storage_state_for,
)
from tinysearch.telemetry import span_scope

MINIMUM_PLAYWRIGHT_VERSION = "1.59"

# browser_screenshots: a viewport JPEG small enough to stream to a chat page
# after every action (tens of kilobytes), never a full-page capture.
SCREENSHOT_QUALITY = 55
SCREENSHOT_TIMEOUT_MS = 3000
# browser_screenshots_for_model: the model's copy of that picture, scaled to
# browser_screenshots_for_model_width. Image tokens follow the pixel count, not
# the file size, so this copy can afford a higher JPEG quality.
MODEL_SCREENSHOT_QUALITY = 80
# How long to spend finding where a click or type lands, for the cursor drawn
# on the picture. Past it the action goes ahead and the picture has no cursor.
AIM_TIMEOUT_MS = 1500

# The cursor drawn on a screenshot: TinySuite's own pointer, the macOS-style
# arrow from the product demo videos (tinysuite-site demos/shared/browser.mjs),
# with the same outline and shadow. Its tip is the point. On the action that
# pressed there it dips to 88% around the tip, as it does in the videos; the
# brand has no ripples or rings on clicks. It is a pseudo-element on the root,
# added by Playwright for the capture only (screenshot(style=)), so the page's
# own DOM and scripts never see it.
_CURSOR_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='30' height='30' viewBox='0 0 30 30'>"
    "<path d='M5.5 3.2v19.1c0 .5.6.8 1 .4l4.3-4.1 2.8 6.4c.3.6 1 .9 1.6.6l1.6-.7c.6-.3.9-1 .6-1.6"
    "l-2.8-6.3h5.9c.5 0 .8-.6.4-1L6.5 2.8c-.4-.4-1-.1-1 .4z' fill='black' stroke='white' "
    "stroke-width='1.7' stroke-linejoin='round'/></svg>"
)
# Drawn at 1.5x the videos' 30px: the same pointer, but these pictures are
# usually shown shrunk in a chat, where 30px all but disappears.
_CURSOR_SCALE = 1.5
_CURSOR_SIZE = 30 * _CURSOR_SCALE
# Where the tip sits in the drawing.
_CURSOR_TIP = (5.0 * _CURSOR_SCALE, 3.0 * _CURSOR_SCALE)
_PRESS_SCALE = 0.88


def _svg_url(svg: str) -> str:
    return "url(\"data:image/svg+xml," + svg.replace("<", "%3C").replace(">", "%3E").replace("#", "%23") + "\")"


def cursor_style(x: float, y: float, *, pressed: bool) -> str:
    """The capture-only stylesheet that draws the cursor with its tip at (x, y) in CSS pixels."""
    scale = _PRESS_SCALE if pressed else 1.0
    size = _CURSOR_SIZE * scale
    left = x - _CURSOR_TIP[0] * scale
    top = y - _CURSOR_TIP[1] * scale
    return (
        ":root::after { content: '' !important; display: block !important; position: fixed !important; "
        f"left: {left:.1f}px !important; top: {top:.1f}px !important; right: auto !important; bottom: auto !important; "
        f"width: {size:.1f}px !important; height: {size:.1f}px !important; margin: 0 !important; padding: 0 !important; "
        "border: 0 !important; z-index: 2147483647 !important; pointer-events: none !important; "
        "transform: none !important; opacity: 1 !important; "
        f"background: {_svg_url(_CURSOR_SVG)} 0 0 / 100% 100% no-repeat !important; "
        "filter: drop-shadow(0 4.5px 7.5px rgba(0, 0, 0, .28)) !important; }"
    )

# The tool surface TinySearch exposes. Deliberately excludes anything that
# evaluates arbitrary code in the page, and anything with a real-world side
# effect (form fill, file upload, drag/drop): a page's own rendered text is
# untrusted input, and it must not be able to reach a tool that runs code.
TOOL_NAMES = (
    "navigate",
    "look",
    "click",
    "type",
    "select",
    "hover",
    "scroll",
    "press",
    "back",
    "forward",
    "wait_for",
    "tabs",
    "close",
)

# Arguments that shape what a call *returns* rather than what it does. Every
# operation handing back a view of the page accepts them, because finding is
# not a sibling of clicking -- it is a filter on the result. Without that, an
# agent pays for a whole tree after each action and then pays again to narrow
# it; with it, a click that reveals a table can return only the table.
VIEW_ARGUMENTS = ("find", "depth")

# MCP has no way to group or nest tools: `tools/list` is flat, and every
# schema is re-sent to the model on every request. So the thirteen operations
# are published as two tools. `navigate` stays first-class -- it is the entry
# point, the only operation that does not need a page already open, and the
# one a model reaches for first -- while the remaining twelve are one page
# session's lifecycle and fold behind `browser_act(action=...)`.
ACT_ACTIONS = (
    "look",
    "click",
    "type",
    "select",
    "hover",
    "scroll",
    "press",
    "back",
    "forward",
    "wait_for",
    "tabs",
    "close",
)

# Keys `press` sends. A fixed list of navigation and dismissal keys: no
# modifier combinations, so a page cannot be driven into a shortcut that
# saves, prints, or opens something.
PRESS_KEYS = (
    "Escape",
    "Enter",
    "Tab",
    "Shift+Tab",
    "Space",
    "Backspace",
    "ArrowUp",
    "ArrowDown",
    "ArrowLeft",
    "ArrowRight",
    "PageUp",
    "PageDown",
    "Home",
    "End",
)

SCROLL_DIRECTIONS = ("down", "up", "bottom", "top")

# `bottom` and `top` scroll a screen at a time until the page stops moving,
# so content a page adds as it is scrolled loads on the way. A page that keeps
# adding content stops after this many screens.
SCROLL_MAX_SCREENS = 30
# How long one screen of scrolling may take to land. The wheel event returns
# before the page has moved.
SCROLL_STEP_TIMEOUT_MS = 1000
SCROLL_POLL_MS = 50
# A fixed, read-only expression, never model input: how far down the page the
# view is, for the header every view starts with.
_PAGE_EXTENT = "() => [scrollY, innerHeight, document.documentElement.scrollHeight]"

# A fixed, read-only expression, never model input: where the page is scrolled
# to, including the scrolling panel under the middle of the page, if any.
_SCROLL_POSITION = """() => {
  let node = document.elementFromPoint(innerWidth / 2, innerHeight / 2);
  while (node && node !== document.scrollingElement) {
    const style = getComputedStyle(node);
    if (node.scrollHeight > node.clientHeight && /(auto|scroll)/.test(style.overflowY)) break;
    node = node.parentElement;
  }
  return [scrollX, scrollY, node ? node.scrollTop : 0];
}"""

# A fixed expression, never model input, run in a context of its own (never
# the page the agent works on): scales a JPEG down to [width, height] and
# returns it re-encoded. The browser does the image work, so TinySearch needs
# no image library. Halving step by step, each step averaging neighbouring
# pixels, keeps thin strokes such as small text from breaking up the way a
# single large jump can.
_SCALE_JPEG = """async ([data, width, height, quality]) => {
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  let source = await createImageBitmap(new Blob([bytes], { type: "image/jpeg" }));
  const draw = (image, w, h) => {
    const canvas = new OffscreenCanvas(w, h);
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(image, 0, 0, w, h);
    return canvas;
  };
  let w = source.width;
  let h = source.height;
  while (w / 2 >= width && h / 2 >= height) {
    w = Math.round(w / 2);
    h = Math.round(h / 2);
    source = draw(source, w, h);
  }
  const blob = await draw(source, width, height).convertToBlob({ type: "image/jpeg", quality });
  const out = new Uint8Array(await blob.arrayBuffer());
  let text = "";
  for (let i = 0; i < out.length; i += 0x8000) {
    text += String.fromCharCode.apply(null, out.subarray(i, i + 0x8000));
  }
  return btoa(text);
}"""

# How long select, scroll and press wait for the network to go quiet before
# returning the view: a dropdown that reloads the page, content loaded as the
# page scrolls, and a key that submits a form all change the page a moment
# after the action itself returns.
SETTLE_MS = 1500

# Which arguments each folded action actually consumes. A flat dispatcher
# cannot express "click requires target" in JSON Schema, so the requirement is
# enforced here and reported as a precise error instead of a TypeError.
_ACT_PARAMETERS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # action: (accepted, required)
    "look": (VIEW_ARGUMENTS, ()),
    "click": (("target", *VIEW_ARGUMENTS), ("target",)),
    "type": (("target", "text", "submit", *VIEW_ARGUMENTS), ("target", "text")),
    "select": (("target", "text", *VIEW_ARGUMENTS), ("target", "text")),
    "hover": (("target", *VIEW_ARGUMENTS), ("target",)),
    "scroll": (("target", "direction", *VIEW_ARGUMENTS), ()),
    "back": (VIEW_ARGUMENTS, ()),
    "forward": (VIEW_ARGUMENTS, ()),
    "press": (("key", "target", *VIEW_ARGUMENTS), ("key",)),
    "wait_for": (("time_seconds", "text", "text_gone", *VIEW_ARGUMENTS), ()),
    "tabs": (("action", "index", *VIEW_ARGUMENTS), ()),
    "close": ((), ()),
}

_REF_PATTERN = re.compile(r"^[A-Za-z0-9_]+$")


class BrowserToolError(Exception):
    """A browser tool could not complete."""


class BrowserDisabledError(BrowserToolError):
    """Browser tools were called while `browser_backend` is "off"."""


class BrowserHostRefusedError(BrowserToolError):
    """navigate was asked for a host that refused automated access a moment ago."""


def _refused_host_ttl(config: Mapping[str, Any]) -> float:
    return float(config.get("scrape_refused_host_ttl_seconds") or 0.0)


def resolve_act_arguments(action: str, supplied: Mapping[str, Any]) -> dict[str, Any]:
    """Select the arguments one folded action uses, and check the required ones.

    Arguments meant for a different action are dropped rather than rejected:
    a model that sends a stray `depth` alongside a click should get the click,
    not an error about an argument that simply does not apply here.
    """
    if action not in _ACT_PARAMETERS:
        raise BrowserToolError(
            f"action must be one of {list(ACT_ACTIONS)}, not {action!r}"
        )
    accepted, required = _ACT_PARAMETERS[action]
    # The MCP dispatcher uses "" / 0 rather than null for absent optional
    # arguments: a nullable JSON-Schema type costs an anyOf block per
    # parameter, and this tool has nine of them. Booleans are exempt --
    # False is a real value -- as is any argument whose own zero is
    # meaningful, such as a tab index.
    resolved = {}
    for key, value in supplied.items():
        if key not in accepted or value is None:
            continue
        if not isinstance(value, bool) and key != "index" and value in ("", 0, 0.0):
            continue
        resolved[key] = value
    missing = [key for key in required if resolved.get(key) in (None, "")]
    if missing:
        raise BrowserToolError(
            f"browser action {action!r} requires {', '.join(missing)}"
        )
    return resolved


def model_screenshot_size(width: int, height: int, wanted: int) -> tuple[int, int] | None:
    """The model's picture size for a `width` x `height` capture, or None to send it as is.

    Never wider than the capture: a picture is only ever scaled down. The
    height keeps the capture's shape. No width asked for (0) is the capture as is.
    """
    if wanted <= 0 or wanted >= width:
        return None
    return wanted, max(1, round(height * wanted / width))


def scale_cursor(cursor: Mapping[str, Any] | None, factor: float) -> dict[str, Any] | None:
    """The pointer's position on a picture scaled by `factor`."""
    if cursor is None:
        return None
    return {**cursor, "x": round(cursor["x"] * factor), "y": round(cursor["y"] * factor)}


def screenshots_wanted(config: Mapping[str, Any]) -> bool:
    """Picture the page after each action: for the person watching, the model, or both."""
    return bool(config.get("browser_screenshots") or config.get("browser_screenshots_for_model"))


def _screens(count: float) -> str:
    if count < 1:
        return "less than a screen"
    rounded = round(count)
    return f"about {rounded} screen{'s' if rounded != 1 else ''}"


async def _goto(page: Any, url: str) -> Any:
    """Open `url` in `page`; a URL that downloads a file says so plainly."""
    try:
        return await page.goto(url, wait_until="domcontentloaded")
    except Exception as exc:
        if "Download is starting" in str(exc):
            raise BrowserToolError(
                f"{url} is a file to download, not a page; scrape_urls reads PDF and Word files"
            ) from exc
        raise


async def _scroll_position(page: Any) -> Any:
    """Where the page is scrolled; None when it is moving on to another document."""
    try:
        return await page.evaluate(_SCROLL_POSITION)
    except Exception as exc:
        if "context was destroyed" in str(exc) or "navigat" in str(exc):
            return None
        raise


def describe_scroll(top: float, screen: float, total: float) -> str:
    """The header line saying where the view is on the page, in screens.

    `top` is how far the page is scrolled, `screen` the viewport height and
    `total` the page height, all in CSS pixels.
    """
    if screen <= 0 or total <= screen * 1.05:
        return "- Scroll: the whole page is in view"
    above = max(0.0, top / screen)
    below = max(0.0, (total - top - screen) / screen)
    percent = round(min(1.0, max(0.0, top / (total - screen))) * 100)
    if percent <= 1:
        return f"- Scroll: top of the page; {_screens(below)} below"
    if percent >= 99:
        return f"- Scroll: bottom of the page; {_screens(above)} above"
    return f"- Scroll: {percent}% down; {_screens(above)} above, {_screens(below)} below"


def browser_backend_enabled(config: Mapping[str, Any]) -> bool:
    return str(config.get("browser_backend") or "playwright").strip().lower() != "off"


def ensure_supported() -> None:
    """Fail early, and legibly, on a Playwright too old for AI-mode snapshots."""
    from playwright.async_api import Locator

    signature = inspect.signature(Locator.aria_snapshot)
    if "mode" not in signature.parameters:
        import importlib.metadata as metadata

        try:
            found = metadata.version("playwright")
        except Exception:  # pragma: no cover - metadata should always exist
            found = "unknown"
        raise BrowserToolError(
            f"browser tools need playwright >= {MINIMUM_PLAYWRIGHT_VERSION} for "
            f"accessibility snapshots with element refs, but {found} is installed"
        )


def _validate_ref(target: str) -> str:
    """Accept only a snapshot ref, never a raw selector.

    Constraining the target to a ref the model actually observed keeps a page
    from talking a model into addressing arbitrary nodes, and keeps this from
    becoming a selector-injection surface.
    """
    value = (target or "").strip()
    if not value or not _REF_PATTERN.match(value):
        raise BrowserToolError(
            f"target must be an element ref from a snapshot, such as 'e42', not {target!r}"
        )
    return value


def cap(text: str, char_budget: int) -> str:
    """Trim a response that outgrew its budget, and say how to ask for less.

    `find` and `depth` are the better levers, so the message points at them
    rather than silently swallowing the rest of the page.
    """
    if char_budget <= 0 or len(text) <= char_budget:
        return text
    return (
        text[:char_budget]
        + f"\n\n[tinysearch: showing the first {char_budget} of {len(text)} characters -- "
        "everything above this line is complete, everything after it was cut off. "
        "Pass find= to return only the matching nodes, or a smaller depth.]"
    )


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _record_bounds(lines: list[str], index: int, max_lines: int = 30) -> tuple[int, int]:
    """Grow a match outward to its enclosing record instead of a fixed window.

    An aria-snapshot nests each record (one video, one result row) several
    levels deep -- a heading and the views/date a few fields below it share a
    common ancestor well above the heading's immediate parent, so a fixed
    +/-2 line window around the heading cuts the date off entirely. Climbing
    to successive ancestors and taking each one's whole subtree, as long as
    it still fits `max_lines`, finds that common ancestor without knowing
    anything about the page: the shared list container (every sibling
    record at once) blows the budget and stops the climb one level below
    it, which is the record boundary.
    """
    best = max(0, index - 2), min(len(lines), index + 3)
    root = index
    indent = _indent(lines[root])
    while True:
        # Search from the current root, not the padded window -- starting
        # from the fallback's edge would skip straight past the true
        # immediate parent whenever it falls inside that +/-2 padding.
        parent = root - 1
        while parent >= 0 and _indent(lines[parent]) >= indent:
            parent -= 1
        if parent < 0:
            return best
        parent_indent = _indent(lines[parent])
        subtree_end = parent + 1
        while subtree_end < len(lines) and _indent(lines[subtree_end]) > parent_indent:
            subtree_end += 1
        if subtree_end - parent > max_lines:
            return best
        best = (parent, subtree_end)
        root, indent = parent, parent_indent


_UNNAMED_HEADING_RE = re.compile(r"^(?P<indent>\s*)- heading(?P<attrs>(?: \[[^\]]*\])*):\s*$")
# The text a snapshot line carries: a quoted name (`link "Task groups"`), or a
# value after the colon (`text: Task groups`). Link targets (`/url:`) are not text.
_LINE_NAME_RE = re.compile(r'^\s*- [a-z][\w-]* "((?:[^"\\]|\\.)*)"')
_LINE_VALUE_RE = re.compile(r"^\s*- (?!/)[^:]*?: (.+)$")
_HEADING_NAME_MAX_CHARS = 120


def _line_text(line: str) -> str:
    if match := _LINE_NAME_RE.match(line):
        return match.group(1).replace('\\"', '"')
    if match := _LINE_VALUE_RE.match(line):
        value = match.group(1).strip()
        if len(value) > 1 and value[0] == value[-1] == '"':
            value = value[1:-1].replace('\\"', '"')
        return value
    return ""


def name_headings(snapshot: str) -> str:
    """Give each heading with no name of its own the text inside it.

    Some sites build a heading around a link or a span, and the snapshot then
    shows `- heading [level=2]:` with the words one level down. Naming the
    heading line after them lets `find` locate a section by its heading text,
    as it does on every other site. The heading's children are kept.
    """
    lines = snapshot.splitlines()
    for index, line in enumerate(lines):
        match = _UNNAMED_HEADING_RE.match(line)
        if match is None:
            continue
        indent = len(match["indent"])
        words: list[str] = []
        for child in lines[index + 1:]:
            if len(child) - len(child.lstrip(" ")) <= indent:
                break
            text = _line_text(child)
            if text and (not words or words[-1] != text):
                words.append(text)
        name = " ".join(" ".join(words).split())[:_HEADING_NAME_MAX_CHARS]
        if name:
            quoted = name.replace("\\", "\\\\").replace('"', '\\"')
            lines[index] = f'{match["indent"]}- heading "{quoted}"{match["attrs"]}:'
    return "\n".join(lines)


def filter_snapshot(snapshot: str, find: str | None) -> str | None:
    """Reduce a snapshot to the nodes matching `find`, with surrounding context.

    `find` is tried as a regular expression first, so alternation and other
    patterns work without a second parameter to remember or a "no matches"
    dead end when a model reaches for `a|b` syntax on the wrong argument.
    Text that fails to compile (an unescaped `[` or a bare `*`) falls back to
    a literal, case-insensitive substring search instead of erroring, so
    plain text never needs escaping.

    Returns None when no filter was asked for, which is how a caller tells
    "show me the whole tree" apart from "nothing matched" -- the second is a
    real answer about the page and must not be mistaken for the first.
    """
    if not find:
        return None

    lines = snapshot.splitlines()
    try:
        search = re.compile(find, re.IGNORECASE).search
    except re.error:
        lowered = find.lower()
        search = lambda line: lowered in line.lower()  # noqa: E731

    blocks: list[str] = []
    covered: list[tuple[int, int]] = []
    for index, line in enumerate(lines):
        if not search(line):
            continue
        if any(start <= index < end for start, end in covered):
            continue
        start, end = _record_bounds(lines, index)
        covered.append((start, end))
        blocks.append("\n".join(lines[start:end]))
    if not blocks:
        return "No matches."
    return f"Found {len(blocks)} matches:\n\n" + "\n\n----\n\n".join(blocks)


class BrowserSession:
    """One Playwright browser, context, and page, shared across tool calls."""

    def __init__(self, config: Mapping[str, Any], *, principal: str | None = None) -> None:
        self._config = dict(config)
        self._runtime = PlaywrightRuntime(config, storage_state=storage_state_for(config, principal))
        self._context: Any = None
        self._page: Any = None
        self._lock = asyncio.Lock()
        self._last_used = time.monotonic()
        self._idle_task: asyncio.Task[None] | None = None
        # The pointer, for screenshots only: where the last click or type
        # landed (viewport CSS pixels), and whether the current action pressed
        # there. `aiming` is set per call while browser_screenshots is on.
        self.aiming = False
        self._cursor: tuple[float, float] | None = None
        self._pressed = False
        # A page in a context of its own, in the same browser, where the
        # model's picture is scaled down. Made on first use; the agent's
        # pages, tabs and cookies never share it.
        self._scaler: Any = None
        # True once a navigate that got a 403, 429 or 503 moved this session
        # to the fallback browser; it stays there until closed.
        self.on_fallback = False

    @property
    def holds_slot(self) -> bool:
        """Counts against browser_max_sessions: from hand-out until its browser closes."""
        return self in _live

    @property
    def started(self) -> bool:
        return self._context is not None

    async def start(self) -> None:
        self._cancel_idle_shutdown()
        async with self._lock:
            if self.started:
                return
            ensure_supported()
            # As scrape_urls does: after a Playwright upgrade the first browser
            # call would otherwise find no Chromium of the new revision.
            if not str(self._config.get("browser_url") or "").strip():
                from tinysearch.services.browser_bundle_service import ensure_chromium_sync

                await asyncio.to_thread(ensure_chromium_sync)
            self._context = await self._runtime.new_context(
                apply_action_timeout=True
            )
            self._page = await self._context.new_page()
            self._last_used = time.monotonic()

    async def close(self) -> None:
        idle_task = self._idle_task
        self._idle_task = None
        if idle_task is not None and idle_task is not asyncio.current_task():
            idle_task.cancel()
        async with self._lock:
            # The fallback browser's cookies are its own: never saved to the
            # caller's session file.
            if not self.on_fallback:
                await self._runtime.persist_storage_state(self._context)
            self.on_fallback = False
            await self._close_scaler()
            if self._context is not None:
                try:
                    await self._context.close()
                except Exception:
                    pass
            await self._runtime.close()
            self._context = self._page = None
            _live.discard(self)

    def _cancel_idle_shutdown(self) -> None:
        task, self._idle_task = self._idle_task, None
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _shutdown_after_idle(self) -> None:
        try:
            idle_seconds = float(
                self._config.get("browser_idle_shutdown_seconds") or 300.0
            )
            await asyncio.sleep(idle_seconds)
            if self.started and self.idle_seconds() >= idle_seconds:
                await self.close()
        except asyncio.CancelledError:
            return

    def schedule_idle_shutdown(self) -> None:
        """Restart the inactivity timer after a completed browser tool call."""
        self._cancel_idle_shutdown()
        if self.started:
            self._last_used = time.monotonic()
            self._idle_task = asyncio.create_task(self._shutdown_after_idle())

    async def page(self) -> Any:
        self._cancel_idle_shutdown()
        await self.start()
        self._last_used = time.monotonic()
        if self._page is None or self._page.is_closed():
            self._page = await self._context.new_page()
        return self._page

    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_used

    async def screenshot(self) -> Screenshot | None:
        """A small JPEG of what the page shows now, or None if it cannot be had.

        For the person watching, not the model: the caller marks it so. A
        failed picture never fails the action it follows. The cursor stays
        where the last click or type left it, as a real pointer would.
        """
        pressed, self._pressed = self._pressed, False
        if self._page is None or self._page.is_closed():
            return None
        viewport = self._page.viewport_size or {}
        width, height = viewport.get("width"), viewport.get("height")
        cursor = self._cursor
        if cursor and width and height and not (0 <= cursor[0] <= width and 0 <= cursor[1] <= height):
            cursor = None
        try:
            data = await self._page.screenshot(
                type="jpeg", quality=SCREENSHOT_QUALITY, scale="css", timeout=SCREENSHOT_TIMEOUT_MS,
                style=cursor_style(*cursor, pressed=pressed) if cursor else None,
            )
        except Exception:
            return None
        return Screenshot(
            data,
            width=width,
            height=height,
            cursor={"x": round(cursor[0]), "y": round(cursor[1]), "pressed": pressed} if cursor else None,
        )

    async def model_screenshot(self, shot: Screenshot, width: int) -> Screenshot | None:
        """`shot` scaled down to `width` pixels for the model, or None if that fails.

        `shot` itself when it is no wider than `width`. The pointer is already
        drawn on `shot`, so it scales with the picture; its position in
        `cursor` is scaled to match.
        """
        if not shot.width or not shot.height:
            return shot
        size = model_screenshot_size(shot.width, shot.height, width)
        if size is None:
            return shot
        try:
            data = await asyncio.wait_for(
                self._scale(shot.data, *size), timeout=SCREENSHOT_TIMEOUT_MS / 1000
            )
        except Exception:
            return None
        return Screenshot(
            data,
            width=size[0],
            height=size[1],
            cursor=scale_cursor(shot.cursor, size[0] / shot.width),
        )

    async def _scale(self, data: bytes, width: int, height: int) -> bytes:
        page = await self._scaler_page()
        scaled = await page.evaluate(
            _SCALE_JPEG,
            [base64.b64encode(data).decode("ascii"), width, height, MODEL_SCREENSHOT_QUALITY / 100],
        )
        return base64.b64decode(scaled)

    async def _scaler_page(self) -> Any:
        """The scaling page, in the browser the agent's page is in now.

        After a move to the fallback browser it is made again there.
        """
        browser = self._page.context.browser if self._page is not None else None
        if browser is None:
            raise RuntimeError("no browser to scale the picture in")
        if self._scaler is not None and not self._scaler.is_closed() and self._scaler.context.browser is browser:
            return self._scaler
        await self._close_scaler()
        context = await browser.new_context()
        try:
            self._scaler = await context.new_page()
        except Exception:
            with suppress(Exception):
                await context.close()
            raise
        return self._scaler

    async def _close_scaler(self) -> None:
        scaler, self._scaler = self._scaler, None
        if scaler is not None:
            with suppress(Exception):
                await scaler.context.close()

    def document_url(self) -> str | None:
        """The open page's URL without its #fragment, or None with no page open."""
        if self._page is None or self._page.is_closed():
            return None
        return str(self._page.url).split("#", 1)[0]

    def clear_pointer(self) -> None:
        self._cursor = None
        self._pressed = False

    async def _aim(self, locator: Any, *, pressed: bool = True) -> None:
        """Note where an action on `locator` lands, for the cursor in the next picture.

        Only while screenshots are on. Scrolls the element into view first, as
        the click itself would, so the point is on screen. Never fails the action.
        """
        if not self.aiming:
            return
        try:
            await locator.scroll_into_view_if_needed(timeout=AIM_TIMEOUT_MS)
            box = await locator.bounding_box(timeout=AIM_TIMEOUT_MS)
        except Exception:
            return
        if box:
            self._cursor = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            self._pressed = pressed

    # --- snapshot helpers -------------------------------------------------

    async def _snapshot(self, depth: int | None = None) -> str:
        """Snapshot the page, tolerating a navigation the last action started.

        Snapshotting at page level rather than through a `body` locator
        matters: a click that triggers navigation swaps the document out, and
        a body-scoped locator can resolve against the torn-down page and fail.
        """
        page = await self.page()
        resolved = depth if depth is not None else self._config.get("browser_snapshot_depth")
        kwargs: dict[str, Any] = {"mode": "ai"}
        if resolved:
            kwargs["depth"] = int(resolved)
        try:
            await page.wait_for_load_state("domcontentloaded")
        except Exception:
            pass
        return await page.aria_snapshot(**kwargs)

    async def _page_header(self) -> str:
        page = await self.page()
        try:
            title = await page.title()
        except Exception:
            title = ""
        header = f"- Page URL: {page.url}\n- Page Title: {title}"
        position = await self._scroll_line(page)
        return f"{header}\n{position}" if position else header

    async def _scroll_line(self, page: Any) -> str:
        """Where the view is on the page, in screens, so the model knows what is left."""
        try:
            extent = await page.evaluate(_PAGE_EXTENT)
            top, screen, total = (float(value) for value in extent)
        except Exception:
            return ""
        return describe_scroll(top, screen, total)

    async def _observation(
        self,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        """Return the page view every action hands back, narrowed if asked.

        Filtering here rather than in a separate tool is what lets one call
        both act and report: the snapshot is taken once either way, so the
        narrow form costs strictly less than the tree it replaces.
        """
        # Snapshot first: it waits for a page an action opened, so the header
        # describes that page rather than the one it replaced.
        snapshot = name_headings(await self._snapshot(depth))
        header = await self._page_header()
        matches = filter_snapshot(snapshot, find)
        if matches is not None:
            return f"{header}\n\n{matches}"
        return f"{header}\n\n### Snapshot\n{snapshot}"

    # --- the ten operations -----------------------------------------------

    async def navigate(
        self,
        url: str,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        page = await self.page()
        # A 403/503 the browser sees is not remembered: a page can answer
        # with one and still load afterwards. Only scrape_urls adds to the
        # shared memory.
        response = await _goto(page, url)
        if refused(response) and not self.on_fallback and self._runtime.has_fallback:
            fallback_page = await self._move_to_fallback()
            if fallback_page is not None:
                page = fallback_page
                response = await _goto(page, url)
        if self.on_fallback:
            await settle_refused(page, response)
        # A new page: nothing has been pointed at on it yet.
        self._cursor = None
        return await self._observation(depth, find)

    async def _move_to_fallback(self) -> Any | None:
        """Carry this session over to the fallback browser; None if it cannot be reached.

        The local cookies go along, so sign-ins carry over. The local browser's
        tabs close, and every later action runs in the fallback browser.
        """
        try:
            context = await self._runtime.new_context(apply_action_timeout=True, fallback=True)
        except FallbackBrowserError:
            return None
        with suppress(Exception):
            cookies = await self._context.cookies()
            if cookies:
                await context.add_cookies(cookies)
        await self._runtime.persist_storage_state(self._context)
        with suppress(Exception):
            await self._context.close()
        self._context = context
        self._page = await context.new_page()
        self.on_fallback = True
        return self._page

    async def look(
        self,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        """Read the current page without touching it.

        With `find` this is the cheap way to get a ref -- on a large page a
        few lines where the whole tree would be tens of thousands. Without
        one it is the full snapshot, for when no filter can name the target.
        """
        return await self._observation(depth, find)

    async def click(
        self,
        target: str,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        page = await self.page()
        locator = page.locator(f"aria-ref={_validate_ref(target)}")
        await self._aim(locator)
        await locator.click()
        return await self._observation(depth, find)

    async def type(
        self,
        target: str,
        text: str,
        submit: bool = False,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        page = await self.page()
        locator = page.locator(f"aria-ref={_validate_ref(target)}")
        await self._aim(locator)
        await locator.fill(text)
        if submit:
            await locator.press("Enter")
        return await self._observation(depth, find)

    async def select(
        self,
        target: str,
        text: str,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        """Choose the option of a dropdown (`<select>`) whose label or value is `text`."""
        page = await self.page()
        locator = page.locator(f"aria-ref={_validate_ref(target)}")
        await self._aim(locator)
        await locator.select_option(text)
        await self._settle(page)
        return await self._observation(depth, find)

    async def hover(
        self,
        target: str,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        """Rest the pointer on an element, for menus and details that open on hover."""
        page = await self.page()
        locator = page.locator(f"aria-ref={_validate_ref(target)}")
        await self._aim(locator, pressed=False)
        await locator.hover()
        await self._settle(page)
        return await self._observation(depth, find)

    async def back(self, depth: int | None = None, find: str | None = None) -> str:
        """Go back one page in this tab's history."""
        page = await self.page()
        if await page.go_back(wait_until="domcontentloaded") is None:
            raise BrowserToolError("there is no earlier page in this tab to go back to")
        self._cursor = None
        return await self._observation(depth, find)

    async def forward(self, depth: int | None = None, find: str | None = None) -> str:
        """Go forward one page in this tab's history, after `back`."""
        page = await self.page()
        if await page.go_forward(wait_until="domcontentloaded") is None:
            raise BrowserToolError("there is no later page in this tab to go forward to")
        self._cursor = None
        return await self._observation(depth, find)

    async def scroll(
        self,
        target: str | None = None,
        direction: str | None = None,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        """Bring an element into view, or scroll the page.

        For pages that load more content as they are scrolled. With `target`
        the element is scrolled into view; otherwise the page scrolls one
        screen `down` (the default) or `up`, or all the way to the `bottom`
        or `top`. Scrolling uses the mouse wheel over the middle of the page,
        as a reader would, so a feed inside a scrolling panel scrolls too.
        """
        page = await self.page()
        if target:
            if direction:
                raise BrowserToolError("scroll takes target or direction, not both")
            locator = page.locator(f"aria-ref={_validate_ref(target)}")
            await locator.scroll_into_view_if_needed()
        else:
            direction = direction or "down"
            if direction not in SCROLL_DIRECTIONS:
                raise BrowserToolError(
                    f"scroll direction must be one of {list(SCROLL_DIRECTIONS)}, not {direction!r}"
                )
            viewport = page.viewport_size or {}
            width, height = viewport.get("width") or 1280, viewport.get("height") or 720
            step = height * 0.9 * (-1 if direction in ("up", "top") else 1)
            screens = 1 if direction in ("down", "up") else SCROLL_MAX_SCREENS
            await page.mouse.move(width / 2, height / 2)
            for _ in range(screens):
                if not await self._wheel(page, step):
                    break
        await self._settle(page)
        return await self._observation(depth, find)

    async def press(
        self,
        key: str,
        target: str | None = None,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        """Press one key from `PRESS_KEYS`, on `target` if given, else on the page."""
        if key not in PRESS_KEYS:
            raise BrowserToolError(f"key must be one of {list(PRESS_KEYS)}, not {key!r}")
        page = await self.page()
        if target:
            locator = page.locator(f"aria-ref={_validate_ref(target)}")
            await self._aim(locator)
            await locator.press(key)
        else:
            await page.keyboard.press(key)
        await self._settle(page)
        return await self._observation(depth, find)

    async def _wheel(self, page: Any, delta: float) -> bool:
        """Scroll by `delta` and wait for it to land; False once the page no longer moves.

        Also False when the page moves on to another document meanwhile (a
        script redirect): there is nothing left to scroll, and the view
        returned describes the page it moved to.
        """
        before = await _scroll_position(page)
        if before is None:
            return False
        await page.mouse.wheel(0, delta)
        waited = 0
        while waited < SCROLL_STEP_TIMEOUT_MS:
            await page.wait_for_timeout(SCROLL_POLL_MS)
            waited += SCROLL_POLL_MS
            now = await _scroll_position(page)
            if now is None:
                return False
            if now != before:
                return True
        return False

    async def _settle(self, page: Any) -> None:
        """Give a change the action started time to land; never fails the action."""
        with suppress(Exception):
            await page.wait_for_load_state("networkidle", timeout=SETTLE_MS)

    async def wait_for(
        self,
        time_seconds: float | None = None,
        text: str | None = None,
        text_gone: str | None = None,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        page = await self.page()
        provided = [value is not None for value in (time_seconds, text, text_gone)]
        if sum(provided) != 1:
            raise BrowserToolError("provide exactly one of time, text, text_gone")
        if time_seconds is not None:
            await page.wait_for_timeout(float(time_seconds) * 1000)
        elif text is not None:
            await page.get_by_text(text).first.wait_for(state="visible")
        else:
            await page.get_by_text(text_gone).first.wait_for(state="hidden")
        return await self._observation(depth, find)

    async def tabs(
        self,
        action: str = "list",
        index: int | None = None,
        depth: int | None = None,
        find: str | None = None,
    ) -> str:
        await self.start()
        pages = self._context.pages
        if action == "list":
            rows = [f"{i}: {p.url}" for i, p in enumerate(pages)]
            return "Open tabs:\n" + ("\n".join(rows) if rows else "(none)")
        if action == "new":
            self._page = await self._context.new_page()
            return f"Opened tab {len(self._context.pages) - 1}"
        if index is None or not 0 <= index < len(pages):
            raise BrowserToolError(f"tab index {index!r} is out of range")
        if action == "select":
            self._page = pages[index]
            await self._page.bring_to_front()
            return await self._observation(depth, find)
        if action == "close":
            await pages[index].close()
            remaining = self._context.pages
            self._page = remaining[0] if remaining else None
            return f"Closed tab {index}"
        raise BrowserToolError(f"unknown tabs action {action!r}")

    async def close_browser(self) -> str:
        if not self.started:
            return "Browser is not open."
        await self.close()
        return "Browser closed."


# One interactive browser per owner and caller. The MCP adapter passes its
# client connection and the caller's identity, so two callers sharing a
# server never see each other's page, tabs or cookies -- not even when one
# connection carries several callers; owner `None` is direct API use.
# Weak keys: a connection that goes away takes its entry with it, and the
# browser itself still closes on its idle timer.
_sessions: weakref.WeakKeyDictionary[object, dict[str | None, BrowserSession]] = weakref.WeakKeyDictionary()
_shared_sessions: dict[str | None, BrowserSession] = {}
# Sessions holding a slot, held strongly: a client can disconnect while its
# browser is still open, and that browser must keep counting against the
# limit, and still be closed at shutdown, until it actually shuts.
_live: set[BrowserSession] = set()


def _all_sessions() -> list[BrowserSession]:
    owned = [s for by_caller in _sessions.values() for s in by_caller.values()]
    return list({*_shared_sessions.values(), *owned, *_live})


def get_session(
    config: Mapping[str, Any], owner: object | None = None, principal: str | None = None
) -> BrowserSession:
    """The owner's session for this caller, created on first use. Holds no slot by itself."""
    if not browser_backend_enabled(config):
        raise BrowserDisabledError(
            "browser tools are disabled; set browser_backend to 'playwright' to enable them"
        )
    by_caller = _shared_sessions if owner is None else _sessions.setdefault(owner, {})
    existing = by_caller.get(principal)
    if existing is not None:
        return existing
    session = BrowserSession(config, principal=principal)
    by_caller[principal] = session
    return session


_SLOT_POLL_SECONDS = 0.25


async def acquire_session(
    config: Mapping[str, Any], owner: object | None = None, principal: str | None = None
) -> BrowserSession:
    """The owner's session, holding one of browser_max_sessions slots.

    A caller that already holds a slot gets straight through. Anyone else
    waits for a slot to free up (a browser closing, by close() or its idle
    timer) for up to browser_session_wait_seconds, then is refused. Claiming
    the slot happens in the same step as the check, with no await between,
    so two waiters can never both take the last one.
    """
    session = get_session(config, owner, principal)
    if session.holds_slot:
        return session
    limit = int(config.get("browser_max_sessions") or 0)
    wait = float(config.get("browser_session_wait_seconds") or 0.0)
    deadline = time.monotonic() + wait
    while limit and len(_live) >= limit:
        if time.monotonic() >= deadline:
            raise BrowserToolError(
                f"all {limit} browser sessions stayed in use for {wait:g}s; "
                "try again shortly"
            )
        await asyncio.sleep(_SLOT_POLL_SECONDS)
    _live.add(session)
    return session


async def shutdown_session() -> None:
    """Close every browser during a server's graceful shutdown."""
    sessions = _all_sessions()
    _shared_sessions.clear()
    _sessions.clear()
    _live.clear()
    for session in sessions:
        await session.close()


async def call_tool(
    name: str,
    config: Mapping[str, Any],
    *,
    owner: object | None = None,
    principal: str | None = None,
    **arguments: Any,
) -> str:
    """Run one browser tool and return its capped text response."""
    view = await call_tool_view(name, config, owner=owner, principal=principal, **arguments)
    return view.text


@dataclass(frozen=True)
class Screenshot:
    """A JPEG of the viewport, its size in CSS pixels, and where the cursor is drawn on it.

    `cursor` is {"x", "y", "pressed"} in the same pixels, or None when nothing
    on this page has been pointed at; `pressed` is true on the action that
    clicked or typed there.
    """

    data: bytes
    width: int | None = None
    height: int | None = None
    cursor: dict[str, Any] | None = None


@dataclass(frozen=True)
class BrowserView:
    """What one browser call returns: the text for the model, and pictures of the page.

    `screenshot`, with browser_screenshots on, is the full-size picture for
    the person. `model_screenshot`, with browser_screenshots_for_model on, is
    the model's copy: scaled to browser_screenshots_for_model_width, or the
    full-size picture itself when that is no narrower.
    """

    text: str
    screenshot: Screenshot | None = None
    model_screenshot: Screenshot | None = None


async def call_tool_view(
    name: str,
    config: Mapping[str, Any],
    *,
    owner: object | None = None,
    principal: str | None = None,
    **arguments: Any,
) -> BrowserView:
    """Run one browser tool; with browser_screenshots on, also picture the page."""
    if name not in TOOL_NAMES:
        raise BrowserToolError(f"unknown browser tool {name!r}")
    # Checked before a session is taken, so a refused host never starts a
    # browser. Only navigate is gated: the other actions work on a page that
    # is already open. With a fallback browser configured nothing is gated:
    # the fallback browser may load a host that is in the memory.
    if (
        name == "navigate"
        and _refused_host_ttl(config) > 0
        and not str(config.get("browser_fallback_url") or "").strip()
    ):
        url = str(arguments.get("url") or "")
        refusal = SHARED_REFUSED_HOSTS.refusal_for(url)
        if refusal is not None:
            raise BrowserHostRefusedError(
                str(SHARED_REFUSED_HOSTS.refused_error(url, refusal))
            )
    session = await acquire_session(config, owner, principal)

    with span_scope(
        "tinysearch.browser_tool",
        attributes={"tinysearch.browser_tool.name": name},
        operation="browser_tool",
    ) as telemetry:
        method = {
            "navigate": session.navigate,
            "look": session.look,
            "click": session.click,
            "type": session.type,
            "select": session.select,
            "hover": session.hover,
            "scroll": session.scroll,
            "press": session.press,
            "back": session.back,
            "forward": session.forward,
            "wait_for": session.wait_for,
            "tabs": session.tabs,
            "close": session.close_browser,
        }[name]
        shot: Screenshot | None = None
        model_shot: Screenshot | None = None
        session.aiming = screenshots_wanted(config)
        try:
            before = session.document_url()
            result = await method(**arguments)
            # An action that opened another page (a link, a submitted form)
            # leaves the pointer where the old page's element was: clear it,
            # as navigate does.
            if before is not None and session.document_url() != before:
                session.clear_pointer()
            # Not after close: there is no page left, and asking for one would start a browser.
            if name != "close" and screenshots_wanted(config):
                shot = await session.screenshot()
                if shot is not None and config.get("browser_screenshots_for_model"):
                    model_shot = await session.model_screenshot(
                        shot, int(config.get("browser_screenshots_for_model_width") or 0)
                    )
                # Taken for the model alone: no full-size picture for the person.
                if not config.get("browser_screenshots"):
                    shot = None
        except BrowserToolError:
            raise
        except Exception as exc:
            raise BrowserToolError(f"{name} failed: {exc}") from exc
        finally:
            telemetry.set_attributes({"tinysearch.browser.fallback": session.on_fallback})
            session.schedule_idle_shutdown()
            # Nothing is open (a failed start, close() on a fresh session):
            # the slot goes back now rather than waiting for an idle timer
            # that was never armed.
            if not session.started:
                _live.discard(session)
        telemetry.complete()

    return BrowserView(
        cap(result, int(config.get("browser_response_char_budget") or 0)), shot, model_shot
    )
