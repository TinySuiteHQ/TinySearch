"""Read a fixed set of unfamiliar pages and report how well TinySearch reads them.

## What this measures

Hand-picked test pages hide problems: they are the pages a change was written
against. This sweep runs TinySearch over pages nobody chose -- every page the
last SimpleQA run fetched (`results/simpleqa.latest.json`), whatever search
returned for those questions -- and reports, per page and in total:

Scrape (`scrape_urls`, page order, no query):

- **pages read**: pages that returned text, and the errors of the rest, by
  kind and HTTP status.
- **empty titles**: pages read with no title.
- **lines**: lines of text in the output. Fewer lines for the same text means
  sentences are not broken apart at links.
- **short lines**: lines of three words or fewer that don't end a sentence.
- **stray punctuation**: lines that start with `.`, `,`, `;`, `:`, `)` or `]`,
  a sign that a sentence was split at a link.
- **tokens**: output tokens.

Browser (`browser_navigate`, then `browser_act` scroll down), with `--browser`:

- **pages opened** and the errors of the rest.
- **unnamed headings**: headings in the page view with no name, out of all
  headings.
- **scroll errors**, and pages where a scroll moved the view.

## Comparing runs

With a previous report (`--compare`, by default the published
`results/page_sweep.latest.json`), the sweep prints each total next to the
previous one and lists the pages whose result changed. Sites answer the same
request differently over time (a page that answered HTTP 403 or 429 once may
read the next time), so a page that changes between "read" and "refused" is a
change on the site's side unless it changes in every run.

## Usage

    python benchmarks/page_sweep.py
    python benchmarks/page_sweep.py --browser
    python benchmarks/page_sweep.py --limit 40 --json-out /tmp/sweep.json
    python benchmarks/page_sweep.py --json-out benchmarks/results/page_sweep.latest.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_BENCHMARKS_ROOT = Path(__file__).resolve().parent
_SRC_ROOT = _BENCHMARKS_ROOT.parent / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from tinysearch.config import resolve_config  # noqa: E402
from tinysearch.pipelines.scrape import run_scrape_pipeline  # noqa: E402
from tinysearch.services.site_crawl_service import create_browser_crawler  # noqa: E402

DEFAULT_PAGES = _BENCHMARKS_ROOT / "results" / "simpleqa.latest.json"
DEFAULT_COMPARE = _BENCHMARKS_ROOT / "results" / "page_sweep.latest.json"
DEFAULT_CONCURRENCY = 6
SCRAPE_MAX_TOKENS = 4000
SCRAPE_TIMEOUT_S = 90
BROWSER_TIMEOUT_S = 60

_WORD_RE = re.compile(r"\w+")
_LIST_MARK_RE = re.compile(r"^(?:[-*]|\d+\.)\s+")
_STRAY_PUNCT_RE = re.compile(r"^[.,;:)\]]")
_HTTP_STATUS_RE = re.compile(r"answered HTTP (\d{3})")
_HEADING_RE = re.compile(r"^\s*- heading\b", re.MULTILINE)
_UNNAMED_HEADING_RE = re.compile(r"^\s*- heading(?: \[[^\]]*\])?:?\s*$", re.MULTILINE)
_SCROLL_LINE_PREFIX = "- Scroll:"


@dataclass
class ScrapeCheck:
    ok: bool
    error: str = ""
    title_empty: bool = False
    lines: int = 0
    short_lines: int = 0
    stray_punctuation: int = 0
    tokens: int = 0
    seconds: float = 0.0


@dataclass
class BrowserCheck:
    ok: bool
    error: str = ""
    seconds: float = 0.0
    headings: int = 0
    unnamed_headings: int = 0
    scroll_error: str = ""
    scroll_moved: bool = False


@dataclass
class PageResult:
    url: str
    scrape: ScrapeCheck
    browser: BrowserCheck | None = None


@dataclass
class Totals:
    pages: int = 0
    read: int = 0
    errors: dict[str, int] = field(default_factory=dict)
    empty_titles: int = 0
    lines: int = 0
    short_lines: int = 0
    stray_punctuation: int = 0
    tokens: int = 0
    browser_pages: int = 0
    browser_opened: int = 0
    browser_errors: dict[str, int] = field(default_factory=dict)
    headings: int = 0
    unnamed_headings: int = 0
    scroll_errors: int = 0
    scroll_moved: int = 0


def load_page_urls(path: Path) -> list[str]:
    """The unique page URLs a SimpleQA report fetched, in the order it fetched them."""
    report = json.loads(path.read_text(encoding="utf-8"))
    urls: list[str] = []
    seen: set[str] = set()
    for question in report.get("questions", []):
        for page in question.get("pages", []):
            url = page.get("url")
            if url and url not in seen:
                seen.add(url)
                urls.append(url)
    return urls


def text_stats(text: str) -> dict[str, int]:
    """Line counts for a page's output text; headings, table rows and code are left out."""
    body: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "|", "```")):
            continue
        body.append(_LIST_MARK_RE.sub("", line))
    return {
        "lines": len(body),
        "short_lines": sum(
            1 for line in body if len(_WORD_RE.findall(line)) <= 3 and not line.endswith((".", ":", "?", "!"))
        ),
        "stray_punctuation": sum(1 for line in body if _STRAY_PUNCT_RE.match(line)),
    }


def error_kind(exc: BaseException) -> str:
    """An error's type, with the HTTP status a refusal names, so errors group by cause."""
    status = _HTTP_STATUS_RE.search(str(exc))
    name = type(exc).__name__
    return f"{name} (HTTP {status.group(1)})" if status else name


def view_stats(text: str) -> dict[str, int]:
    return {
        "headings": len(_HEADING_RE.findall(text)),
        "unnamed_headings": len(_UNNAMED_HEADING_RE.findall(text)),
    }


def _scroll_line(text: str) -> str:
    return next((line for line in text.splitlines() if line.startswith(_SCROLL_LINE_PREFIX)), "")


async def check_scrape(url: str, *, config: dict[str, Any], crawler: Any) -> ScrapeCheck:
    started = time.monotonic()
    try:
        result = await asyncio.wait_for(
            run_scrape_pipeline(url, None, config=config, max_tokens=SCRAPE_MAX_TOKENS, crawler=crawler),
            SCRAPE_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001 - every failure is a result here
        return ScrapeCheck(ok=False, error=error_kind(exc), seconds=round(time.monotonic() - started, 1))
    text = "\n".join(str(chunk.get("text", "")) for chunk in result.chunks)
    return ScrapeCheck(
        ok=True,
        title_empty=not result.title.strip(),
        tokens=result.content_tokens,
        seconds=round(time.monotonic() - started, 1),
        **text_stats(text),
    )


async def check_browser(url: str, *, config: dict[str, Any], owner: object) -> BrowserCheck:
    from tinysearch.services import browser_tool_service as browser

    started = time.monotonic()
    try:
        view = await asyncio.wait_for(browser.call_tool_view("navigate", config, owner=owner, url=url), BROWSER_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 - every failure is a result here
        return BrowserCheck(ok=False, error=error_kind(exc), seconds=round(time.monotonic() - started, 1))
    check = BrowserCheck(ok=True, seconds=round(time.monotonic() - started, 1), **view_stats(view.text))
    try:
        scrolled = await asyncio.wait_for(
            browser.call_tool_view("scroll", config, owner=owner, direction="down"), BROWSER_TIMEOUT_S
        )
    except Exception as exc:  # noqa: BLE001
        check.scroll_error = error_kind(exc)
    else:
        check.scroll_moved = _scroll_line(scrolled.text) != _scroll_line(view.text)
    return check


def summarize(results: list[PageResult]) -> Totals:
    totals = Totals(pages=len(results))
    errors: Counter[str] = Counter()
    browser_errors: Counter[str] = Counter()
    for result in results:
        scrape = result.scrape
        if scrape.ok:
            totals.read += 1
            totals.empty_titles += scrape.title_empty
            totals.lines += scrape.lines
            totals.short_lines += scrape.short_lines
            totals.stray_punctuation += scrape.stray_punctuation
            totals.tokens += scrape.tokens
        else:
            errors[scrape.error] += 1
        browser = result.browser
        if browser is None:
            continue
        totals.browser_pages += 1
        if browser.ok:
            totals.browser_opened += 1
            totals.headings += browser.headings
            totals.unnamed_headings += browser.unnamed_headings
            totals.scroll_errors += bool(browser.scroll_error)
            totals.scroll_moved += browser.scroll_moved
        else:
            browser_errors[browser.error] += 1
    totals.errors = dict(errors.most_common())
    totals.browser_errors = dict(browser_errors.most_common())
    return totals


_COMPARED_FIELDS = (
    ("read", "pages read"),
    ("empty_titles", "empty titles"),
    ("lines", "lines"),
    ("short_lines", "short lines"),
    ("stray_punctuation", "stray punctuation"),
    ("tokens", "tokens"),
    ("browser_opened", "browser pages opened"),
    ("unnamed_headings", "unnamed headings"),
    ("scroll_errors", "scroll errors"),
)


def compare(totals: Totals, results: list[PageResult], previous: dict[str, Any]) -> list[str]:
    """Lines setting this run's totals beside a previous report's, and the pages that changed."""
    before = previous.get("totals", {})
    lines: list[str] = []
    for key, label in _COMPARED_FIELDS:
        if key not in before:
            continue
        now, then = getattr(totals, key), before[key]
        if key.startswith(("browser", "unnamed", "scroll")) and not totals.browser_pages:
            continue
        lines.append(f"{label}: {then} -> {now}" + (f" ({now - then:+d})" if now != then else ""))
    previous_pages = {page["url"]: page for page in previous.get("pages", [])}
    for result in results:
        old = previous_pages.get(result.url)
        if old is None:
            continue
        was_ok = old["scrape"]["ok"]
        if was_ok and not result.scrape.ok:
            lines.append(f"now unreadable: {result.url} ({result.scrape.error})")
        elif not was_ok and result.scrape.ok:
            lines.append(f"now read: {result.url} (was {old['scrape']['error']})")
        old_browser = old.get("browser")
        if result.browser is not None and old_browser is not None and old_browser["ok"] and not result.browser.ok:
            lines.append(f"browser now fails: {result.url} ({result.browser.error})")
    return lines


def _print_report(totals: Totals) -> None:
    print(f"[sweep] scrape: {totals.read}/{totals.pages} pages read")
    for error, count in totals.errors.items():
        print(f"[sweep]   {count} x {error}")
    print(
        f"[sweep] text: {totals.lines} lines, {totals.short_lines} short, "
        f"{totals.stray_punctuation} starting with punctuation; {totals.empty_titles} empty titles; "
        f"{totals.tokens} tokens"
    )
    if totals.browser_pages:
        print(f"[sweep] browser: {totals.browser_opened}/{totals.browser_pages} pages opened")
        for error, count in totals.browser_errors.items():
            print(f"[sweep]   {count} x {error}")
        print(
            f"[sweep] headings: {totals.unnamed_headings} of {totals.headings} unnamed; "
            f"scroll: moved on {totals.scroll_moved} pages, {totals.scroll_errors} errors"
        )


async def _run(urls: list[str], *, browser: bool, concurrency: int) -> list[PageResult]:
    config = resolve_config(None).to_dict()
    semaphore = asyncio.Semaphore(concurrency)

    async with create_browser_crawler() as crawler:

        async def one(url: str) -> ScrapeCheck:
            async with semaphore:
                return await check_scrape(url, config=config, crawler=crawler)

        scrapes = await asyncio.gather(*(one(url) for url in urls))
    results = [PageResult(url=url, scrape=scrape) for url, scrape in zip(urls, scrapes)]
    print(f"[sweep] scraped {len(urls)} pages", flush=True)

    if browser:
        from tinysearch.services import browser_tool_service

        class _Owner:
            """One browser session for the whole sweep."""

        owner = _Owner()
        try:
            for index, result in enumerate(results, start=1):
                result.browser = await check_browser(result.url, config=config, owner=owner)
                if index % 25 == 0:
                    print(f"[sweep] browser {index}/{len(results)}", flush=True)
        finally:
            await browser_tool_service.shutdown_session()
    return results


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--pages",
        type=Path,
        default=DEFAULT_PAGES,
        help="A SimpleQA report whose fetched pages to sweep (default: the published one).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Sweep only the first N pages.")
    parser.add_argument("--browser", action="store_true", help="Also open each page in the browser tools and scroll.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Pages scraped at once (default: {DEFAULT_CONCURRENCY}).",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=DEFAULT_COMPARE,
        help="A previous sweep report to compare with (default: the published one, if present).",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path for a JSON report.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    urls = load_page_urls(args.pages)
    if args.limit is not None:
        urls = urls[: args.limit]
    print(f"[sweep] {len(urls)} pages from {args.pages}", flush=True)
    # Read before the run: the new report may replace this very file.
    previous = (
        json.loads(args.compare.read_text(encoding="utf-8")) if args.compare and args.compare.exists() else None
    )
    results = asyncio.run(_run(urls, browser=args.browser, concurrency=args.concurrency))
    totals = summarize(results)
    _print_report(totals)
    if previous is not None:
        print(f"[sweep] compared with {args.compare}:")
        for line in compare(totals, results, previous):
            print(f"[sweep]   {line}")
    if args.json_out:
        payload = {
            "benchmark": "page-sweep",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "settings": {"pages": str(args.pages), "limit": args.limit, "browser": args.browser},
            "totals": asdict(totals),
            "pages": [asdict(result) for result in results],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[sweep] wrote {args.json_out}")


if __name__ == "__main__":
    main()
