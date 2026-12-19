"""Compare scrape speed and content with the plain HTTP fetch tier off and on.

`scrape_http_first` reads a page with a plain HTTP fetch first and loads it in
Chromium only when the plain response isn't usable (#57). This script measures
what that changes, on the same pages, in one run:

1. Runs TinySearch's `search` for each query and takes the top
   `--pages-per-query` result URLs. The page set is fixed before any scrape,
   so both modes read the same pages.
2. Scrapes every URL twice with TinySearch's real `scrape_urls` pipeline:
   once with the plain tier off (every page loaded in Chromium) and once with
   it on. Which mode goes first alternates from URL to URL, so neither mode
   always gets a server's warm cache.
3. Records for each scrape: the fetch time (the page fetch alone), the total
   scrape time (fetch plus extraction and reranking), the tier that served
   the page, why it escalated, and the outcome.
4. Compares content. For each page served by the plain tier, `coverage` is the
   share of the distinct words in the browser load's page text that also
   appear in the plain tier's page text. A page whose text is fully in its
   HTML scores close to 1. The browser load's words include text that scripts
   add after load, such as navigation menus and pickers, so a page with
   script-built navigation scores below 1 when its main text is complete.

The report shows the median and p90 fetch time per mode, the speedup, the
share of pages served without a browser load, the escalation reasons, and the
coverage of the pages the plain tier served.

Both modes use TinySearch's default configuration (`resolve_config()`), as the
token-savings benchmark does, and differ only in `scrape_http_first`. The plain tier's
per-domain hint is cleared before each "on" scrape, so every page is measured
on its own signals rather than an earlier page's.

## Usage

    python scripts/benchmark_fetch_tiers.py
    python scripts/benchmark_fetch_tiers.py --pages-per-query 5
    python scripts/benchmark_fetch_tiers.py --queries "what is a bloom filter" "explain CAP theorem"
    python scripts/benchmark_fetch_tiers.py --json-out scripts/benchmark_fetch_tiers.latest.json
    python scripts/benchmark_fetch_tiers.py --pages-from scripts/benchmark_fetch_tiers.latest.json

`--pages-from` reads the query and URL of every page in an earlier report and
skips search, so two runs (two commits or two configurations) measure the same
pages.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _PROJECT_ROOT / "src"
for _path in (_SRC_ROOT, _PROJECT_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from benchmark_token_savings import DEFAULT_QUERIES, _search_with_retry  # noqa: E402

from tinysearch.config import resolve_config  # noqa: E402
from tinysearch.pipelines.scrape import run_scrape_pipeline  # noqa: E402
from tinysearch.services import site_crawl_service  # noqa: E402
from tinysearch.services.embedding_service import normalize_embedding_backend  # noqa: E402
from tinysearch.services.onnx_bundle_service import ensure_onnx_bundle_sync  # noqa: E402
from tinysearch.services.site_crawl_service import (  # noqa: E402
    create_browser_crawler,
    fetch_html_for_query,
)

DEFAULT_PAGES_PER_QUERY = 3
MODES = ("off", "on")
_WORD_RE = re.compile(r"[^\W_]{3,}")


@dataclass
class ScrapeRun:
    mode: str
    status: str
    fetch_s: float | None = None
    total_s: float = 0.0
    tier: str = ""
    escalation_reason: str = ""
    browser_outcome: str = ""
    page_words: int = 0
    error: str = ""
    page_text: str = field(default="", repr=False)


@dataclass
class PageComparison:
    query: str
    url: str
    off: ScrapeRun
    on: ScrapeRun
    coverage: float | None = None


def _words(text: str) -> set[str]:
    return {word.lower() for word in _WORD_RE.findall(text)}


def _coverage(browser_text: str, plain_text: str) -> float | None:
    browser_words = _words(browser_text)
    if not browser_words:
        return None
    return len(browser_words & _words(plain_text)) / len(browser_words)


async def _scrape(
    url: str, query: str, *, mode: str, config: dict[str, Any], crawler: Any
) -> ScrapeRun:
    captured: dict[str, Any] = {}

    async def crawl_fn(**kwargs: Any) -> dict[str, Any]:
        kwargs["crawler"] = kwargs.get("crawler") or crawler
        started = time.perf_counter()
        result = await fetch_html_for_query(**kwargs)
        captured["fetch_s"] = time.perf_counter() - started
        captured["result"] = result
        return result

    if mode == "on":
        site_crawl_service._needs_browser.clear()
    started = time.perf_counter()
    try:
        await run_scrape_pipeline(
            url,
            query,
            max_tokens=int(config["scrape_max_tokens"]),
            config=config,
            crawler=crawler,
            crawl_fn=crawl_fn,
        )
        status, error = "ok", ""
    except Exception as exc:  # noqa: BLE001 - every outcome is recorded, none skipped
        status, error = type(exc).__name__, str(exc)[:200]
    total_s = time.perf_counter() - started

    result = captured.get("result") or {}
    metadata = result.get("metadata") or {}
    page_text = str(result.get("markdown_raw") or "")
    return ScrapeRun(
        mode=mode,
        status=status,
        fetch_s=captured.get("fetch_s"),
        total_s=total_s,
        tier=str(metadata.get("fetch_tier") or ("browser" if result else "")),
        escalation_reason=str(metadata.get("escalation_reason") or ""),
        browser_outcome=str(metadata.get("browser_outcome") or ""),
        page_words=len(page_text.split()),
        error=error,
        page_text=page_text,
    )


def _pages_from_report(path: Path) -> list[tuple[str, str]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return [(str(page["query"]), str(page["url"])) for page in report["pages"]]


SKIPPED_QUERIES: list[str] = []


async def _search_pages(queries: list[str], pages_per_query: int, config: dict[str, Any]) -> list[tuple[str, str]]:
    """The top result URLs per query. A query whose search keeps coming back
    empty is skipped and listed in the report: it only means fewer pages, and
    both modes still read the same ones."""
    pages: list[tuple[str, str]] = []
    for index, query in enumerate(queries):
        if index > 0:
            await asyncio.sleep(3.0)  # spaced out, as in the token benchmark
        print(f"[fetch-tiers] searching {query!r} ...", flush=True)
        try:
            results = await _search_with_retry(
                query, max(1, int(config["search_top_k"])), config=config, attempts=4, backoff_s=20.0
            )
        except RuntimeError as exc:
            print(f"[fetch-tiers]   skipped: {exc}", flush=True)
            SKIPPED_QUERIES.append(query)
            continue
        pages.extend((query, result.url) for result in results[: max(1, pages_per_query)])
    return pages


async def _run(
    queries: list[str], pages_per_query: int, pages_from: Path | None = None
) -> list[PageComparison]:
    base = resolve_config(None).to_dict()
    if normalize_embedding_backend(str(base["embedding_backend"])) == "onnx":
        await asyncio.to_thread(ensure_onnx_bundle_sync, str(base["embedding_model"]))
    configs = {mode: {**base, "scrape_http_first": mode == "on"} for mode in MODES}

    if pages_from is not None:
        pages = _pages_from_report(pages_from)
    else:
        pages = await _search_pages(queries, pages_per_query, base)

    comparisons: list[PageComparison] = []
    async with create_browser_crawler(configs["off"]) as off_crawler, create_browser_crawler(
        configs["on"]
    ) as on_crawler:
        crawlers = {"off": off_crawler, "on": on_crawler}
        for index, (query, url) in enumerate(pages):
            order = MODES if index % 2 == 0 else tuple(reversed(MODES))
            runs: dict[str, ScrapeRun] = {}
            for mode in order:
                runs[mode] = await _scrape(
                    url, query, mode=mode, config=configs[mode], crawler=crawlers[mode]
                )
            comparison = PageComparison(query=query, url=url, off=runs["off"], on=runs["on"])
            if runs["on"].tier == "http" and runs["off"].status == "ok":
                comparison.coverage = _coverage(runs["off"].page_text, runs["on"].page_text)
            comparisons.append(comparison)
            print(
                f"[fetch-tiers] {index + 1}/{len(pages)} {url}\n"
                f"              off {_fmt_s(runs['off'].fetch_s)} {runs['off'].status}"
                f" | on {_fmt_s(runs['on'].fetch_s)} {runs['on'].status}"
                f" tier={runs['on'].tier} {runs['on'].escalation_reason}"
                + (f" coverage={comparison.coverage:.2f}" if comparison.coverage is not None else ""),
                flush=True,
            )
    return comparisons


def _fmt_s(value: float | None) -> str:
    return "  -  " if value is None else f"{value:5.2f}s"


def _percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(share * (len(ordered) - 1))))]


def _summary(comparisons: list[PageComparison]) -> dict[str, Any]:
    both_ok = [c for c in comparisons if c.off.status == "ok" and c.on.status == "ok"]
    summary: dict[str, Any] = {
        "pages": len(comparisons),
        "pages_ok_in_both_modes": len(both_ok),
        "skipped_queries": list(SKIPPED_QUERIES),
    }
    for mode in MODES:
        fetch = [getattr(c, mode).fetch_s for c in both_ok if getattr(c, mode).fetch_s is not None]
        total = [getattr(c, mode).total_s for c in both_ok]
        summary[mode] = {
            "fetch_median_s": statistics.median(fetch) if fetch else None,
            "fetch_p90_s": _percentile(fetch, 0.9) if fetch else None,
            "fetch_sum_s": sum(fetch),
            "total_median_s": statistics.median(total) if total else None,
            "total_sum_s": sum(total),
            "outcomes": dict(Counter(getattr(c, mode).status for c in comparisons)),
        }
    if summary["on"]["fetch_sum_s"]:
        summary["fetch_speedup"] = summary["off"]["fetch_sum_s"] / summary["on"]["fetch_sum_s"]
    if summary["on"]["total_sum_s"]:
        summary["total_speedup"] = summary["off"]["total_sum_s"] / summary["on"]["total_sum_s"]
    served = Counter(c.on.tier or "none" for c in comparisons)
    summary["on_served_by"] = dict(served)
    summary["on_share_served_by_http"] = served.get("http", 0) / len(comparisons) if comparisons else 0.0
    summary["escalation_reasons"] = dict(
        Counter(c.on.escalation_reason for c in comparisons if c.on.escalation_reason)
    )
    summary["plain_pages_kept_after_browser"] = dict(
        Counter(c.on.browser_outcome for c in comparisons if c.on.browser_outcome)
    )
    coverage = [c.coverage for c in comparisons if c.coverage is not None]
    summary["http_coverage_median"] = statistics.median(coverage) if coverage else None
    summary["http_coverage_min"] = min(coverage) if coverage else None
    summary["http_pages_below_0_8_coverage"] = [
        c.url for c in comparisons if c.coverage is not None and c.coverage < 0.8
    ]
    summary["outcome_changed"] = [
        {"url": c.url, "off": c.off.status, "on": c.on.status}
        for c in comparisons
        if c.off.status != c.on.status
    ]
    return summary


def _print_report(summary: dict[str, Any]) -> None:
    def seconds(value: float | None) -> str:
        return "-" if value is None else f"{value:.2f}s"

    print()
    print(f"Pages: {summary['pages']} ({summary['pages_ok_in_both_modes']} read in both modes)")
    if summary["skipped_queries"]:
        print(f"Skipped queries (search came back empty): {summary['skipped_queries']}")
    print(f"{'':16}{'off':>10}{'on':>10}")
    for label, key in (
        ("fetch median", "fetch_median_s"),
        ("fetch p90", "fetch_p90_s"),
        ("fetch total", "fetch_sum_s"),
        ("scrape median", "total_median_s"),
        ("scrape total", "total_sum_s"),
    ):
        print(f"{label:16}{seconds(summary['off'][key]):>10}{seconds(summary['on'][key]):>10}")
    if "fetch_speedup" in summary:
        print(f"Fetch speedup: {summary['fetch_speedup']:.2f}x   Scrape speedup: {summary.get('total_speedup', 0):.2f}x")
    print(f"Served by plain HTTP: {summary['on_share_served_by_http']:.0%}  {summary['on_served_by']}")
    print(f"Escalation reasons: {summary['escalation_reasons'] or '-'}")
    if summary["plain_pages_kept_after_browser"]:
        print(f"Plain page kept after the browser did worse: {summary['plain_pages_kept_after_browser']}")
    if summary["http_coverage_median"] is not None:
        print(
            f"Coverage of plain-HTTP pages: median {summary['http_coverage_median']:.2f}, "
            f"min {summary['http_coverage_min']:.2f}"
        )
    for url in summary["http_pages_below_0_8_coverage"]:
        print(f"  below 0.8 coverage: {url}")
    for change in summary["outcome_changed"]:
        print(f"  outcome differs: {change['url']} off={change['off']} on={change['on']}")
    print(f"Outcomes off: {summary['off']['outcomes']}  on: {summary['on']['outcomes']}")


def _write_json(path: Path, comparisons: list[PageComparison], summary: dict[str, Any]) -> None:
    def run_dict(run: ScrapeRun) -> dict[str, Any]:
        data = asdict(run)
        data.pop("page_text")
        return data

    payload = {
        "summary": summary,
        "pages": [
            {
                "query": c.query,
                "url": c.url,
                "coverage": c.coverage,
                "off": run_dict(c.off),
                "on": run_dict(c.on),
            }
            for c in comparisons
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES, help="Queries whose top results are scraped.")
    parser.add_argument(
        "--pages-per-query",
        type=int,
        default=DEFAULT_PAGES_PER_QUERY,
        help=f"Top search results scraped per query (default {DEFAULT_PAGES_PER_QUERY}).",
    )
    parser.add_argument("--json-out", type=Path, help="Write per-page results and the summary as JSON.")
    parser.add_argument(
        "--pages-from",
        type=Path,
        help="Scrape the pages listed in an earlier --json-out report instead of searching.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    comparisons = asyncio.run(_run(list(args.queries), args.pages_per_query, args.pages_from))
    summary = _summary(comparisons)
    _print_report(summary)
    if args.json_out:
        _write_json(args.json_out, comparisons, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
