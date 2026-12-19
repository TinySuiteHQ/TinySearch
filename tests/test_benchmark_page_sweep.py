from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parent.parent / "benchmarks" / "page_sweep.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("benchmark_page_sweep", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_page_sweep"] = module
    spec.loader.exec_module(module)
    return module


sweep = _load_script()


class PageListTests(unittest.TestCase):
    def test_pages_come_from_a_simpleqa_report_once_each_in_order(self) -> None:
        report = {
            "questions": [
                {"pages": [{"url": "https://a.example/1"}, {"url": "https://b.example/2"}]},
                {"pages": [{"url": "https://a.example/1"}, {"url": "https://c.example/3"}]},
                {"pages": []},
            ]
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "simpleqa.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(
                sweep.load_page_urls(path),
                ["https://a.example/1", "https://b.example/2", "https://c.example/3"],
            )


class TextStatsTests(unittest.TestCase):
    def test_counts_body_lines_short_lines_and_stray_punctuation(self) -> None:
        text = "\n".join(
            [
                "# Heading is left out",
                "| table | row |",
                "A full sentence that reads as one line.",
                "partial differential equations",
                ",",
                "- combinatorics",
                "Done.",
            ]
        )
        self.assertEqual(
            sweep.text_stats(text),
            {"lines": 5, "short_lines": 3, "stray_punctuation": 1},
        )


class ErrorKindTests(unittest.TestCase):
    def test_a_refusal_groups_by_its_http_status(self) -> None:
        class FetchUnavailableError(Exception):
            pass

        error = FetchUnavailableError("https://x.example/ answered HTTP 403; no readable copy of the page was available")
        self.assertEqual(sweep.error_kind(error), "FetchUnavailableError (HTTP 403)")
        self.assertEqual(sweep.error_kind(TimeoutError()), "TimeoutError")


class ViewStatsTests(unittest.TestCase):
    def test_counts_headings_and_those_without_a_name(self) -> None:
        view = '- heading "Named" [level=1]\n  - heading [level=2]:\n    - link "x"\n- heading [level=3]\n'
        self.assertEqual(sweep.view_stats(view), {"headings": 3, "unnamed_headings": 2})


def _results():
    return [
        sweep.PageResult(
            url="https://a.example/",
            scrape=sweep.ScrapeCheck(ok=True, lines=10, short_lines=2, stray_punctuation=1, tokens=100),
            browser=sweep.BrowserCheck(ok=True, headings=4, unnamed_headings=1, scroll_moved=True),
        ),
        sweep.PageResult(
            url="https://b.example/",
            scrape=sweep.ScrapeCheck(ok=False, error="FetchUnavailableError (HTTP 403)"),
            browser=sweep.BrowserCheck(ok=False, error="BrowserToolError"),
        ),
        sweep.PageResult(
            url="https://c.example/",
            scrape=sweep.ScrapeCheck(ok=True, title_empty=True, lines=5, tokens=50),
            browser=sweep.BrowserCheck(ok=True, headings=2, scroll_error="BrowserToolError"),
        ),
    ]


class SummaryTests(unittest.TestCase):
    def test_totals_add_up_pages_text_and_browser_results(self) -> None:
        totals = sweep.summarize(_results())
        self.assertEqual(
            (totals.pages, totals.read, totals.errors, totals.empty_titles, totals.lines, totals.tokens),
            (3, 2, {"FetchUnavailableError (HTTP 403)": 1}, 1, 15, 150),
        )
        self.assertEqual(
            (totals.browser_opened, totals.browser_errors, totals.headings, totals.unnamed_headings),
            (2, {"BrowserToolError": 1}, 6, 1),
        )
        self.assertEqual((totals.scroll_moved, totals.scroll_errors), (1, 1))


class CompareTests(unittest.TestCase):
    def test_lists_changed_totals_and_pages_that_changed(self) -> None:
        results = _results()
        previous = {
            "totals": {"read": 3, "lines": 30, "tokens": 150, "browser_opened": 2},
            "pages": [
                {"url": "https://a.example/", "scrape": {"ok": False, "error": "TimeoutError"}, "browser": {"ok": True}},
                {"url": "https://b.example/", "scrape": {"ok": True, "error": ""}, "browser": {"ok": True}},
            ],
        }
        lines = sweep.compare(sweep.summarize(results), results, previous)
        self.assertIn("pages read: 3 -> 2 (-1)", lines)
        self.assertIn("lines: 30 -> 15 (-15)", lines)
        self.assertIn("tokens: 150 -> 150", lines)
        self.assertIn("now read: https://a.example/ (was TimeoutError)", lines)
        self.assertIn("now unreadable: https://b.example/ (FetchUnavailableError (HTTP 403))", lines)
        self.assertIn("browser now fails: https://b.example/ (BrowserToolError)", lines)


if __name__ == "__main__":
    unittest.main()
