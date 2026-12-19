# Page sweep

`benchmarks/page_sweep.py` reads a fixed set of pages that nobody picked and
reports how well TinySearch reads them. The pages are every page the last
SimpleQA run fetched (`benchmarks/results/simpleqa.latest.json`): whatever
search returned for those questions, across encyclopedias, news, government
pages, databases, forums and PDFs. Run it before a release and compare with the
previous sweep: a change to how pages are read shows up here on pages it was
not written against.

## Running it

```bash
python benchmarks/page_sweep.py                    # scrape only
python benchmarks/page_sweep.py --browser          # also the browser tools
python benchmarks/page_sweep.py --limit 40         # the first 40 pages
python benchmarks/page_sweep.py --browser --json-out benchmarks/results/page_sweep.latest.json
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--pages` | `benchmarks/results/simpleqa.latest.json` | The SimpleQA report whose fetched pages to sweep. |
| `--limit` | all | Sweep only the first N pages. |
| `--browser` | off | Also open each page with `browser_navigate` and scroll it down with `browser_act`. |
| `--concurrency` | `6` | Pages scraped at once. |
| `--compare` | `benchmarks/results/page_sweep.latest.json` | A previous sweep report to compare with, if it exists. |
| `--json-out` | none | Write a JSON report with per-page results. |

The sweep uses the search and browser backends in your TinySearch
configuration, the same as any other TinySearch entry point.

## What it reports

Each page goes through `scrape_urls` in page order (no query), up to 4,000
tokens.

- **Pages read**: pages that returned text. The rest are grouped by error and
  by the HTTP status a site answered with.
- **Lines**: lines of text in the output. For the same text, fewer lines means
  sentences read as one line rather than one line per link.
- **Short lines**: lines of three words or fewer that don't end a sentence.
- **Stray punctuation**: lines that start with `.`, `,`, `;`, `:`, `)` or `]`.
- **Empty titles**: pages read with no title.
- **Tokens**: output tokens.

With `--browser`, each page is also opened with `browser_navigate` and
scrolled one screen down:

- **Pages opened**, and the errors of the rest.
- **Unnamed headings**: headings in the page view with no name, out of all
  headings.
- **Scroll**: pages where the scroll moved the view, and scroll errors.

## Comparing runs

With a previous report, the sweep prints each total next to the previous one
and lists the pages that changed: pages read that were not before, pages that
can no longer be read, and pages the browser can no longer open. Sites answer
the same request differently over time, so a page that changes between read
and HTTP 403 or 429 in one run is the site's answer, not a change in
TinySearch; a change that repeats across runs is.
