# Benchmarks

Each benchmark runs TinySearch's real pipeline locally, against the search and
browser backends in your TinySearch configuration. Run them from the
repository root.

| Script | Measures | Docs |
| --- | --- | --- |
| [`token_savings.py`](token_savings.py) | Tokens TinySearch's `scrape_urls` output saves compared with pasting the same full pages into the model. | [docs/token-savings.md](../docs/token-savings.md) |
| [`simpleqa.py`](simpleqa.py) | How often the answers to SimpleQA questions appear in the fetched pages and in TinySearch's output. | [docs/simpleqa.md](../docs/simpleqa.md) |
| [`page_sweep.py`](page_sweep.py) | How well `scrape_urls` and the browser tools read the pages the last SimpleQA run fetched, compared with the previous sweep. | [docs/page-sweep.md](../docs/page-sweep.md) |
| [`fetch_tiers.py`](fetch_tiers.py) | Scrape speed and page content with the plain HTTP fetch tier off and on, on the same pages. | [docs/fetching.md](../docs/fetching.md) |
| [`screenshot_resolution.py`](screenshot_resolution.py) | The narrowest picture of a page a vision model still reads as well as the full-size one, for `browser_screenshots_for_model_width`. | [docs/screenshot-resolution.md](../docs/screenshot-resolution.md) |

```bash
python benchmarks/token_savings.py --json-out benchmarks/results/token_savings.latest.json
python benchmarks/simpleqa.py --json-out benchmarks/results/simpleqa.latest.json
python benchmarks/fetch_tiers.py --json-out benchmarks/results/fetch_tiers.latest.json
python benchmarks/page_sweep.py --browser --json-out benchmarks/results/page_sweep.latest.json
python benchmarks/screenshot_resolution.py --base-url <openai-compatible-url> --model <vision-model> --json-out benchmarks/results/screenshot_resolution.latest.json
```

[`results/`](results/) holds the latest published report from each benchmark.
