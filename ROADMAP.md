# TinySearch Roadmap

## North star

> **Make TinySearch the smallest web toolkit that lets an agent reliably investigate the open web.**

TinySearch should give an agent a small set of composable primitives for discovering, reading, and navigating web information while leaving the reasoning loop in the hands of the model using it.

The goal is not to one-shot a research task or predict everything the agent will need up front. The agent should be able to search, inspect evidence, change direction, follow up, and escalate to browser interaction when normal retrieval is insufficient.

The roadmap is intentionally ordered around capability rather than tool count. New features should make web investigation more reliable while keeping the public surface small, composable, and model-driven.

## Product principles

- **Keep the primitive set small.** Add capabilities when they unlock a distinct part of web investigation, not just because a larger web platform exposes them.
- **Let the model drive the loop.** Search, read, interact, reason, and repeat should remain composable rather than hidden behind one monolithic research call.
- **Browser interaction is a retrieval primitive.** Clicking, typing, or waiting is useful when it helps an agent reach information that cannot otherwise be retrieved. TinySearch does not need to become a general-purpose browser automation framework.
- **Prefer existing infrastructure over reimplementing it.** Compose proven search, crawling, browser, and model components such as SearXNG, DDGS, Playwright, and external CDP browsers rather than replacing them.
- **Token efficiency supports usability; it does not define it.** Filtering, ranking, and bounded outputs should reduce unnecessary context without preventing the agent from asking for more evidence or changing course.
- **No internal research loop.** TinySearch never runs its own model-driven research loop or delegates investigation to an internal LLM. The calling model always decides what to search, read, and do next; TinySearch supplies the primitives and the evidence.
- **Measure before adding features.** Changes to retrieval should be evaluated against the existing primitives rather than assumed to be better because they are more sophisticated.
- **Do not roadmap by competitor checklist.** Source-specific adapters, caches, monitors, or platform features should exist only when real usage demonstrates a need.

## Current shape

The core web-investigation loop is complete:

```text
current time  -> ground time-sensitive questions
search        -> discover candidate sources
scrape        -> read known sources
browser       -> interact when normal retrieval is insufficient
```

Each primitive is in place:

- **Search** through SearXNG or DDGS, with site icons on every result.
- **Scrape** with local hybrid reranking and a bounded evidence budget, reading each page the cheapest way that works: a plain HTTP fetch first, a full Chromium load when the page needs it, and an operator's fallback browser or fetcher after that.
- **Browser** interaction for pages that need it first: open a page, look, click, type, choose from a dropdown, hover, scroll, press a key, go back and forward, wait for text and switch tabs, with a compact accessibility view of the page that a `find` pattern narrows to what was asked for. See [docs/browser-tools.md](docs/browser-tools.md).
- **Current time** for grounding time-sensitive questions.

TinySearch is now in a maintenance phase. Work from here keeps this loop reliable, measured and easy to run, rather than adding primitives.

## Ongoing — measure retrieval quality

Retrieval changes such as chunking, reranking, evidence budgets or a new embedding model are judged by measurement, not by sophistication.

### Evidence check for the benchmark — #58

Extend the existing token-savings benchmark so it measures whether TinySearch keeps the evidence that answers each query, not only how many tokens it returns.

Each benchmark case lists the evidence a good answer must contain. Each run records whether that evidence was in the fetched pages and whether it survived into TinySearch's output, along with latency and failures. The resulting **evidence retention** sits next to token savings, so a change that saves tokens by dropping the answer shows up as a regression.

### SimpleQA

Score TinySearch on SimpleQA, the most widely reported public benchmark for web search used by language models. The benchmark checks, deterministically and with no model in the loop, whether each question's answer appears in the fetched pages and in TinySearch's output. See [docs/simpleqa.md](docs/simpleqa.md).

An optional model-graded mode can follow, for numbers comparable with published SimpleQA accuracy.

## Ongoing — maintenance

- Keep dependencies, the Docker image and the bundled Chromium current.
- Keep the MCP Registry entry, PyPI package and Docker image published in step with each release.
- Keep the docs in step with the configuration and the tools.

## Later — only when evidence justifies it

Potential future work includes:

- source-aware handling for structured or difficult sources such as code hosts, forums, social platforms, video sites, PDFs, and documentation sites;
- additional search/browser/model backends where real users require them.

These are intentionally not committed roadmap items yet. They should be added only when real usage or evaluation data demonstrates that the core primitives cannot solve the problem cleanly.

## What TinySearch is not trying to become

TinySearch is not trying to be:

- a full browser automation/RPA framework;
- a hosted search platform;
- a general-purpose crawler/indexer;
- an autonomous research agent, optional or otherwise;
- a multi-agent framework;
- a collection of brittle site-specific scrapers.

The intended end state is still small:

```text
current time  -> ground time-sensitive questions
search        -> discover candidate sources
scrape        -> read known sources
browser       -> navigate when normal retrieval is insufficient
```

The research loop belongs to the calling model.

Everything else should make that loop more reliable, cheaper, or easier to use.