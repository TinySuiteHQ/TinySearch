from __future__ import annotations

import unittest
from datetime import datetime
from unittest.mock import AsyncMock, patch

from tinysearch import to_prompt
from tinysearch.config import normalize_config
from tinysearch.pipelines.scrape import _links_under_budget, run_scrape_pipeline
from tinysearch.results import public_chunk, result_envelope
from tinysearch.services.scrape_service import (
    DEFAULT_SCRAPE_MAX_TOKENS,
    EmptyContentError,
    FetchUnavailableError,
    FetchFailedError,
    FetchTimeoutError,
    SCRAPE_ERROR_MAP,
    ScrapeResult,
    UnsupportedDocumentError,
)
from tinysearch.services.token_counter_service import token_count
from tinysearch.services.url_safety_service import BlockedUrlError, InvalidUrlError


TOKENIZER = "o200k_base"


class LinkBudgetTests(unittest.TestCase):
    def test_link_budget_keeps_complete_links_and_is_independent(self) -> None:
        links = [
            {"url": "https://example.com/one", "text": "One", "score": 1.0},
            {"url": "https://example.com/two", "text": "Two", "score": 0.9},
        ]
        selected, tokens = _links_under_budget(
            links, max_tokens=25, tokenizer_name=TOKENIZER
        )
        self.assertLessEqual(tokens, 25)
        self.assertTrue(selected)
        self.assertTrue(all("url" in link and "text" in link for link in selected))


async def _fake_embedder(inputs: list[str]) -> list[list[float]]:
    return [
        [1.0, 0.0] if "async" in text.lower() else [0.0, 1.0]
        for text in inputs
    ]


async def scrape_url(*args, **kwargs) -> ScrapeResult:
    kwargs.pop("tokenizer_name", None)
    kwargs.setdefault("embedder", _fake_embedder)
    return await run_scrape_pipeline(*args, **kwargs)


def _answer(result: ScrapeResult) -> str:
    payload = result_envelope(
        operation="scrape",
        status="ok",
        query=result.query,
        retrieved_at=result.retrieved_at,
        sources=[
            {
                "id": "1",
                "title": result.title,
                "url": result.url,
                "metadata": result.metadata or {},
                "chunks": [
                    public_chunk(chunk, rank=rank)
                    for rank, chunk in enumerate(result.chunks, start=1)
                ],
            }
        ],
        stats={
            "content_tokens": result.content_tokens,
            "truncated": result.truncated,
        },
    )
    return to_prompt(payload, today="2026-06-12")


def _config(**overrides) -> dict:
    base = {
        "blocked_domains": [],
        "pipeline_timeout_seconds": 120.0,
        "crawl_max_chunk_tokens": 500,
        "crawl_overlap_tokens": 80,
    }
    base.update(overrides)
    return base


def _fake_safe_url(url, blocked_domains):
    return url


async def _fake_html_page(*, url, user_query):
    return {
        "final_url": url,
        "html": "<html><head><title>Example Article</title></head><body></body></html>",
        "markdown_raw": (
            "# Section A\n\nPython asyncio guide explains async tasks.\n\n"
            "# Section B\n\nBread recipes use flour and yeast.\n\n"
            "# Section C\n\nAnother paragraph about async."
        ),
        "metadata": {
            "title": "Example Article",
            "description": "A short description",
            "author": "Alice",
            "article:published_time": "2026-01-01T00:00:00Z",
        },
    }


async def _fake_html_redirected(*, url, user_query):
    page = await _fake_html_page(
        url=url, user_query=user_query
    )
    page["final_url"] = "https://redirected.example/x"
    return page


async def _fake_html_redirect_to_blocked(*, url, user_query):
    page = await _fake_html_page(
        url=url, user_query=user_query
    )
    page["final_url"] = "https://blocked.example/x"
    return page


async def _fake_html_empty(*, url, user_query):
    return {
        "final_url": url,
        "html": "",
        "markdown_raw": "",
        "metadata": {},
    }


async def _fake_html_page_with_links(*, url, user_query):
    return {
        "final_url": url,
        "html": (
            "<html><head><title>Example Article</title></head><body>"
            "<p>Read more about async programming techniques.</p>"
            '<p><a href="/async-guide">Async Guide</a></p>'
            '<p><a href="/bread-recipes">Bread Recipes</a></p>'
            '<a href="#top">Back to top</a>'
            '<a href="javascript:void(0)">JS trigger</a>'
            '<a href="https://blocked.example/x">Blocked Site</a>'
            "</body></html>"
        ),
        "markdown_raw": (
            "# Section A\n\nPython asyncio guide explains async tasks."
        ),
        "metadata": {"title": "Example Article"},
    }


async def _fake_html_page_many_links(*, url, user_query):
    filler = "".join(f'<a href="/filler-{i}">Filler {i}</a>' for i in range(150))
    return {
        "final_url": url,
        "html": (
            "<html><head><title>Example Article</title></head><body>"
            f"{filler}"
            '<a href="/async-guide">Async Guide</a>'
            "</body></html>"
        ),
        "markdown_raw": (
            "# Section A\n\nPython asyncio guide explains async tasks."
        ),
        "metadata": {"title": "Example Article"},
    }


async def _fake_html_page_image_only_links(*, url, user_query):
    # No <title>, alt text, or surrounding text, so every link's
    # `text`/`context` tokenizes to nothing -- an all-empty BM25 corpus.
    # (A page <title> would otherwise leak into every link's leading
    # context via the parser's shared context buffer.)
    filler = "".join(
        f'<a href="/img-{i}"><img src="pic{i}.png"></a>' for i in range(150)
    )
    return {
        "final_url": url,
        "html": f"<html><head></head><body>{filler}</body></html>",
        "markdown_raw": (
            "# Section A\n\nPython asyncio guide explains async tasks."
        ),
        "metadata": {"title": "Example Article"},
    }


def _fake_document(url: str) -> tuple[str, str]:
    return (
        "## Page 1\n\nPython asyncio guide explains async tasks.\n\n## Page 2\n\nMore content.",
        "pdf",
    )


def _fake_document_doc(url: str) -> tuple[str, str]:
    raise ValueError("legacy .doc files are not supported; use PDF or DOCX")


class ScrapeUrlHappyPathTests(unittest.IsolatedAsyncioTestCase):
    async def test_omitted_query_returns_first_tokens_in_raw_page_order(self) -> None:
        async def should_not_embed(_inputs: list[str]) -> list[list[float]]:
            self.fail("raw page-order scrape must not create embeddings")

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            result = await run_scrape_pipeline(
                "https://example.com/article",
                None,
                config=_config(),
                max_tokens=DEFAULT_SCRAPE_MAX_TOKENS,
                embedder=should_not_embed,
                crawl_fn=_fake_html_page,
            )

        self.assertEqual(result.query, "*")
        self.assertEqual(len(result.chunks), 1)
        self.assertIn("Section A", result.chunks[0]["text"])
        self.assertIn("Section B", result.chunks[0]["text"])
        self.assertNotIn("dense_score", result.chunks[0])

    async def test_uses_hybrid_embedding_ranking(self) -> None:
        embedded_inputs: list[str] = []

        async def recording_embedder(inputs: list[str]) -> list[list[float]]:
            embedded_inputs.extend(inputs)
            return await _fake_embedder(inputs)

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            result = await run_scrape_pipeline(
                "https://example.com/article",
                "async",
                config=_config(),
                embedder=recording_embedder,
                crawl_fn=_fake_html_page,
            )

        self.assertGreaterEqual(len(embedded_inputs), 2)
        self.assertIn("dense_score", result.chunks[0])
        self.assertIn("bm25_score", result.chunks[0])
        self.assertIn("rrf_score", result.chunks[0])

    async def test_related_links_do_not_add_embedding_work(self) -> None:
        embedded_inputs: list[str] = []

        async def recording_embedder(inputs: list[str]) -> list[list[float]]:
            embedded_inputs.extend(inputs)
            return await _fake_embedder(inputs)

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            await run_scrape_pipeline(
                "https://example.com/article",
                "async",
                config=_config(scrape_max_links=2),
                embedder=recording_embedder,
                crawl_fn=_fake_html_page_with_links,
            )

        prefix = normalize_config(_config())["dense_query_prefix"]
        self.assertEqual(embedded_inputs.count(f"{prefix}async"), 1)
        self.assertFalse(any("Async Guide" in text for text in embedded_inputs))
        self.assertFalse(any("Bread Recipes" in text for text in embedded_inputs))

    async def test_focused_scrape_caps_page_before_chunk_embedding(self) -> None:
        async def long_page(*, url, user_query):
            page = await _fake_html_page(
                url=url,
                user_query=user_query,
            )
            page["markdown_raw"] = "async evidence " * 100 + "TAIL_SENTINEL"
            return page

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            result = await scrape_url(
                "https://example.com/article",
                "async",
                config=_config(crawl_max_page_tokens=20),
                crawl_fn=long_page,
            )

        self.assertNotIn("TAIL_SENTINEL", "".join(c["text"] for c in result.chunks))

    async def test_returns_grounded_prompt_and_token_counts(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/article",
                "What does this page say about async?",
                config=_config(),
                tokenizer_name=TOKENIZER,
                crawl_fn=_fake_html_page,
            )

        self.assertIsInstance(result, ScrapeResult)
        self.assertIn("<url_grounded_answer", _answer(result))
        self.assertIn("https://example.com/article", _answer(result))
        self.assertIn("Example Article", _answer(result))
        self.assertIn("What does this page say about async?", _answer(result))
        self.assertEqual(result.url, "https://example.com/article")
        self.assertEqual(result.title, "Example Article")
        self.assertEqual(result.query, "What does this page say about async?")
        self.assertGreater(result.content_tokens, 0)
        self.assertGreater(token_count(_answer(result), TOKENIZER), 0)
        self.assertFalse(result.truncated)

    async def test_metadata_populated_when_include_metadata_true(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/article",
                "q",
                config=_config(),
                tokenizer_name=TOKENIZER,
                crawl_fn=_fake_html_page,
            )

        self.assertEqual(result.metadata["description"], "A short description")
        self.assertEqual(result.metadata["author"], "Alice")
        self.assertEqual(result.metadata["published_date"], "2026-01-01T00:00:00Z")

    async def test_metadata_omitted_when_include_metadata_false(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/article",
                "q",
                include_metadata=False,
                config=_config(),
                tokenizer_name=TOKENIZER,
                crawl_fn=_fake_html_page,
            )

        self.assertIsNone(result.metadata)
        self.assertNotIn("metadata", result.to_response(include_metadata=False))

    async def test_metadata_partial_fills_with_none(self) -> None:
        async def _fake_partial(*, url, user_query):
            return {
                "final_url": url,
                "html": "<html><head><title>T</title></head></html>",
                "markdown_raw": "Hello world content about async.",
                "metadata": {"title": "T", "description": "only this"},
            }

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/x",
                "q",
                config=_config(),
                tokenizer_name=TOKENIZER,
                crawl_fn=_fake_partial,
            )

        self.assertEqual(result.metadata["description"], "only this")
        self.assertIsNone(result.metadata["author"])
        self.assertIsNone(result.metadata["published_date"])

    async def test_retrieved_at_is_utc_iso_with_z_suffix(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/x",
                "q",
                config=_config(),
                tokenizer_name=TOKENIZER,
                crawl_fn=_fake_html_page,
            )

        self.assertTrue(result.retrieved_at.endswith("Z"))
        parsed = datetime.strptime(result.retrieved_at, "%Y-%m-%dT%H:%M:%SZ")
        self.assertIsNotNone(parsed)

    async def test_preserves_original_query_wording(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/x",
                "  What does THIS page say about 'Async/Await'?  ",
                config=_config(),
                tokenizer_name=TOKENIZER,
                crawl_fn=_fake_html_page,
            )

        self.assertEqual(result.query, "What does THIS page say about 'Async/Await'?")
        self.assertIn("What does THIS page say about 'Async/Await'?", _answer(result))


class ScrapeUrlLinksTests(unittest.IsolatedAsyncioTestCase):
    async def test_zero_link_limit_skips_link_parsing(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ), patch("tinysearch.pipelines.scrape.extract_links_from_html") as extract:
            result = await run_scrape_pipeline(
                "https://example.com/article",
                "async",
                config=_config(scrape_max_links=0),
                embedder=_fake_embedder,
                crawl_fn=_fake_html_page_with_links,
            )

        extract.assert_not_called()
        self.assertEqual(result.links, [])

    async def test_ranked_query_returns_bounded_safe_links(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            result = await run_scrape_pipeline(
                "https://example.com/article",
                "async",
                config=_config(scrape_max_links=1),
                embedder=_fake_embedder,
                crawl_fn=_fake_html_page_with_links,
            )

        self.assertEqual(len(result.links), 1)
        link = result.links[0]
        self.assertIn(link["url"], {
            "https://example.com/async-guide",
            "https://example.com/bread-recipes",
            "https://blocked.example/x",
        })
        self.assertIsInstance(link["score"], float)
        urls = {l["url"] for l in result.links}
        self.assertNotIn("https://example.com/article", urls)

    async def test_raw_page_order_returns_unranked_page_order_links_without_embedding(
        self,
    ) -> None:
        async def should_not_embed(_inputs: list[str]) -> list[list[float]]:
            self.fail("raw page-order scrape must not create embeddings for links")

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            result = await run_scrape_pipeline(
                "https://example.com/article",
                None,
                config=_config(),
                embedder=should_not_embed,
                crawl_fn=_fake_html_page_with_links,
            )

        self.assertEqual(
            [link["url"] for link in result.links],
            [
                "https://example.com/async-guide",
                "https://example.com/bread-recipes",
                "https://blocked.example/x",
            ],
        )
        for link in result.links:
            self.assertIsNone(link["score"])

    async def test_fragment_javascript_and_blocked_links_are_excluded(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            result = await run_scrape_pipeline(
                "https://example.com/article",
                "async",
                config=_config(blocked_domains=["blocked.example"]),
                embedder=_fake_embedder,
                crawl_fn=_fake_html_page_with_links,
            )

        urls = {link["url"] for link in result.links}
        self.assertEqual(
            urls,
            {"https://example.com/async-guide", "https://example.com/bread-recipes"},
        )

    async def test_bm25_ranks_relevant_link_across_full_link_set(self) -> None:
        # 150 irrelevant filler links precede the relevant link in DOM order.
        # BM25 scores the complete candidate set directly, with no dense rerank
        # and no pre-ranking candidate cap.
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            result = await run_scrape_pipeline(
                "https://example.com/article",
                "async",
                config=_config(scrape_max_links=3),
                embedder=_fake_embedder,
                crawl_fn=_fake_html_page_many_links,
            )

        urls = [link["url"] for link in result.links]
        self.assertIn("https://example.com/async-guide", urls)

    async def test_image_only_links_do_not_crash_bm25_ranking(
        self,
    ) -> None:
        # Every candidate tokenizes to an empty string; link ranking must
        # fall back to DOM order instead of constructing an invalid BM25 corpus.
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            result = await run_scrape_pipeline(
                "https://example.com/article",
                "async",
                config=_config(scrape_max_links=3),
                embedder=_fake_embedder,
                crawl_fn=_fake_html_page_image_only_links,
            )

        self.assertEqual(len(result.links), 3)

    async def test_links_surface_in_grounded_answer_prompt(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            result = await run_scrape_pipeline(
                "https://example.com/article",
                "async",
                config=_config(),
                embedder=_fake_embedder,
                crawl_fn=_fake_html_page_with_links,
            )

        from tinysearch.results import public_link

        payload = result_envelope(
            operation="scrape",
            status="ok",
            query=result.query,
            retrieved_at=result.retrieved_at,
            sources=[
                {
                    "id": "1",
                    "title": result.title,
                    "url": result.url,
                    "metadata": result.metadata or {},
                    "chunks": [
                        public_chunk(chunk, rank=rank)
                        for rank, chunk in enumerate(result.chunks, start=1)
                    ],
                    "links": [
                        public_link(link, rank=rank)
                        for rank, link in enumerate(result.links, start=1)
                    ],
                }
            ],
            stats={"content_tokens": result.content_tokens, "truncated": result.truncated},
        )
        from tinysearch.services.grounded_prompt_service import format_url_grounded_answers

        text = format_url_grounded_answers(
            results=[{"status": "ok", "result": payload}]
        )
        self.assertIn("<related_links>", text)
        self.assertIn("https://example.com/async-guide", text)


class ScrapeUrlBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_truncates_when_total_exceeds_max_tokens(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/x",
                "async",
                max_tokens=15,
                config=_config(crawl_max_chunk_tokens=20, crawl_overlap_tokens=0),
                tokenizer_name=TOKENIZER,
                crawl_fn=_fake_html_page,
            )

        self.assertTrue(result.truncated)
        self.assertLessEqual(result.content_tokens, 15)
        self.assertGreater(result.content_tokens, 0)

    async def test_no_truncation_when_budget_covers_all_chunks(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/x",
                "async",
                max_tokens=100_000,
                config=_config(),
                tokenizer_name=TOKENIZER,
                crawl_fn=_fake_html_page,
            )

        self.assertFalse(result.truncated)

    async def test_single_oversized_chunk_is_truncated_at_token_level(self) -> None:
        long_text = "Python asyncio. " * 200

        async def _fake_long(*, url, user_query):
            return {
                "final_url": url,
                "html": "",
                "markdown_raw": long_text,
                "metadata": {"title": "Long"},
            }

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/x",
                "async",
                max_tokens=20,
                config=_config(crawl_max_chunk_tokens=4000, crawl_overlap_tokens=0),
                tokenizer_name=TOKENIZER,
                crawl_fn=_fake_long,
            )

        self.assertTrue(result.truncated)
        self.assertEqual(result.content_tokens, 20)


class ScrapeUrlValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_blank_query_returns_raw_page_order(self) -> None:
        async def should_not_embed(_inputs: list[str]) -> list[list[float]]:
            self.fail("raw page-order scrape must not create embeddings")

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=_fake_safe_url,
        ):
            result = await run_scrape_pipeline(
                "https://example.com/x",
                "   ",
                config=_config(),
                embedder=should_not_embed,
                crawl_fn=_fake_html_page,
            )

        self.assertEqual(result.query, "*")
        self.assertIn("Section B", result.chunks[0]["text"])
        self.assertNotIn("dense_score", result.chunks[0])

    async def test_invalid_url_propagates(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=InvalidUrlError("bad"),
        ):
            with self.assertRaises(InvalidUrlError):
                await scrape_url(
                    "ftp://example.com/x",
                    "q",
                    config=_config(),
                    tokenizer_name=TOKENIZER,
                    crawl_fn=_fake_html_page,
                )

    async def test_blocked_url_propagates(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable",
            side_effect=BlockedUrlError("nope"),
        ):
            with self.assertRaises(BlockedUrlError):
                await scrape_url(
                    "https://blocked.example/x",
                    "q",
                    config=_config(blocked_domains=["blocked.example"]),
                    tokenizer_name=TOKENIZER,
                    crawl_fn=_fake_html_page,
                )

    async def test_redirect_to_blocked_host_raises(self) -> None:
        calls = {"n": 0}

        def _safe(url, blocked_domains):
            calls["n"] += 1
            if calls["n"] == 1:
                return url
            raise BlockedUrlError("redirect blocked")

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_safe
        ):
            with self.assertRaises(BlockedUrlError):
                await scrape_url(
                    "https://example.com/x",
                    "q",
                    config=_config(blocked_domains=["blocked.example"]),
                    tokenizer_name=TOKENIZER,
                    crawl_fn=_fake_html_redirect_to_blocked,
                )


class ScrapeUrlErrorMappingTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_markdown_raises_empty_content(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            with self.assertRaises(EmptyContentError):
                await scrape_url(
                    "https://example.com/x",
                    "q",
                    config=_config(),
                    tokenizer_name=TOKENIZER,
                    crawl_fn=_fake_html_empty,
                )

    async def test_crawl_timeout_raises_fetch_timeout(self) -> None:
        import asyncio

        async def _slow(*, url, user_query):
            raise asyncio.TimeoutError("slow")

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            with self.assertRaises(FetchTimeoutError):
                await scrape_url(
                    "https://example.com/x",
                    "q",
                    config=_config(),
                    tokenizer_name=TOKENIZER,
                    crawl_fn=_slow,
                )

    async def test_crawl_generic_failure_raises_fetch_failed(self) -> None:
        async def _boom(*, url, user_query):
            raise RuntimeError("crawler died")

        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            with self.assertRaises(FetchFailedError):
                await scrape_url(
                    "https://example.com/x",
                    "q",
                    config=_config(),
                    tokenizer_name=TOKENIZER,
                    crawl_fn=_boom,
                )

    async def test_legacy_doc_raises_unsupported_document(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            with self.assertRaises(UnsupportedDocumentError):
                await scrape_url(
                    "https://example.com/file.doc",
                    "q",
                    config=_config(),
                    tokenizer_name=TOKENIZER,
                    document_fn=_fake_document_doc,
                )


class ScrapeUrlDocumentPathTests(unittest.IsolatedAsyncioTestCase):
    async def test_pdf_path_returns_grounded_prompt_with_null_metadata(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/file.pdf",
                "What does the document say about async?",
                config=_config(),
                tokenizer_name=TOKENIZER,
                document_fn=_fake_document,
            )

        self.assertIn("<url_grounded_answer", _answer(result))
        self.assertEqual(result.url, "https://example.com/file.pdf")
        # A document without a title of its own is titled by its first line.
        self.assertEqual(result.title, "Python asyncio guide explains async tasks.")
        self.assertEqual(
            result.metadata,
            {"description": None, "author": None, "published_date": None},
        )

    async def test_pdf_path_omits_metadata_when_include_metadata_false(self) -> None:
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            result = await scrape_url(
                "https://example.com/file.pdf",
                "q",
                include_metadata=False,
                config=_config(),
                tokenizer_name=TOKENIZER,
                document_fn=_fake_document,
            )

        self.assertIsNone(result.metadata)


_LONG_TEXT = " ".join(
    f"Sentence {i} of the article covers one more detail about the topic."
    for i in range(1, 6)
)


async def _fake_html_long(*, url, user_query):
    return {
        "final_url": url,
        "html": "<html><head><title>Long Article</title></head><body></body></html>",
        "markdown_raw": _LONG_TEXT,
        "metadata": {"title": "Long Article", "status": 200},
    }


async def _fake_html_holding_page(*, url, user_query):
    return {
        "final_url": url,
        "html": "<html><head><title>One moment</title></head><body></body></html>",
        "markdown_raw": '- heading "One moment" [level=1]\n- paragraph: Loading the page.',
        "metadata": {"title": "One moment", "status": 200},
    }


async def _fake_html_forbidden(*, url, user_query):
    return {
        "final_url": url,
        "html": "<html><head><title>403 Forbidden</title></head><body></body></html>",
        "markdown_raw": "403 Forbidden",
        "metadata": {"title": "403 Forbidden", "status": 403},
    }


def _fake_html_status(status: int, title: str):
    """A readable-length error page: enough words that no fallback is asked for."""

    async def _fake(*, url, user_query):
        return {
            "final_url": url,
            "html": f"<html><head><title>{title}</title></head><body></body></html>",
            "markdown_raw": f"# {title}\n" + _LONG_TEXT,
            "metadata": {"title": title, "status": status},
        }

    return _fake


def _fallback_returning(page: dict | None = None, *, error: Exception | None = None):
    calls: list[dict] = []

    async def _fallback(*, url, crawler):
        calls.append({"url": url, "crawler": crawler})
        if error is not None:
            raise error
        return page if page is not None else {
            "final_url": url,
            "html": "<html><head><title>Real Article</title></head><body></body></html>",
            "markdown_raw": _LONG_TEXT + " Python asyncio guide explains async tasks via fallback.",
            "metadata": {"title": "Real Article", "status": 200},
        }

    _fallback.calls = calls
    return _fallback


class ScrapeFallbackFetcherTests(unittest.IsolatedAsyncioTestCase):
    async def _scrape(self, crawl_fn, fallback_fn=None, **config):
        with patch(
            "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_fake_safe_url
        ):
            return await scrape_url(
                "https://example.com/x",
                "*",
                config=_config(**config),
                tokenizer_name=TOKENIZER,
                crawl_fn=crawl_fn,
                fallback_fn=fallback_fn,
            )

    async def test_forbidden_page_uses_fallback_content(self) -> None:
        fallback = _fallback_returning()
        result = await self._scrape(_fake_html_forbidden, fallback)
        self.assertEqual(len(fallback.calls), 1)
        self.assertEqual(fallback.calls[0]["url"], "https://example.com/x")
        self.assertIn("via fallback", result.chunks[0]["text"])
        self.assertNotIn("403 Forbidden", result.chunks[0]["text"])
        self.assertEqual(result.title, "Real Article")

    async def test_forbidden_page_without_fallback_raises_fetch_unavailable(self) -> None:
        with self.assertRaises(FetchUnavailableError):
            await self._scrape(_fake_html_forbidden)

    async def test_failed_fallback_raises_fetch_unavailable(self) -> None:
        fallback = _fallback_returning(error=RuntimeError("service down"))
        with self.assertRaises(FetchUnavailableError):
            await self._scrape(_fake_html_forbidden, fallback)
        self.assertEqual(len(fallback.calls), 1)

    async def test_fallback_that_is_also_forbidden_raises_fetch_unavailable(self) -> None:
        forbidden_again = await _fake_html_forbidden(url="https://example.com/x", user_query=None)
        with self.assertRaises(FetchUnavailableError):
            await self._scrape(_fake_html_forbidden, _fallback_returning(forbidden_again))

    async def test_not_found_page_raises_page_not_found(self) -> None:
        # A 404 with a full page of navigation text is still not the page.
        from tinysearch.services.scrape_service import PageNotFoundError

        with self.assertRaises(PageNotFoundError) as ctx:
            await self._scrape(_fake_html_status(404, "Page not found"))
        self.assertIn("HTTP 404", str(ctx.exception))

    async def test_not_found_page_never_calls_fallback(self) -> None:
        # 404 and 410 mean the page is not there; a second fetch path cannot
        # return it, so the fallback is not asked.
        from tinysearch.services.scrape_service import PageNotFoundError

        fallback = _fallback_returning()
        with self.assertRaises(PageNotFoundError):
            await self._scrape(_fake_html_status(404, "Page not found"), fallback)
        self.assertEqual(fallback.calls, [])

    async def test_other_error_statuses_raise_fetch_unavailable(self) -> None:
        # 404 and 410 raise PageNotFoundError instead (see the tests above).
        for status in (400, 401, 500, 502, 504):
            with self.subTest(status=status), self.assertRaises(FetchUnavailableError):
                await self._scrape(_fake_html_status(status, f"Error {status}"))

    async def test_success_statuses_are_content(self) -> None:
        for status in (200, 203, 299):
            with self.subTest(status=status):
                result = await self._scrape(_fake_html_status(status, "Article"))
                self.assertIn("Sentence 1", result.chunks[0]["text"])

    async def test_fallback_that_answers_not_found_raises_page_not_found(self) -> None:
        from tinysearch.services.scrape_service import PageNotFoundError

        not_found = await _fake_html_status(404, "Page not found")(
            url="https://example.com/x", user_query=None
        )
        with self.assertRaises(PageNotFoundError):
            await self._scrape(_fake_html_forbidden, _fallback_returning(not_found))

    async def test_empty_page_uses_fallback_content(self) -> None:
        fallback = _fallback_returning()
        result = await self._scrape(_fake_html_empty, fallback)
        self.assertIn("via fallback", result.chunks[0]["text"])

    async def test_empty_page_with_failed_fallback_stays_empty_content(self) -> None:
        with self.assertRaises(EmptyContentError):
            await self._scrape(
                _fake_html_empty, _fallback_returning(error=RuntimeError("down"))
            )

    async def test_readable_page_never_calls_fallback(self) -> None:
        fallback = _fallback_returning()
        await self._scrape(_fake_html_long, fallback)
        self.assertEqual(fallback.calls, [])

    async def test_short_page_uses_fallback_content(self) -> None:
        fallback = _fallback_returning()
        result = await self._scrape(_fake_html_holding_page, fallback)
        self.assertEqual(len(fallback.calls), 1)
        self.assertIn("via fallback", result.chunks[0]["text"])

    async def test_short_page_keeps_its_own_text_when_fallback_fails(self) -> None:
        result = await self._scrape(
            _fake_html_holding_page, _fallback_returning(error=RuntimeError("down"))
        )
        self.assertIn("Loading the page", result.chunks[0]["text"])

    async def test_short_page_keeps_its_own_text_when_fallback_is_also_short(self) -> None:
        short = await _fake_html_holding_page(url="https://example.com/x", user_query=None)
        short["markdown_raw"] = "Still loading."
        result = await self._scrape(_fake_html_holding_page, _fallback_returning(short))
        self.assertIn("Loading the page", result.chunks[0]["text"])

    async def test_min_words_zero_only_triggers_on_empty_pages(self) -> None:
        fallback = _fallback_returning()
        await self._scrape(_fake_html_holding_page, fallback, scrape_fallback_min_words=0)
        self.assertEqual(fallback.calls, [])

    async def test_fallback_final_url_is_safety_checked(self) -> None:
        page = await _fallback_returning()(url="https://example.com/x", crawler=None)
        page["final_url"] = "https://blocked.example/x"

        def _safe(url, blocked_domains):
            if "blocked.example" in url:
                raise BlockedUrlError("redirect blocked")
            return url

        with patch("tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=_safe):
            with self.assertRaises(BlockedUrlError):
                await scrape_url(
                    "https://example.com/x",
                    "*",
                    config=_config(),
                    tokenizer_name=TOKENIZER,
                    crawl_fn=_fake_html_forbidden,
                    fallback_fn=_fallback_returning(page),
                )


class ScrapeErrorMapTests(unittest.TestCase):
    def test_maps_all_known_errors(self) -> None:
        codes = {value[0] for value in SCRAPE_ERROR_MAP.values()}
        self.assertEqual(
            codes,
            {
                "invalid_url",
                "blocked_url",
                "fetch_timeout",
                "fetch_failed",
                "fetch_unavailable",
                "not_found",
                "unsupported_document",
                "empty_content",
            },
        )

    def test_default_max_tokens(self) -> None:
        self.assertEqual(DEFAULT_SCRAPE_MAX_TOKENS, 4000)


class ErrorPageAndDocumentTests(unittest.IsolatedAsyncioTestCase):
    """An error page is never returned as content; documents are read as documents."""

    def _page(self, status: int) -> AsyncMock:
        return AsyncMock(return_value={
            "final_url": "https://example.com/x", "html": "<p>Sorry</p>",
            "markdown_raw": " ".join(["sorry this page could not be found"] * 20),
            "metadata": {"status": status},
        })

    async def test_404_and_410_are_not_found(self) -> None:
        from tinysearch.services.scrape_service import PageNotFoundError

        for status in (404, 410):
            with self.subTest(status), patch(
                "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=lambda u, _b: u
            ):
                with self.assertRaises(PageNotFoundError):
                    await run_scrape_pipeline("https://example.com/x", None, config={}, crawl_fn=self._page(status))

    async def test_other_error_statuses_are_unavailable(self) -> None:
        from tinysearch.services.scrape_service import FetchUnavailableError

        for status in (401, 500, 502):
            with self.subTest(status), patch(
                "tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=lambda u, _b: u
            ):
                with self.assertRaises(FetchUnavailableError):
                    await run_scrape_pipeline("https://example.com/x", None, config={}, crawl_fn=self._page(status))

    async def test_a_document_response_is_read_as_a_document(self) -> None:
        from tinysearch.services.http_fetch_service import DocumentResponse

        crawl = AsyncMock(side_effect=DocumentResponse("https://example.com/paper/123"))
        seen: list[str] = []

        def document(url: str) -> tuple[str, str]:
            seen.append(url)
            return "Attention is all you need. " * 20, "pdf"

        with patch("tinysearch.pipelines.scrape.assert_url_is_fetchable", side_effect=lambda u, _b: u):
            result = await run_scrape_pipeline(
                "https://example.com/paper/123", None, config={}, crawl_fn=crawl, document_fn=document
            )
        self.assertEqual(seen, ["https://example.com/paper/123"])
        self.assertIn("Attention", result.chunks[0]["text"])
        self.assertTrue(result.title.startswith("Attention is all you need."))
        self.assertLessEqual(len(result.title), 160)


if __name__ == "__main__":
    unittest.main()
