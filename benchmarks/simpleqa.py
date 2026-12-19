"""Measure whether TinySearch surfaces the answers to SimpleQA questions.

## What this measures

SimpleQA is a set of 4,326 short fact-seeking questions, each with one short,
verifiable answer (Wei et al., 2024, "Measuring short-form factuality in large
language models"; MIT license). Search products usually report it as model
accuracy: a model answers each question with the search tool's help and a
grader model scores the answer.

This script scores the retrieval layer on its own, with no model in the loop.
For each sampled question it runs TinySearch's recommended flow:

1. `search` with the question as the query.
2. `scrape_urls` on the top `--pages-per-query` results, with the question as
   each item's query, so the same hybrid rerank a real call uses runs.

It then checks, by deterministic string matching, whether the gold answer
appears in:

- **the fetched pages**: the full, unfiltered page text TinySearch's crawler
  extracted, before reranking and chunking. This measures whether search
  found pages that contain the answer.
- **TinySearch's output**: the title and evidence chunks `scrape_urls`
  returns for those pages. This is the text the calling model actually reads.

The headline numbers:

- **answer in pages**: share of questions whose answer appears in any
  fetched page.
- **answer in output**: share of questions whose answer appears in
  TinySearch's output. This is the ceiling for a model answering from
  TinySearch's evidence alone.
- **retention**: of the questions whose answer was in the fetched pages,
  the share where it also reached the output. A change to chunking or
  reranking that drops answers shows up here.

## Matching

Text and answers are normalized the same way: Unicode compatibility form,
accents removed, case folded, punctuation replaced with spaces. An answer
matches when its normalized form appears as a whole-word sequence. Each
answer also matches a few equivalent spellings: without a trailing period or
surrounding quotes, without a leading article, numbers with and without
thousands separators, and dates in "March 7, 2012", "7 March 2012" and
"2012-03-07" forms.

String matching is a lower bound for answers a page phrases differently, and
short numeric answers such as a year can match unrelated text. The report
breaks results down by SimpleQA's answer type so both effects are visible.

## Dataset copies on the web

SimpleQA questions are published, and pages that reproduce the dataset
contain each question next to its answer. Any fetched page whose text contains
the full question is counted as a dataset copy and left out of both checks.
The report records how many pages were left out.

## Usage

    python benchmarks/simpleqa.py
    python benchmarks/simpleqa.py --sample 200 --seed 1
    python benchmarks/simpleqa.py --ids 0 17 42
    python benchmarks/simpleqa.py --json-out report.json

The dataset is downloaded once to TinySearch's cache directory and verified
against a pinned SHA-256. `--dataset` reads a local copy instead.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_SCRIPTS_ROOT = Path(__file__).resolve().parent
if str(_SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ROOT))

# Importing this module also puts src/ on sys.path.
from token_savings import (  # noqa: E402
    _make_capturing_crawl_fn,
    _scrape_one,
    _search_with_retry,
)

import platformdirs  # noqa: E402

from tinysearch.config import resolve_config  # noqa: E402
from tinysearch.services.embedding_service import normalize_embedding_backend  # noqa: E402
from tinysearch.services.grounded_prompt_service import format_url_grounded_answers  # noqa: E402
from tinysearch.services.onnx_bundle_service import ensure_onnx_bundle_sync  # noqa: E402
from tinysearch.services.site_crawl_service import create_browser_crawler  # noqa: E402
from tinysearch.services.token_counter_service import token_count  # noqa: E402

DATASET_URL = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"
DATASET_SHA256 = "feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032"
DATASET_FILENAME = "simple_qa_test_set.csv"

DEFAULT_SAMPLE = 50
DEFAULT_SEED = 0
DEFAULT_PAGES_PER_QUERY = 3
SEARCH_SPACING_S = 3.0


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Question:
    id: int
    question: str
    answer: str
    topic: str
    answer_type: str


def _default_dataset_path() -> Path:
    return Path(platformdirs.user_cache_dir("tinysearch")) / "benchmarks" / DATASET_FILENAME


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_dataset(path: Path | None) -> Path:
    """Return a local path to the SimpleQA CSV, downloading it if needed."""
    if path is not None:
        return path
    target = _default_dataset_path()
    if target.exists() and _sha256(target) == DATASET_SHA256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[simpleqa] downloading dataset to {target} ...", flush=True)
    partial = target.with_suffix(".partial")
    with urllib.request.urlopen(DATASET_URL, timeout=60) as response:  # noqa: S310 - fixed https URL
        partial.write_bytes(response.read())
    actual = _sha256(partial)
    if actual != DATASET_SHA256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"SimpleQA dataset checksum is {actual}, expected {DATASET_SHA256}. "
            "Pass --dataset with a verified local copy."
        )
    partial.replace(target)
    return target


def load_questions(path: Path) -> list[Question]:
    questions: list[Question] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            try:
                metadata = ast.literal_eval(row.get("metadata") or "{}")
            except (ValueError, SyntaxError):
                metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}
            questions.append(
                Question(
                    id=index,
                    question=str(row["problem"]).strip(),
                    answer=str(row["answer"]).strip(),
                    topic=str(metadata.get("topic") or "Unknown"),
                    answer_type=str(metadata.get("answer_type") or "Unknown"),
                )
            )
    return questions


def select_questions(
    questions: list[Question],
    *,
    sample: int,
    seed: int,
    ids: list[int] | None,
) -> list[Question]:
    if ids:
        by_id = {q.id: q for q in questions}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"Unknown SimpleQA ids: {missing} (valid: 0-{len(questions) - 1})")
        return [by_id[i] for i in ids]
    count = max(1, min(sample, len(questions)))
    picked = random.Random(seed).sample(range(len(questions)), count)
    return [questions[i] for i in sorted(picked)]


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------

_MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]
_MONTH_INDEX = {name: i + 1 for i, name in enumerate(_MONTHS)}
_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_ARTICLE = re.compile(r"^(a|an|the)\s+", re.IGNORECASE)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_PLAIN_INT = re.compile(r"^\d{4,}$")
_DATE_MDY = re.compile(r"^([A-Za-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{3,4})$")
_DATE_DMY = re.compile(r"^(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([A-Za-z]+)\.?,?\s+(\d{3,4})$")
_DATE_ISO = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")


def normalize(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_ALNUM.sub(" ", stripped.casefold()).strip()


def _month(name: str) -> int | None:
    name = name.casefold()
    for full, number in _MONTH_INDEX.items():
        if name == full or (len(name) >= 3 and full.startswith(name)):
            return number
    return None


def _date_spellings(text: str) -> list[str]:
    day = month = year = None
    if match := _DATE_MDY.match(text):
        month, day, year = _month(match.group(1)), int(match.group(2)), int(match.group(3))
    elif match := _DATE_DMY.match(text):
        day, month, year = int(match.group(1)), _month(match.group(2)), int(match.group(3))
    elif match := _DATE_ISO.match(text):
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (day and month and year) or not 1 <= month <= 12 or not 1 <= day <= 31:
        return []
    name = _MONTHS[month - 1].capitalize()
    return [
        f"{name} {day}, {year}",
        f"{day} {name} {year}",
        f"{year}-{month:02d}-{day:02d}",
    ]


def answer_variants(answer: str) -> list[str]:
    """Normalized spellings that count as the gold answer."""
    base = answer.strip().strip('"\u201c\u201d\'').strip()
    candidates = {base, base.rstrip(".").strip()}
    for text in list(candidates):
        if _ARTICLE.match(text):
            candidates.add(_ARTICLE.sub("", text))
        if _THOUSANDS.search(text):
            candidates.add(_THOUSANDS.sub("", text))
        if _PLAIN_INT.match(text) and len(text) > 4:
            candidates.add(f"{int(text):,}")
        candidates.update(_date_spellings(text))
    variants = {normalize(c) for c in candidates}
    variants.discard("")
    return sorted(variants, key=len, reverse=True)


def contains_any(normalized_text: str, variants: list[str]) -> bool:
    padded = f" {normalized_text} "
    return any(f" {variant} " in padded for variant in variants)


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


@dataclass
class PageCheck:
    url: str
    status: str
    error: str | None = None
    dataset_copy: bool = False
    answer_in_page: bool = False
    answer_in_output: bool = False


@dataclass
class QuestionResult:
    id: int
    question: str
    answer: str
    topic: str
    answer_type: str
    status: str = "ok"
    error: str | None = None
    pages: list[PageCheck] = field(default_factory=list)
    pages_scored: int = 0
    dataset_copies: int = 0
    answer_in_pages: bool = False
    answer_in_output: bool = False
    page_tokens: int = 0
    output_tokens: int = 0
    search_s: float = 0.0
    scrape_s: float = 0.0


def _output_text(item: dict[str, Any]) -> str:
    """Title plus evidence chunks of one scrape_urls item: what the model reads as evidence."""
    if item.get("status") != "ok":
        return ""
    sources = (item.get("result") or {}).get("sources") or []
    if not sources:
        return ""
    source = sources[0]
    parts = [str(source.get("title") or "")]
    parts.extend(str(chunk.get("text") or "") for chunk in source.get("chunks") or [])
    return "\n".join(parts)


async def _run_question(
    question: Question,
    *,
    config: dict[str, Any],
    encoding_name: str,
    pages_per_query: int,
    crawler: Any,
) -> QuestionResult:
    result = QuestionResult(
        id=question.id,
        question=question.question,
        answer=question.answer,
        topic=question.topic,
        answer_type=question.answer_type,
    )
    variants = answer_variants(question.answer)
    question_norm = normalize(question.question)

    t0 = time.perf_counter()
    try:
        hits = await _search_with_retry(
            question.question, max(1, int(config["search_top_k"])), config=config
        )
    except Exception as exc:  # noqa: BLE001 - recorded per question, the run continues
        result.status = "search_failed"
        result.error = f"{type(exc).__name__}: {exc}"
        result.search_s = time.perf_counter() - t0
        return result
    result.search_s = time.perf_counter() - t0

    urls = [hit.url for hit in hits[: max(1, pages_per_query)]]
    capture: dict[str, str] = {}
    crawl_fn = _make_capturing_crawl_fn(capture, crawler)

    t1 = time.perf_counter()
    items = await asyncio.gather(
        *(
            _scrape_one(
                url,
                question.question,
                max_tokens=int(config["scrape_max_tokens"]),
                config=config,
                crawler=crawler,
                crawl_fn=crawl_fn,
            )
            for url in urls
        )
    )
    result.scrape_s = time.perf_counter() - t1

    for url, item in zip(urls, items):
        check = PageCheck(url=url, status=str(item.get("status") or "error"))
        result.pages.append(check)
        if check.status != "ok":
            error = item.get("error") or {}
            check.error = f"{error.get('code', 'Error')}: {error.get('message', '')}".strip()
            continue
        output = _output_text(item)
        # Document URLs (PDF/DOCX) bypass the crawl hook; their output is the
        # only text available, so it stands in for the page text.
        page = capture.get(url) or output
        page_norm = normalize(page)
        if question_norm and question_norm in page_norm:
            check.dataset_copy = True
            result.dataset_copies += 1
            continue
        check.answer_in_page = contains_any(page_norm, variants)
        check.answer_in_output = contains_any(normalize(output), variants)
        result.pages_scored += 1
        result.page_tokens += token_count(page, encoding_name)
        result.output_tokens += token_count(
            format_url_grounded_answers(results=[item]), encoding_name
        )

    if not any(check.status == "ok" for check in result.pages):
        result.status = "scrape_failed"
    elif result.pages_scored == 0:
        result.status = "only_dataset_copies"
    result.answer_in_pages = any(c.answer_in_page for c in result.pages)
    result.answer_in_output = any(c.answer_in_output for c in result.pages)
    return result


async def _run(questions: list[Question], pages_per_query: int) -> list[QuestionResult]:
    config = resolve_config(None).to_dict()
    encoding_name = str(config["encoding_name"])
    if normalize_embedding_backend(str(config["embedding_backend"])) == "onnx":
        await asyncio.to_thread(ensure_onnx_bundle_sync, str(config["embedding_model"]))

    results: list[QuestionResult] = []
    async with create_browser_crawler() as crawler:
        for index, question in enumerate(questions, start=1):
            if index > 1:
                await asyncio.sleep(SEARCH_SPACING_S)
            print(f"[simpleqa] {index}/{len(questions)} #{question.id}: {question.question}", flush=True)
            outcome = await _run_question(
                question,
                config=config,
                encoding_name=encoding_name,
                pages_per_query=pages_per_query,
                crawler=crawler,
            )
            results.append(outcome)
            if outcome.status == "search_failed":
                print(f"[simpleqa]   search failed: {outcome.error}", flush=True)
            elif outcome.status == "scrape_failed":
                print(f"[simpleqa]   every scrape failed, first: {outcome.pages[0].error}", flush=True)
            else:
                print(
                    f"[simpleqa]   answer={question.answer!r} "
                    f"in_pages={'yes' if outcome.answer_in_pages else 'no'} "
                    f"in_output={'yes' if outcome.answer_in_output else 'no'} "
                    f"pages={outcome.pages_scored} copies_skipped={outcome.dataset_copies} "
                    f"({outcome.search_s + outcome.scrape_s:.1f}s)",
                    flush=True,
                )
    return results


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def _pct(part: int, whole: int) -> float:
    return part / whole * 100.0 if whole else 0.0


def summarize(results: list[QuestionResult]) -> dict[str, Any]:
    scored = [r for r in results if r.status == "ok"]
    in_pages = sum(r.answer_in_pages for r in scored)
    in_output = sum(r.answer_in_output for r in scored)
    retained = sum(r.answer_in_pages and r.answer_in_output for r in scored)

    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"questions": 0, "in_pages": 0, "in_output": 0})
    for r in scored:
        row = by_type[r.answer_type]
        row["questions"] += 1
        row["in_pages"] += r.answer_in_pages
        row["in_output"] += r.answer_in_output

    page_tokens = sum(r.page_tokens for r in scored)
    output_tokens = sum(r.output_tokens for r in scored)
    return {
        "questions": len(results),
        "scored": len(scored),
        "search_failed": sum(r.status == "search_failed" for r in results),
        "scrape_failed": sum(r.status == "scrape_failed" for r in results),
        "only_dataset_copies": sum(r.status == "only_dataset_copies" for r in results),
        "dataset_copies_skipped": sum(r.dataset_copies for r in results),
        "answer_in_pages": in_pages,
        "answer_in_output": in_output,
        "pct_answer_in_pages": _pct(in_pages, len(scored)),
        "pct_answer_in_output": _pct(in_output, len(scored)),
        "pct_retention": _pct(retained, in_pages),
        "page_tokens": page_tokens,
        "output_tokens": output_tokens,
        "pct_tokens_saved": _pct(page_tokens - output_tokens, page_tokens),
        "avg_search_s": sum(r.search_s for r in results) / len(results) if results else 0.0,
        "avg_scrape_s": sum(r.scrape_s for r in scored) / len(scored) if scored else 0.0,
        "by_answer_type": {
            name: {
                **row,
                "pct_in_pages": _pct(row["in_pages"], row["questions"]),
                "pct_in_output": _pct(row["in_output"], row["questions"]),
            }
            for name, row in sorted(by_type.items())
        },
    }


def _print_report(summary: dict[str, Any]) -> None:
    print()
    print(f"{'answer type':<20} {'questions':>9} {'in pages':>9} {'in output':>10}")
    print("-" * 51)
    for name, row in summary["by_answer_type"].items():
        print(
            f"{name:<20} {row['questions']:>9} {row['pct_in_pages']:>8.1f}% {row['pct_in_output']:>9.1f}%"
        )
    print("-" * 51)
    print(
        f"{'ALL':<20} {summary['scored']:>9} {summary['pct_answer_in_pages']:>8.1f}% "
        f"{summary['pct_answer_in_output']:>9.1f}%"
    )
    print()
    print(
        f"[simpleqa] {summary['scored']} of {summary['questions']} questions scored "
        f"({summary['search_failed']} search failures, {summary['scrape_failed']} scrape failures, "
        f"{summary['only_dataset_copies']} with only dataset copies; "
        f"{summary['dataset_copies_skipped']} dataset-copy pages skipped)."
    )
    print(
        f"[simpleqa] answer in fetched pages: {summary['pct_answer_in_pages']:.1f}%, "
        f"in TinySearch output: {summary['pct_answer_in_output']:.1f}%, "
        f"retention: {summary['pct_retention']:.1f}%."
    )
    print(
        f"[simpleqa] tokens: {summary['page_tokens']} in pages, {summary['output_tokens']} in output "
        f"({summary['pct_tokens_saved']:.1f}% fewer)."
    )


def _write_json_report(
    path: Path, results: list[QuestionResult], summary: dict[str, Any], args: argparse.Namespace
) -> None:
    payload = {
        "benchmark": "simpleqa-answer-in-evidence",
        "dataset_sha256": DATASET_SHA256,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": {
            "sample": None if args.ids else args.sample,
            "seed": None if args.ids else args.seed,
            "ids": args.ids,
            "pages_per_query": args.pages_per_query,
        },
        "summary": summary,
        "questions": [asdict(r) for r in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[simpleqa] wrote {path}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=DEFAULT_SAMPLE,
        help=f"How many questions to sample from the 4,326 (default: {DEFAULT_SAMPLE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Sampling seed; the same seed picks the same questions (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--ids",
        type=int,
        nargs="+",
        default=None,
        help="Run these dataset row numbers (0-based) instead of a sample.",
    )
    parser.add_argument(
        "--pages-per-query",
        type=int,
        default=DEFAULT_PAGES_PER_QUERY,
        help=(
            "How many top search results to scrape per question "
            f"(default: {DEFAULT_PAGES_PER_QUERY}; scrape_urls caps a batch at 5)."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to a local simple_qa_test_set.csv instead of the cached download.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path for a JSON report.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    questions = select_questions(
        load_questions(ensure_dataset(args.dataset)),
        sample=args.sample,
        seed=args.seed,
        ids=args.ids,
    )
    results = asyncio.run(_run(questions, args.pages_per_query))
    summary = summarize(results)
    _print_report(summary)
    if args.json_out:
        _write_json_report(args.json_out, results, summary, args)


if __name__ == "__main__":
    main()
