"""Find the narrowest picture of a page a vision model still reads correctly.

## What this measures

With `browser_screenshots_for_model` on, every browser action sends the model
a picture of the page, scaled to `browser_screenshots_for_model_width`. A
narrower picture costs fewer image tokens. This benchmark finds how narrow it
can go before the model reads the page less well.

The model never clicks by position: every action names an element by its
snapshot ref. So the picture's job is to show what the text view leaves out,
and each question here can only be answered from the picture:

- **small_text**: words and codes at 16, 14, 13, 12 and 11 px.
- **numbers**: table cells and dashboard figures.
- **charts**: values and labels drawn on a canvas.
- **overlays**: whether a dialog covers the page, what it says, where the
  menu is.
- **state**: the selected tab, switches, a highlighted card, a field in error,
  a ticked box, all shown by colour or shape alone.
- **pointer**: which element the drawn pointer is on, after a real hover or
  click.
- **grounding**: the page's text view and the picture together, and a target
  described by how it looks ("the red button", "the bell icon"). The answer is
  the element's ref, exactly what the model passes to `browser_act`. This is
  the check that a smaller picture leaves the model choosing the same
  elements.

Each question has a known answer, so grading is automatic.

## How it runs

1. The fixture pages in `fixtures/screenshot_resolution/` are served on
   127.0.0.1 and opened with TinySearch's own browser tools
   (`call_tool_view`), in TinySearch's default configuration with a local
   Chromium. Steps such as "hover Export" run as real actions, so the picture
   is the real one, pointer included.
2. Each picture is scaled to every width and JPEG quality asked for, with the
   same code that scales the model's picture in TinySearch
   (`BrowserSession.model_screenshot`). At 1280 the model gets the picture as
   taken (JPEG quality 55), as TinySearch sends it.
3. Every question goes to every model at every width and quality,
   `--repeats` times, at temperature 0. A text-only call per question gives
   the prompt's size without the picture, so the difference is the picture's
   tokens.

Any endpoint that serves the OpenAI chat completions API with image input
works: a local server or a hosted one.

## The verdict

Per model and JPEG quality: the narrowest width at which every category's
accuracy stays within `--tolerance` percentage points of the same model's
accuracy at 1280, with every wider width passing too. A reply that runs out of
tokens before answering counts as wrong. Answers that failed with an API error
are left out of the accuracy, and counted.

Fonts differ between operating systems, so pictures from the same page differ
slightly from machine to machine.

## Usage

    python benchmarks/screenshot_resolution.py --capture-only --save-images /tmp/shots
    python benchmarks/screenshot_resolution.py --base-url http://127.0.0.1:8080/v1 --model my-vision-model
    python benchmarks/screenshot_resolution.py --base-url https://api.example.com/v1 \\
        --api-key-env EXAMPLE_API_KEY --model model-a --model model-b --repeats 3 \\
        --json-out benchmarks/results/screenshot_resolution.latest.json
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import functools
import http.server
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_BENCHMARKS_ROOT = Path(__file__).resolve().parent
_SRC_ROOT = _BENCHMARKS_ROOT.parent / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from tinysearch.config import MIN_MODEL_SCREENSHOT_WIDTH, resolve_config  # noqa: E402
from tinysearch.services import browser_tool_service as bt  # noqa: E402

FIXTURES = _BENCHMARKS_ROOT / "fixtures" / "screenshot_resolution"
DEFAULT_WIDTHS = [1280, 1152, 1024, 960, 896, 832, 768, 704, 640, 576, 512, 448, 384, 320]
DEFAULT_QUALITIES = [55, 80]
DEFAULT_TOLERANCE = 2.0
DEFAULT_CONCURRENCY = 4
DEFAULT_MAX_TOKENS = 300
API_ATTEMPTS = 3
CATEGORIES = ["small_text", "numbers", "charts", "overlays", "state", "pointer", "grounding"]

# Refs are e12, or f1e12 on a later page of the same browser.
_REF_RE = re.compile(r"\b((?:f\d+)?e\d+)\b")
_ANSWER_PREFIX_RE = re.compile(r"^\s*(?:final\s+)?answer\s*[:\-]\s*", re.IGNORECASE)

IMAGE_PROMPT = "This is a screenshot of a web page.\n\n{ask}\n\nReply with the answer only, no explanation."
REF_PROMPT = (
    "You are using a web browser through tools. Below is the page's text view, where every element "
    "has a ref such as e12, and a screenshot of the same page.\n\n{snapshot}\n\n{ask}\n\n"
    "Reply with the element's ref only, such as e12."
)


# --- grading ----------------------------------------------------------------


def normalize_answer(text: str) -> str:
    """Lower case, letters and digits only: "1,947" and "1947" are the same answer."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def grade(reply: str, *, mode: str, accepted: list[str]) -> bool:
    lines = [line for line in reply.strip().splitlines() if line.strip()]
    first = _ANSWER_PREFIX_RE.sub("", lines[0]) if lines else ""
    if mode == "ref":
        match = _REF_RE.search(first) or _REF_RE.search(reply)
        return bool(match) and match.group(1) in accepted
    return normalize_answer(first.strip(" .\"'`*")) in {normalize_answer(a) for a in accepted}


def ref_of(snapshot: str, name: str) -> str:
    """The ref of the first element with this accessible name in a text view."""
    match = re.search(rf'"{re.escape(name)}"[^\n]*?\[ref=((?:f\d+)?e\d+)\]', snapshot)
    if not match:
        raise LookupError(f"no element named {name!r} in the page's text view")
    return match.group(1)


# --- pictures ---------------------------------------------------------------


@dataclass
class Picture:
    case: str
    width: int
    height: int
    quality: int
    bytes: int
    resize_ms: float
    data: bytes


@dataclass
class Capture:
    case: str
    snapshot: str
    refs: dict[str, str]
    pictures: list[Picture]


def _variants(widths: list[int], qualities: list[int]) -> list[tuple[int, int]]:
    """(width, quality) pairs. At full width the picture is sent as taken, so once."""
    full = max(widths)
    pairs = [(full, bt.SCREENSHOT_QUALITY)]
    pairs += [(w, q) for w in sorted(set(widths), reverse=True) if w < full for q in qualities]
    return pairs


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_args: Any) -> None:
        pass


def _serve_fixtures() -> tuple[http.server.ThreadingHTTPServer, str]:
    handler = functools.partial(_QuietHandler, directory=str(FIXTURES))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _browser_config() -> dict[str, Any]:
    """TinySearch's defaults, a local Chromium, and the full-size picture."""
    config = resolve_config(None).to_dict()
    config.update(
        browser_backend="playwright",
        browser_url="",
        browser_fallback_url="",
        browser_storage_state_path="",
        browser_proxy_server="",
        browser_screenshots=True,
        browser_screenshots_for_model=False,
    )
    return config


async def capture(cases: list[dict[str, Any]], widths: list[int], qualities: list[int]) -> list[Capture]:
    server, base = _serve_fixtures()
    config = _browser_config()
    captures: list[Capture] = []
    try:
        for case in cases:
            view = await bt.call_tool_view("navigate", config, url=f"{base}/{case['page']}")
            for step in case.get("steps", []):
                target = ref_of(view.text, step["name"])
                view = await bt.call_tool_view(step["action"], config, target=target)
            shot = view.screenshot
            if shot is None:
                raise RuntimeError(f"no picture of {case['id']}")
            session = bt.get_session(config)
            pictures = []
            for width, quality in _variants(widths, qualities):
                bt.MODEL_SCREENSHOT_QUALITY = quality
                started = time.perf_counter()
                scaled = await session.model_screenshot(shot, width)
                elapsed = (time.perf_counter() - started) * 1000
                if scaled is None:
                    raise RuntimeError(f"scaling {case['id']} to {width} failed")
                pictures.append(Picture(case["id"], scaled.width, scaled.height, quality,
                                        len(scaled.data), round(elapsed, 1), scaled.data))
            refs = {q["ref_of"]: ref_of(view.text, q["ref_of"]) for q in case["questions"] if "ref_of" in q}
            captures.append(Capture(case["id"], view.text, refs, pictures))
    finally:
        await bt.shutdown_session()
        server.shutdown()
    return captures


def save_images(captures: list[Capture], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for cap in captures:
        for picture in cap.pictures:
            name = f"{cap.case}-{picture.width}w-q{picture.quality}.jpg"
            (directory / name).write_bytes(picture.data)


# --- asking -----------------------------------------------------------------


@dataclass
class Answer:
    model: str
    question: str
    category: str
    width: int
    quality: int
    repeat: int
    reply: str
    correct: bool | None
    prompt_tokens: int | None
    error: str = ""


def _messages(prompt: str, picture: Picture | None) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    if picture is not None:
        url = "data:image/jpeg;base64," + base64.b64encode(picture.data).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    return [{"role": "user", "content": content}]


class NoAnswer(Exception):
    """The reply ran out of tokens before giving any answer."""


async def _ask(
    client: Any,
    model: str,
    prompt: str,
    picture: Picture | None,
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
) -> tuple[str, int | None]:
    last: Exception | None = None
    for attempt in range(API_ATTEMPTS):
        try:
            response = await client.chat.completions.create(
                model=model, messages=_messages(prompt, picture), temperature=0,
                max_tokens=max_tokens, extra_body=extra_body or None,
            )
        except Exception as exc:  # retried, then reported as an error row
            last = exc
            await asyncio.sleep(2 ** attempt)
            continue
        usage = getattr(response, "usage", None)
        choice = response.choices[0]
        content = choice.message.content or ""
        if not content.strip() and choice.finish_reason == "length":
            raise NoAnswer(f"no answer within {max_tokens} reply tokens")
        return content, (usage.prompt_tokens if usage else None)
    raise RuntimeError(str(last))


def _prompt(question: dict[str, Any], cap: Capture) -> str:
    if question.get("mode") == "ref":
        return REF_PROMPT.format(snapshot=cap.snapshot, ask=question["ask"])
    return IMAGE_PROMPT.format(ask=question["ask"])


def _accepted(question: dict[str, Any], cap: Capture) -> list[str]:
    return [cap.refs[question["ref_of"]]] if question.get("mode") == "ref" else question["answer"]


async def ask_model(
    client: Any,
    model: str,
    cases: list[dict[str, Any]],
    captures: list[Capture],
    *,
    repeats: int,
    concurrency: int,
    max_tokens: int,
    extra_body: dict[str, Any] | None = None,
) -> tuple[list[Answer], dict[str, int | None]]:
    by_case = {cap.case: cap for cap in captures}
    gate = asyncio.Semaphore(concurrency)
    total = sum(len(c["questions"]) for c in cases) * len(captures[0].pictures) * repeats
    done = 0

    async def control(question: dict[str, Any], cap: Capture) -> tuple[str, int | None]:
        async with gate:
            try:
                return question["id"], (await _ask(client, model, _prompt(question, cap), None, max_tokens, extra_body))[1]
            except Exception:
                return question["id"], None

    async def one(question: dict[str, Any], cap: Capture, picture: Picture, repeat: int) -> Answer:
        nonlocal done
        async with gate:
            try:
                reply, tokens = await _ask(client, model, _prompt(question, cap), picture, max_tokens, extra_body)
                correct: bool | None = grade(reply, mode=question.get("mode", "image"), accepted=_accepted(question, cap))
                error = ""
            except NoAnswer as exc:
                # Counted wrong, not left out: a picture too small to read can
                # make the model think until it runs out of tokens.
                reply, tokens, correct, error = "", None, False, str(exc)
            except Exception as exc:
                reply, tokens, correct, error = "", None, None, str(exc)[:200]
        done += 1
        if done % 50 == 0 or done == total:
            print(f"  {model}: {done}/{total}", file=sys.stderr)
        return Answer(model, question["id"], question["category"], picture.width, picture.quality,
                      repeat, reply.strip()[:200], correct, tokens, error)

    pairs = [(q, by_case[c["id"]]) for c in cases for q in c["questions"]]
    controls = dict(await asyncio.gather(*(control(q, cap) for q, cap in pairs)))
    jobs = [one(q, cap, picture, r) for q, cap in pairs for picture in cap.pictures for r in range(repeats)]
    return list(await asyncio.gather(*jobs)), controls


# --- summary ----------------------------------------------------------------


def summarize(
    answers: list[Answer], controls: dict[str, int | None], captures: list[Capture]
) -> list[dict[str, Any]]:
    """One row per (width, quality): accuracy per category and overall, tokens, size."""
    groups: dict[tuple[int, int], list[Answer]] = defaultdict(list)
    for answer in answers:
        groups[(answer.width, answer.quality)].append(answer)
    sizes: dict[tuple[int, int], list[Picture]] = defaultdict(list)
    for cap in captures:
        for picture in cap.pictures:
            sizes[(picture.width, picture.quality)].append(picture)
    rows = []
    for (width, quality), group in sorted(groups.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        graded = [a for a in group if a.correct is not None]
        categories = {}
        for category in CATEGORIES:
            in_category = [a for a in graded if a.category == category]
            if in_category:
                categories[category] = round(100 * sum(a.correct for a in in_category) / len(in_category), 1)
        image_tokens = [
            a.prompt_tokens - controls[a.question]
            for a in graded
            if a.prompt_tokens is not None and controls.get(a.question) is not None
        ]
        pictures = sizes[(width, quality)]
        rows.append({
            "width": width,
            "height": pictures[0].height if pictures else None,
            "quality": quality,
            "accuracy": categories,
            "overall": round(100 * sum(a.correct for a in graded) / len(graded), 1) if graded else None,
            "answers": len(graded),
            "errors": len(group) - len(graded),
            "image_tokens": round(sum(image_tokens) / len(image_tokens)) if image_tokens else None,
            "kilobytes": round(sum(p.bytes for p in pictures) / len(pictures) / 1024, 1) if pictures else None,
            "resize_ms": round(sum(p.resize_ms for p in pictures) / len(pictures), 1) if pictures else None,
        })
    return rows


def per_question(answers: list[Answer]) -> dict[str, dict[str, str]]:
    """Right answers out of graded ones, per question and picture ("960w-q80": "3/3")."""
    counts: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for a in answers:
        if a.correct is None:
            continue
        cell = counts[a.question][f"{a.width}w-q{a.quality}"]
        cell[0] += int(a.correct)
        cell[1] += 1
    return {q: {k: f"{right}/{total}" for k, (right, total) in cells.items()} for q, cells in counts.items()}


def verdict(rows: list[dict[str, Any]], tolerance: float) -> dict[str, int | None]:
    """Per JPEG quality, the narrowest width whose every category stays within tolerance of full width."""
    full = max(rows, key=lambda r: r["width"])
    baseline = full["accuracy"]
    result: dict[str, int | None] = {}
    for quality in sorted({r["quality"] for r in rows if r["width"] < full["width"]}):
        narrowest = full["width"]
        for row in sorted((r for r in rows if r["quality"] == quality and r["width"] < full["width"]),
                          key=lambda r: -r["width"]):
            if all(row["accuracy"].get(c, 0.0) >= score - tolerance for c, score in baseline.items()):
                narrowest = row["width"]
            else:
                break
        result[str(quality)] = narrowest
    return result


def print_table(model: str, rows: list[dict[str, Any]], result: dict[str, int | None]) -> None:
    present = [c for c in CATEGORIES if any(c in r["accuracy"] for r in rows)]
    print(f"\n## {model}\n")
    print("| width | q | " + " | ".join(present) + " | overall | image tokens | KB | errors |")
    print("|---|---|" + "---|" * len(present) + "---|---|---|---|")
    for r in rows:
        cells = " | ".join(f"{r['accuracy'].get(c, float('nan')):.0f}" for c in present)
        tokens = r["image_tokens"] if r["image_tokens"] is not None else "-"
        print(f"| {r['width']}x{r['height']} | {r['quality']} | {cells} | {r['overall']} | {tokens} | {r['kilobytes']} | {r['errors']} |")
    for quality, width in result.items():
        print(f"\nNarrowest width within tolerance at JPEG quality {quality}: {width}")


# --- main -------------------------------------------------------------------


def _int_list(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", help="OpenAI-compatible API base URL, such as http://127.0.0.1:8080/v1.")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY",
                        help="Environment variable holding the API key (default OPENAI_API_KEY; unset sends a placeholder, for local servers).")
    parser.add_argument("--model", action="append", default=[], help="Model to ask; repeat to compare models.")
    parser.add_argument("--widths", type=_int_list, default=DEFAULT_WIDTHS, help="Comma-separated widths in pixels.")
    parser.add_argument("--qualities", type=_int_list, default=DEFAULT_QUALITIES, help="Comma-separated JPEG qualities for scaled pictures.")
    parser.add_argument("--repeats", type=int, default=3, help="Times each question is asked per picture (default 3).")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="Percentage points a category may drop below full width.")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Requests in flight at once.")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Reply token limit per request.")
    parser.add_argument("--extra-body", type=json.loads, default=None,
                        help='JSON merged into every request, such as \'{"reasoning": {"effort": "low"}}\'.')
    parser.add_argument("--category", action="append", choices=CATEGORIES, help="Only these categories; repeatable.")
    parser.add_argument("--capture-only", action="store_true", help="Take and scale the pictures, ask no model.")
    parser.add_argument("--save-images", type=Path, help="Write every picture here, for a look by eye.")
    parser.add_argument("--json-out", type=Path, help="Optional path for a JSON report.")
    parser.add_argument("--keep-answers", action="store_true",
                        help="Also put every reply in the JSON report (large), not only per-question scores.")
    args = parser.parse_args(argv)
    if min(args.widths) < MIN_MODEL_SCREENSHOT_WIDTH:
        parser.error(f"widths start at {MIN_MODEL_SCREENSHOT_WIDTH}, the setting's floor")
    if not args.capture_only and (not args.base_url or not args.model):
        parser.error("--base-url and --model are required unless --capture-only")
    return args


def _cases(categories: list[str] | None) -> list[dict[str, Any]]:
    cases = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))["cases"]
    if not categories:
        return cases
    kept = []
    for case in cases:
        questions = [q for q in case["questions"] if q["category"] in categories]
        if questions:
            kept.append({**case, "questions": questions})
    return kept


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    cases = _cases(args.category)
    print(f"Capturing {len(cases)} page states at {len(_variants(args.widths, args.qualities))} sizes...", file=sys.stderr)
    captures = await capture(cases, args.widths, args.qualities)
    if args.save_images:
        save_images(captures, args.save_images)
        print(f"Pictures saved to {args.save_images}", file=sys.stderr)
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "widths": sorted(set(args.widths), reverse=True),
            "qualities": args.qualities,
            "full_width_quality": bt.SCREENSHOT_QUALITY,
            "repeats": args.repeats,
            "tolerance": args.tolerance,
            "max_tokens": args.max_tokens,
            "extra_body": args.extra_body,
            "questions": sum(len(c["questions"]) for c in cases),
            "platform": sys.platform,
        },
        "pictures": [
            {k: v for k, v in asdict(p).items() if k != "data"} for cap in captures for p in cap.pictures
        ],
        "models": {},
    }
    if args.capture_only:
        return report

    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env) or "not-needed")
    for model in args.model:
        print(f"Asking {model}...", file=sys.stderr)
        answers, controls = await ask_model(
            client, model, cases, captures,
            repeats=args.repeats, concurrency=args.concurrency, max_tokens=args.max_tokens,
            extra_body=args.extra_body,
        )
        rows = summarize(answers, controls, captures)
        result = verdict(rows, args.tolerance)
        print_table(model, rows, result)
        report["models"][model] = {
            "summary": rows,
            "verdict": result,
            "text_only_prompt_tokens": controls,
            "per_question": per_question(answers),
        }
        if args.keep_answers:
            report["models"][model]["answers"] = [asdict(a) for a in answers]
    verdicts = [v for m in report["models"].values() for v in m["verdict"].values() if v is not None]
    if verdicts:
        by_quality: dict[str, int] = {}
        for m in report["models"].values():
            for quality, width in m["verdict"].items():
                by_quality[quality] = max(by_quality.get(quality, 0), width or 0)
        report["verdict_all_models"] = by_quality
        print(f"\nNarrowest width every model passes, by JPEG quality: {by_quality}")
    return report


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    report = asyncio.run(_run(args))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report written to {args.json_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
