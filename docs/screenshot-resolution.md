# Screenshot resolution

With [`browser_screenshots_for_model`](browser-screenshots.md#for-the-model)
on, every browser action sends the model a picture of the page.
`browser_screenshots_for_model_width` sets how wide that picture is: 1280 by
default, down to 320. A narrower picture costs fewer image tokens on every
action. This page measures what a vision model can still read at each width,
to help choose one.

The browser window stays 1280 by 720 at every width, so pages keep their
desktop layout, and the model acts by snapshot ref, never by a position in
the picture. The width changes what the model can read in the picture, not
where its actions land.

## The benchmark

[`benchmarks/screenshot_resolution.py`](../benchmarks/screenshot_resolution.py)
opens fixture pages with TinySearch's own browser tools, takes the real
picture (pointer included), scales it with the same code TinySearch uses for
the model's picture, and asks a vision model 44 questions that can only be
answered from the picture. Every question has a known answer.

| Category | What the model is asked |
| --- | --- |
| small_text | Words and codes at 16, 14, 13, 12 and 11 px |
| numbers | Table cells and dashboard figures |
| charts | Values and labels drawn on a canvas |
| overlays | Whether a dialog covers the page, what it says, where the menu is |
| state | Selected tab, switches, a highlighted card, a field in error, a ticked box |
| pointer | Which element the drawn pointer is on, after a real hover or click |
| grounding | The text view and the picture together: the ref of an element described by how it looks ("the red button", "the bell icon") |

Each question is asked three times per picture at temperature 0, at every
width from 1280 down to 320 and at JPEG quality 55 and 80. At 1280 the model
gets the picture as taken. A text-only call per question measures the prompt
without the picture, so the difference is the picture's tokens.

```bash
python benchmarks/screenshot_resolution.py \
  --base-url <openai-compatible-url> --api-key-env <KEY_VARIABLE> \
  --model <vision-model> --json-out report.json
```

Any endpoint that serves the OpenAI chat completions API with image input
works. `--capture-only --save-images DIR` writes every picture without asking
a model.

## Results

`deepseek/deepseek-v4.1-flash`, run on 2026-12-20. Accuracy in percent,
JPEG quality 80 below full width. The full report, quality 55 included, is
[`benchmarks/results/screenshot_resolution.latest.json`](../benchmarks/results/screenshot_resolution.latest.json).

| Width | small_text | numbers | charts | overlays | state | pointer | grounding | Overall | Image tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1280×720 | 100 | 100 | 100 | 100 | 100 | 100 | 76 | 96.2 | 583 |
| 1152×648 | 95 | 100 | 100 | 100 | 100 | 100 | 76 | 95.5 | 469 |
| 1024×576 | 90 | 100 | 100 | 100 | 100 | 75 | 86 | 93.9 | 371 |
| 960×540 | 86 | 100 | 100 | 100 | 100 | 100 | 71 | 93.2 | 316 |
| 896×504 | 86 | 100 | 100 | 100 | 100 | 75 | 90 | 93.9 | 286 |
| 832×468 | 86 | 100 | 100 | 100 | 100 | 92 | 86 | 94.7 | 262 |
| 768×432 | 57 | 100 | 100 | 100 | 100 | 100 | 86 | 90.9 | 230 |
| 704×396 | 48 | 100 | 100 | 100 | 100 | 100 | 81 | 88.6 | 200 |
| 640×360 | 57 | 95 | 100 | 100 | 100 | 100 | 67 | 87.1 | 201 |
| 576×324 | 43 | 81 | 89 | 100 | 100 | 83 | 90 | 83.3 | 200 |
| 512×288 | 29 | 52 | 100 | 100 | 100 | 67 | 71 | 73.5 | 198 |
| 448×252 | 29 | 43 | 89 | 86 | 100 | 58 | 67 | 66.7 | 202 |
| 384×216 | 19 | 33 | 78 | 86 | 94 | 50 | 38 | 56.1 | 198 |
| 320×180 | 14 | 14 | 67 | 86 | 83 | 42 | 52 | 50.8 | 194 |

What the run shows, for this model:

- **Text at 13 px and larger, tables, charts, dialogs and page state read the
  same down to 704 wide.** Every one of those questions was answered right at
  every width from 1280 to 704.
- **The pointer reads the same at most widths.** Of the four pointer
  questions, one (a small toolbar button) was missed at 1024 and 896 and
  answered right at 960 and from 768 down, so it does not fall steadily with
  the width.
- **Small text is the first to go.** An 11 px code is misread at 1152 and
  1024 and lost from 960. 12 px text starts to be misread at 768 and is lost
  at 704.
- **Grounding varies at every width, full size included** (76% at 1280), and
  does not fall with the width until below 576. It reflects how well the
  model matches a picture to refs, more than the picture's size.
- **Image tokens stop falling at about 200** below 704 wide: narrower
  pictures cost this model no less.
- **JPEG quality 80 reads better than 55 at the same width** (small text at
  832: 86% against 57%) for the same image tokens, which is why the model's
  picture is a JPEG at quality 80.

With a 2-point tolerance on every category, no width below 1280 matches full
size for this model: the 11 px code is the difference.

## Choosing a width

| Width | For this model |
| --- | --- |
| 1280 (default) | Everything the full-size picture shows. 583 image tokens. |
| 960 | All but the 11 px code. 316 image tokens, 46% fewer. |
| 832 | As 960, at 262 image tokens, 55% fewer. |
| 768 and below | 12 px text is misread; below 704 there are no further savings. |

Models count image tokens differently and read small text differently, so
run the benchmark against the model you use before lowering the width. Fonts
differ between operating systems, so pictures of the same page differ
slightly from one machine to another.
