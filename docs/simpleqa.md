# SimpleQA benchmark

[SimpleQA](https://arxiv.org/abs/2411.04368) is a public set of 4,326 short
fact-seeking questions, each with one short, verifiable answer. It is the most
widely reported benchmark for web search used by language models.

`benchmarks/simpleqa.py` scores TinySearch's retrieval on SimpleQA with
no model in the loop. For each question it runs the recommended flow, `search`
with the question as the query and then `scrape_urls` on the top results, and
checks whether the gold answer appears in what TinySearch fetched and in what
it returns.

## Running it

```bash
python benchmarks/simpleqa.py                      # 50 questions, seed 0
python benchmarks/simpleqa.py --sample 200 --seed 1
python benchmarks/simpleqa.py --ids 0 17 42        # specific questions
python benchmarks/simpleqa.py --json-out report.json
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--sample` | `50` | How many questions to sample from the 4,326. |
| `--seed` | `0` | Sampling seed. The same seed always picks the same questions. |
| `--ids` | none | Run these dataset rows (0-based) instead of a sample. |
| `--pages-per-query` | `3` | How many top search results to scrape per question. |
| `--dataset` | cached download | Path to a local `simple_qa_test_set.csv`. |
| `--json-out` | none | Write a JSON report with per-question and per-page results. |

The dataset is downloaded once to TinySearch's cache directory and verified
against a pinned SHA-256. The benchmark uses the search and browser backends in
your TinySearch configuration, the same as any other TinySearch entry point.

## What it reports

- **Answer in pages**: the share of questions whose answer appears in the full,
  unfiltered text of any fetched page. This measures search: did it find pages
  that contain the answer?
- **Answer in output**: the share of questions whose answer appears in the
  title and evidence chunks `scrape_urls` returns. This is the text the calling
  model reads, so it is the ceiling for a model answering from TinySearch's
  evidence alone.
- **Retention**: of the questions whose answer was in the fetched pages, the
  share where it also reached the output. This measures chunking and
  reranking: a change that saves tokens by dropping answers lowers it.
- **Tokens** in the fetched pages and in the output, and average search and
  scrape time.

Results are broken down by SimpleQA's answer type (person, date, number,
place and so on). Search failures, scrape failures and questions whose pages
were all dataset copies are counted separately and left out of the rates.

## How answers are matched

Page text, output text and answers are normalized the same way: Unicode
compatibility form, accents removed, case folded, punctuation replaced with
spaces. An answer matches when its normalized form appears as a whole-word
sequence. Each answer also matches a few equivalent spellings:

- without a trailing period, surrounding quotes or a leading article;
- numbers with and without thousands separators;
- dates as `March 7, 2012`, `7 March 2012` and `2012-03-07`.

String matching counts an answer only when a page states it in one of these
forms, and a short answer such as a year can also match unrelated text on the
page. The per-answer-type breakdown shows where each applies.

## Dataset copies

SimpleQA's questions and answers are published, so some pages on the web
reproduce them. A fetched page whose text contains the full question is
treated as a dataset copy: it is left out of both checks, and the report
records how many pages were left out.

## How this compares with published SimpleQA scores

Published SimpleQA scores are model accuracy: a model answers each question
using a search tool, and a grader model marks the answer correct, incorrect
or not attempted. Those scores depend on the model as much as on the search
tool. This benchmark measures the retrieval layer on its own, so its numbers
are not directly comparable with published accuracy. Answer in output is the
closest equivalent: the share of questions where TinySearch put the answer in
front of the model.
