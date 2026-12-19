# Fallback fetcher

`scrape_urls` reads a page in steps: a plain HTTP fetch, the main browser,
and the fallback browser when one is configured (see
[how TinySearch reads a page](fetching.md)). Some pages don't come back
readable that way: the server answers with an error status, or the page holds
almost no text. By default TinySearch reports those cases and moves on. You
can also give it a last step: an HTTP service you run, which TinySearch asks
for the page when the earlier steps fall short.

TinySearch defines the contract below. What runs behind it -- a separate
rendering service, a hosted fetch API, or anything else that speaks the
contract -- is your choice, and it is off unless you configure it.

For a second *browser* rather than an HTML service, used by the browser tools
as well as `scrape_urls`, see [fallback-browser.md](fallback-browser.md).

## When it is used

After the browser steps, TinySearch asks the fallback fetcher for an HTML page
when ([the same rule as every step](fetching.md#when-a-page-needs-the-next-step)):

- the page answered **HTTP 403, 429, or 503** (forbidden, too many requests,
  temporarily unavailable), or
- the render has **fewer than `scrape_fallback_min_words` visible words**
  (default 30). Words are counted from the page text a reader sees; the
  accessibility-outline markup around it is not counted. `0` limits this to
  pages with no text at all.

A page that answered 404 or 410 never uses it. PDF and DOCX URLs never use it. Pages that read normally never use it.

## What happens next

| Situation | Result |
| --- | --- |
| The fetcher returns a page with enough text | That page is used: its text, title, links and final URL |
| The original answered 403, 429 or 503 and the fetcher fails, isn't configured, or returns another such page | The item fails with `fetch_unavailable` |
| The final page answered 404 or 410, however much text it has | The item fails with `not_found` |
| The final page answered any other HTTP status of 400 or above (401, 500, 502, ...), however much text it has | The item fails with `fetch_unavailable` |
| The original answered 200 with little text and the fetcher fails or returns little text | The original page is used as before |

`not_found` and `fetch_unavailable` apply whether or not a fallback fetcher is
configured: an error page's text is never evidence about the page that was
asked for, so TinySearch no longer returns it as if it were.

The final URL the fetcher reports goes through the same URL safety checks and
`blocked_domains` rules as any redirect.

## Refused hosts are remembered briefly

When an item fails with `fetch_unavailable` because the site answered 403, 429
or 503, `scrape_urls` remembers that host for `scrape_refused_host_ttl_seconds`
(default 600, ten minutes). Until then, any URL on that host (same page or
another one, HTML or document) fails at once as `HostRecentlyRefusedError`,
without a fetch and without asking the fallback fetcher. The message says when
the host refused and that a person can open the page in their own browser.

The memory only skips fetches. It never retries, changes request headers, or
tries another way past the refusal; after the TTL the host is fetched normally
once more. A host is matched by its lowercase name without a leading `www.`, so
subdomains such as `cdn.example.com` are separate. Pages that read normally,
including ones rescued by the fallback fetcher, are never remembered, and 404s
are not refusals. Tool calls are stateless, so the memory is per host for the
whole server process, not per conversation. `0` turns it off.

`browser_navigate` checks the same memory: a host that `scrape_urls`
remembered fails `browser_navigate` before a browser is started. The browser
never adds to the memory, though: a page can answer 403 or 503 and still
load afterwards, so a status the browser sees is not remembered. With a
[fallback browser](fallback-browser.md) configured, `browser_navigate` doesn't
check the memory.
`browser_act` is not gated: it works on a page that is already open.

## Settings

| Key | Default | Meaning |
| --- | --- | --- |
| `scrape_fallback_fetcher_url` | `""` (off) | The service's `http` or `https` URL |
| `scrape_fallback_fetcher_timeout_seconds` | `60` | How long the service may take; sent to it as `timeout_seconds` |
| `scrape_fallback_min_words` | `30` | Visible-word threshold for a short page; `0` = only empty pages |
| `scrape_refused_host_ttl_seconds` | `600` | How long a host that answered 403/429/503 is answered from memory by `scrape_urls` and `browser_navigate`; `0` = off |

`scrape_fallback_fetcher_url` is operator-managed like the browser settings:
set it in the config file or with `TINYSEARCH_SCRAPE_FALLBACK_FETCHER_URL`. It
cannot be changed through `PUT /config`, and `GET /config` masks it, since the
URL may carry a credential.

```json
{
  "scrape_fallback_fetcher_url": "http://127.0.0.1:8002/fetch",
  "scrape_fallback_fetcher_timeout_seconds": 60,
  "scrape_fallback_min_words": 30
}
```

## Contract

TinySearch sends one request per page:

```http
POST <scrape_fallback_fetcher_url>
Content-Type: application/json

{"url": "https://example.com/page", "timeout_seconds": 60}
```

A successful answer is a 2xx JSON object:

```json
{
  "html": "<html>...</html>",
  "final_url": "https://example.com/page",
  "status": 200
}
```

- `html` (required): the page's HTML.
- `final_url` (optional): the URL after redirects; defaults to the requested URL.
- `status` (optional): the HTTP status the page answered with.

Any other answer -- a non-2xx status, invalid JSON, no `html` string, a
response over 20 MB, or no answer within the timeout -- counts as a failed
fallback.

## Safety

The returned HTML is rendered in TinySearch's Chromium with JavaScript turned
off, then read the same way as a normal scrape. It renders at the page's final
URL and loads only its stylesheets, so content the site hides with CSS, such as
closed dialogs or the mobile copy of a desktop table, stays hidden. Every
stylesheet URL must pass the same URL-safety and `blocked_domains` checks as a
page fetch, and every other request is aborted. If the final URL fails those
checks, the HTML renders with no network access at all. The service can supply
page content, but nothing in that content runs, and nothing but stylesheets
loads.

Run the service on a private network or loopback interface. TinySearch sends it
every URL that triggers a fallback, so it sees which pages your agents read.
