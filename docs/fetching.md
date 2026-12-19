# How TinySearch reads a page

`scrape_urls` reads each page in steps. A step runs only when the one before it
did not give a readable page, so most pages take one step. The browser tools
(`browser_navigate`, `browser_act`) use the browsers from the same list.

Everything beyond TinySearch's own Chromium is optional and operator-managed:
it is set in the config file or the environment, never over the HTTP API, and
`GET /config` shows its addresses as `***`.

## The steps

| Step | Setting | Used by | Runs when |
| --- | --- | --- | --- |
| 1. Plain HTTP fetch | `scrape_http_first` (on by default) | `scrape_urls` | always, unless skipped (see below) |
| 2. Main browser | TinySearch's own Chromium, or `browser_url` | `scrape_urls`, browser tools | step 1 is off, skipped, or not enough |
| 3. Fallback browser | `browser_fallback_url` | `scrape_urls`, browser tools | the main browser's page needs the next step |
| 4. Fallback fetcher | `scrape_fallback_fetcher_url` | `scrape_urls` | the browsers' page needs the next step |

PDF and DOCX URLs are downloaded directly and take none of these steps.

### When a page needs the next step

One rule applies between the browser steps and the fetcher. A page needs the
next step when:

- it answered **HTTP 403, 429 or 503**, or
- it has fewer than **`scrape_fallback_min_words`** visible words (default
  30; `0` limits this to pages with no text at all).

A page that answered **404 or 410** is final however short it is: the site has
said the page isn't there.

After a status, the fallback browser's page is used. After a short page, it is
used when it reads as a full page; otherwise the first page stands and the
fetcher, when configured, is asked next.

The browser tools use the status half of the rule only: a `browser_navigate`
that gets 403, 429 or 503 moves its session to the fallback browser. A short
page stays where it is, for the agent to read.

### Step 1: the plain HTTP fetch

TinySearch first asks for the page with a plain HTTP request and reads its
HTML without running scripts, through the same extractor as a browser load.
That is much faster for pages whose text is in their HTML. It moves on to the
browser when the answer isn't a readable page: an error status, little text,
or a page whose content is built by its scripts. Each page's telemetry
records `fetch_tier` (`http` or `browser`) and, when it moved on, why.

The step is skipped:

- when `browser_url` is set: pages are read through the operator's browser;
- for sites the browser holds a saved session for
  (`browser_storage_state_path`);
- for a domain whose pages recently needed the browser.

Set `scrape_http_first` to `false` to always start with the browser.

### Step 2: the main browser

By default TinySearch launches its own headless Chromium. With `browser_url`,
it uses a browser the operator runs instead, for scraping and the browser
tools alike. TinySearch connects to it and never closes it.

### Step 3: the fallback browser

A second browser the operator runs, used as described above. See
[fallback-browser.md](fallback-browser.md) for how a browser tools session
moves to it, and what moves with it.

### Step 4: the fallback fetcher

An HTTP service the operator runs, asked for a page's HTML. TinySearch defines
the request and the answer; see [fallback-fetcher.md](fallback-fetcher.md).

## Browser addresses

`browser_url` and `browser_fallback_url` each name a browser by address. A
prefix on the scheme names the protocol:

| Address | Protocol | Browsers |
| --- | --- | --- |
| `cdp+http://`, `cdp+https://`, `cdp+ws://`, `cdp+wss://` | Chrome DevTools Protocol | Chromium-based browsers started with remote debugging |
| `playwright+ws://`, `playwright+wss://` | Playwright's own protocol | Chromium or Firefox served by `playwright launch-server` |

An address without a prefix keeps its setting's protocol: CDP for
`browser_url`, Playwright for `browser_fallback_url`.

A browser served over Playwright's protocol must run **the same Playwright
version as TinySearch**. `tinysearch doctor` connects to every configured
browser, reports its version, and names the Playwright version to run when
they differ.

Keep the endpoints private: whoever can reach one can drive the browser.

`browser_url` was called `browser_cdp_url` before it took both protocols.
`browser_cdp_url` and `TINYSEARCH_BROWSER_CDP_URL` still work; `browser_url`
wins when both are set.

### Example: Firefox as the main browser

Serve Firefox with Playwright, on the Playwright version TinySearch uses:

```json
{ "port": 3000, "host": "127.0.0.1", "wsPath": "firefox-path" }
```

```sh
playwright launch-server --browser firefox --config server.json
```

Then point TinySearch at it:

```json
{ "browser_url": "playwright+ws://127.0.0.1:3000/firefox-path" }
```

or `TINYSEARCH_BROWSER_URL=playwright+ws://127.0.0.1:3000/firefox-path`.

## Proxies

`browser_proxy_server` (with `browser_proxy_username`,
`browser_proxy_password` and `browser_proxy_bypass`) sends the plain HTTP
fetch and the main browser's pages through one or more proxies. Several
comma-separated proxies take turns, one per page. The fallback browser and the
fallback fetcher use their own network.

## Hosts that answered 403, 429 or 503

When a page ends with 403, 429 or 503 after every step, `scrape_urls`
remembers its host for `scrape_refused_host_ttl_seconds` (default 600). Until
then, URLs on that host fail at once without a fetch, and the message says a
person can open the page in their own browser. `browser_navigate` checks the
same memory, except when a fallback browser is configured. `0` turns it off.
See [fallback-fetcher.md](fallback-fetcher.md#refused-hosts-are-remembered-briefly)
for the details.

## Settings

| Key | Default | Meaning |
| --- | --- | --- |
| `scrape_http_first` | `true` | Step 1 on or off |
| `browser_url` | `""` (own Chromium) | The main browser's address |
| `browser_fallback_url` | `""` (off) | The fallback browser's address |
| `scrape_fallback_fetcher_url` | `""` (off) | The fallback fetcher's `http` or `https` URL |
| `scrape_fallback_fetcher_timeout_seconds` | `60` | How long the fetcher may take per page |
| `scrape_fallback_min_words` | `30` | Pages with fewer visible words need the next step |
| `scrape_refused_host_ttl_seconds` | `600` | How long a host that answered 403/429/503 is remembered; `0` = off |
| `browser_proxy_server` | `""` | Proxy server(s), comma-separated |
| `browser_storage_state_path` | `""` | A saved browser session file for the main browser |

Environment variables: `TINYSEARCH_BROWSER_URL`, `TINYSEARCH_BROWSER_FALLBACK_URL`,
`TINYSEARCH_SCRAPE_FALLBACK_FETCHER_URL`, `TINYSEARCH_SCRAPE_HTTP_FIRST`,
`TINYSEARCH_BROWSER_PROXY_SERVER` (and `_USERNAME`, `_PASSWORD`, `_BYPASS`),
`TINYSEARCH_BROWSER_STORAGE_STATE_PATH`.
