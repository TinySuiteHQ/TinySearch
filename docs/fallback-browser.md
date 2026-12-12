# Fallback browser

TinySearch reads pages and runs the browser tools in its own Chromium. Some
pages answer it with an error status. You can give TinySearch a second browser
for those pages: a browser you run elsewhere, which TinySearch connects to over
Playwright's own protocol. `scrape_urls` and the browser tools both use it, in
the same way.

It is off unless you configure it. What runs behind the address (which
browser, where, through which network) is your choice.

## Setting it up

```json
{ "browser_fallback_url": "ws://fallback-browser:3000/some-path" }
```

or `TINYSEARCH_BROWSER_FALLBACK_URL`. The address must use `ws://` or `wss://`
and name a host. Like `browser_cdp_url`, it can be set in the config file or
the environment, but never over the HTTP API, and `GET /config` shows it as
`***`.

The remote side is a browser served by Playwright's browser server, for
example `playwright launch-server --browser firefox --config server.json`, with
`port`, `host` and `wsPath` in `server.json`. Firefox and Chromium both work.

**The browser server must run the same Playwright version as TinySearch.**
Playwright refuses a connection between different versions. `tinysearch doctor`
connects to the fallback browser, and when the versions differ its error names
the version to run.

Keep the endpoint private: whoever can reach it can drive the browser.

## When it is used

TinySearch turns to the fallback browser when its own browser's page load
answers **HTTP 403, 429 or 503**. Other statuses, including 404 and 410, never
use it.

A page can answer with one of those statuses and load another document by
itself a moment later. In the fallback browser, TinySearch waits up to 15
seconds for a document with another status, then reads whatever the page
shows.

### scrape_urls

The page is loaded again in a new, empty context in the fallback browser, read
the same way as a local load, and the context is closed. The order is:

1. a plain HTTP fetch, when `scrape_http_first` is on
2. TinySearch's own browser
3. the fallback browser
4. the [fallback fetcher](fallback-fetcher.md), when one is configured

A page the fallback browser reads is not added to the refused-host memory.

### browser_navigate and browser_act

When a `browser_navigate` gets one of those answers, the caller's session
moves to the fallback browser and the page is opened there. The agent sees
nothing different: the navigate returns the page as usual.

- **Later actions:** every `browser_act` after it (click, type, look, tabs)
  runs in the fallback browser, on the same page, until the session closes
  (`close`, or the idle shutdown). A session never moves back.
- **Cookies:** the session's cookies go with it, so sign-ins carry over.
  Cookies the fallback browser picks up are never written to the saved
  session file (`browser_storage_state_path`).
- **Tabs:** tabs open in the local browser close when the session moves.
- **Other callers:** they keep their own sessions; each one moves only if its
  own navigate gets one of those answers.
- **Refused-host memory:** with a fallback browser configured,
  `browser_navigate` doesn't refuse hosts in that memory up front, because the
  fallback browser may load them.

Screenshots (`browser_screenshots`) and the pointer work the same in either
browser.

## When it can't be reached

If the fallback browser can't be reached, TinySearch carries on as if none
were configured. Scraping goes on to the fallback fetcher or reports the
page's status, and the browser tools stay on the local page. A connection
that drops is made again on next use.

## With browser_cdp_url

`browser_cdp_url` replaces TinySearch's own browser. The fallback browser is
separate and works the same on top of either one.
