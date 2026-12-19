# Fallback browser

TinySearch reads pages and runs the browser tools in its main browser: its
own Chromium, or the browser at `browser_url`. You can give it a second
browser, run elsewhere, for pages the main browser can't read: step 3 of
[how TinySearch reads a page](fetching.md). `scrape_urls` and the browser
tools both use it.

It is off unless you configure it. What runs behind the address (which
browser, where, through which network) is your choice.

## Setting it up

```json
{ "browser_fallback_url": "ws://fallback-browser:3000/some-path" }
```

or `TINYSEARCH_BROWSER_FALLBACK_URL`. A plain `ws://` or `wss://` address is a
browser served by Playwright's browser server, for example
`playwright launch-server --browser firefox --config server.json`, with
`port`, `host` and `wsPath` in `server.json`. Firefox and Chromium both work.
A `cdp+http://` or `cdp+ws://` address is a Chromium-based browser over the
Chrome DevTools Protocol. [Browser addresses](fetching.md#browser-addresses)
lists every form.

Like `browser_url`, it can be set in the config file or the environment, but
never over the HTTP API, and `GET /config` shows it as `***`.

**A Playwright browser server must run the same Playwright version as
TinySearch.** Playwright accepts a connection only between equal versions.
`tinysearch doctor` connects to the fallback browser, and when the versions
differ its message names the version to run.

Keep the endpoint private: whoever can reach it can drive the browser.

## When it is used

TinySearch turns to the fallback browser when the main browser's page load
answers **HTTP 403, 429 or 503**. For `scrape_urls`, a page with fewer than
`scrape_fallback_min_words` visible words goes there too; the browser tools
move on status only. 404 and 410 never use it. The rule is the same for every
step: [when a page needs the next step](fetching.md#when-a-page-needs-the-next-step).

A page can answer with one of those statuses and load another document by
itself a moment later. In the fallback browser, TinySearch waits up to 15
seconds for a document with another status, then reads whatever the page
shows.

### scrape_urls

The page is loaded again in a new, empty context in the fallback browser, read
the same way as a local load, and the context is closed. After a status, the
fallback browser's page is used; after a short page, it is used when it reads
as a full page. If the page still needs the next step, the
[fallback fetcher](fallback-fetcher.md) is asked, when one is configured.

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

## With browser_url

`browser_url` replaces TinySearch's own browser. The fallback browser is
separate and works the same on top of either one.
