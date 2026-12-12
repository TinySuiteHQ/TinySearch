# Site icons

`search`, `scrape_urls` and the browser tools return text for the model, with
links to the pages they found or read. With `site_icons` on, each result also
carries the icons of those sites, so a chat app can show the familiar icon
beside each link. The model never sees them.

It is off by default.

## Turning it on

Set `"site_icons": true` in the config file, or `TINYSEARCH_SITE_ICONS=true`.

## What comes back

The result's text and `structuredContent` are unchanged. The icons are in the
result's `_meta`, under `tinysearch/site_icons`, keyed by host (lowercase,
without a leading `www.`):

```json
{
  "_meta": {
    "tinysearch/site_icons": {
      "example.com": { "mimeType": "image/png", "data": "<base64>" }
    }
  }
}
```

A client that does not know the key ignores it. A site without an icon, or
one not fetched in time, is simply left out.

- `search`: the sites of the results.
- `scrape_urls`: the sites of the pages read, where each one ended up.
- `browser_navigate` and `browser_act`: the site of the page the browser is on.

## How icons are fetched

TinySearch asks for `/favicon.ico`, then for the icons the site's front page
links to, first on the host itself, then on its `www.` name. Each request goes
through the same checks as a page fetch: every redirect hop is checked against
private addresses and `blocked_domains`, and the configured proxies are used.
An icon is at most 64 KB, and only bytes that are an image (PNG, ICO, GIF,
JPEG, WebP or SVG, judged by the bytes themselves) are returned.

Each host's icon is fetched once and kept in memory: a found icon for a day, a
site without one for an hour.

Icons never slow a result down. A result carries the icons that are ready and
leaves out the rest, which finish in the background and come with the next
result that names the site. `scrape_urls` and `browser_navigate` start fetching
the icons of the pages they were asked for as they begin, so those are usually
ready by the time the pages are. `search` only learns its sites from its
results, so the first time a site turns up its icon usually comes later, for
example when the page is read.

An SVG icon is returned as it is. A client that shows it should show it as an
image (an `<img>`), not inline in its page.
