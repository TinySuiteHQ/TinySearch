# Browser tools

`browser_navigate` and `browser_act` let an agent read a page that needs an
interaction first: a client-side search box, a "load more" control, a filter
dropdown, a cookie banner, a feed that loads as it is scrolled, or content that
renders after load. For an ordinary page, `scrape_urls`
reads the same text for a fraction of the cost, so the browser tools are the
step after a scrape, not a replacement for it.

## The page view

Both tools return a compact text view of the page: its accessibility tree,
the outline a screen reader uses. Every element the agent can act on carries a
ref such as `[ref=e22]`:

```text
- Page URL: https://docs.example.org/
- Page Title: Documentation
- Scroll: top of the page; about 3 screens below

- search [ref=e20]:
  - searchbox "Quick search" [ref=e22]
  - button "Go" [ref=e23]
```

A heading that a page builds around a link or a span is named after the text
inside it, so `find` can locate any section by its heading.

The `Scroll` line says where the view is on the page: at the top, at the
bottom, or how far down, with about how many screens of page lie above and
below. After a scroll that loads more content, it counts the new content too.

Two arguments keep the view small:

- `find`: a case-insensitive regular expression. Only the matching nodes and
  their context come back, instead of the whole tree. Plain text that is not a
  valid regular expression is matched literally. A full page can be 50 times
  larger than a filtered view, so pass `find` unless the whole tree is needed.
- `depth`: for an unfiltered view, the maximum tree depth. A smaller depth
  returns a shallower but still complete tree.

## browser_navigate

Opens an exact URL and returns the page view.

| Argument | Meaning |
| --- | --- |
| `url` | The exact URL to open. |
| `find` | Return only nodes matching this pattern. |
| `depth` | Maximum tree depth for an unfiltered view. `0` uses `browser_snapshot_depth`. |

## browser_act

Acts on the page `browser_navigate` opened. Every action except `close`
returns the updated page view, and takes `find` and `depth` as above.

| Action | Arguments | What it does |
| --- | --- | --- |
| `look` | | Returns the current page view. |
| `click` | `target` | Clicks the element with that ref. |
| `type` | `target`, `text`, `submit` | Types `text` into the element with that ref. `submit: true` presses Enter afterwards. |
| `select` | `target`, `text` | Chooses the option whose label or value is `text` in the dropdown with that ref. |
| `hover` | `target` | Rests the pointer on the element with that ref, for menus and details that open on mouse-over. |
| `scroll` | `target` or `direction` | Scrolls the element with that ref into view, or scrolls the page one screen `down` (the default) or `up`, or to the `bottom` or `top`. Content a page loads as it is scrolled is in the view that comes back. |
| `press` | `key`, optional `target` | Presses one key, on the element with that ref or on the page: `Escape`, `Enter`, `Tab`, `Shift+Tab`, `Space`, `Backspace`, the arrow keys, `PageUp`, `PageDown`, `Home` or `End`. |
| `back` | | Goes back one page in this tab's history. |
| `forward` | | Goes forward one page in this tab's history, after `back`. |
| `wait_for` | one of `text`, `text_gone`, `time` | Waits until `text` appears, `text_gone` disappears, or `time` seconds pass. |
| `tabs` | `tab_action`, `index` | `list` the open tabs, open a `new` one, or `select` or `close` the tab at `index`. |
| `close` | | Closes the browser. |

Refs come from the latest page view. After the page changes, read the refs
from the view the last action returned.

## Example

Searching a documentation site with its own search box and opening a result:

```text
browser_navigate  url="https://docs.example.org/"  find="searchbox"
browser_act       action="type"      target="e22"  text="walrus"  submit=true
browser_act       action="wait_for"  text="Abstract syntax trees"
browser_act       action="click"     target="f1e38"
browser_act       action="look"      find="walrus"
browser_act       action="close"
```

## Sessions

Each MCP client connection gets its own browser and tabs, so callers sharing
one server never see each other's pages. A browser keeps its slot until it is
closed or has been idle for `browser_idle_shutdown_seconds`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `browser_snapshot_depth` | `0` | Default tree depth for an unfiltered view. `0` = unlimited. |
| `browser_response_char_budget` | `20000` | Maximum characters one call returns. `0` = no cap. |
| `browser_action_timeout_seconds` | `10` | Deadline for each click, type and wait. |
| `browser_idle_shutdown_seconds` | `300` | Close a browser after this many idle seconds. |
| `browser_max_sessions` | `4` | Browsers open at once, one per client connection. |
| `browser_session_wait_seconds` | `30` | How long a new caller waits for a free slot. `0` = answer at once. |

The browser tools use the same browsers as `scrape_urls`, described in
[fetching.md](fetching.md). [browser-screenshots.md](browser-screenshots.md)
covers the optional page pictures, for a person watching the agent work or for
a vision-capable model.
