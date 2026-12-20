# Browser screenshots

`browser_navigate` and `browser_act` return text: a compact view of the page
for the model. With `browser_screenshots` on, each call also returns a small
picture of the page, for the person watching the agent work. A chat app can
show it as a live view of the browser; the model never needs it.

It is off by default.

A second setting, `browser_screenshots_for_model`, sends the model a picture
too, at a width you choose (see [For the model](#for-the-model)).

## Turning it on

Set `"browser_screenshots": true` in the config file, or
`TINYSEARCH_BROWSER_SCREENSHOTS=true`. Only turn it on for a client that
shows pictures to the user and keeps them out of the model's context (see
below): a client that sends every tool result to its model would send it
every picture too.

## What comes back

After every action except `close`, the tool result carries two content items:

1. The text result, as always. `structuredContent` keeps its usual
   `{"result": "<text>"}` shape.
2. An `image` item: a JPEG of the visible part of the page (the viewport, not
   the whole page), at CSS pixel scale, usually tens of kilobytes. It is
   marked `annotations.audience: ["user"]`, the MCP way of saying it is for the
   person, not the model.

If the picture can't be taken in time (3 seconds), the result is the text
alone. A failed picture never fails the action.

## The cursor

The picture shows a mouse pointer where the agent last clicked or typed, so
the person can see what it acted on. It is TinySuite's pointer, the same
macOS-style arrow as in the product demo videos:

- On a `click` or `type`, TinySearch scrolls the element into view, as the
  action itself would, and puts the pointer's tip on the element's centre.
  On that picture the pointer is pressed: it dips slightly, to 88% of its
  size around the tip.
- On a `hover`, the pointer rests on the element's centre without pressing.
- On later calls that don't point at anything (`look`, `wait_for`, `tabs`),
  the pointer stays where it was, at full size, as a real mouse would.
- `browser_navigate`, `back` and `forward` open a new page, so the pointer is cleared until the
  next click or type.
- A pointer outside the viewport isn't drawn.

The pointer is drawn for the capture only, with a stylesheet Playwright
applies while it takes the picture. Nothing is added to the page's DOM, and
the page's scripts never see it.

Measuring where an action lands only happens while screenshots are on. With
them off, `click` and `type` run exactly as before.

### Pointer position for clients

The image item's `_meta` also carries the picture's size and the pointer,
for a client that wants to draw or animate its own pointer between pictures:

```json
{
  "tinysearch/screenshot": {
    "width": 1280,
    "height": 720,
    "cursor": {"x": 224, "y": 198, "pressed": true}
  }
}
```

`width` and `height` are the picture's own size in pixels, and `x` and `y`
are pixels from its top left. On the person's picture these are CSS pixels of
the browser window; on the model's picture (below) they are scaled with it.
`cursor` is `null` when no pointer is drawn. `pressed` is true on the call
that clicked or typed there.

## For the model

The text view covers what a page says and what can be acted on. It leaves out
what is only visible: images without a text description, charts, canvas
drawings, layout, and what covers what, such as a banner over the content. A
vision-capable model can see those in the picture.

Set `"browser_screenshots_for_model": true` in the config file, or
`TINYSEARCH_BROWSER_SCREENSHOTS_FOR_MODEL=true`. Each browser action then
returns a picture for the model, pointer included, so the model sees where
its last click or type landed.

Every picture costs the model image tokens, on every browser action. Turn it
on for vision-capable models only; it is off by default. It works on its own:
`browser_screenshots` does not need to be on as well.

### The model's picture size

`browser_screenshots_for_model_width` sets the width of the model's picture,
in pixels (`TINYSEARCH_BROWSER_SCREENSHOTS_FOR_MODEL_WIDTH`). The default is
1280, the full-size picture; the smallest accepted value is 320. A narrower
picture costs fewer image tokens on every action. The height keeps the
browser window's shape: 1280 by 720, so 16:9.

Only the picture changes. The browser window stays 1280 by 720, so pages
keep the layout they show on a desktop, and the page's text view and its
refs are the same at every picture size. The model acts by ref, never by a
position in the picture, so the size changes what the model can read in the
picture, not where its actions land.

TinySearch takes one picture and scales the model's copy down in the browser
itself, on a canvas in a separate browser context: the agent's pages, tabs
and cookies never share it, and TinySearch needs no image library. The
model's copy is a JPEG at quality 80. At 1280 or more the model gets the
picture as taken. The pointer is scaled with the picture, and its position
in `_meta` is given in the model's picture's pixels.

[Screenshot resolution](screenshot-resolution.md) measures how small the
picture can go before a vision model reads pages less well, to help choose a
width.

### Which pictures a result carries

| `browser_screenshots` | `browser_screenshots_for_model` | Images in the result |
| --- | --- | --- |
| on | off | the full-size picture, `audience: ["user"]` |
| off | on | the model's picture, `audience: ["user", "assistant"]` |
| on | on | the full-size picture, `audience: ["user"]`, and the model's picture, `audience: ["assistant"]` |

When the model's picture is the full-size picture (a width of 1280 or more),
the result carries it once, marked `audience: ["user", "assistant"]`.

If the model's copy can't be made in time (3 seconds), the result leaves it
out for that call. The action itself never fails because of a picture.

See also [site icons](site-icons.md): the icons of the sites a result links to.
