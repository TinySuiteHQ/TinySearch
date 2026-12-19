# Browser screenshots

`browser_navigate` and `browser_act` return text: a compact view of the page
for the model. With `browser_screenshots` on, each call also returns a small
picture of the page, for the person watching the agent work. A chat app can
show it as a live view of the browser; the model never needs it.

It is off by default.

A second setting, `browser_screenshots_for_model`, sends the same picture to
the model as well (see [For the model](#for-the-model)).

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

`x` and `y` are CSS pixels from the top left of the picture. `cursor` is
`null` when no pointer is drawn. `pressed` is true on the call that clicked
or typed there.

## For the model

The text view covers what a page says and what can be acted on. It leaves out
what is only visible: images without a text description, charts, canvas
drawings, layout, and what covers what, such as a banner over the content. A
vision-capable model can see those in the picture.

Set `"browser_screenshots_for_model": true` in the config file, or
`TINYSEARCH_BROWSER_SCREENSHOTS_FOR_MODEL=true`. Each browser action then
returns the picture marked `annotations.audience: ["user", "assistant"]`, for
the person and the model. It is the same picture, pointer included, so the
model sees where its last click or type landed.

Every picture costs the model image tokens, on every browser action. Turn it
on for vision-capable models only; it is off by default. It works on its own:
`browser_screenshots` does not need to be on as well.

See also [site icons](site-icons.md): the icons of the sites a result links to.
