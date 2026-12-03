# Inkwell IO

ComfyUI nodes for driving a graph from your own program through the ComfyUI API.

I wrote these for [Inkwell Infinity](https://www.patreon.com/cw/JulienTonsuso), a local-first
AI storytelling sandbox for Windows that generates its scenes, characters and textures with
ComfyUI. Nothing in the nodes is specific to Inkwell Infinity, though. Your app
looks the nodes up by `class_type` (and extras by their `key` widget) instead of by node title,
so renaming a node in ComfyUI doesn't break anything. The graph's wiring also tells the app
which inputs it actually uses.

The nodes are in the **Inkwell** category of the node menu.

![A text-to-image graph with Inkwell Inputs on the left and Inkwell Output on the right](docs/images/hero_graph.webp)

A basic text-to-image graph. The app writes the prompt, negative, seed and size into Inkwell
Inputs, and picks up the file Inkwell Output saves. The nodes in between are standard ComfyUI.

The pack has:

- one node for the common inputs (prompt, negative, seed, frame size and a few more), plus
  single-value nodes for anything else, each found by a `key`;
- an image node with ten optional slots. An empty slot outputs a 64×64 placeholder and
  `present = false`, so the prompt still runs where an empty `LoadImage` would fail;
- an output node that can remove the background, trim to the subject and save PNG or lossless
  WebP, keeping the workflow metadata;
- a loader that opens PNG, WebP or JPEG from a path (`InkwellLoadImageFromPath`);
- seamless tiling for textures and tile sheets, and 9-slice UI frames: each a model patch, a matching VAE decode and a
  preview that repeats each tile so you can check the seams. They work with SD, SDXL, Flux,
  Krea 2, Qwen-Image and MiniMax H3, including sheets where every cell tiles on its own.

If the pack is useful to you, [Inkwell Infinity on Patreon](https://www.patreon.com/c/JulienTonsuso)
is where supporters get the newest builds of the app these nodes were written for.

## Install

By hand: clone this repo into `ComfyUI/custom_nodes/`, run `pip install -r requirements.txt`
with ComfyUI's Python, and restart ComfyUI.

If you use Inkwell Infinity, don't install the pack here as well. The app installs and updates its own
copy in `custom_nodes/inkwell_io`, and two copies of the pack register the same node classes.

The one dependency is [transparent-background](https://github.com/plemeri/transparent-background)
(MIT), and it's only imported when `remove_bg` is on. It downloads its InSPyReNet weights the
first time it runs. Those weights aren't part of this pack and come with their own licence.

## Using it from an app

A graph with an `InkwellInputs` node in it is what I call a contract graph. To run one from
code:

1. Find the nodes by class: `InkwellInputs` (one), `InkwellImages` (none or one),
   `InkwellOutput` (one or more), and any extras (`InkwellText`, `InkwellToggle`,
   `InkwellNumber`, `InkwellImage`), told apart by their `key` widget.
2. Treat a field of `InkwellInputs` or `InkwellImages` as supported only if its output is linked
   to something. If a graph doesn't use the seed, don't offer a seed. The number of image slots
   is the highest one that's wired.
3. Set the widget values and queue the graph with `POST /prompt`. Each `InkwellOutput` reports
   its files in `ui.images`, in the same shape as `SaveImage`.
4. Read `contract_version` on `InkwellInputs` and skip graphs newer than your app supports. It's
   `1` today.

A contract graph also follows these rules:

- one `InkwellInputs` with an `id`, at most one `InkwellImages`, at least one `InkwellOutput`;
- width and height are either both wired or both unwired;
- wired image slots start at `image` with no gaps, so no `image_3` without `image_2`;
- each extra has a literal `key` that's unique in the graph. Use one of the shared keys below or
  a graph-specific `x_<name>`, and don't reuse the name of an Inputs or Images field.

Shared extra keys: `positive_outfit`, `description`, `emotions` and `regions` (text);
`same_size_as_input` (toggle); `steps`, `cfg`, `denoise` and `mask_blur` (number);
`openpose` (image).

### Output order doesn't change

Saved graphs connect to outputs by index, so new outputs only ever go at the end and existing
ones are never moved or reused. The order is defined in `inkwell_core.py` (`INPUTS_OUTPUTS`,
`IMAGES_OUTPUTS`). Class names and widget names stay the same between versions too, and new
widgets are added as optional inputs so graphs saved with an older version still load.

## Nodes

### InkwellInputs (one per graph)

<img src="docs/images/inkwell_inputs.webp" width="320" alt="Inkwell Inputs node: outputs prompt, positive_style, negative, seed, width, height, refine_prompt, refine_instructions; widgets for id, roles, the text fields, seed, size and frame fallback">

These widgets describe the graph and have no outputs:

| Widget | Type | Notes |
|---|---|---|
| `contract_version` | INT, default 1 | Must not be newer than the app's version |
| `id` | STRING | The id your app knows this graph by. Required |
| `roles` | STRING | Comma-separated list of what the graph is for, e.g. `location_image, tpose` |
| `description` | STRING, multiline | |

`preset` (`custom`, `21:9`, `16:9`, `3:2`, `4:3`, `1:1`, `3:4`, `2:3`, `9:16`), `max_megapixels`
(default 1.0), `multiple` (default 16) and `max_side` (default 2048) control the frame size and
have no outputs either.

Outputs:

| # | Field | Type |
|---|---|---|
| 0 | `prompt` | STRING |
| 1 | `positive_style` | STRING |
| 2 | `negative` | STRING |
| 3 | `seed` | INT (0 … 2⁶⁴−1, control after generate) |
| 4 | `width` | INT |
| 5 | `height` | INT |
| 6 | `refine_prompt` | BOOLEAN |
| 7 | `refine_instructions` | STRING |

The app normally sets the exact width and height. The node then:

1. works out a size from the ratio and `max_megapixels` when `preset` is a ratio and width or
   height is 0 (useful when you run the graph by hand);
2. scales the size down to `max_side` if the longest side is bigger, keeping the ratio;
3. rounds each side to the nearest `multiple` (halves round up) without going over `max_side`.

With the defaults (16 and 2048), 960×1280 and 1536×2048 come out unchanged. 1768×2360 needs
`multiple` set to 8 and `max_side` to at least 2360, since 1768 isn't a multiple of 16 and 2360
is over 2048; with the defaults it becomes 1536×2048.

### InkwellImages (at most one per graph)

`image`, `image_2` … `image_10` (IMAGE) and `mask` (MASK) are optional sockets, so the node has
no text boxes.

An app fills a slot by writing a file path into that input of the API graph. ComfyUI only
type-checks literal INT/FLOAT/STRING/BOOLEAN values, so a path in an IMAGE socket is accepted. A
path can be absolute, relative to ComfyUI's input folder, or written as `name.png [input]`, and a
path that doesn't exist is an error.

To test a graph by hand, wire a Load Image (or any IMAGE / MASK) into a slot: a connected image is
used as it is, with `present = True`. Disconnect it before you export the graph, or it replaces the
path the app sends. A slot with nothing set gives the placeholder.

| # | Output | Type |
|---|---|---|
| 2(N−1) | slot N image (`image`, `image_2`, …) | IMAGE |
| 2(N−1)+1 | slot N `present` | BOOLEAN |
| 20 | `mask` | MASK |
| 21 | `mask_present` | BOOLEAN |

In full: 0 `image`, 1 `image_present`, 2 `image_2`, 3 `image_2_present`, … 18 `image_10`,
19 `image_10_present`, 20 `mask`, 21 `mask_present`.

An empty slot outputs a 64×64 black image (or an empty 64×64 mask) with `present = False`. Wire
`present` into a switch if the graph should do something different when there's no reference.
The mask comes from the alpha channel if the file has one (1 − alpha, like `LoadImage`), and
from the brightness otherwise (white is masked).

### InkwellOutput (one or more per graph)

<img src="docs/images/inkwell_output.webp" width="300" alt="Inkwell Output node set to remove the background, trim, and save lossless WebP">

| Input | Type | Notes |
|---|---|---|
| `images` | IMAGE | |
| `remove_bg` | BOOLEAN | Removes the background with transparent-background (InSPyReNet). The model is loaded the first time this is on and kept afterwards. When the picture's border is a chroma-key colour (green, magenta), what the remover kept of it (between tassels and strands) is cleared and its colour cast is taken off pixels within 10 px of the cut; a grey or white backdrop is left as the remover cut it |
| `trim` | BOOLEAN | Crops to the visible part of the image. Fully opaque or fully transparent images are left alone |
| `filename_prefix` | STRING | Default `Inkwell` |
| `folder` | STRING | Subfolder of ComfyUI's output folder. Absolute paths and `..` are rejected |
| `kind` | STRING | A label for the output (`scene`, `portrait`, …), saved as `inkwell_kind` in the file's metadata |
| `format` | `png` / `webp` (optional) | Default `png`, so graphs saved before this option existed still write PNG |
| `quality` | INT 1–100 (optional) | WebP only. 100 (the default) is lossless, anything lower is lossy |

Images are saved as RGBA, with the colour set to black wherever a pixel is fully transparent.
The node reports its files in `ui.images` like `SaveImage` does:
`{filename, subfolder, type: "output"}`.

PNG files keep the prompt and workflow in PNG text chunks.

WebP files drop the alpha channel when the image is fully opaque, which makes them smaller
without changing any pixels. Anything wider or taller than 16383 px is saved as PNG instead,
since that's WebP's size limit. The metadata goes in EXIF, laid out the same way as ComfyUI's
own WebP nodes: `0x0110` holds `prompt:<json>`, then each `extra_pnginfo` entry (the workflow
and so on) goes in `0x010F` and the tags below it as `<key>:<json>`, followed by
`inkwell_kind:<kind>`. `inkwell_core.read_webp_metadata` reads it back.

In my tests lossless WebP came out 25–40% smaller than PNG. If you might edit an image again
later, keep the lossless original and make lossy copies for display.

Metadata isn't written when ComfyUI runs with `--disable-metadata`.

### InkwellLoadImageFromPath

<img src="docs/images/inkwell_load_image_from_path.webp" width="320" alt="Inkwell Load Image From Path node: one image path widget; outputs image, mask and present">

A plain file loader for graphs that don't use the contract, for example ones that find their
inputs by node title. It has one `image` widget and outputs IMAGE (0), MASK (1) and `present`
(2). The first two match the `LoadImageFromPath` node from Ib_CustomNodes, so you can switch a
graph over by changing the class name. Paths work the same as in the other image nodes
(absolute, relative to the input folder, or `x.png [input]`), and PNG, WebP and JPEG all load.
An empty path gives the placeholder image and `present = false`.

Contract graphs should use `InkwellImages` or `InkwellImage` instead.

### InkwellSeamlessTiling, InkwellSeamlessDecode and InkwellTilePreview

For textures and tilesets that have to repeat without a visible seam.

![Inkwell Seamless Tiling patching the model before KSampler, and Inkwell Seamless Decode in place of VAE Decode after it](docs/images/inkwell_seamless_tiling.webp)

The three go around an ordinary sampler:

```
model loader → LoRAs → InkwellSeamlessTiling → KSampler → InkwellSeamlessDecode → InkwellTilePreview
                                                              ↑ vae
```

Give all three the same `tile_x` / `tile_y` and `grid_x` / `grid_y`. In the graph above they come
from shared integer nodes so they can't drift apart.

| Node | Inputs and widgets | Output |
|---|---|---|
| `InkwellSeamlessTiling` | `model`; `padding` (INT, 128, 8–1024, step 8); `tile_x`, `tile_y` (BOOLEAN, on); `grid_x`, `grid_y` (INT, 1, 1–16); `shift_each_step` (BOOLEAN, on) | 0 MODEL |
| `InkwellSeamlessDecode` | `samples`, `vae`; `padding` (INT, 64, 8–1024, step 8); `tile_x`, `tile_y`; `grid_x`, `grid_y` | 0 IMAGE |
| `InkwellTilePreview` | `image`; `tiles_x`, `tiles_y` (INT, 3, 1–8); `half_offset` (BOOLEAN, off); `grid_x`, `grid_y`; `gap` (INT, 8, 0–64) | 0 IMAGE `tiled`, plus a preview in the node |

`InkwellSeamlessTiling` goes between the model loader (and any LoRAs) and the sampler. At each
step it pads the latent with its own opposite edges, runs the model, and crops the result back,
so every border is denoised knowing what is across the seam. Widgets: `padding` (pixels of the
far edge each border sees; 128 by default, which suits a single 2048 px texture), `tile_x` and
`tile_y`. The padding is converted to latent cells using the model's own latent format
(8× for SD, SDXL and Krea 2, 16× for Qwen-Image 2.1 and MiniMax H3), and it works with both
4-D and 5-D latents. Decode with `InkwellSeamlessDecode` (below): a plain VAE Decode
leaves a line at the edges.

`shift_each_step` (on by default) moves each tile's content by a different amount at every
step and moves it back after. Without it, models and LoRAs that like to draw a frame or darker
rim at the canvas edge build that rim into the tile's edges, and the grid shows when it repeats.
The shift is exact: a step's result is the same as without it, apart from where the edge falls.

Keep `padding` small: about 1/16 of the tile's side (16 px for a 256 px tile). More padding
fills the model's canvas with copies of the tile and the picture gets muddier; at a quarter of
the side it breaks up.

Krea 2 is handled differently (since 1.7.2). It can't take a padded latent: every token copied
into the padding is in its canvas twice, and Krea fills both copies with colourful noise, a band
`padding` wide on each side of every seam (a frame around a single texture, or a moving line
with `shift_each_step`). For Krea 2 the latent is no longer padded. Instead, the node patches
its attention so each cell's border tokens see the cell's opposite edge as their neighbours: up
to `padding` px across the seam, with no token doubled. Every `padding` works, and more costs
only a little attention time, so the 1/16 rule doesn't apply. `shift_each_step` and
`grid_x` / `grid_y` work as before. Cell sizes must be an even number of latent cells (so a
multiple of 16 px); otherwise the node falls back to padding the latent.

For a tile sheet, set the optional `grid_x` / `grid_y` to its layout (for example 4 × 4). Each
cell then tiles on its own, not with its neighbours. At every step the sheet is spread out so
each cell is surrounded by its own opposite edges, the model runs on the whole spread-out sheet
(so the tiles share one style), and the borders are cut away again. The canvas the model sees
grows by `2 × padding` per cell. Pick a size that divides evenly, such as 1024 × 1024 for
4 × 4 (256 px tiles).

`InkwellSeamlessDecode` replaces VAE Decode after a seamless sample. Give it the same
`tile_x` / `tile_y` and `grid_x` / `grid_y`. It pads the latent with its own opposite edges (per
cell for a sheet) before decoding and cuts the extra pixels away. A plain decode can't see
across the seam and leaves a line there, about ten times stronger than a normal step between
neighbouring pixels in my tests. This one leaves none. `padding` (64 px by default) is how
much of the far edge is decoded with each border. Outputs IMAGE (0), like VAE Decode.

<img src="docs/images/inkwell_tile_preview.webp" width="240" align="right" alt="Inkwell Tile Preview node: tiles_x 2, tiles_y 2, half_offset on, grid_x and grid_y connected, gap 8, showing a wooden plank texture repeated">

`InkwellTilePreview` takes an IMAGE and shows it repeated `tiles_x` × `tiles_y` times (3 × 3
by default). With `grid_x` / `grid_y` set like on the tiling node, every cell of the sheet is
repeated on its own, with `gap` pixels between cells (filled dark grey). It also outputs the
result as IMAGE (0), so you can save it or pass it on.

`half_offset` moves each tile by half its width and height before repeating it, so the tile's
own seam crosses its middle. That's the classic seam check, and it's what to use with
`tiles_x` / `tiles_y` at 1: a seam the eye skips at the edge of a picture is easy to spot in
the centre. With 2 or more copies it makes little difference: the repeated pattern is the same,
only shifted by half a tile, because the seams already sit between the copies.

<br clear="right">

Checking a result: look for a line or a change of brightness where copies meet, and for one
big feature (a dark patch, a large stone) that turns into an obvious grid when repeated. The
first is a seam the decode should have fixed; the second is the prompt.

#### Recipe: a sheet of 16 textures with Krea 2

What I use for a 4 × 4 sheet of pixel-art textures with Krea 2 Turbo (8 steps, CFG 1) and a
pixel-art LoRA:

| Node | Settings |
|---|---|
| Empty latent | 1024 × 1024 |
| `InkwellSeamlessTiling` | `padding` 16, `grid_x` 4, `grid_y` 4, `shift_each_step` on |
| `InkwellSeamlessDecode` (instead of VAE Decode) | `grid_x` 4, `grid_y` 4 |
| `InkwellTilePreview` | `grid_x` 4, `grid_y` 4, `tiles_x` 2, `tiles_y` 2 |

Describe the sheet row by row and ask for no frames, since Krea likes to draw a border around
a "tile":

```
pixelart, a game texture atlas: a 4 by 4 grid of 16 square seamless texture tiles placed edge
to edge, each tile a different material filling its whole square, no borders, no frames, no
gaps, no labels, no text, flat even lighting from above, no shadows, detailed high resolution
pixel art. Row 1: grey cobblestone street; lush green grass with tiny wildflowers; packed brown
dirt road with pebbles; orange and red fallen autumn leaves. Row 2: ... Row 3: ... Row 4: ...
```

Krea 2 kept all 16 in order in my tests. Turn off any prompt rewriting step, or it will reorder
the rows. Even, small-scale subjects ("calm water with small even ripples") repeat better than
ones with one big feature, which shows up as a pattern once tiled.

### InkwellNineSlice, InkwellNineSliceDecode and InkwellNineSlicePreview

9-slice frames and panels: dialogue boxes, buttons, window borders and anything else that has to
stretch to any size. The four corners are drawn once and stay put, the top and bottom edges
repeat sideways, the left and right edges repeat up and down, and the middle repeats both ways.

```
┌───────┬──────────────────┬───────┐
│  TL   │    top  <->      │  TR   │  <- slice_top tall
├───────┼──────────────────┼───────┤
│ left  │                  │ right │
│  ^    │  middle <-> ^ v  │  ^    │
│  v    │                  │  v    │
├───────┼──────────────────┼───────┤
│  BL   │   bottom <->     │  BR   │  <- slice_bottom tall
└───────┴──────────────────┴───────┘
 slice_left                 slice_right
   wide                        wide
```

![Inkwell Nine Slice Decode feeding Inkwell Nine Slice Preview, which shows a 512 × 512 parchment frame stretched to 1152 × 832 with the corners intact](docs/images/inkwell_nine_slice.webp)

Above: a 512 × 512 frame (bottom preview) and the same frame stretched to 1152 × 832 by the
preview node, middle column × 3 and middle row × 2. The corner flourishes stay whole and the
repeated edges show no joins.

The wiring is the same as for tiling:

```
model loader → LoRAs → InkwellNineSlice → KSampler → InkwellNineSliceDecode → InkwellNineSlicePreview
                          ↑ vae (for the margin)          ↑ vae
```

All three take the border widths `slice_left`, `slice_right`, `slice_top` and `slice_bottom`
(INT, pixels, multiples of 16, 96 by default, 0–4096). Use the same values on all three.

| Node | Other inputs and widgets | Output |
|---|---|---|
| `InkwellNineSlice` | `model`; `repeat_x`, `repeat_y` (BOOLEAN, on); `margin` (INT, 16, 0–512, step 16); `margin_color` (STRING, `#000000`); `vae` (optional, needed when `margin` is above 0) | 0 MODEL |
| `InkwellNineSliceDecode` | `samples`, `vae`; `repeat_x`, `repeat_y` (BOOLEAN, on) | 0 IMAGE, the frame at the size it was sampled |
| `InkwellNineSlicePreview` | `image`; `repeat_x` (INT, 3, 1–8), `repeat_y` (INT, 2, 1–8) | 0 IMAGE `stretched`, plus a preview in the node |

Note that `repeat_x` / `repeat_y` are switches on the patch and the decode (which directions
repeat) but counts on the preview (how many copies of the middle to draw).

The image to save is the decode's output, not the preview's: your UI does the stretching.

`InkwellNineSlice` goes between the model loader (and LoRAs) and the sampler.

- On alternate steps it rolls the middle band by half its size within itself. On those steps the
  middle's end meets its own start inside the band, so the model makes that join seamless; on the
  others the corners sit next to the real edges. Nothing is copied onto the canvas, so a step
  costs the same as without the patch. (Doubling the middle on the canvas was tried first: it broke
  large plain middles on Krea 2.)
- `repeat_x` / `repeat_y` choose which directions repeat.
- `margin` (16 px by default) and `margin_color` (`#000000`) keep a band of plain colour around the
  canvas at every step, noised to the step's level like the kept part of an inpaint, and drop it
  afterwards. Models tend to draw a frame a little larger than the picture, so its outer edge or a
  corner ornament gets cut off, most often at the top and bottom. With the margin the model sees
  where the picture ends and finishes the frame inside it. Connect the VAE when `margin` is above 0;
  it turns the colour into a latent.

What the margin did on Krea 2 (512 × 512, four seeds per setting):

| `margin` | Result |
|---|---|
| 0 | Corner ornaments and the outer rail often cut at the top and bottom |
| 16 | Corners and edges complete. The frame comes out slightly thinner, and a thin line of the margin colour can show along the outer edge |
| 32 | Complete but clearly thinner frames |
| 64 | Much thinner; a dark frame on a dark panel disappeared entirely |

Pick a `margin_color` close to whatever will sit around the panel in your UI, since a thin line
of it can end up in the outer pixels.

`InkwellNineSliceDecode` replaces VAE Decode. It decodes the middle twice side by side and
averages the two copies, so the decoder sees both the "middle | middle" join and the real borders.

`InkwellNineSlicePreview` draws the panel stretched: corners once, the middle column repeated
`repeat_x` times and the middle row `repeat_y` times. Cut-off borders and visible joins both show
up there.

In my tests the step across a repeat join was about twice a normal step between neighbouring
pixels, against about five times without the patch. That's invisible at normal size, but not as
exact as texture tiling.

Prompt the frame to be about as thick as the slices, keep the inside plain, and ask for the
border to be complete:

```
pixelart, a game UI dialogue box panel seen straight on, an ornate carved dark wooden frame
running along all four edges of the image, the frame about one fifth of the image thick,
decorated brass corner pieces fully inside the image, plain aged parchment paper filling the
whole inside, the parchment even and empty, no text, flat even lighting, no shadows
```

With a 512 px image, "one fifth" is about 100 px, so slices of 96 hold the whole frame. If the
frame comes out much thinner than the slices, the inner part of each border is plain middle and
repeats fine; if it comes out thicker, part of the frame spills into the repeating area.

#### Recipe: a window frame with Krea 2

The settings I use for frames like the parchment one above, with Krea 2 Turbo and no LoRA:

| Node | Settings |
|---|---|
| Empty latent | 512 × 512 |
| KSampler | 8 steps, CFG 1, `euler`, `simple` |
| `InkwellNineSlice` | slices 96, `repeat_x` / `repeat_y` on, `margin` 32, `margin_color` `#000000`, VAE connected |
| `InkwellNineSliceDecode` (instead of VAE Decode) | slices 96, `repeat_x` / `repeat_y` on |
| `InkwellNineSlicePreview` | slices 96, `repeat_x` 3, `repeat_y` 2 |

```
2D game UI asset, a single rectangular RPG spellbook window frame viewed straight-on. Ornate
dark gold and wood filigree border with distinct corner flourishes. Inside the frame is a
completely blank, smooth, cream-colored parchment background with subtle paper texture. Crisp
high-resolution 16-bit pixel art style, classic SNES JRPG aesthetic, flat even lighting, no
text, no icons, no 3D perspective.
```

A `margin` of 32 trades a slightly thinner frame for corners that are never cut; drop it to 16
if you want the frame heavier.

### Extras

<img src="docs/images/inkwell_extras.webp" width="600" alt="The four extras: Inkwell Text keyed positive_outfit, Inkwell Toggle keyed same_size_as_input, Inkwell Number keyed steps, Inkwell Image keyed openpose">

Each extra holds a single value. They all have `key`, `label` and `group` widgets; `label` and
`group` are only there to help an app build its form.

| Class | Value widgets | Outputs |
|---|---|---|
| `InkwellText` | `value` (multiline) | 0 STRING |
| `InkwellToggle` | `value` | 0 BOOLEAN |
| `InkwellNumber` | `value`, `min`, `max`, `step` | 0 INT (rounded), 1 FLOAT. Kept between min and max unless they're equal |
| `InkwellImage` | `path` | 0 IMAGE, 1 MASK, 2 `present` BOOLEAN |

## Example

`examples/minimal_t2i_api.json` is a small contract graph in API format: Inputs, then a
checkpoint, CLIP and KSampler with placeholder settings, then Output.

## Code and tests

- `inkwell_core.py` has the logic that doesn't need ComfyUI: output tables, frame sizes, ratio
  presets, alpha cleanup, trimming, image loading, choosing the file format and WebP metadata.
  It doesn't import torch or comfy.
- `nodes.py` has the ComfyUI node classes and `NODE_CLASS_MAPPINGS` /
  `NODE_DISPLAY_NAME_MAPPINGS`.
- `tests/` has the pytest suite. Run `python -m pytest tests`. It only needs numpy, Pillow and
  pytest (no GPU, torch or ComfyUI).

## Support

The pack is free and MIT-licensed. It comes out of the work on
[Inkwell Infinity](https://store.steampowered.com/app/1914280/), where it drives every picture
the game makes. If you'd like to help that work, you can back it on
[Patreon](https://www.patreon.com/c/JulienTonsuso); supporters get the newest builds first.
Bugs and ideas for the nodes go to the
[issue tracker](https://github.com/Elzean/comfyui-inkwell-io/issues).

## Licence

MIT. See [LICENSE](LICENSE).
