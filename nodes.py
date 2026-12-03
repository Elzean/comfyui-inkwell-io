"""ComfyUI nodes of the Inkwell IO pack.

The app finds these by class_type (+ the `key` widget on extras), never by
title. Contract: README.md ("Building an app on it").
Pure logic lives in inkwell_core (tested without torch / comfy).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths
import nodes as comfy_nodes

from . import inkwell_core as core

SEED_MAX = 0xFFFFFFFFFFFFFFFF
MULTILINE = {"multiline": True, "default": ""}


def _input_dir():
    try:
        return folder_paths.get_input_directory()
    except Exception:
        return None


def _image_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32))[None, ...]


def _mask_tensor(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))[None, ...]


def _paths_fingerprint(*paths: str) -> str:
    """Changes when a set path changes or its file is rewritten."""
    h = hashlib.sha256()
    for p in paths:
        p = p if isinstance(p, str) else ""  # linked sockets are fingerprinted by their source node
        h.update(p.encode("utf-8"))
        try:
            full = core.resolve_image_path(p, _input_dir())
        except FileNotFoundError:
            full = None
        if full:
            st = os.stat(full)
            h.update(f"{st.st_mtime_ns}:{st.st_size}".encode())
        h.update(b"\0")
    return h.hexdigest()


def _extra_meta():
    return {
        "key": ("STRING", {"default": "", "tooltip": "App key: a reserved EXTRA_KEYS name or x_<name>"}),
        "label": ("STRING", {"default": "", "tooltip": "Label shown in the app"}),
        "group": ("STRING", {"default": "", "tooltip": "Group the app shows this field under"}),
    }


# ---------------------------------------------------------------------------
# InkwellInputs
# ---------------------------------------------------------------------------


class InkwellInputs:
    """Workflow metadata + the common fields. Exactly one per contract graph."""

    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    # Order comes from core.INPUTS_OUTPUTS (append-only).
    RETURN_TYPES = tuple(t for _, t in core.INPUTS_OUTPUTS)
    RETURN_NAMES = tuple(n for n, _ in core.INPUTS_OUTPUTS)
    DESCRIPTION = "Inkwell workflow inputs: id/roles metadata, prompt, seed and frame. Only wired outputs count as supported."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "contract_version": ("INT", {"default": core.CONTRACT_VERSION, "min": 1, "max": 999}),
                "id": ("STRING", {"default": "", "tooltip": "Workflow id the app knows this graph by"}),
                "roles": ("STRING", {"default": "", "tooltip": "Comma list of roles, e.g. scene, portrait"}),
                "description": ("STRING", MULTILINE),
                "prompt": ("STRING", MULTILINE),
                "positive_style": ("STRING", MULTILINE),
                "negative": ("STRING", MULTILINE),
                "seed": ("INT", {"default": 0, "min": 0, "max": SEED_MAX, "control_after_generate": True}),
                "width": ("INT", {"default": 1024, "min": 0, "max": 16384, "step": 1}),
                "height": ("INT", {"default": 1024, "min": 0, "max": 16384, "step": 1}),
                "refine_prompt": ("BOOLEAN", {"default": False}),
                "refine_instructions": ("STRING", MULTILINE),
                "preset": (list(core.PRESET_NAMES), {"default": "custom"}),
                "max_megapixels": ("FLOAT", {"default": core.DEFAULT_MAX_MEGAPIXELS, "min": 0.05, "max": 64.0, "step": 0.05}),
                "multiple": ("INT", {"default": core.DEFAULT_MULTIPLE, "min": 1, "max": 512}),
                "max_side": ("INT", {"default": core.DEFAULT_MAX_SIDE, "min": 64, "max": 16384}),
            }
        }

    def run(
        self,
        contract_version,
        id,
        roles,
        description,
        prompt,
        positive_style,
        negative,
        seed,
        width,
        height,
        refine_prompt,
        refine_instructions,
        preset,
        max_megapixels,
        multiple,
        max_side,
    ):
        w, h = core.resolve_frame(width, height, preset, max_megapixels, multiple, max_side)
        values = {
            "prompt": prompt or "",
            "positive_style": positive_style or "",
            "negative": negative or "",
            "seed": int(seed),
            "width": w,
            "height": h,
            "refine_prompt": bool(refine_prompt),
            "refine_instructions": refine_instructions or "",
        }
        return tuple(values[n] for n, _ in core.INPUTS_OUTPUTS)


# ---------------------------------------------------------------------------
# InkwellImages
# ---------------------------------------------------------------------------


class InkwellImages:
    """Reference image slots image, image_2…image_10 and a mask.

    Each slot is an optional socket, so the node shows no text boxes. The app
    fills a slot by writing a path string into that input of the API graph
    (ComfyUI only type-checks literal INT/FLOAT/STRING/BOOLEAN values). When
    testing by hand in ComfyUI, wire a Load Image into a slot instead.
    """

    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    # Order comes from core.IMAGES_OUTPUTS (append-only).
    RETURN_TYPES = tuple(t for _, t in core.IMAGES_OUTPUTS)
    RETURN_NAMES = tuple(n for n, _ in core.IMAGES_OUTPUTS)
    DESCRIPTION = "Inkwell reference images. The app sends a path per slot; wire a Load Image to test by hand. Empty slot = 64x64 black image, present=False."

    @classmethod
    def INPUT_TYPES(cls):
        tip = "Set by the app (file path). Wire an image here to test by hand."
        optional = {name: ("IMAGE", {"tooltip": tip}) for name in core.IMAGE_SLOT_NAMES}
        optional["mask"] = ("MASK", {"tooltip": tip})
        return {"required": {}, "optional": optional}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        names = list(core.IMAGE_SLOT_NAMES) + ["mask"]
        return _paths_fingerprint(*(kwargs.get(n) for n in names))

    def run(self, mask=None, **slots):
        input_dir = _input_dir()
        out = []
        for name in core.IMAGE_SLOT_NAMES:
            value = slots.get(name)
            if isinstance(value, torch.Tensor):
                out += [value, True]
                continue
            rgb, _alpha_mask, present = core.load_image_arrays(value or "", input_dir)
            out += [_image_tensor(rgb), bool(present)]
        if isinstance(mask, torch.Tensor):
            out += [mask, True]
        else:
            m, m_present = core.load_mask_array(mask or "", input_dir)
            out += [_mask_tensor(m), bool(m_present)]
        return tuple(out)


# ---------------------------------------------------------------------------
# InkwellOutput
# ---------------------------------------------------------------------------

_REMOVER = None
_REMOVER_LOCK = threading.Lock()


def _remover():
    """transparent-background (InSPyReNet, MIT) Remover, loaded on first use and cached.

    Its weights download on first use; nothing is bundled with Inkwell.
    """
    global _REMOVER
    with _REMOVER_LOCK:
        if _REMOVER is None:
            from transparent_background import Remover

            _REMOVER = Remover()
        return _REMOVER


def _remove_bg(rgb_u8: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 → HxWx4 uint8 with the background cut out."""
    out = _remover().process(Image.fromarray(rgb_u8, "RGB"), type="rgba")
    return np.asarray(out.convert("RGBA"), dtype=np.uint8)


class InkwellOutput:
    """Saves RGBA PNG or WebP, with optional background removal and alpha trim."""

    CATEGORY = core.CATEGORY
    FUNCTION = "save"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    DESCRIPTION = "Inkwell output: RGBA PNG or WebP (lossless at quality 100), RGB zeroed under clear alpha; remove_bg cuts out the subject, trim crops to alpha."

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "remove_bg": ("BOOLEAN", {"default": False}),
                "trim": ("BOOLEAN", {"default": False}),
                "filename_prefix": ("STRING", {"default": "Inkwell"}),
                "folder": ("STRING", {"default": "", "tooltip": "Subfolder of the ComfyUI output directory"}),
                "kind": ("STRING", {"default": "", "tooltip": "What this output is (e.g. scene, portrait); stored in the file metadata"}),
            },
            # Optional so graphs saved before these widgets existed still validate.
            "optional": {
                "format": (list(core.OUTPUT_FORMATS), {"default": "png", "tooltip": "webp: lossless at quality 100, alpha dropped when fully opaque; PNG past 16383 px"}),
                "quality": ("INT", {"default": core.WEBP_LOSSLESS_QUALITY, "min": 1, "max": core.WEBP_LOSSLESS_QUALITY, "tooltip": "WebP only: 100 = lossless, lower = lossy"}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    def save(
        self,
        images,
        remove_bg,
        trim,
        filename_prefix,
        folder,
        kind,
        format="png",
        quality=core.WEBP_LOSSLESS_QUALITY,
        prompt=None,
        extra_pnginfo=None,
    ):
        sub = core.clean_subfolder(folder)
        prefix = (filename_prefix or "Inkwell").strip() or "Inkwell"
        if sub:
            prefix = f"{sub}/{prefix}"
        full_dir, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            prefix, self.output_dir, images[0].shape[1], images[0].shape[0]
        )
        results = []
        for batch_number, image in enumerate(images):
            rgba = core.to_rgba(core.float_to_uint8(image.cpu().numpy()))
            if remove_bg:
                src = np.ascontiguousarray(rgba[..., :3])
                rgba = _remove_bg(src)
                # What the remover kept of a chroma-key backdrop (between tassels, strands) and its colour bleeding
                # into the edge go; a neutral backdrop is left as the remover cut it.
                rgba = core.clean_chroma_leftovers(rgba, core.backdrop_key(src, rgba[..., 3]))
            rgba = core.zero_rgb_under_clear_alpha(rgba)
            if trim:
                rgba = core.trim_to_alpha(rgba)

            plan = core.plan_image_save(rgba, format, quality)
            name = filename.replace("%batch_num%", str(batch_number))
            file = f"{name}_{counter:05}_{plan['ext']}"
            out = Image.fromarray(plan["array"], plan["mode"])
            if plan["ext"] == ".webp":
                exif = _webp_metadata(prompt, extra_pnginfo, kind)
                extra = {"exif": exif} if exif is not None else {}
                out.save(os.path.join(full_dir, file), format="WEBP", **plan["params"], **extra)
            else:
                metadata = _png_metadata(prompt, extra_pnginfo, kind)
                out.save(os.path.join(full_dir, file), pnginfo=metadata, compress_level=self.compress_level)
            results.append({"filename": file, "subfolder": subfolder, "type": self.type})
            counter += 1
        return {"ui": {"images": results}}


def _metadata_disabled() -> bool:
    try:
        from comfy.cli_args import args

        return bool(args.disable_metadata)
    except Exception:
        return False


def _webp_metadata(prompt, extra_pnginfo, kind):
    if _metadata_disabled():
        return None
    return core.webp_exif(prompt, extra_pnginfo, kind)


def _png_metadata(prompt, extra_pnginfo, kind):
    if _metadata_disabled():
        return None
    meta = PngInfo()
    if prompt is not None:
        meta.add_text("prompt", json.dumps(prompt))
    if extra_pnginfo is not None:
        for k in extra_pnginfo:
            meta.add_text(k, json.dumps(extra_pnginfo[k]))
    if kind:
        meta.add_text("inkwell_kind", str(kind))
    return meta


# ---------------------------------------------------------------------------
# Extras: one value each, found by their `key` widget
# ---------------------------------------------------------------------------


class InkwellText:
    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("value",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**_extra_meta(), "value": ("STRING", MULTILINE)}}

    def run(self, key, label, group, value):
        return (value or "",)


class InkwellToggle:
    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("BOOLEAN",)
    RETURN_NAMES = ("value",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**_extra_meta(), "value": ("BOOLEAN", {"default": False})}}

    def run(self, key, label, group, value):
        return (bool(value),)


class InkwellNumber:
    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("INT", "FLOAT")
    RETURN_NAMES = ("int", "float")

    @classmethod
    def INPUT_TYPES(cls):
        big = 1e9
        return {
            "required": {
                **_extra_meta(),
                "value": ("FLOAT", {"default": 0.0, "min": -big, "max": big, "step": 0.01}),
                "min": ("FLOAT", {"default": 0.0, "min": -big, "max": big, "step": 0.01}),
                "max": ("FLOAT", {"default": 100.0, "min": -big, "max": big, "step": 0.01}),
                "step": ("FLOAT", {"default": 1.0, "min": 0.0, "max": big, "step": 0.01, "tooltip": "Step the app's control uses"}),
            }
        }

    def run(self, key, label, group, value, min, max, step):
        v = float(value)
        if min != max:
            v = core.clamp_number(v, float(min), float(max))
        return (int(round(v)), v)


class InkwellImage:
    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "MASK", "BOOLEAN")
    RETURN_NAMES = ("image", "mask", "present")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**_extra_meta(), "path": ("STRING", {"default": ""})}}

    @classmethod
    def IS_CHANGED(cls, path="", **_):
        return _paths_fingerprint(path)

    def run(self, key, label, group, path):
        rgb, mask, present = core.load_image_arrays(path, _input_dir())
        return (_image_tensor(rgb), _mask_tensor(mask), bool(present))


class InkwellLoadImageFromPath:
    """Drop-in for the third-party `LoadImageFromPath`: same `image` widget, IMAGE at 0, MASK at 1.

    For title-based graphs (`input_image*`), so they need no extra node pack just
    to open a file. Contract graphs use InkwellImages / InkwellImage instead.
    """

    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "MASK", "BOOLEAN")
    RETURN_NAMES = ("image", "mask", "present")
    DESCRIPTION = "Load an image from a path (absolute, ComfyUI input-relative, or `x.png [input]`). Alpha → mask as in LoadImage; an empty path gives a 64×64 black image and present=false."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("STRING", {"default": ""})}}

    @classmethod
    def IS_CHANGED(cls, image="", **_):
        return _paths_fingerprint(image)

    def run(self, image):
        rgb, mask, present = core.load_image_arrays(image, _input_dir())
        return (_image_tensor(rgb), _mask_tensor(mask), bool(present))


def _wrap_pad(v: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
    """Circular pad of the last two (spatial) dims, for latents of any rank."""
    if pad_h:
        v = torch.cat([v[..., -pad_h:, :], v, v[..., :pad_h, :]], dim=-2)
    if pad_w:
        v = torch.cat([v[..., -pad_w:], v, v[..., :pad_w]], dim=-1)
    return v


def _grid_wrap(v: torch.Tensor, rows: list, cols: list, pad_h: int, pad_w: int) -> torch.Tensor:
    """Spread the sheet out so every cell is surrounded by its own opposite edges."""
    return torch.cat(
        [torch.cat([_wrap_pad(cell, pad_h, pad_w) for cell in row.split(cols, dim=-1)], dim=-1) for row in v.split(rows, dim=-2)],
        dim=-2,
    )


def _grid_crop(v: torch.Tensor, rows: list, cols: list, pad_h: int, pad_w: int) -> torch.Tensor:
    """Inverse of _grid_wrap: cut the borders away and close the sheet up again."""
    padded_rows = [r + 2 * pad_h for r in rows]
    padded_cols = [c + 2 * pad_w for c in cols]
    return torch.cat(
        [
            torch.cat([cell[..., pad_h : cell.shape[-2] - pad_h, pad_w : cell.shape[-1] - pad_w] for cell in row.split(padded_cols, dim=-1)], dim=-1)
            for row in v.split(padded_rows, dim=-2)
        ],
        dim=-2,
    )


def _grid_roll(v: torch.Tensor, rows: list, cols: list, fy: float, fx: float, sign: int) -> torch.Tensor:
    """Roll every cell within itself by a fraction of its size (sign -1 undoes it)."""
    def roll(cell):
        sy, sx = int(fy * cell.shape[-2]) // 2 * 2, int(fx * cell.shape[-1]) // 2 * 2
        return torch.roll(cell, shifts=(sign * sy, sign * sx), dims=(-2, -1))

    return torch.cat([torch.cat([roll(cell) for cell in row.split(cols, dim=-1)], dim=-1) for row in v.split(rows, dim=-2)], dim=-2)


def _nine_expand(v: torch.Tensor, cols, rows) -> torch.Tensor:
    """9-slice: put a second copy of the middle column / row next to the first.

    `cols` / `rows` are (start, middle, end) sizes along W / H, or None to leave that axis alone.
    Seamless Decode uses it so the decoder sees a real "middle | middle" join (the sampler rolls instead).
    """
    if cols:
        a, m, _ = cols
        v = torch.cat([v[..., : a + m], v[..., a : a + m], v[..., a + m :]], dim=-1)
    if rows:
        a, m, _ = rows
        v = torch.cat([v[..., : a + m, :], v[..., a : a + m, :], v[..., a + m :, :]], dim=-2)
    return v


def _nine_fold(v: torch.Tensor, cols, rows) -> torch.Tensor:
    """Inverse of _nine_expand: average the two copies of the middle back into one."""
    if rows:
        a, m, _ = rows
        v = torch.cat([v[..., :a, :], (v[..., a : a + m, :] + v[..., a + m : a + 2 * m, :]) * 0.5, v[..., a + 2 * m :, :]], dim=-2)
    if cols:
        a, m, _ = cols
        v = torch.cat([v[..., :a], (v[..., a : a + m] + v[..., a + m : a + 2 * m]) * 0.5, v[..., a + 2 * m :]], dim=-1)
    return v


def _nine_roll(v: torch.Tensor, cols, rows, sx: int, sy: int) -> torch.Tensor:
    """9-slice: roll only the middle column / row band within itself (negative shifts undo it)."""
    if cols and sx:
        a, m, _ = cols
        v = torch.cat([v[..., :a], torch.roll(v[..., a : a + m], sx, dims=-1), v[..., a + m :]], dim=-1)
    if rows and sy:
        a, m, _ = rows
        v = torch.cat([v[..., :a, :], torch.roll(v[..., a : a + m, :], sy, dims=-2), v[..., a + m :, :]], dim=-2)
    return v


def _scaled(parts, k: int):
    return tuple(p * k for p in parts) if parts else None


def _slice_parts(size: int, start_px: int, end_px: int, downscale: int, on: bool):
    """(start, middle, end) cells of one axis for 9-slice, or None when that axis doesn't repeat."""
    return core.nine_slice_parts(size, start_px, end_px, downscale) if on else None


def _colour_latent(vae, latent_format, hex_color: str, who: str) -> torch.Tensor:
    """A plain colour as a one-cell latent in the sampler's space (after process_in)."""
    if vae is None:
        raise ValueError(f"{who}: connect the VAE to use a margin, or set margin to 0.")
    r, g, b = core.parse_hex_color(hex_color)
    swatch = torch.tensor([r, g, b], dtype=torch.float32).expand(1, 64, 64, 3)
    return latent_format.process_in(vae.encode(swatch).mean(dim=(-2, -1), keepdim=True))


def _margin_canvas(x: torch.Tensor, sigma: torch.Tensor, border: int, colour: torch.Tensor, model_sampling) -> torch.Tensor:
    """`x` in the middle of a canvas `border` cells larger on every side.

    The band is the colour noised to this step's level (fixed noise), like the kept part of an inpaint,
    so at every step the model sees a plain surround and where the picture really ends.
    """
    h, w = x.shape[-2], x.shape[-1]
    shape = (*x.shape[:-2], h + 2 * border, w + 2 * border)
    gen = torch.Generator(device=x.device).manual_seed(0)
    noise = torch.randn(shape, generator=gen, device=x.device, dtype=x.dtype)
    canvas = model_sampling.noise_scaling(sigma, noise, colour.to(x.device, x.dtype).expand(shape))
    canvas[..., border : border + h, border : border + w] = x
    return canvas


def _edge_pad(v: torch.Tensor, p: int) -> torch.Tensor:
    """Pad the last two dims by repeating the outermost row / column `p` times."""
    v = torch.cat([v[..., :1, :].expand(*v.shape[:-2], p, v.shape[-1]), v, v[..., -1:, :].expand(*v.shape[:-2], p, v.shape[-1])], dim=-2)
    return torch.cat([v[..., :1].expand(*v.shape[:-1], p), v, v[..., -1:].expand(*v.shape[:-1], p)], dim=-1)


def _wraps_in_attention(diffusion_model) -> bool:
    """Models whose seams are wrapped inside attention instead of by padding the latent.

    Krea 2 can't take a padded latent: every token copied into the padding sits in the canvas twice, and the
    model fills both copies with colourful noise (the border strips `padding` wide on each side of every seam).
    """
    try:
        from comfy.ldm.krea2.model import SingleStreamDiT
    except Exception:
        return False
    return isinstance(diffusion_model, SingleStreamDiT)


def _nearest_copy(n: int, p: int, device) -> torch.Tensor:
    """[n, n + 2p] bool along one axis of a cell `n` tokens long with `p` tokens of wrap on each side.

    Key slot b (local position b - p, a copy of position (b - p) mod n) is open to the query at local a when it is
    the nearest copy of that position to a, so a query sees each position once, at its wrapped distance.
    """
    a = torch.arange(n, device=device)[:, None]
    b = torch.arange(-p, n + p, device=device)[None, :]
    src = b % n
    best = pick = None
    for cand in (src, src - n, src + n):  # on a tie the real copy wins
        dist = torch.where((cand >= -p) & (cand < n + p), (cand - a).abs(), torch.full_like(cand - a, 1 << 30))
        cand = cand.expand_as(dist)
        if best is None:
            best, pick = dist, cand
        else:
            pick = torch.where(dist < best, cand, pick)
            best = torch.minimum(dist, best)
    return pick == b.expand_as(pick)


class _AttentionWrap:
    """attn1_patch that makes Krea 2's attention wrap around each cell's edges, with an unpadded latent.

    Every attention layer gets extra keys and values: copies of the cell's own opposite-edge tokens, with rotary
    positions in a ring just outside the cell, `pad` tokens wide. A mask lets each image query see every token
    of its cell exactly once, at the copy nearest to it, so a border token sees what is across the seam as its
    neighbour and no token is ever doubled. Other cells of a sheet are seen as they are; their positions are
    spread 2 * pad apart, like the padded sheet, so the rings don't overlap. Text tokens don't see the copies.
    """

    def __init__(self, diffusion_model, rows: list, cols: list, pad_h: int, pad_w: int):
        p = diffusion_model.patch
        self.dm = diffusion_model
        self.rows, self.cols = [r // p for r in rows], [c // p for c in cols]
        self.ph, self.pw = pad_h // p, pad_w // p
        self.layouts = {}

    def _layout(self, device, txtlen: int, total: int, dtype):
        rows, cols, ph, pw = self.rows, self.cols, self.ph, self.pw
        h, w = sum(rows), sum(cols)

        def axis(sizes, p):
            cell = torch.cat([torch.full((n,), i) for i, n in enumerate(sizes)]).to(device)  # per token
            local = torch.cat([torch.arange(n) for n in sizes]).to(device)
            start = torch.tensor([sum(sizes[:i]) for i in range(len(sizes))], device=device)
            slot0 = torch.tensor([sum(n + 2 * p for n in sizes[:i]) for i in range(len(sizes))], device=device)
            slot_cell = torch.cat([torch.full((n + 2 * p,), i) for i, n in enumerate(sizes)]).to(device)
            slot_local = torch.cat([torch.arange(-p, n + p) for n in sizes]).to(device)
            ok = torch.zeros(sum(sizes), len(slot_cell), dtype=torch.bool, device=device)
            for i, n in enumerate(sizes):
                ok[int(start[i]) : int(start[i]) + n, int(slot0[i]) : int(slot0[i]) + n + 2 * p] = _nearest_copy(n, p, device)
            # rotary position of a slot: cells spread 2p apart; the first cell's real tokens keep 0..n-1
            slot_pos = slot0[slot_cell] + slot_local - slot0[0]
            return dict(cell=cell, local=local, start=start, slot0=slot0, slot_cell=slot_cell, slot_local=slot_local,
                        ok=ok, slot_pos=slot_pos, sizes=torch.tensor(sizes, device=device), p=p)

        ay, ax = axis(rows, ph), axis(cols, pw)
        qy = torch.arange(h, device=device)[:, None].expand(h, w).flatten()  # image tokens in raster order
        qx = torch.arange(w, device=device)[None, :].expand(h, w).flatten()
        # real keys: the nearest-copy rule inside the query's cell, plain geometry across cells
        ky = ay["slot0"][ay["cell"][qy]] + ay["p"] + ay["local"][qy]
        kx = ax["slot0"][ax["cell"][qx]] + ax["p"] + ax["local"][qx]
        own = ay["ok"][qy][:, ky] & ax["ok"][qx][:, kx]
        if len(rows) > 1 or len(cols) > 1:
            same = (ay["cell"][qy][:, None] == ay["cell"][qy][None, :]) & (ax["cell"][qx][:, None] == ax["cell"][qx][None, :])
            own = own | ~same
        # copies: every slot pair of a cell outside the cell itself that some query would pick
        sy, sx = torch.meshgrid(torch.arange(len(ay["slot_cell"]), device=device), torch.arange(len(ax["slot_cell"]), device=device), indexing="ij")
        sy, sx = sy.flatten(), sx.flatten()
        ly, lx = ay["slot_local"][sy], ax["slot_local"][sx]
        ny, nx = ay["sizes"][ay["slot_cell"][sy]], ax["sizes"][ax["slot_cell"][sx]]
        keep = ((ly < 0) | (ly >= ny) | (lx < 0) | (lx >= nx)) & ay["ok"][:, sy].any(0) & ax["ok"][:, sx].any(0)
        sy, sx, ly, lx, ny, nx = sy[keep], sx[keep], ly[keep], lx[keep], ny[keep], nx[keep]
        src = (ay["start"][ay["slot_cell"][sy]] + ly % ny) * w + ax["start"][ax["slot_cell"][sx]] + lx % nx
        copies = ay["ok"][qy][:, sy] & ax["ok"][qx][:, sx]
        if len(rows) > 1 or len(cols) > 1:
            copies &= (ay["cell"][qy][:, None] == ay["slot_cell"][sy][None, :]) & (ax["cell"][qx][:, None] == ax["slot_cell"][sx][None, :])

        n_img, n_copy = h * w, len(src)
        mask = torch.zeros(total, total + n_copy, dtype=dtype, device=device)
        block = -torch.finfo(dtype).max
        mask[txtlen : txtlen + n_img, txtlen : txtlen + n_img].masked_fill_(~own, block)
        mask[:, total:] = block
        mask[txtlen : txtlen + n_img, total:].masked_fill_(copies, 0.0)
        del own, copies

        def freqs(py, px):
            ids = torch.stack([torch.zeros_like(py), py, px], dim=-1).float()[None]
            return self.dm.pe_embedder(ids)

        img_freqs = None
        if len(rows) > 1 or len(cols) > 1:  # real tokens move to the spread-out positions too
            img_freqs = freqs(ay["slot_pos"][ky], ax["slot_pos"][kx])
        return dict(mask=mask, src=src + txtlen, copy_freqs=freqs(ay["slot_pos"][sy], ax["slot_pos"][sx]), img_freqs=img_freqs, n_img=n_img)

    def __call__(self, q, k, v, pe=None, attn_mask=None, extra_options=None):
        from comfy.ldm.flux.math import apply_rope, apply_rope1

        if pe is None or attn_mask is not None or not extra_options or "img_slice" not in extra_options:
            return {}
        txtlen, total = extra_options["img_slice"][0], q.shape[2]
        key = (q.device, q.dtype, txtlen, total)
        lay = self.layouts.get(key)
        if lay is None:
            if len(self.layouts) > 4:
                self.layouts.clear()
            lay = self.layouts[key] = self._layout(q.device, txtlen, total, q.dtype)
        if lay["img_freqs"] is not None:
            pe = pe.clone()
            pe[:, :, txtlen : txtlen + lay["n_img"]] = lay["img_freqs"].to(pe.dtype)
        k_copy, v_copy = k[:, :, lay["src"]], v[:, :, lay["src"]]
        q, k = apply_rope(q, k, pe)
        f = lay["copy_freqs"].to(pe.dtype)
        k_copy = apply_rope1(k_copy, f.expand(k_copy.shape[0], *f.shape[1:]))
        return {"q": q, "k": torch.cat([k, k_copy], dim=2), "v": torch.cat([v, v_copy], dim=2), "pe": None, "attn_mask": lay["mask"]}


def _step_shift(t: torch.Tensor, tile_y: bool, tile_x: bool):
    """Fractions of a cell to roll by at this step: from the timestep, so the same for cond and uncond."""
    s = float(t.flatten()[0]) * 1000.0
    return ((s * 0.6180339887) % 1.0 if tile_y else 0.0), ((s * 0.7548776662) % 1.0 if tile_x else 0.0)


def _with_attn_patch(c: dict, patch) -> dict:
    """`c` with `patch` appended to its transformer_options' attn1_patch list (nothing shared is modified)."""
    options = dict(c.get("transformer_options", {}))
    patches = dict(options.get("patches", {}))
    patches["attn1_patch"] = list(patches.get("attn1_patch", [])) + [patch]
    options["patches"] = patches
    return {**c, "transformer_options": options}


class InkwellSeamlessTiling:
    """Makes the sampled image tile: every model call sees the latent wrapped around its edges."""

    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("MODEL",)
    DESCRIPTION = (
        "Patches the model so its output tiles seamlessly. Before each step the latent is padded "
        "with its own opposite edges and cropped back after, so each border is denoised knowing "
        "what sits across the seam. Shift each step moves every tile's content by a different amount at each step (and back after), so no part of the tile is always next to the canvas edge: models that like to draw a frame or darker rim there can't build one up. With grid_x / grid_y above 1 the image is a sheet of cells and "
        "every cell tiles on its own, while the model still sees the whole sheet. Works with 4-D "
        "(SD, SDXL, Flux, Qwen) and 5-D (Krea 2, MiniMax H3, Wan) latents. Krea 2 is not padded (it fills "
        "copied edges with noise): its attention is wrapped instead, padding px across each seam."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "padding": ("INT", {"default": 128, "min": 8, "max": 1024, "step": 8, "tooltip": "Pixels of the opposite edge each border sees. More = smoother seams, slower steps"}),
                "tile_x": ("BOOLEAN", {"default": True, "tooltip": "Left and right edges meet"}),
                "tile_y": ("BOOLEAN", {"default": True, "tooltip": "Top and bottom edges meet"}),
            },
            "optional": {
                "grid_x": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Columns of tiles in the sheet; each cell tiles on its own"}),
                "grid_y": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Rows of tiles in the sheet"}),
                "shift_each_step": ("BOOLEAN", {"default": True, "tooltip": "Move each tile's content around at every step so no dark rim builds up along its edges"}),
            },
        }

    def run(self, model, padding, tile_x, tile_y, grid_x=1, grid_y=1, shift_each_step=True):
        if not tile_x and not tile_y:
            return (model,)
        patched = model.clone()
        downscale = patched.get_model_object("latent_format").spacial_downscale_ratio
        previous = patched.model_options.get("model_function_wrapper")
        diffusion_model = patched.get_model_object("diffusion_model")
        in_attention = _wraps_in_attention(diffusion_model)
        patch = getattr(diffusion_model, "patch", 1)
        attention_wraps = {}
        warned = []

        def wrapper(apply_model, args):
            x, t, c = args["input"], args["timestep"], args["c"]
            rows = core.split_sizes(x.shape[-2], grid_y)
            cols = core.split_sizes(x.shape[-1], grid_x)
            pad_h = core.seamless_latent_pad(padding, downscale, min(rows)) if tile_y else 0
            pad_w = core.seamless_latent_pad(padding, downscale, min(cols)) if tile_x else 0

            def run_model(xx, tt, **cc):
                if previous is None:
                    return apply_model(xx, tt, **cc)
                return previous(apply_model, {**args, "input": xx, "timestep": tt, "c": cc})

            if not pad_h and not pad_w:
                return run_model(x, t, **c)
            if in_attention and all(n % patch == 0 for n in rows + cols):
                # Krea 2: the latent stays as it is and the attention wraps (see _AttentionWrap).
                key = (tuple(rows), tuple(cols), pad_h, pad_w)
                if key not in attention_wraps:
                    attention_wraps.clear()
                    attention_wraps[key] = _AttentionWrap(diffusion_model, rows, cols, pad_h, pad_w)
                wrapped_c = _with_attn_patch(c, attention_wraps[key])
                if not shift_each_step:
                    return run_model(x, t, **wrapped_c)
                fy, fx = _step_shift(t, tile_y, tile_x)
                wrapped_c = {
                    k: _grid_roll(v, rows, cols, fy, fx, 1)
                    if isinstance(v, torch.Tensor) and v.ndim == x.ndim and v.shape[-2:] == x.shape[-2:]
                    else v
                    for k, v in wrapped_c.items()
                }
                out = run_model(_grid_roll(x, rows, cols, fy, fx, 1), t, **wrapped_c)
                return _grid_roll(out, rows, cols, fy, fx, -1)
            if in_attention and not warned:
                warned.append(True)
                print(f"[Inkwell] Seamless Tiling: cells {rows} x {cols} latent cells aren't all even, so Krea 2 gets a padded latent and may draw noise along the seams. Use cell sizes that are a multiple of 16 px.")
            # Spatial conds (c_concat of inpaint models...) wrap with the latent; text passes through.
            padded_c = {
                k: _grid_wrap(v, rows, cols, pad_h, pad_w)
                if isinstance(v, torch.Tensor) and v.ndim == x.ndim and v.shape[-2:] == x.shape[-2:]
                else v
                for k, v in c.items()
            }
            if not shift_each_step:
                out = run_model(_grid_wrap(x, rows, cols, pad_h, pad_w), t, **padded_c)
                return _grid_crop(out, rows, cols, pad_h, pad_w)
            fy, fx = _step_shift(t, tile_y, tile_x)
            # Spatial conds stay where they are relative to the content, so they roll with it.
            padded_c = {
                k: _grid_wrap(_grid_roll(c[k], rows, cols, fy, fx, 1), rows, cols, pad_h, pad_w) if v is not c[k] else v
                for k, v in padded_c.items()
            }
            out = run_model(_grid_wrap(_grid_roll(x, rows, cols, fy, fx, 1), rows, cols, pad_h, pad_w), t, **padded_c)
            return _grid_roll(_grid_crop(out, rows, cols, pad_h, pad_w), rows, cols, fy, fx, -1)

        patched.set_model_unet_function_wrapper(wrapper)
        return (patched,)


class InkwellSeamlessDecode:
    """VAE Decode that wraps each cell around its own edges, so the decoder leaves no line at the seams."""

    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    DESCRIPTION = (
        "Use instead of VAE Decode after Inkwell Seamless Tiling, with the same tile and grid settings. "
        "The latent is padded with its own opposite edges (per cell for a sheet) before decoding and the "
        "extra pixels are cut away, so the edges are decoded knowing what is across the seam."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "padding": ("INT", {"default": 64, "min": 8, "max": 1024, "step": 8, "tooltip": "Pixels of the opposite edge decoded with each border"}),
                "tile_x": ("BOOLEAN", {"default": True, "tooltip": "Left and right edges meet"}),
                "tile_y": ("BOOLEAN", {"default": True, "tooltip": "Top and bottom edges meet"}),
            },
            "optional": {
                "grid_x": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Columns of tiles in the sheet (same as on Seamless Tiling)"}),
                "grid_y": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Rows of tiles in the sheet"}),
            },
        }

    def run(self, samples, vae, padding, tile_x, tile_y, grid_x=1, grid_y=1):
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        rows = core.split_sizes(latent.shape[-2], grid_y)
        cols = core.split_sizes(latent.shape[-1], grid_x)
        ratio = vae.spacial_compression_decode()
        pad_h = core.seamless_latent_pad(padding, ratio, min(rows)) if tile_y else 0
        pad_w = core.seamless_latent_pad(padding, ratio, min(cols)) if tile_x else 0

        images = vae.decode(_grid_wrap(latent, rows, cols, pad_h, pad_w))
        # Images are channels-last; move channels out of the way so H, W are the last two dims.
        images = images.movedim(-1, 0)
        scale = images.shape[-1] // sum(c + 2 * pad_w for c in cols)
        images = _grid_crop(images, [r * scale for r in rows], [c * scale for c in cols], pad_h * scale, pad_w * scale)
        images = images.movedim(0, -1)
        if images.ndim == 5:  # combine batches, as VAEDecode does
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)


class InkwellTilePreview:
    """Repeats each tile in a grid so seams show; previews it and passes the result on."""

    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("tiled",)
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Shows the image repeated tiles_x × tiles_y times so you can check it tiles. For a sheet, set "
        "grid_x / grid_y to its layout: every cell is repeated on its own, with a gap between cells. "
        "Half offset moves the seams to the middle of each tile."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "tiles_x": ("INT", {"default": 3, "min": 1, "max": 8}),
                "tiles_y": ("INT", {"default": 3, "min": 1, "max": 8}),
                "half_offset": ("BOOLEAN", {"default": False, "tooltip": "Shift each tile by half so the seams cross its centre"}),
            },
            "optional": {
                "grid_x": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Columns of tiles in the sheet (same as on Seamless Tiling)"}),
                "grid_y": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Rows of tiles in the sheet"}),
                "gap": ("INT", {"default": 8, "min": 0, "max": 64, "tooltip": "Pixels between the repeated cells of a sheet"}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    def run(self, image, tiles_x, tiles_y, half_offset, grid_x=1, grid_y=1, gap=8, prompt=None, extra_pnginfo=None):
        def repeat(cell):
            if half_offset:
                cell = torch.roll(cell, shifts=(cell.shape[1] // 2, cell.shape[2] // 2), dims=(1, 2))
            return cell.repeat(1, tiles_y, tiles_x, 1)

        if grid_x == 1 and grid_y == 1:
            tiled = repeat(image)
        else:
            rows = core.split_sizes(image.shape[1], grid_y)
            cols = core.split_sizes(image.shape[2], grid_x)
            blocks = [[repeat(cell) for cell in row.split(cols, dim=2)] for row in image.split(rows, dim=1)]
            b, ch = image.shape[0], image.shape[3]
            width = sum(c * tiles_x for c in cols) + gap * (grid_x - 1)
            height = sum(r * tiles_y for r in rows) + gap * (grid_y - 1)
            tiled = torch.full((b, height, width, ch), 0.15, dtype=image.dtype, device=image.device)
            top = 0
            for row in blocks:
                left = 0
                for block in row:
                    tiled[:, top : top + block.shape[1], left : left + block.shape[2]] = block
                    left += block.shape[2] + gap
                top += row[0].shape[1] + gap
        ui = comfy_nodes.PreviewImage().save_images(tiled, "inkwell_tile", prompt, extra_pnginfo)["ui"]
        return {"ui": ui, "result": (tiled,)}


def _grid_lines_mask(h: int, w: int, rows: int, cols: int, line: int, border: int, like: torch.Tensor) -> torch.Tensor:
    """[h, w] mask, 1 on the lines between grid cells (`line` cells wide) and on a `border` along the edges."""
    m = torch.zeros(h, w, device=like.device, dtype=like.dtype)
    for size, n, axis in ((h, rows, 0), (w, cols, 1)):
        edges = [sum(core.split_sizes(size, n)[:k]) for k in range(1, n)]
        for e in edges:
            a = max(0, e - line // 2)
            b = min(size, a + line)
            if axis == 0:
                m[a:b, :] = 1
            else:
                m[:, a:b] = 1
        if border:
            if axis == 0:
                m[:border, :] = 1
                m[size - border :, :] = 1
            else:
                m[:, :border] = 1
                m[:, size - border :] = 1
    return m


class InkwellGridGuide:
    """Holds the lines between the cells of a sheet to a plain colour, so the model draws every cell inside its slot."""

    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("MODEL",)
    DESCRIPTION = (
        "Patches the model for sheets (expression sheets, sprite sheets): the image is split into columns x rows "
        "equal cells, and the lines between them (plus an optional border) are held to a plain colour at every "
        "step, noised to the step's level like the kept part of an inpaint. Nothing can be drawn across a line, "
        "so each cell sits exactly where a cutter expects it. Use an image size whose cells are whole multiples "
        "of the model's latent step (8 or 16 px), or the lines can't fall exactly between cells."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE", {"tooltip": "Turns the line colour into a latent"}),
                "columns": ("INT", {"default": 6, "min": 1, "max": 32}),
                "rows": ("INT", {"default": 4, "min": 1, "max": 32}),
                "line": ("INT", {"default": 16, "min": 8, "max": 256, "step": 8, "tooltip": "Width of the lines between cells, in pixels"}),
                "border": ("INT", {"default": 0, "min": 0, "max": 256, "step": 8, "tooltip": "Width of a held strip along the outer edges, in pixels. 0 = the outer cells may reach the edge"}),
                "line_color": ("STRING", {"default": "#E2E2E2", "tooltip": "Colour of the lines, as #rrggbb: the sheet's background"}),
                "band_noise": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How noisy the lines are compared with the rest. Below 1 the model sees them in the first steps, when it decides where things go"}),
            },
        }

    def run(self, model, vae, columns, rows, line, border, line_color, band_noise):
        patched = model.clone()
        latent_format = patched.get_model_object("latent_format")
        model_sampling = patched.get_model_object("model_sampling")
        ds = latent_format.spacial_downscale_ratio
        line_cells, border_cells = max(1, round(line / ds)), round(border / ds)
        colour = _colour_latent(vae, latent_format, line_color, "Inkwell Grid Guide")
        previous = patched.model_options.get("model_function_wrapper")

        def wrapper(apply_model, args):
            x, t = args["input"], args["timestep"]
            m = _grid_lines_mask(x.shape[-2], x.shape[-1], rows, columns, line_cells, border_cells, x)
            col = colour.to(x.device, x.dtype).expand(x.shape)
            gen = torch.Generator(device=x.device).manual_seed(0)
            held = model_sampling.noise_scaling(t * band_noise, torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype), col)
            xx = torch.lerp(x, held, m)
            if previous is None:
                out = apply_model(xx, t, **args["c"])
            else:
                out = previous(apply_model, {**args, "input": xx})
            # The output is the model's clean-image estimate: on the lines that is the colour itself.
            return torch.lerp(out, col, m)

        patched.set_model_unet_function_wrapper(wrapper)
        return (patched,)


SLICE_INPUTS = {
    "slice_left": ("INT", {"default": 96, "min": 0, "max": 4096, "step": 16, "tooltip": "Width of the left border in pixels (multiple of 16)"}),
    "slice_right": ("INT", {"default": 96, "min": 0, "max": 4096, "step": 16, "tooltip": "Width of the right border in pixels"}),
    "slice_top": ("INT", {"default": 96, "min": 0, "max": 4096, "step": 16, "tooltip": "Height of the top border in pixels"}),
    "slice_bottom": ("INT", {"default": 96, "min": 0, "max": 4096, "step": 16, "tooltip": "Height of the bottom border in pixels"}),
}


class InkwellNineSlice:
    """9-slice: corners stay put, the edges and the middle are made to repeat."""

    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("MODEL",)
    DESCRIPTION = (
        "Patches the model for 9-slice frames and panels (dialogue boxes, buttons, window borders) that "
        "stretch to any size. The four corners are drawn once; the top and bottom edges repeat sideways, "
        "the left and right edges up and down, the middle both ways. On alternate steps the middle band "
        "is rolled by half within itself, so its end meets its own start and the model makes that join "
        "seamless. The margin keeps a plain colour around the canvas at every step, so the model sees "
        "where the picture ends and finishes the frame inside it instead of cutting it off. Use Inkwell "
        "Nine Slice Decode with the same slices."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                **SLICE_INPUTS,
                "repeat_x": ("BOOLEAN", {"default": True, "tooltip": "Top edge, bottom edge and middle repeat sideways"}),
                "repeat_y": ("BOOLEAN", {"default": True, "tooltip": "Left edge, right edge and middle repeat up and down"}),
                "margin": ("INT", {"default": 16, "min": 0, "max": 512, "step": 16, "tooltip": "Pixels of plain colour held around the canvas while sampling, then dropped. 16 keeps frames from being cut off; more makes the frame thinner. 0 = off"}),
                "margin_color": ("STRING", {"default": "#000000", "tooltip": "Colour of the margin, as #rrggbb"}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "Needed when margin is above 0: turns the margin colour into a latent"}),
            },
        }

    def run(self, model, slice_left, slice_right, slice_top, slice_bottom, repeat_x, repeat_y, margin, margin_color, vae=None):
        patched = model.clone()
        latent_format = patched.get_model_object("latent_format")
        model_sampling = patched.get_model_object("model_sampling")
        downscale = latent_format.spacial_downscale_ratio
        previous = patched.model_options.get("model_function_wrapper")
        border = margin // downscale
        colour = _colour_latent(vae, latent_format, margin_color, "Inkwell Nine Slice") if border else None
        step = {"t": None, "k": -1}

        def wrapper(apply_model, args):
            x, t, c = args["input"], args["timestep"], args["c"]

            def run_model(xx, tt, **cc):
                if previous is None:
                    return apply_model(xx, tt, **cc)
                return previous(apply_model, {**args, "input": xx, "timestep": tt, "c": cc})

            cols9 = _slice_parts(x.shape[-1], slice_left, slice_right, downscale, repeat_x)
            rows9 = _slice_parts(x.shape[-2], slice_top, slice_bottom, downscale, repeat_y)
            # Count steps by timestep changes (cond and uncond of one step share it). Odd steps roll the
            # middle by half so its end meets its own start inside the band; even steps leave the corners
            # next to the real edges. (Doubling the middle on the canvas broke large plain middles on Krea 2.)
            tv = float(t.flatten()[0])
            if tv != step["t"]:
                step["t"], step["k"] = tv, step["k"] + 1
            sx = cols9[1] // 2 if cols9 and step["k"] % 2 else 0
            sy = rows9[1] // 2 if rows9 and (step["k"] // 2) % 2 else 0

            spatial = [k for k, v in c.items() if isinstance(v, torch.Tensor) and v.ndim == x.ndim and v.shape[-2:] == x.shape[-2:]]
            xx = _nine_roll(x, cols9, rows9, sx, sy)
            cc = {**c, **{k: _nine_roll(c[k], cols9, rows9, sx, sy) for k in spatial}}
            if border:
                xx = _margin_canvas(xx, t, border, colour, model_sampling)
                cc = {**cc, **{k: _edge_pad(cc[k], border) for k in spatial}}
            out = run_model(xx, t, **cc)
            if border:
                out = out[..., border : out.shape[-2] - border, border : out.shape[-1] - border]
            return _nine_roll(out, cols9, rows9, -sx, -sy)

        patched.set_model_unet_function_wrapper(wrapper)
        return (patched,)


class InkwellNineSliceDecode:
    """VAE Decode for 9-slice: the middle is decoded next to its own copy so the repeat join has no line."""

    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    DESCRIPTION = (
        "Use instead of VAE Decode after Inkwell Nine Slice, with the same slices. The middle column / row "
        "is decoded twice side by side and the two copies averaged, so the decoder sees both the "
        "middle | middle join and the real borders."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                **SLICE_INPUTS,
                "repeat_x": ("BOOLEAN", {"default": True}),
                "repeat_y": ("BOOLEAN", {"default": True}),
            },
        }

    def run(self, samples, vae, slice_left, slice_right, slice_top, slice_bottom, repeat_x, repeat_y):
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]
        ratio = vae.spacial_compression_decode()
        cols9 = _slice_parts(latent.shape[-1], slice_left, slice_right, ratio, repeat_x)
        rows9 = _slice_parts(latent.shape[-2], slice_top, slice_bottom, ratio, repeat_y)
        images = vae.decode(_nine_expand(latent, cols9, rows9)).movedim(-1, 0)
        scale = images.shape[-2] // (latent.shape[-2] + (rows9[1] if rows9 else 0))
        images = _nine_fold(images, _scaled(cols9, scale), _scaled(rows9, scale)).movedim(0, -1)
        if images.ndim == 5:  # combine batches, as VAEDecode does
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)


class InkwellNineSlicePreview:
    """Draws a 9-slice panel stretched: corners once, the middle repeated."""

    CATEGORY = core.CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("stretched",)
    OUTPUT_NODE = True
    DESCRIPTION = "Shows the panel stretched with the same slices: corners once, the middle column repeated repeat_x times and the middle row repeat_y times, so joins and cut-off borders show."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                **SLICE_INPUTS,
                "repeat_x": ("INT", {"default": 3, "min": 1, "max": 8, "tooltip": "Copies of the middle column"}),
                "repeat_y": ("INT", {"default": 2, "min": 1, "max": 8, "tooltip": "Copies of the middle row"}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    def run(self, image, slice_left, slice_right, slice_top, slice_bottom, repeat_x, repeat_y, prompt=None, extra_pnginfo=None):
        panel = image
        cols9 = core.nine_slice_parts(image.shape[2], slice_left, slice_right, 1)
        rows9 = core.nine_slice_parts(image.shape[1], slice_top, slice_bottom, 1)
        if cols9:
            a, m, _ = cols9
            panel = torch.cat([panel[:, :, :a], panel[:, :, a : a + m].repeat(1, 1, repeat_x, 1), panel[:, :, a + m :]], dim=2)
        if rows9:
            a, m, _ = rows9
            panel = torch.cat([panel[:, :a], panel[:, a : a + m].repeat(1, repeat_y, 1, 1), panel[:, a + m :]], dim=1)
        ui = comfy_nodes.PreviewImage().save_images(panel, "inkwell_nine_slice", prompt, extra_pnginfo)["ui"]
        return {"ui": ui, "result": (panel,)}


NODE_CLASS_MAPPINGS = {
    "InkwellInputs": InkwellInputs,
    "InkwellImages": InkwellImages,
    "InkwellOutput": InkwellOutput,
    "InkwellText": InkwellText,
    "InkwellToggle": InkwellToggle,
    "InkwellNumber": InkwellNumber,
    "InkwellImage": InkwellImage,
    "InkwellLoadImageFromPath": InkwellLoadImageFromPath,
    "InkwellSeamlessTiling": InkwellSeamlessTiling,
    "InkwellSeamlessDecode": InkwellSeamlessDecode,
    "InkwellTilePreview": InkwellTilePreview,
    "InkwellGridGuide": InkwellGridGuide,
    "InkwellNineSlice": InkwellNineSlice,
    "InkwellNineSliceDecode": InkwellNineSliceDecode,
    "InkwellNineSlicePreview": InkwellNineSlicePreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "InkwellInputs": "Inkwell Inputs",
    "InkwellImages": "Inkwell Images",
    "InkwellOutput": "Inkwell Output",
    "InkwellText": "Inkwell Text",
    "InkwellToggle": "Inkwell Toggle",
    "InkwellNumber": "Inkwell Number",
    "InkwellImage": "Inkwell Image",
    "InkwellLoadImageFromPath": "Inkwell Load Image From Path",
    "InkwellSeamlessTiling": "Inkwell Seamless Tiling",
    "InkwellSeamlessDecode": "Inkwell Seamless Decode",
    "InkwellTilePreview": "Inkwell Tile Preview",
    "InkwellGridGuide": "Inkwell Grid Guide",
    "InkwellNineSlice": "Inkwell Nine Slice",
    "InkwellNineSliceDecode": "Inkwell Nine Slice Decode",
    "InkwellNineSlicePreview": "Inkwell Nine Slice Preview",
}
