"""Luna-UpscaleDetail — keeps what an image upscaler sharpens, drops the fine grain it invents.

An upscaler's output is a bicubic enlargement of its source plus what the upscaler adds (the residual). Below about one
and a half source pixels the source holds nothing: anything the upscaler puts there is its own. Kandinsky Image SR lays
an even crackle over skin there (measured 2026-12-04 on Krea 2, 2 MP to 4K: about a quarter of its finest band follows
nothing in the source); SeedVR2 replaces the skin there with its own.

This node takes the upscaled picture and the picture that went into the upscaler, and scales the residual in three
bands with the same split as Luna-RelayVSR (`detail_bands.py`), the cuts set by the source pixel instead of fixed
output pixels:
- fine: below a Gaussian of 1.5 source px (full width at half height), 3 output px at x2;
- broad: above 4 source px, 8 output px at x2 (the upscaler's shifts of light and colour);
- the band between (sharper edges, lashes, hair) is always kept.
"""

import math

import torch
import torch.nn.functional as F

import comfy.model_management

from .detail_bands import gaussian_blur, split_residual

NODE_ID = "Luna-UpscaleDetail"
FINE_CUT_SOURCE_PX = 1.5  # full width at half height of the Gaussian, in source pixels
BROAD_CUT_SOURCE_PX = 4.0
_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))  # 2.355
_ASPECT_TOLERANCE = 0.02


def upscale_factor(source_hw, upscaled_hw):
    """The factor from source to upscaled size; the same in height and width within 2 %, and at least 1."""
    (sh, sw), (uh, uw) = source_hw, upscaled_hw
    fy, fx = uh / sh, uw / sw
    if abs(fy - fx) > _ASPECT_TOLERANCE * max(fy, fx):
        raise ValueError(
            f"{NODE_ID}: after_upscale ({uw}x{uh}) is not before_upscale ({sw}x{sh}) enlarged: x{fx:.3f} wide, "
            f"x{fy:.3f} high. Wire before_upscale from the same output that feeds the upscaler, with no crop or pad "
            "between.")
    factor = (fy + fx) / 2.0
    if factor < 1.0:
        raise ValueError(f"{NODE_ID}: after_upscale ({uw}x{uh}) is smaller than before_upscale ({sw}x{sh}); "
                         "after_upscale is the upscaler's output, before_upscale what went into it.")
    return factor


def band_sigmas(factor):
    """(fine, broad) Gaussian sigmas in output pixels for an upscale by `factor`."""
    return (FINE_CUT_SOURCE_PX * factor / _FWHM_PER_SIGMA, BROAD_CUT_SOURCE_PX * factor / _FWHM_PER_SIGMA)


def restore_detail(source, upscaled, detail, fine, broad, factor):
    """One picture, (1, C, H, W) each, on one device: the bicubic enlargement of `source` plus the upscaler's residual
    scaled by band, times `detail`."""
    base = F.interpolate(source, size=upscaled.shape[-2:], mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
    fine_sigma, broad_sigma = band_sigmas(factor)
    residual = split_residual(upscaled - base, fine, broad, fine_sigma, broad_sigma)
    return (base + residual * detail).clamp_(0.0, 1.0)


class LunaUpscaleDetail:
    DESCRIPTION = (
        "Goes after an image upscaler (Kandinsky Image SR, SeedVR2, RTX, a model upscaler). Upscalers paint fine grain "
        "of their own, like Kandinsky's crackle over skin. This node takes that grain out and keeps the upscaler's "
        "sharper edges, lashes and hair.\n\n"
        "Wire after_upscale from the upscaler's output, and before_upscale from the same output that feeds the "
        "upscaler. With detail, fine_detail and broad_detail all at 1 the upscaled picture passes through unchanged."
    )
    CATEGORY = "Luna-Media-Tools"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    OUTPUT_TOOLTIPS = ("The upscaled pictures without the grain the upscaler painted. Goes to Luna-SaveImage or any "
                       "IMAGE input.",)
    SEARCH_ALIASES = ["upscale detail", "upscale grain", "kandinsky", "seedvr2", "pores", "detail bands"]

    # Renamed 2026-12-04 (images -> after_upscale, source_images -> before_upscale); web/luna_upscale_detail.js renames
    # them in older saves. Keep the order: saved links point at slot numbers.
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "after_upscale": ("IMAGE", {
                    "tooltip": "The upscaler's output (Kandinsky Image SR, SeedVR2, ...), or a switch that passes it on."}),
                "before_upscale": ("IMAGE", {
                    "tooltip": "The picture the upscaler got: wire it from the same output that feeds the upscaler's "
                               "image input. Same number of pictures."}),
                "detail": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How much of the upscaler's work is kept. 1 = all of it (after the two settings "
                               "below), 0 = before_upscale simply enlarged."}),
                "fine_detail": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "The finest grain the upscaler paints (pores, Kandinsky's crackle over skin). 0 = taken "
                               "out: the picture's own pores and freckles, enlarged. 1 = kept as the upscaler made it."}),
                "broad_detail": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "The upscaler's changes to light, shading and colour. 1 = kept, 0 = the light of "
                               "before_upscale."}),
            },
        }

    def run(self, after_upscale, before_upscale, detail, fine_detail, broad_detail):
        images, source_images = after_upscale, before_upscale
        if images.shape[0] != source_images.shape[0]:
            raise ValueError(f"{NODE_ID}: {images.shape[0]} pictures in after_upscale but {source_images.shape[0]} in "
                             "before_upscale; wire before_upscale from the same output that feeds the upscaler.")
        factor = upscale_factor(source_images.shape[1:3], images.shape[1:3])
        if (detail, fine_detail, broad_detail) == (1.0, 1.0, 1.0):
            return (images,)
        channels = min(3, images.shape[-1], source_images.shape[-1])
        fine_sigma, broad_sigma = band_sigmas(factor)
        print(f"[{NODE_ID}] x{factor:.2f}, fine below sigma {fine_sigma:.2f} px x{fine_detail:g}, "
              f"broad above sigma {broad_sigma:.2f} px x{broad_detail:g}, detail {detail:g}.")
        device = comfy.model_management.get_torch_device()
        out = images.clone()
        for i in range(images.shape[0]):
            comfy.model_management.throw_exception_if_processing_interrupted()
            up = images[i:i + 1, ..., :channels].movedim(-1, 1).to(device=device, dtype=torch.float32)
            src = source_images[i:i + 1, ..., :channels].movedim(-1, 1).to(device=device, dtype=torch.float32)
            result = restore_detail(src, up, detail, fine_detail, broad_detail, factor)
            out[i, ..., :channels] = result.movedim(1, -1)[0].to(device=out.device, dtype=out.dtype)
            del up, src, result
        return (out,)


NODE_CLASS_MAPPINGS = {NODE_ID: LunaUpscaleDetail}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: NODE_ID}
