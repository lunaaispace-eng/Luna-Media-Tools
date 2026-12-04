"""Detail bands: split what an upscaler adds to a bicubic enlargement into fine, middle and broad parts.

Pure torch, no ComfyUI imports. Used by Luna-RelayVSR (its decoder's residual, cuts in output pixels) and
Luna-UpscaleDetail (any image upscaler's residual, cuts scaled to the source pixel).

A cut is the sigma of a Gaussian blur: the part of the residual the blur removes is the band below the cut.
"""

import torch
import torch.nn.functional as F

FINE_CUT_PX = 3.0  # Luna-RelayVSR's cuts, sigmas in output pixels (lab 2026-12-04, measured on H3 2 MP to 4K)
BROAD_CUT_PX = 8.0


def gaussian_blur(x, sigma):
    """Separable Gaussian blur of (N, C, H, W), reflect padded (replicate when the frame is smaller than the kernel)."""
    radius = max(1, int(round(3 * sigma)))
    kernel = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (kernel / sigma) ** 2)
    kernel = (kernel / kernel.sum()).to(x.dtype)
    n, c, h, w = x.shape
    mode = "reflect" if radius < h and radius < w else "replicate"
    y = F.pad(x.reshape(n * c, 1, h, w), (radius, radius, radius, radius), mode=mode)
    y = F.conv2d(y, kernel.view(1, 1, 1, -1))
    y = F.conv2d(y, kernel.view(1, 1, -1, 1))
    return y.reshape(n, c, h, w)


def split_residual(residual, fine, broad, fine_sigma=FINE_CUT_PX, broad_sigma=BROAD_CUT_PX):
    """The residual (N, C, H, W) with its band below `fine_sigma` scaled by `fine` and its band above `broad_sigma`
    scaled by `broad`; the band between is kept. 1 and 1 return it unchanged."""
    if fine == 1.0 and broad == 1.0:
        return residual
    low = gaussian_blur(residual, fine_sigma)
    out = low + fine * (residual - low)
    if broad != 1.0:
        out = out + (broad - 1.0) * gaussian_blur(residual, broad_sigma)
    return out
