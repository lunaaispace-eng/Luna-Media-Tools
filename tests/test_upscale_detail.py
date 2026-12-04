"""Luna-UpscaleDetail: an upscaler's residual over the bicubic enlargement, scaled in three bands set by the source pixel.

No model files, no ComfyUI server: synthetic pictures.
"""

import math
import os
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_registration import load_pack  # noqa: E402

PACK = load_pack()
node_module = sys.modules[PACK.__name__ + ".upscale_detail"]
bands = sys.modules[PACK.__name__ + ".detail_bands"]
NODE = node_module.LunaUpscaleDetail()


def picture(seed, h=48, w=64, channels=3):
    """A smooth random picture, [1, H, W, C], kept inside 0.15..0.85 so nothing added in a test clips."""
    torch.manual_seed(seed)
    small = 0.15 + 0.7 * torch.rand(1, channels, h // 8, w // 8)
    return F.interpolate(small, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1).movedim(1, -1)


def enlarged(source, factor):
    nchw = source.movedim(-1, 1)
    size = (round(source.shape[1] * factor), round(source.shape[2] * factor))
    return F.interpolate(nchw, size=size, mode="bicubic", align_corners=False).clamp(0, 1).movedim(1, -1)


def run(images, source, detail=1.0, fine=0.0, broad=1.0):
    return NODE.run(images, source, detail, fine, broad)[0]


class FactorTests(unittest.TestCase):
    def test_factor_from_sizes(self):
        self.assertEqual(node_module.upscale_factor((100, 150), (200, 300)), 2.0)
        self.assertAlmostEqual(node_module.upscale_factor((1664, 1248), (3328, 2496)), 2.0)
        self.assertAlmostEqual(node_module.upscale_factor((100, 100), (150, 151)), 1.505)

    def test_other_aspect_is_refused(self):
        with self.assertRaisesRegex(ValueError, "is not before_upscale"):
            node_module.upscale_factor((100, 100), (200, 260))

    def test_smaller_is_refused(self):
        with self.assertRaisesRegex(ValueError, "smaller"):
            node_module.upscale_factor((200, 200), (100, 100))

    def test_cuts_follow_the_source_pixel(self):
        fwhm = 2 * math.sqrt(2 * math.log(2))
        fine, broad = node_module.band_sigmas(2.0)
        self.assertAlmostEqual(fine, 3.0 / fwhm)
        self.assertAlmostEqual(broad, 8.0 / fwhm)
        self.assertEqual(node_module.band_sigmas(4.0), (2 * fine, 2 * broad))


class NodeTests(unittest.TestCase):
    def test_all_ones_pass_the_upscale_through(self):
        source = picture(1)
        upscaled = enlarged(source, 2) + 0.01
        self.assertIs(run(upscaled, source, 1.0, 1.0, 1.0), upscaled)

    def test_the_result_is_the_banded_residual_on_the_bicubic_enlargement(self):
        source = picture(2)
        torch.manual_seed(5)
        upscaled = (enlarged(source, 2) + 0.05 * torch.randn(1, 96, 128, 3)).clamp(0, 1)
        out = run(upscaled, source, 0.8, 0.25, 0.5)
        base = enlarged(source, 2).movedim(-1, 1)
        fine, broad = node_module.band_sigmas(2.0)
        residual = upscaled.movedim(-1, 1) - base
        expected = (base + 0.8 * bands.split_residual(residual, 0.25, 0.5, fine, broad)).clamp(0, 1).movedim(1, -1)
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))

    def test_fine_zero_takes_out_invented_grain_and_keeps_a_wider_sharpening(self):
        source = picture(3)
        base = enlarged(source, 2)
        y, x = torch.meshgrid(torch.arange(96), torch.arange(128), indexing="ij")
        grain = 0.04 * ((x + y) % 2 * 2 - 1).float()[None, :, :, None]  # a 2 px checker: nothing the source had
        ridge = 0.08 * torch.exp(-((x - 64).float() ** 2) / (2 * 6.0 ** 2))[None, :, :, None]  # 6 px wide
        out = run((base + grain + ridge).clamp(0, 1), source)
        kept = out - base
        self.assertLess((kept - ridge).abs().max().item(), 0.01)  # the grain is gone, the ridge is there
        self.assertGreater(kept[0, 48, 64, 0].item(), 0.06)

    def test_broad_zero_keeps_the_source_light(self):
        source = picture(4)
        brighter = (enlarged(source, 2) + 0.1).clamp(0, 1)
        out = run(brighter, source, 1.0, 1.0, 0.0)
        inner = (slice(None), slice(12, -12), slice(12, -12))
        self.assertLess((out - enlarged(source, 2))[inner].abs().max().item(), 0.005)

    def test_detail_zero_is_the_bicubic_enlargement(self):
        source = picture(5)
        torch.manual_seed(6)
        upscaled = (enlarged(source, 2) + 0.05 * torch.randn(1, 96, 128, 3)).clamp(0, 1)
        self.assertTrue(torch.allclose(run(upscaled, source, 0.0, 0.5, 0.5), enlarged(source, 2), atol=1e-6))

    def test_a_batch_and_an_odd_factor(self):
        source = torch.cat([picture(7, 40, 60), picture(8, 40, 60)])
        upscaled = enlarged(source, 1.5)
        out = run(upscaled, source)
        self.assertEqual(out.shape, upscaled.shape)
        self.assertLess((out - upscaled).abs().max().item(), 1e-4)  # nothing added, nothing taken

    def test_an_alpha_channel_passes_through(self):
        source = picture(9, channels=4)
        upscaled = enlarged(source, 2)
        upscaled[..., 3] = 0.25
        out = run(upscaled, source)
        self.assertTrue(torch.equal(out[..., 3], upscaled[..., 3]))

    def test_counts_must_match(self):
        with self.assertRaisesRegex(ValueError, "in before_upscale"):
            run(enlarged(picture(10), 2).repeat(2, 1, 1, 1), picture(10))

    def test_the_inputs_are_not_changed(self):
        source = picture(11)
        upscaled = (enlarged(source, 2) + 0.03).clamp(0, 1)
        before = upscaled.clone()
        run(upscaled, source)
        self.assertTrue(torch.equal(upscaled, before))


if __name__ == "__main__":
    unittest.main()
