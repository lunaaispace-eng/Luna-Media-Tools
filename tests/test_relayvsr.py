"""Luna-RelayVSR and the encoder it shares with Luna-SaveVideo.

The per-window decode must give exactly the frames ComfyUI's native single VSR Decode gives, and the node must
write every frame to the file at the model's size. Runs on the CPU with a tiny RelayVSR Flash decoder of random
weights: no model files, no ComfyUI server.
"""

import os
import sys
import tempfile
import threading
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_registration import load_pack  # noqa: E402

PACK = load_pack()
relay = sys.modules[PACK.__name__ + ".relayvsr_node"]
video_nodes = sys.modules[PACK.__name__ + ".video_nodes"]

from comfy.ldm.wan.model_vsr import RelayFlash, relay_keyframes, relay_latent_size  # noqa: E402


def tiny_decoder(factor=2):
    torch.manual_seed(0)
    decoder = RelayFlash(factor, latent_channels=48, dim=128, depth=2, num_heads=2, kv_groups=1, hidden_dim=128,
                         head_dim=64)
    for parameter in decoder.parameters():
        parameter.data = torch.randn_like(parameter) * 0.05
    return decoder.eval()


class FakeVAE:
    """What comfy.sd.VAE.decode does around the Flash decoder, without the memory management."""

    def __init__(self, decoder):
        self.first_stage_model = decoder
        self.device = torch.device("cpu")
        self.vae_dtype = torch.float32
        self.calls = 0
        self.prepared = 0

    def decode(self, samples, vae_options={}):
        self.calls += 1
        with torch.no_grad():
            return self.first_stage_model.decode(samples, **vae_options).movedim(1, -1)

    def vae_output_dtype(self):
        return torch.float32

    def memory_used_decode(self, shape, dtype):
        return 1

    def prepare_decode(self, shape, memory_required=None):
        self.prepared += 1
        return 1


class FakeModel:
    def __init__(self, latent_stride):
        diffusion_model = type("DM", (), {})()
        diffusion_model.positive_conditioning = torch.zeros(4, 8)
        diffusion_model.latent_stride = latent_stride
        self.model = type("M", (), {})()
        self.model.diffusion_model = diffusion_model


def clip(frames, height=32, width=48):
    torch.manual_seed(frames)
    return torch.rand(frames, height, width, 3)


def latent_for(images, decoder):
    keyframes = relay_keyframes(images.shape[0])
    height, width = relay_latent_size(images.shape[1], images.shape[2], decoder.latent_stride)
    torch.manual_seed(1)
    return torch.randn(1, 48, len(keyframes), height, width)


class WindowTests(unittest.TestCase):
    def test_windows_give_every_frame_once_in_order(self):
        for frames in range(1, 200):
            _, windows = relay.relay_windows(frames)
            out = []
            for index, (first, last) in enumerate(windows):
                span = list(range(first, last + 1))
                out += span if index == 0 else span[1:]
            self.assertEqual(out, list(range(frames)), frames)

    def test_window_decode_equals_native_decode(self):
        decoder = tiny_decoder()
        for frames in (1, 2, 15, 16, 17, 31, 33, 46):
            images = clip(frames)
            samples = latent_for(images, decoder)
            vae = FakeVAE(decoder)
            native = vae.decode(samples, {"lq_images": images, "detail": 1.0})
            native = native.reshape(-1, *native.shape[-3:])
            windowed = torch.cat(list(relay.decode_windows(vae, samples, images, 1.0)))
            self.assertEqual(windowed.shape, native.shape, frames)
            self.assertTrue(torch.equal(windowed, native), f"{frames} frames differ")

    def test_detail_is_passed_through(self):
        decoder = tiny_decoder()
        images = clip(17)
        samples = latent_for(images, decoder)
        vae = FakeVAE(decoder)
        native = vae.decode(samples, {"lq_images": images, "detail": 0.3})
        windowed = torch.cat(list(relay.decode_windows(vae, samples, images, 0.3)))
        self.assertTrue(torch.equal(windowed, native.reshape(-1, *native.shape[-3:])))


class DetailBandTests(unittest.TestCase):
    """fine_detail / broad_detail: the decoder's residual split in three bands at the output size."""

    def test_one_and_one_is_the_residual_itself(self):
        residual = torch.randn(2, 3, 40, 60)
        self.assertIs(relay.split_residual(residual, 1.0, 1.0), residual)

    def test_bands_add_up(self):
        torch.manual_seed(3)
        residual = torch.randn(2, 3, 64, 96)
        low = relay.gaussian_blur(residual, relay.FINE_CUT_PX)
        broadest = relay.gaussian_blur(residual, relay.BROAD_CUT_PX)
        out = relay.split_residual(residual, 0.25, 0.5)
        expected = 0.25 * (residual - low) + (low - broadest) + 0.5 * broadest
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))
        self.assertTrue(torch.allclose(relay.split_residual(residual, 0.0, 1.0), low, atol=1e-6))

    def test_blur_keeps_a_flat_field_and_small_frames(self):
        flat = torch.full((1, 3, 8, 8), 0.7)  # smaller than the kernel: replicate padding
        self.assertTrue(torch.allclose(relay.gaussian_blur(flat, relay.BROAD_CUT_PX), flat, atol=1e-6))

    def test_banded_decode_is_the_split_residual_on_the_bicubic_upscale(self):
        # detail 0 gives the bicubic upscale, detail 1 adds the whole residual (pixels kept inside [0, 1], so the
        # decoder's clamp does not cut them); the banded decode must be bicubic + split(residual) x detail
        decoder = tiny_decoder()
        images = clip(17) * 0.6 + 0.2
        samples = latent_for(images, decoder)
        vae = FakeVAE(decoder)
        full = vae.decode(samples, {"lq_images": images, "detail": 1.0}).reshape(-1, 64, 96, 3)
        base = vae.decode(samples, {"lq_images": images, "detail": 0.0}).reshape(-1, 64, 96, 3)
        self.assertTrue(0.0 < full.min() and full.max() < 1.0)
        residual = (full - base).permute(0, 3, 1, 2)
        for detail in (1.0, 0.6):
            expected = base + (relay.split_residual(residual, 0.0, 0.5) * detail).permute(0, 2, 3, 1)
            undo = relay.install_detail_bands(decoder, 0.0, 0.5)
            try:
                banded = torch.cat(list(relay.decode_windows(vae, samples, images, detail)))
            finally:
                undo()
            self.assertTrue(torch.allclose(banded, expected, atol=1e-5), detail)
        self.assertNotIn("decode_frame", decoder.__dict__)
        native = torch.cat(list(relay.decode_windows(vae, samples, images, 1.0)))
        self.assertTrue(torch.equal(native, full))


class NodeTests(unittest.TestCase):
    def setUp(self):
        import folder_paths

        self.folder_paths = folder_paths
        self.old_output = folder_paths.get_output_directory()
        self.tmp = tempfile.TemporaryDirectory()
        folder_paths.set_output_directory(self.tmp.name)
        self.old_sample = relay.sample_keyframes

    def tearDown(self):
        relay.sample_keyframes = self.old_sample
        self.folder_paths.set_output_directory(self.old_output)
        self.tmp.cleanup()

    def frames_in(self, path):
        from comfy_api.latest import InputImpl

        return InputImpl.VideoFromFile(path).get_components().images

    def test_node_writes_every_frame_at_the_model_size(self):
        decoder = tiny_decoder()
        images = clip(33)
        relay.sample_keyframes = lambda model, imgs, seed, sampler, scheduler: latent_for(imgs, decoder)
        vae = FakeVAE(decoder)
        result = relay.LunaRelayVSR().upscale(
            images, FakeModel(decoder.latent_stride), vae, 24.0, 0, 1.0, "H.264", "MP4", "8-bit", 18,
            "relay_test", "", True, False, False, "Auto", "192k",
        )
        path, video = result["result"]
        self.assertTrue(os.path.isfile(path))
        # an encoder FFmpeg lists but cannot open costs one decoded window before the next one is tried
        self.assertGreaterEqual(vae.prepared, len(relay.relay_windows(33)[1]))
        written = self.frames_in(path)
        self.assertEqual(tuple(written.shape), (33, 64, 96, 3))
        self.assertEqual(result["ui"]["gifs"][0]["filename"], os.path.basename(path))
        self.assertEqual((result["ui"]["gifs"][0]["width"], result["ui"]["gifs"][0]["fps"]), (96, 24.0))
        del video, written

    def test_sampler_and_scheduler_reach_the_keyframe_pass(self):
        decoder = tiny_decoder()
        seen = []
        relay.sample_keyframes = lambda model, imgs, seed, sampler, scheduler: seen.append((sampler, scheduler)) or latent_for(imgs, decoder)
        relay.LunaRelayVSR().upscale(
            clip(16), FakeModel(decoder.latent_stride), FakeVAE(decoder), 24.0, 0, 1.0, "H.264", "MP4", "8-bit", 18,
            "relay_sampler", "", True, False, False, "Auto", "192k", "er_sde", "simple",
        )
        self.assertEqual(seen, [("er_sde", "simple")])

    def test_new_widgets_come_last(self):
        names = list(relay.LunaRelayVSR.INPUT_TYPES()["required"])
        self.assertEqual(names[-3:], ["sampler_name", "scheduler", "windows_ahead"])
        self.assertEqual(relay.LunaRelayVSR.INPUT_TYPES()["required"]["windows_ahead"][1]["default"], 2)
        self.assertIn("er_sde", relay.LunaRelayVSR.INPUT_TYPES()["required"]["sampler_name"][0])

    def test_wrong_model_is_refused(self):
        decoder = tiny_decoder()
        with self.assertRaises(ValueError):
            relay.LunaRelayVSR().upscale(
                clip(3), object(), FakeVAE(decoder), 24.0, 0, 1.0, "H.264", "MP4", "8-bit", 18, "x", "", True,
                False, False, "Auto", "192k",
            )

    def stream_line(self, path):
        """FFmpeg's own description of the file's video stream: codec, pixel format and colour tags."""
        import subprocess

        result = subprocess.run([video_nodes.find_ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True)
        return next(line for line in result.stderr.splitlines() if "Video:" in line)

    def test_hdr_hlg_save_writes_10bit_hevc_with_the_hdr_tags(self):
        # 2026-11-11: an HDR file an HDR screen shows as HDR. H.264 asked for, H.265 written.
        result = video_nodes.SaveVideoSimple().combine(
            clip(9, 64, 64), 24.0, "H.264", "MP4", "8-bit", 18, False, False, "hdr_hlg", True, False,
            color="HDR HLG (BT.2020)",
        )
        _, path, video = result["result"]
        line = self.stream_line(path)
        self.assertIn("hevc", line)
        self.assertIn("yuv420p10le", line)
        self.assertIn("bt2020nc/bt2020/arib-std-b67", line)
        self.assertEqual(result["ui"]["gifs"][0]["bit_depth"], 10)
        self.assertEqual(tuple(self.frames_in(path).shape), (9, 64, 64, 3))
        del video

    def test_relayvsr_hdr_pq_save(self):
        decoder = tiny_decoder()
        relay.sample_keyframes = lambda model, imgs, seed, sampler, scheduler: latent_for(imgs, decoder)
        result = relay.LunaRelayVSR().upscale(
            clip(16), FakeModel(decoder.latent_stride), FakeVAE(decoder), 24.0, 0, 1.0, "H.264", "MP4", "8-bit", 18,
            "relay_pq", "", True, False, False, "Auto", "192k", color="HDR PQ (BT.2020)",
        )
        path, video = result["result"]
        line = self.stream_line(path)
        self.assertIn("hevc", line)
        self.assertIn("bt2020nc/bt2020/smpte2084", line)
        self.assertEqual(tuple(self.frames_in(path).shape), (16, 64, 96, 3))
        del video

    def test_sdr_save_is_bt709(self):
        self.assertIn("-colorspace", video_nodes._color_arguments("SDR"))
        self.assertEqual(video_nodes._selected_bit_depth("H.264", "8-bit", clip(2), "SDR"), 8)
        self.assertEqual(video_nodes._selected_bit_depth("H.264", "8-bit", clip(2), "HDR HLG (BT.2020)"), 10)
        self.assertEqual(video_nodes._hdr_codec("Auto", "Auto"), "H.265 (HEVC)")
        self.assertEqual(video_nodes._hdr_codec("VP9", "WebM"), "AV1")
        self.assertEqual(video_nodes._hdr_codec("AV1", "MP4"), "AV1")
        with self.assertRaises(ValueError):
            video_nodes.SaveVideoSimple().combine(
                clip(3, 64, 64), 24.0, "Auto", "Animated WebP", "Auto", 18, False, False, "hdr_webp", True, False,
                color="HDR HLG (BT.2020)",
            )

    def test_color_widget_comes_last_on_both_nodes(self):
        for node in (relay.LunaRelayVSR, video_nodes.SaveVideoSimple):
            optional = node.INPUT_TYPES()["optional"]
            self.assertEqual(optional["color"][1]["default"], "SDR")
        self.assertEqual(list(video_nodes.SaveVideoSimple.INPUT_TYPES()["optional"])[-1], "color")
        # the detail bands came after color (2026-12-04), so saved workflows keep their widget positions
        optional = relay.LunaRelayVSR.INPUT_TYPES()["optional"]
        self.assertEqual(list(optional)[-3:], ["color", "fine_detail", "broad_detail"])
        self.assertEqual((optional["fine_detail"][1]["default"], optional["broad_detail"][1]["default"]), (1.0, 1.0))

    def test_detail_bands_reach_the_decoder_and_are_removed_after(self):
        decoder = tiny_decoder()
        images = clip(16) * 0.6 + 0.2
        relay.sample_keyframes = lambda model, imgs, seed, sampler, scheduler: latent_for(imgs, decoder)
        seen = []
        original = relay.install_detail_bands

        def spy(dec, fine, broad):
            seen.append((fine, broad))
            undo = original(dec, fine, broad)
            seen.append("decode_frame" in dec.__dict__)
            return undo

        relay.install_detail_bands = spy
        try:
            result = relay.LunaRelayVSR().upscale(
                images, FakeModel(decoder.latent_stride), FakeVAE(decoder), 24.0, 0, 1.0, "H.264", "MP4", "8-bit",
                18, "relay_bands", "", True, False, False, "Auto", "192k", fine_detail=0.0, broad_detail=0.5,
            )
        finally:
            relay.install_detail_bands = original
        self.assertEqual(seen, [(0.0, 0.5), True])
        self.assertNotIn("decode_frame", decoder.__dict__)
        del result

    def test_save_video_still_encodes_after_the_encoder_moved(self):
        images = clip(9, 64, 64)
        result = video_nodes.SaveVideoSimple().combine(
            images, 24.0, "H.264", "MP4", "8-bit", 18, False, False, "save_test", True, False,
        )
        frames, path, video = result["result"]
        self.assertEqual(frames.shape[0], 0)
        self.assertEqual(tuple(self.frames_in(path).shape), (9, 64, 64, 3))
        self.assertTrue(result["ui"]["gifs"])
        del video


class WindowsAheadTests(unittest.TestCase):
    """windows_ahead overlaps the GPU decode with the FFmpeg write; the bytes FFmpeg receives must not change."""

    def setUp(self):
        self.old_sample = relay.sample_keyframes
        self.old_encode = relay.encode_video_file

    def tearDown(self):
        relay.sample_keyframes = self.old_sample
        relay.encode_video_file = self.old_encode

    def fed_bytes(self, windows_ahead, frames=46, retry_after=None, bit_depth="8-bit"):
        """Every byte the node hands the encoder. retry_after = chunks read before a failed encoder gives up."""
        decoder = tiny_decoder()
        relay.sample_keyframes = lambda model, imgs, seed, sampler, scheduler: latent_for(imgs, decoder)
        fed = []

        def fake_encode(frame_chunks, *args, **kwargs):
            if retry_after is not None:
                attempt = frame_chunks()
                for _ in range(retry_after):
                    next(attempt)
                attempt.close()
            fed.append(b"".join(frame_chunks()))
            return {"path": os.path.join(tempfile.gettempdir(), "relay_fake.mp4"), "subfolder": None}

        relay.encode_video_file = fake_encode
        relay.LunaRelayVSR().upscale(
            clip(frames), FakeModel(decoder.latent_stride), FakeVAE(decoder), 24.0, 0, 1.0, "H.264", "MP4",
            bit_depth, 18, "x", "", True, False, False, "Auto", "192k", "euler", "simple", windows_ahead,
        )
        return fed[0]

    def test_device_bytes_equal_the_native_decode_bytes(self):
        # the GPU path (decode into a device buffer, convert there) must hand FFmpeg exactly what
        # VSR Decode's frames through Luna-SaveVideo's converter would
        decoder = tiny_decoder()
        for frames in (1, 2, 16, 17, 33, 46):
            images = clip(frames)
            samples = latent_for(images, decoder)
            for bit_depth in (8, 10):
                native = b"".join(
                    chunk
                    for pixels in relay.decode_windows(FakeVAE(decoder), samples, images, 0.8)
                    for chunk in video_nodes._iter_frame_byte_chunks(pixels, bit_depth, False)
                )
                device = b"".join(
                    bytes(chunk)
                    for _, packed in relay.decode_windows_to_bytes(FakeVAE(decoder), samples, images, 0.8, bit_depth)
                    for chunk in relay.byte_chunks(packed)
                )
                self.assertEqual(device, native, (frames, bit_depth))

    def test_same_bytes_at_any_depth(self):
        serial = self.fed_bytes(0)
        self.assertEqual(len(serial), 46 * 64 * 96 * 3)
        for depth in (1, 2, 8):
            self.assertEqual(self.fed_bytes(depth), serial, depth)
        self.assertEqual(self.fed_bytes(2, bit_depth="10-bit"), self.fed_bytes(0, bit_depth="10-bit"))

    def test_failed_encoder_restarts_from_the_first_frame(self):
        self.assertEqual(self.fed_bytes(2, retry_after=1), self.fed_bytes(0))
        self.assertFalse([t for t in threading.enumerate() if t.name == "luna-relayvsr-decode"])

    def test_error_in_the_decode_thread_reaches_the_node(self):
        def produce():
            yield 1
            raise RuntimeError("decode failed")

        got = []
        with self.assertRaisesRegex(RuntimeError, "decode failed"):
            for item in relay.run_ahead(produce, 2):
                got.append(item)
        self.assertEqual(got, [1])

    def test_closing_stops_the_decode_thread(self):
        made = []

        def produce():
            for index in range(100):
                made.append(index)
                yield index

        pipeline = relay.run_ahead(produce, 2)
        self.assertEqual(next(pipeline), 0)
        pipeline.close()
        self.assertFalse([t for t in threading.enumerate() if t.name == "luna-relayvsr-decode"])
        self.assertLessEqual(len(made), 5)

    def test_decode_thread_runs_in_inference_mode(self):
        def produce():
            yield torch.is_inference_mode_enabled()

        self.assertEqual(list(relay.run_ahead(produce, 1)), [True])


class ColorAutoTests(unittest.TestCase):
    """color Auto follows RTX Video HDR before the node; a bypassed one is not in the prompt ComfyUI runs."""

    def graph(self, rtx_space=None, through_watermark=True):
        prompt = {
            "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["8", 0]}},
            "11": {"class_type": "DLSS5EnhanceImages", "inputs": {"images": ["10", 0], "settings": ["12", 0]}},
            "30": {"class_type": "Luna-RelayVSR", "inputs": {}},
        }
        last = "11"
        if rtx_space is not None:
            prompt["20"] = {"class_type": "RTXTrueHDR", "inputs": {"images": ["11", 0], "output_colorspace": rtx_space}}
            last = "20"
        if through_watermark:
            prompt["21"] = {"class_type": "Luna-Watermark", "inputs": {"images": [last, 0]}}
            last = "21"
        prompt["30"]["inputs"]["images"] = [last, 0]
        return prompt

    def test_follows_rtx_video_hdr(self):
        self.assertEqual(relay.color_from_graph(self.graph("HDR"), "30")[0], "HDR HLG (BT.2020)")
        self.assertEqual(relay.color_from_graph(self.graph("HDR PQ"), "30")[0], "HDR PQ (BT.2020)")
        self.assertEqual(relay.color_from_graph(self.graph("HDR", through_watermark=False), 30)[0], "HDR HLG (BT.2020)")

    def test_bypassed_or_absent_is_sdr(self):
        self.assertEqual(relay.color_from_graph(self.graph(None), "30")[0], "SDR")
        self.assertEqual(relay.color_from_graph(None, "30")[0], "SDR")
        self.assertEqual(relay.color_from_graph(self.graph("HDR"), None)[0], "SDR")

    def test_a_loop_in_the_graph_ends(self):
        prompt = {"1": {"class_type": "X", "inputs": {"images": ["2", 0]}},
                  "2": {"class_type": "Y", "inputs": {"images": ["1", 0]}},
                  "30": {"class_type": "Luna-RelayVSR", "inputs": {"images": ["1", 0]}}}
        self.assertEqual(relay.color_from_graph(prompt, "30")[0], "SDR")

    def test_auto_is_last_and_reaches_the_encoder(self):
        options = relay.LunaRelayVSR.INPUT_TYPES()["optional"]["color"][0]
        self.assertEqual(options[-1], relay.COLOR_AUTO)
        self.assertEqual(options[:-1], list(video_nodes.COLOR_OPTIONS))
        self.assertEqual(relay.LunaRelayVSR.INPUT_TYPES()["hidden"]["unique_id"], "UNIQUE_ID")
        decoder = tiny_decoder()
        old_sample, old_encode = relay.sample_keyframes, relay.encode_video_file
        seen = []
        try:
            relay.sample_keyframes = lambda model, imgs, seed, sampler, scheduler: latent_for(imgs, decoder)

            def fake_encode(frame_chunks, *args, **kwargs):
                seen.append((args[6], kwargs["color"]))  # selected_bit_depth, color
                return {"path": os.path.join(tempfile.gettempdir(), "relay_fake.mp4"), "subfolder": None}

            relay.encode_video_file = fake_encode
            for space, expected, depth in (("HDR", "HDR HLG (BT.2020)", 10), (None, "SDR", 8)):
                relay.LunaRelayVSR().upscale(
                    clip(2), FakeModel(decoder.latent_stride), FakeVAE(decoder), 24.0, 0, 1.0, "H.264", "MP4",
                    "8-bit", 18, "x", "", True, False, False, "Auto", "192k", "euler", "simple", 2,
                    prompt=self.graph(space), color=relay.COLOR_AUTO, unique_id="30",
                )
                self.assertEqual(seen[-1], (depth, expected))
        finally:
            relay.sample_keyframes, relay.encode_video_file = old_sample, old_encode


class BitDepthTests(unittest.TestCase):
    """detect_bit_depth samples before it converts, so a long 4K batch costs no copy of itself."""

    def old_detect(self, images):
        values = images.detach().to(device="cpu", dtype=torch.float32).flatten()
        if values.numel() > 250_000:
            values = values[:: max(1, values.numel() // 250_000)]
        values = values.clamp(0, 1)
        error_8 = torch.mean(torch.abs(values * 255 - torch.round(values * 255)))
        error_10 = torch.mean(torch.abs(values * 1023 - torch.round(values * 1023)))
        return 10 if error_10 < error_8 * 0.8 else 8

    def test_same_answer_as_before(self):
        torch.manual_seed(3)
        eight = torch.round(torch.rand(40, 64, 96, 3) * 255) / 255
        ten = torch.round(torch.rand(40, 64, 96, 3) * 1023) / 1023
        for images in (eight, ten, eight.half(), ten.to(torch.bfloat16), torch.rand(3, 8, 8, 3)):
            self.assertEqual(video_nodes.detect_bit_depth(images), self.old_detect(images))

    def test_huge_fp16_batch_is_not_copied(self):
        # expand() gives a 4K fp16 batch of 1076 frames (about 54 GB) that takes no memory; converting it whole would.
        frame = (torch.round(torch.rand(1, 2176, 3840, 3) * 1023) / 1023).half()
        images = frame.expand(1076, -1, -1, -1)
        self.assertEqual(video_nodes.detect_bit_depth(images), 10)
        self.assertEqual(video_nodes.detect_bit_depth(images[:2].contiguous()), 10)

    def test_empty_and_integer_batches(self):
        self.assertEqual(video_nodes.detect_bit_depth(torch.zeros(0, 4, 4, 3)), 8)
        self.assertEqual(video_nodes.detect_bit_depth(torch.zeros(2, 4, 4, 3, dtype=torch.uint8)), 8)
        self.assertEqual(video_nodes.detect_bit_depth(torch.zeros(2, 4, 4, 3, dtype=torch.int16)), 10)


if __name__ == "__main__":
    unittest.main()
