"""CPU regression tests for StreamVGGT geometry history. No checkpoints required."""

import unittest
from unittest.mock import patch

import torch

from qwen_vl.model.geometry_encoders import GeometryEncoderConfig, StreamVGGTEncoder, StreamVGGTKVCache
from qwen_vl.model.streamvggt.models.aggregator import Aggregator


class StreamVGGTCacheTest(unittest.TestCase):
    def setUp(self):
        # Exercise the real attention and RoPE code with a small patch embedding.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = torch.nn.Module()
            model.aggregator = Aggregator(
                img_size=28, patch_embed="conv", embed_dim=32, num_heads=4, depth=3
            )
            self.frames = torch.rand(5, 3, 28, 42)
        with patch("qwen_vl.model.streamvggt.models.streamvggt.StreamVGGT", return_value=model):
            self.encoder = StreamVGGTEncoder(GeometryEncoderConfig(encoder_type="streamvggt")).eval()

    def test_prefill_and_updates_match_full_causal_encoding(self):
        patches, camera_and_patches = self.encoder.encode(self.frames)
        cache = StreamVGGTKVCache()
        for start, end in [(0, 3), (3, 4), (4, 5)]:
            actual, combined = self.encoder.encode(self.frames[start:end], cache=cache)
            torch.testing.assert_close(actual, patches[start:end], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(combined, camera_and_patches[start:end], atol=1e-5, rtol=1e-5)
            self.assertEqual(cache.num_frames, end)
            self.assertEqual(len(cache.past_key_values), self.encoder.streamvggt.aggregator.depth)
            for key, value in cache.past_key_values:
                self.assertEqual(key.shape[2], end)
                self.assertEqual(value.shape[2], end)

    def test_default_path_and_separate_requests(self):
        aggregator = self.encoder.streamvggt.aggregator
        with patch.object(aggregator, "forward", wraps=aggregator.forward) as forward:
            self.encoder.encode(self.frames)
            forward.assert_called_once()
            torch.testing.assert_close(forward.call_args.args[0], self.frames[None])
            self.assertEqual(forward.call_args.kwargs, {})

        first, second = StreamVGGTKVCache(), StreamVGGTKVCache()
        self.encoder.encode(self.frames[:3], cache=first)
        standalone = self.encoder.encode(self.frames[3:4])
        fresh = self.encoder.encode(self.frames[3:4], cache=second)
        continued = self.encoder.encode(self.frames[3:4], cache=first)
        torch.testing.assert_close(fresh, standalone)
        self.assertFalse(torch.allclose(continued[1], standalone[1]))
        self.assertEqual((first.num_frames, second.num_frames), (4, 1))

    def test_invalid_stream_is_rejected_before_updating_cache(self):
        cache = StreamVGGTKVCache()
        self.encoder.encode(self.frames[:1], cache=cache)
        with self.assertRaisesRegex(ValueError, "frame size"):
            self.encoder.encode(self.frames[1:2].transpose(-1, -2), cache=cache)
        self.encoder.reference_frame = "last"
        with self.assertRaisesRegex(ValueError, "reference_frame"):
            self.encoder.encode(self.frames[1:2], cache=cache)
        self.assertEqual(cache.num_frames, 1)
