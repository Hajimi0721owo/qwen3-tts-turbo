"""Synthetic samples only. No audio files, SDK, network or CUDA required."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock
from threading import Event

import numpy as np

from qwen_tts_turbo import accelerate, GenerationCancelled
from qwen_tts_turbo._preview import Delivery, Window


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.parts = []
        self.event = Event()
        self.sink = Delivery(lambda x, sr: self.parts.append(x), self.event)
        self.sink.ref = NS(shape=(85, 16))
        self.decoder = Mock(failed=False)
        self.decoder.decode.side_effect = lambda ref, codes, n: np.full(n * Window.samples, .1, dtype="f")
        self.wave = np.full(40 * Window.samples, .2, dtype="f")
        self.full = ([self.wave], 24000)

    def run_frames(self, count):
        for _ in range(count):
            self.sink.step(NS(hidden_states=(None, object())), self.decoder)

    def test_full_wave_and_player_buffers_are_independent(self):
        self.run_frames(30)
        self.assertIs(self.sink.finish(self.full), self.full)
        self.assertEqual(self.sink.mode, "stream")
        self.assertEqual(len(np.concatenate(self.parts)), len(self.wave))
        for part in self.parts:
            part.fill(0)
        np.testing.assert_equal(self.wave, np.full_like(self.wave, .2))

    def test_fallback_on_short_reference(self):
        self.sink.ref = NS(shape=(38, 16))
        self.run_frames(40)
        self.sink.finish(self.full)
        self.assertEqual(self.sink.reason, "short_reference")
        self.assertEqual(self.sink.mode, "full")
        self.decoder.decode.assert_not_called()
        np.testing.assert_array_equal(self.parts[0], self.wave)

    def test_decoder_failure_uses_only_the_unsent_tail(self):
        self.run_frames(12)
        self.decoder.decode.side_effect = RuntimeError("decoder")
        self.run_frames(12)
        self.assertTrue(self.decoder.failed)
        self.assertIs(self.sink.finish(self.full), self.full)
        self.assertEqual(self.sink.mode, "partial")
        self.assertEqual(len(self.parts), 2)
        np.testing.assert_array_equal(self.parts[1], self.wave[12 * Window.samples:])

    def test_cancel_prevents_tail(self):
        self.run_frames(12)
        self.event.set()
        with self.assertRaises(GenerationCancelled):
            self.sink.finish(self.full)
        self.assertEqual(len(self.parts), 1)

    def test_callback_errors_are_not_decoder_failures(self):
        self.sink.callback = Mock(side_effect=RuntimeError("consumer"))
        with self.assertRaisesRegex(RuntimeError, "consumer"):
            self.run_frames(12)
        self.assertFalse(self.decoder.failed)

    def test_unsupported_models_deliver_one_copy(self):
        sdk = Mock()
        sdk.generate_voice_clone.return_value = self.full
        turbo = accelerate(sdk)
        result = turbo.preview_voice_clone("text", on_chunk=self.sink.callback)
        self.assertIs(result, self.full)
        self.assertEqual(turbo.status()["last_preview"], "full")
        self.assertEqual(turbo.status()["chunks"], 1)
        self.assertFalse(np.shares_memory(self.wave, self.parts[0]))
        sdk.generate_voice_clone.assert_called_once_with("text")

    def test_cancelling_inside_callback_does_not_leave_a_pending_status(self):
        sdk = Mock()
        sdk.generate_voice_clone.return_value = self.full
        turbo = accelerate(sdk)
        with self.assertRaises(GenerationCancelled):
            turbo.preview_voice_clone("text", on_chunk=lambda *_: self.event.set(), cancel_event=self.event)
        self.assertEqual(turbo.status()["last_call"], "cancelled")
        self.assertEqual(turbo.status()["last_preview"], "partial")
        self.assertFalse(turbo.status()["busy"])
