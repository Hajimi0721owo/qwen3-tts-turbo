"""Run against the installed wheel, with no device, weights or network."""
import json
import threading
import unittest
from unittest.mock import Mock, patch

from qwen_tts_turbo import BusyError, GenerationCancelled, accelerate
from qwen_tts_turbo._errors import ContextLimit, GraphError


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.sdk = Mock(generate_defaults={})
        self.args = dict(text="test", ref_audio="local.wav", ref_text="authorized")
        self.turbo = accelerate(self.sdk)

    def runtime(self):
        with patch("qwen_tts_turbo.api.Runtime") as build:
            self.turbo = accelerate(self.sdk)
            rt = build.return_value
        rt.validate.return_value = None
        rt.decoder.failed = False
        rt.decoder.window = None
        rt.talker.validated = True
        return rt

    def test_passthrough_is_lazy_and_idempotent(self):
        self.assertFalse(self.turbo.status()["enabled"])
        self.assertIs(accelerate(self.turbo), self.turbo)
        self.assertIs(self.turbo.processor, self.sdk.processor)
        answer = self.turbo.generate_voice_clone(**self.args)
        self.assertIs(answer, self.sdk.generate_voice_clone.return_value)
        self.sdk.generate_voice_clone.assert_called_once_with(**self.args)
        self.assertEqual(self.turbo.status()["last_call"], "sdk")
        self.assertNotIn("authorized", json.dumps(self.turbo.status()))
        self.assertIs(self.turbo.disable(), self.sdk)
        self.assertEqual(self.turbo.status()["talker"], "off")

    def test_unsupported_options_skip_both_graphs(self):
        rt = self.runtime()
        self.turbo.generate_voice_clone(**self.args, temperature=0.73)
        self.sdk.generate_voice_clone.assert_called_once_with(**self.args, temperature=0.73)
        rt.run.assert_not_called()
        self.assertEqual(self.turbo.status()["last_reason"], "sampling")
        self.assertTrue(self.turbo.status()["enabled"])

    def test_context_limit_is_local(self):
        rt = self.runtime()
        rt.run.side_effect = ContextLimit("context_limit")
        self.turbo.generate_voice_clone(**self.args)
        rt.restore.assert_called_once_with(rt.snapshot.return_value)
        self.sdk.generate_voice_clone.assert_called_once()
        self.assertTrue(self.turbo.status()["enabled"])
        self.assertEqual(self.turbo.status()["last_reason"], "context_limit")

    def test_graph_error_retries_once_and_stays_off(self):
        rt = self.runtime()
        rt.run.side_effect = GraphError("decode")
        self.turbo.generate_voice_clone(**self.args)
        rt.restore.assert_called_once_with(rt.snapshot.return_value)
        self.sdk.generate_voice_clone.assert_called_once()
        self.assertFalse(self.turbo.status()["enabled"])
        self.assertEqual(self.turbo.status()["talker"], "fallback")
        self.turbo.generate_voice_clone(**self.args)
        rt.run.assert_called_once()

    def test_no_retry_on_unrelated_errors(self):
        rt = self.runtime()
        rt.run.side_effect = RuntimeError("SDK failed")
        with self.assertRaisesRegex(RuntimeError, "SDK failed"):
            self.turbo.generate_voice_clone(**self.args)
        self.sdk.generate_voice_clone.assert_not_called()
        rt.restore.assert_not_called()
        self.assertFalse(self.turbo.status()["busy"])
        self.assertIs(self.turbo.disable(), self.sdk)

    def test_pre_cancel_and_preview_contract(self):
        event = threading.Event()
        event.set()
        with self.assertRaises(GenerationCancelled):
            self.turbo.generate_voice_clone(**self.args, cancel_event=event)
        self.assertEqual(self.turbo.status()["last_call"], "cancelled")
        with self.assertRaises(ValueError):
            self.turbo.preview_voice_clone(["one", "two"], on_chunk=Mock())
        with self.assertRaises(TypeError):
            self.turbo.preview_voice_clone(**self.args, on_chunk=None)
        self.sdk.generate_voice_clone.assert_not_called()

    def test_no_deadlock_when_generation_is_busy(self):
        entered, release = threading.Event(), threading.Event()

        def wait(**kwargs):
            entered.set()
            release.wait(timeout=5)

        self.sdk.generate_voice_clone.side_effect = wait
        worker = threading.Thread(target=self.turbo.generate_voice_clone, kwargs=self.args)
        worker.start()
        try:
            self.assertTrue(entered.wait(timeout=5))
            self.assertTrue(self.turbo.status()["busy"])
            for fn in (self.turbo.generate_voice_clone, self.turbo.disable, self.turbo.create_voice_clone_prompt):
                with self.assertRaises(BusyError):
                    fn()
        finally:
            release.set()
            worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        self.assertFalse(self.turbo.status()["busy"])

    def test_nested_gpu_adapters_cannot_share_the_generator(self):
        rt = self.runtime()
        first = self.turbo
        self.runtime()

        def overlap(*_):
            with self.assertRaises(BusyError):
                self.turbo.generate_voice_clone(**self.args)
            return ("ok", 24000)

        rt.run.side_effect = overlap
        self.assertEqual(first.generate_voice_clone(**self.args), ("ok", 24000))
        self.assertFalse(self.turbo.status()["busy"])
        self.turbo.generate_voice_clone(**self.args)
