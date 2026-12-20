"""Pure-Python checks for SDK pass-through and compact eligibility decisions."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from qwen_tts_turbo._guard import check_model, request_reason
from qwen_tts_turbo._errors import Unsupported


class RequestTests(unittest.TestCase):
    def setUp(self):
        item = NS(ref_code=NS(shape=(80, 16)), icl_mode=True, x_vector_only_mode=False, ref_text="words")
        self.request = dict(text="hello", language="English", voice_clone_prompt=[item])

    def test_recognized_requests(self):
        self.assertIsNone(request_reason((), self.request, {}))
        self.assertIsNone(request_reason(("hi", "English", "example.wav", "words"), {}, {}))
        self.assertIsNone(request_reason((), dict(self.request, max_new_tokens=144), {}))

    def test_unsupported_arguments_are_identified(self):
        for options, reason in [
            ({"text": ["two", "lines"]}, "batch_or_input"),
            ({"voice_clone_prompt": []}, "prompt"),
            ({"voice_clone_prompt": {}}, "prompt"),
            ({"non_streaming_mode": True}, "input_mode"),
            ({"x_vector_only_mode": True}, "x_vector"),
            ({"subtalker_temperature": 0.2}, "sampling"),
            ({"do_sample": False}, "sampling"),
            ({"num_beams": 2}, "options"),
            ({"max_new_tokens": 0}, "token_limit"),
        ]:
            with self.subTest(options=options):
                self.assertEqual(request_reason((), {**self.request, **options}, {}), reason)
        self.assertEqual(request_reason((), self.request, {"top_p": 0.7}), "sampling")
        self.assertEqual(request_reason(("duplicate",), self.request, {}), "options")

    @patch("qwen_tts_turbo._guard.sys.platform", "win32")
    @patch("qwen_tts_turbo._guard.platform.machine", return_value="AMD64")
    @patch("qwen_tts_turbo._guard.metadata.version")
    def test_reject_other_devices_versions_and_models(self, version, _):
        wrapper = type("Qwen3TTSModel", (), {"__module__": "qwen_tts.inference.qwen3_tts_model"})
        sdk = wrapper()
        sdk.device = NS(type="cpu")
        with self.assertRaisesRegex(Unsupported, "device"):
            check_model(sdk)
        sdk.device.type = "cuda"
        sdk.model = NS(tts_model_type="base", tts_model_size="1b7", tokenizer_type="qwen3_tts_tokenizer_12hz")
        with self.assertRaisesRegex(Unsupported, "model"):
            check_model(sdk)
        sdk.model.tts_model_size = "0b6"
        version.return_value = "other"
        with self.assertRaisesRegex(Unsupported, "sdk_version"):
            check_model(sdk)
        version.side_effect = {"qwen-tts": "0.1.1", "transformers": "4.57.3"}.get
        torch = Mock(__version__="2.10.0+cu128")
        torch.cuda.device_count.return_value = 1
        torch.cuda.get_device_capability.return_value = (8, 9)
        with patch.dict("sys.modules", {"torch": torch}), self.assertRaisesRegex(Unsupported, "gpu"):
            check_model(sdk)
