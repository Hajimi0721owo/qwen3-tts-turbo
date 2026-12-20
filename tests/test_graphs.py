"""Graph validation and cleanup without torch."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from qwen_tts_turbo import _predictor
from qwen_tts_turbo._errors import GraphError
from qwen_tts_turbo._runtime import _method, _private_sdk


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.torch = Mock(bfloat16="bf16")
        self.torch.equal.side_effect = lambda a, b: a == b
        self.torch.cuda.get_rng_state.side_effect = ["before", "after", "after"]
        values = NS(shape=(1, 2, 1024), dtype="bf16", device="cuda:0", is_cuda=True)
        self.args = dict(_predictor._OPTIONS, inputs_embeds=values)
        self.predictor = Mock(training=False)
        self.predictor.generate.return_value = NS(sequences="sdk")
        self.adapter = _predictor.Predictor(self.torch, self.predictor)

    @patch.object(_predictor, "_Replay")
    def test_first_call_returns_sdk_result_and_replays_only_after_validation(self, build):
        build.return_value.side_effect = ["sdk", "replay"]
        self.assertIs(self.adapter.generate(**self.args), self.predictor.generate.return_value)
        self.assertEqual(self.adapter.generate(**self.args).sequences, "replay")
        self.predictor.generate.assert_called_once()
        self.torch.cuda.set_rng_state.assert_called_with("after", "cuda:0")

    @patch.object(_predictor, "_Replay")
    def test_wrong_codes_fail_closed(self, build):
        build.return_value.return_value = "different"
        with self.assertRaisesRegex(GraphError, "residual_mismatch"):
            self.adapter.generate(**self.args)
        self.assertIsNone(self.adapter.graph)
        self.torch.cuda.set_rng_state.assert_called_with("after", "cuda:0")

    @patch.object(_predictor, "_Replay")
    def test_wrong_random_state_fails_closed(self, build):
        build.return_value.return_value = "sdk"
        self.torch.cuda.get_rng_state.side_effect = ["before", "after", "diverged"]
        with self.assertRaisesRegex(GraphError, "rng_mismatch"):
            self.adapter.generate(**self.args)
        self.assertIsNone(self.adapter.graph)
        self.torch.cuda.set_rng_state.assert_called_with("after", "cuda:0")

    def test_replay_error_is_marked_for_full_retry(self):
        self.adapter.graph = Mock(side_effect=RuntimeError("replay"))
        with self.assertRaisesRegex(GraphError, "predictor_replay"):
            self.adapter.generate(**self.args)
        self.predictor.generate.assert_not_called()

    def test_failed_replay_still_clears_buffers(self):
        replay = _predictor._Replay.__new__(_predictor._Replay)
        replay.x, replay.y, replay.graph = Mock(), Mock(), Mock()
        replay.graph.replay.side_effect = RuntimeError("replay")
        with self.assertRaisesRegex(RuntimeError, "replay"):
            replay(object())
        replay.x.zero_.assert_called_once()
        replay.y.zero_.assert_called_once()


class Shell:
    """Small stand-in for nn.Module child storage."""
    def __init__(self, **modules):
        self._modules = modules

    def __getattr__(self, key):
        children = vars(self).get("_modules", {})
        if key in children:
            return children[key]
        raise AttributeError(key)

    def __setattr__(self, key, value):
        if key in vars(self).get("_modules", {}):
            self._modules[key] = value
        else:
            object.__setattr__(self, key, value)

    def forward(self):
        return "sdk"


class ShellTests(unittest.TestCase):
    def test_private_shells_share_only_weights_and_leave_original_methods_alone(self):
        layer = object()
        original = Shell(model=Shell(layer=layer), code_predictor=Shell())
        sdk = NS(model=Shell(talker=original))
        clone = _private_sdk(sdk)
        self.assertIsNot(clone.model, sdk.model)
        self.assertIsNot(clone.model.talker, original)
        self.assertIsNot(clone.model.talker.code_predictor, original.code_predictor)
        core = clone.model.talker.model
        self.assertIsNot(core, original.model)
        self.assertIs(core.layer, layer)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with _method(core, "forward", lambda: "fast"):
                self.assertEqual(core.forward(), "fast")
                self.assertEqual(original.model.forward(), "sdk")
                raise RuntimeError("interrupted")
        self.assertFalse("forward" in vars(core))
        self.assertEqual(core.forward(), "sdk")
