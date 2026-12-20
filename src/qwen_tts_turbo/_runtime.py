"""Per-adapter execution state. The caller retains ownership of all weights."""
from contextlib import contextmanager, ExitStack
from copy import copy
from functools import wraps

from ._errors import Unsupported
from ._guard import check_model, fingerprint
from ._predictor import Predictor
from ._preview import Decoder, check_cancel
from ._talker import MainReplay


def _shell(module):
    # torch.nn.Module keeps child references in a mutable dictionary. Separate
    # that dictionary before substituting any children. Parameters stay shared.
    clone = copy(module)
    clone._modules = module._modules.copy()
    return clone


def _private_sdk(sdk):
    clone = copy(sdk)
    clone.model = _shell(sdk.model)
    source = sdk.model.talker
    talker = _shell(source)
    clone.model.talker = talker
    talker.model = _shell(source.model)
    talker.code_predictor = _shell(source.code_predictor)
    return clone


@contextmanager
def _method(owner, name, method):
    # Only used on private shells. Restore descriptor lookup even on cancellation.
    if name in vars(owner):
        raise Unsupported("custom_method")
    setattr(owner, name, method)
    try:
        yield
    finally:
        delattr(owner, name)


class Runtime:
    def __init__(self, sdk):
        self.torch = check_model(sdk)
        self.signature = fingerprint(self.torch, sdk)
        self.client = _private_sdk(sdk)
        talker = self.client.model.talker
        self.talker = MainReplay(self.torch, talker.model)
        self.predictor = Predictor(self.torch, talker.code_predictor)
        self.decoder = Decoder(self.torch, self.client.model.speech_tokenizer.model.decoder)

    def validate(self, sdk):
        if self.torch.cuda.is_current_stream_capturing():
            return "outer_capture"
        if self.signature != fingerprint(self.torch, sdk):
            raise Unsupported("model_changed")
        if self.torch.cuda.current_stream() != self.torch.cuda.default_stream():
            return "custom_stream"
        if self.torch.is_autocast_enabled("cuda"):
            return "autocast"
        return None

    def snapshot(self):
        return self.torch.random.get_rng_state(), self.torch.cuda.get_rng_state()

    def restore(self, state):
        self.torch.random.set_rng_state(state[0])
        self.torch.cuda.set_rng_state(state[1])

    def run(self, args, kwargs, delivery):
        self.talker.replayed = 0
        talker = self.client.model.talker
        forward = talker.forward
        prompt = self.client._prompt_items_to_voice_clone_prompt

        @wraps(forward)
        def watched(*a, **kw):
            check_cancel(delivery.event)
            result = forward(*a, **kw)
            check_cancel(delivery.event)
            if delivery.callback is not None and self.talker.validated and self.predictor.graph is not None:
                delivery.step(result, self.decoder)
            return result

        def reference(items):
            values = prompt(items)
            delivery.ref = items[0].ref_code
            return values

        with self.torch.inference_mode():
            try:
                with ExitStack() as stack:
                    stack.enter_context(_method(talker.code_predictor, "generate", self.predictor.generate))
                    stack.enter_context(_method(talker.model, "forward", self.talker.forward))
                    if delivery.callback is not None or delivery.event is not None:
                        stack.enter_context(_method(talker, "forward", watched))
                    if delivery.callback is not None:
                        stack.enter_context(_method(self.client, "_prompt_items_to_voice_clone_prompt", reference))
                    result = self.client.generate_voice_clone(*args, **kwargs)
                    delivery.replayed = self.talker.replayed
                    if self.decoder.failed and delivery.callback is not None:
                        delivery.reason = "decoder"
                    return result
            finally:
                talker.rope_deltas = None
                delivery.ref = None
                delivery.codes.clear()
                self.talker.clear()
                self.decoder.clear()
