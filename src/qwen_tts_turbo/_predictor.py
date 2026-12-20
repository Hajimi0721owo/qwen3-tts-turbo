"""Replay one frame's 15 residual predictions with the SDK sampling order."""
from types import SimpleNamespace

from ._errors import GraphError

_OPTIONS = dict(max_new_tokens=15, do_sample=True, top_p=1.0, top_k=50,
                temperature=0.9, output_hidden_states=True, return_dict_in_generate=True)


def _frame(torch, predictor, x):
    # One unpadded sample. SDPA applies causal attention for the initial pair;
    # each subsequent query sees exactly the prefix in this frame's fresh KV cache.
    tokens = []
    cache = None
    for step in range(15):
        out = predictor(
            inputs_embeds=x if not step else None,
            input_ids=tokens[-1] if step else None,
            attention_mask={"full_attention": None},
            past_key_values=cache, use_cache=True,
            generation_steps=step, return_dict=True,
        )
        cache = out.past_key_values
        # Mirror the pinned Transformers temperature, top-k (including ties)
        # and multinomial sampler without changing CUDA RNG consumption.
        logits = out.logits[:, -1, :].float() / 0.9
        cutoff = torch.topk(logits, 50).values[:, -1:]
        scores = logits.masked_fill(logits < cutoff, -float("inf"))
        tokens.append(torch.multinomial(scores.softmax(-1), num_samples=1))
    return torch.cat(tokens, dim=1)


class _Replay:
    def __init__(self, torch, predictor, x):
        self.x = x.clone()
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _frame(torch, predictor, self.x)
            _frame(torch, predictor, self.x)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.y = _frame(torch, predictor, self.x)

    def __call__(self, x):
        self.x.copy_(x)
        try:
            self.graph.replay()
            return self.y.clone()
        finally:
            self.x.zero_()
            self.y.zero_()


class Predictor:
    def __init__(self, torch, predictor):
        self.torch = torch
        self.module = predictor
        self.original = predictor.generate
        self.graph = None

    def generate(self, *args, **kwargs):
        torch = self.torch
        options = kwargs.copy()
        x = options.pop("inputs_embeds", None)
        if (args or options != _OPTIONS or x is None or x.shape != (1, 2, 1024)
                or x.dtype != torch.bfloat16 or not x.is_cuda or self.module.training):
            raise GraphError("predictor_inputs")
        if self.graph is not None:
            try:
                return SimpleNamespace(sequences=self.graph(x))
            except (RuntimeError, MemoryError, ValueError) as error:
                raise GraphError("predictor_replay") from error

        # Validate against the real sampler, including its effect on the next draw.
        before = torch.cuda.get_rng_state(x.device)
        reference = self.original(*args, **kwargs)
        after = torch.cuda.get_rng_state(x.device)
        try:
            candidate = _Replay(torch, self.module, x)
            torch.cuda.set_rng_state(before, x.device)
            trial = candidate(x)
            if not torch.equal(trial, reference.sequences):
                raise GraphError("residual_mismatch")
            if not torch.equal(torch.cuda.get_rng_state(x.device), after):
                raise GraphError("rng_mismatch")
            self.graph = candidate
        except (AttributeError, RuntimeError, TypeError, ValueError, IndexError, MemoryError) as error:
            raise GraphError("predictor_capture") from error
        finally:
            torch.cuda.set_rng_state(after, x.device)
        return reference
