"""Static KV with length-exact, unpadded SDPA between projection graphs.

For each prefix length one attention graph serves all 28 layers. Prefill,
conditioning, main-code sampling and stopping remain in the SDK.
"""
from ._errors import ContextLimit, GraphError


class MainReplay:
    capacity = 512
    # Every captured length retains a private CUDA allocator pool. Bound
    # graph count and size on a 6 GiB laptop. Other lengths still use the
    # same unpadded attention, dispatched directly between projection graphs.
    attention_limit = 64
    attention_max_length = 160

    def __init__(self, torch, core):
        from qwen_tts.core.models.modeling_qwen3_tts import apply_multimodal_rotary_pos_emb
        self.rotate = apply_multimodal_rotary_pos_emb
        self.core = core
        self.torch = torch
        self.original = core.forward
        self.blocks = []
        self.attentions = {}
        self.validated = False
        self.n = 0
        self.replayed = 0

    def _block(self, index):
        # Complete the previous layer, then prepare Q/K/V for the next one.
        if index:
            layer = self.core.layers[index - 1]
            projected = layer.self_attn.o_proj(self.o.transpose(1, 2).reshape(1, 1, -1))
            h = self.x + projected
            self.x.copy_(h + layer.mlp(layer.post_attention_layernorm(h)))
        else:
            cos, sin = self.core.rotary_emb(self.x, self.ids)
            self.cos.copy_(cos)
            self.sin.copy_(sin)
        if index == len(self.core.layers):
            self.out.copy_(self.core.norm(self.x))
            return
        layer = self.core.layers[index]
        attn = layer.self_attn
        h = layer.input_layernorm(self.x)

        def project(linear):
            return linear(h).view(1, 1, -1, attn.head_dim).transpose(1, 2)

        q, k = self.rotate(
            attn.q_norm(project(attn.q_proj)), attn.k_norm(project(attn.k_proj)),
            self.cos, self.sin, attn.rope_scaling["mrope_section"], attn.rope_scaling["interleaved"],
        )
        self.q.copy_(q)
        self.keys[index].index_copy_(2, self.pos, k)
        self.values[index].index_copy_(2, self.pos, project(attn.v_proj))
        self.key_buf.copy_(self.keys[index])
        self.value_buf.copy_(self.values[index])

    def _attention(self, n):
        # Masked fixed-capacity SDPA dispatches a different kernel on SM86.
        # Slice to exactly n and retain the unmasked GQA route of this SDK.
        self.o.copy_(self.torch.nn.functional.scaled_dot_product_attention(
            self.q, self.key_buf[:, :, :n], self.value_buf[:, :, :n],
            enable_gqa=True, scale=self.scale,
        ))

    def _capture(self, x):
        t = self.torch
        self.x = x.new_zeros((1, 1, 1024))
        self.out = t.zeros_like(self.x)
        self.pos = t.zeros(1, device=x.device, dtype=t.long)
        self.ids = t.zeros((3, 1, 1), device=x.device, dtype=t.long)
        self.cos, self.sin = self.core.rotary_emb(self.x, self.ids)
        self.scale = self.core.layers[0].self_attn.scaling
        self.q = x.new_zeros((1, 16, 1, 128))
        self.o = t.zeros_like(self.q)
        self.keys = x.new_zeros((28, 1, 8, self.capacity, 128))
        self.values = t.zeros_like(self.keys)
        self.key_buf = t.zeros_like(self.keys[0])
        self.value_buf = t.zeros_like(self.values[0])
        self.buffers = (self.x, self.out, self.pos, self.ids, self.cos, self.sin,
                        self.q, self.o, self.keys, self.values, self.key_buf, self.value_buf)
        self.stream = t.cuda.Stream(device=x.device)
        self.stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(self.stream):
            for i in range(29):
                self._block(i)
            self._attention(16)
        self.stream.synchronize()
        for i in range(29):
            graph = t.cuda.CUDAGraph()
            with t.cuda.graph(graph, stream=self.stream):
                self._block(i)
            self.blocks.append(graph)

    def _step(self, x, ids, pos):
        self.x.copy_(x)
        self.ids.copy_(ids)
        self.pos.copy_(pos)
        self.n += 1
        if (self.n not in self.attentions and self.n <= self.attention_max_length
                and len(self.attentions) < self.attention_limit):
            graph = self.torch.cuda.CUDAGraph()
            with self.torch.cuda.graph(graph, stream=self.stream):
                self._attention(self.n)
            self.attentions[self.n] = graph
        attention = self.attentions.get(self.n)
        for block in self.blocks[:-1]:
            block.replay()
            if attention is None:
                self._attention(self.n)
            else:
                attention.replay()
        self.blocks[-1].replay()
        return self.out.clone()

    def _prefill(self, x, mask, result):
        self.n = 0
        n = x.shape[1]
        if (x.shape != (1, n, 1024) or not x.is_cuda or x.dtype != self.torch.bfloat16
                or n >= self.capacity or mask is None or mask.shape != (1, n)
                or not bool(mask.eq(1).all()) or result.past_key_values.get_seq_length() != n):
            raise ContextLimit("unsupported_prefix")
        if not self.blocks:
            self._capture(x)
        cache = result.past_key_values
        if len(cache.layers) != 28:
            raise GraphError("kv_layer_count")
        for i, layer in enumerate(cache.layers):
            self.keys[i, :, :, :n].copy_(layer.keys)
            self.values[i, :, :, :n].copy_(layer.values)
        self.n = n

    def forward(self, *args, **kw):
        from transformers.modeling_outputs import BaseModelOutputWithPast
        x = kw.get("inputs_embeds")
        if x is None or x.shape[1] != 1 or not self.n:
            result = self.original(*args, **kw)
            if x is not None and x.shape[1] > 1:
                try:
                    self._prefill(x, kw.get("attention_mask"), result)
                except (ValueError, TypeError, AttributeError, IndexError, RuntimeError, MemoryError) as error:
                    raise GraphError("prefill") from error
            return result
        if self.n >= self.capacity:
            raise ContextLimit("context_limit")
        try:
            mask = kw["attention_mask"]
            if (mask.shape != (1, self.n + 1)
                    or x.shape != (1, 1, 1024) or kw["cache_position"].numel() != 1):
                raise GraphError("invalid_context")
            z = self._step(x, kw["position_ids"], kw["cache_position"])
            if not self.validated:
                reference = self.original(*args, **kw)
                t = self.torch
                comparisons = [z.eq(reference.last_hidden_state).all()]
                for i, layer in enumerate(reference.past_key_values.layers):
                    comparisons.extend((self.keys[i, :, :, :self.n].eq(layer.keys).all(),
                                        self.values[i, :, :, :self.n].eq(layer.values).all()))
                if not bool(t.stack(comparisons).all()):
                    raise GraphError("hidden_or_kv_mismatch")
                self.validated = True
                return reference
            # The adapter owns incremental KV. The pinned Qwen wrapper
            # consumes only hidden_states[-1] and supplies explicit positions.
            self.replayed += 1
            return BaseModelOutputWithPast(last_hidden_state=z,
                                           past_key_values=kw["past_key_values"], hidden_states=(z,))
        except (KeyError, ValueError, TypeError, AttributeError, IndexError, RuntimeError, MemoryError) as error:
            raise GraphError("decode") from error

    def clear(self):
        self.n = 0
        with self.torch.inference_mode():
            for value in getattr(self, "buffers", ()):
                value.zero_()
