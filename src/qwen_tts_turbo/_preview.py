"""Optional approximate audio. The SDK always decodes the complete result too."""
from collections import deque

from ._errors import GenerationCancelled


class Window:
    frames = 90
    samples = 1920

    def __init__(self, torch, decoder):
        if decoder.total_upsample != self.samples:
            raise ValueError("Unsupported codec stride")
        self.codes = torch.zeros(1, 16, self.frames, dtype=torch.long, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            decoder(self.codes)
            decoder(self.codes)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.wave = decoder(self.codes).float().reshape(-1)

    def decode(self, codes, n):
        import numpy as np
        self.codes[0].copy_(codes[-self.frames:].T)
        self.graph.replay()
        x = self.wave[-n * self.samples:].cpu().numpy()
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite preview")
        return x.copy()

    def clear(self):
        self.codes.zero_()
        self.wave.zero_()


def check_cancel(event):
    if event is not None and event.is_set():
        raise GenerationCancelled("Generation cancelled")


class Decoder:
    """Only allocate decoder graph storage when a preview actually requests it."""

    def __init__(self, torch, module):
        self.torch = torch
        self.module = module
        self.window = None
        self.failed = False

    def decode(self, ref, codes, count):
        if self.window is None:
            self.window = Window(self.torch, self.module)
        block = self.torch.cat([ref[-Window.frames:], *codes], dim=0)
        return self.window.decode(block, count)

    def clear(self):
        if self.window is not None:
            self.window.clear()
            if self.failed:
                self.window = None


class Delivery:
    """One request owns all reference codes and never emits a prefix twice."""

    def __init__(self, callback, event):
        self.callback = callback
        self.event = event
        self.codes = deque(maxlen=Window.frames)
        self.ref = None
        self.next_frame = 12
        self.sizes = iter((2, 4, 6, 10, 14))
        self.frames = self.sent = self.chunks = 0
        self.replayed = 0
        self.stopped = False
        self.mode = "off" if callback is None else "pending"
        self.reason = ""

    def emit(self, samples, rate):
        check_cancel(self.event)
        self.callback(samples, rate)
        self.chunks += 1
        check_cancel(self.event)

    def step(self, output, decoder):
        if self.stopped or decoder.failed:
            return
        try:
            ids = output.hidden_states[-1]
            if ids is None:
                return
            self.frames += 1
            self.codes.append(ids)
            if self.frames < self.next_frame:
                return
            if self.ref is None or self.frames + self.ref.shape[0] < Window.frames:
                if self.frames >= 32:
                    self.reason = "short_reference"
                    self.stopped = True
                return
            chunk = decoder.decode(self.ref, self.codes, self.frames - self.sent)
        except (ValueError, RuntimeError, TypeError, AttributeError, IndexError, OSError, MemoryError):
            decoder.failed = True
            self.reason = "decoder"
            return
        # Application exceptions must propagate, never trigger a second synthesis.
        self.emit(chunk, 24000)
        self.sent = self.frames
        self.mode = "stream"
        self.next_frame = self.frames + next(self.sizes, 16)

    def finish(self, result):
        check_cancel(self.event)
        if self.callback is None:
            return result
        waves, rate = result
        if len(waves) != 1:
            raise ValueError("Preview requires one utterance")
        offset = self.sent * Window.samples
        if not self.sent:
            self.mode = "full"
        elif offset > len(waves[0]) or rate != 24000:
            self.mode = "partial"
            self.reason = "incompatible_tail"
            return result
        elif self.reason:
            self.mode = "partial"
        if len(waves[0]) > offset:
            import numpy as np
            self.emit(np.array(waves[0][offset:], dtype=np.float32, copy=True), rate)
        return result
