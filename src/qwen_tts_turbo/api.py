"""An explicit wrapper, never a process-wide patch."""
from contextlib import contextmanager
from threading import Lock

from ._errors import BusyError, ContextLimit, GenerationCancelled, GraphError, Unsupported
from ._guard import request_reason
from ._preview import Delivery, check_cancel
from ._runtime import Runtime

# Graph capture and sampling share a GPU and a default generator. Fail fast on
# overlapping accelerated calls, including recursive calls from a chunk callback.
_CUDA = Lock()
_PROBE_ERRORS = (ImportError, AttributeError, TypeError, ValueError, RuntimeError,
                 KeyError, IndexError, OSError, MemoryError)


class TurboModel:
    """Wrap a loaded SDK object. Call disable() to release graphs and recover it."""

    def __init__(self, model):
        self._sdk = model
        self._lock = Lock()
        self._runtime = None
        self._mode = "unsupported"
        self._reason = ""
        self._last = dict(last_call="none", last_reason="", last_preview="off", chunks=0, replayed_frames=0)
        try:
            self._runtime = Runtime(model)
            self._mode = "pending"
        except Unsupported as error:
            self._reason = str(error)
        except _PROBE_ERRORS:
            self._reason = "incompatible_sdk"

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._sdk, name)

    def __reduce__(self):
        raise TypeError("Call accelerate() inside the process that owns the model")

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise BusyError("This adapter is already in use")
        try:
            gpu = self._runtime is not None
            if gpu and not _CUDA.acquire(blocking=False):
                raise BusyError("Another accelerated call is in progress")
            try:
                yield
            finally:
                if gpu:
                    _CUDA.release()
        finally:
            self._lock.release()

    def status(self):
        """Return a JSON-friendly snapshot. No prompt, audio or local paths."""
        rt = self._runtime
        predictor = talker = preview = self._mode
        if rt is not None:
            predictor = "active" if rt.predictor.graph is not None else "pending"
            talker = "active" if rt.talker.validated else "pending"
            preview = "fallback" if rt.decoder.failed else ("ready" if rt.decoder.window else "idle")
        return dict(enabled=rt is not None, reason=self._reason, busy=self._lock.locked(),
                    predictor=predictor, talker=talker, preview=preview, **self._last)

    def _release(self, mode, reason):
        self._runtime = None
        self._mode = mode
        self._reason = reason

    def disable(self):
        """Drop graph references and return the exact original SDK object."""
        with self._exclusive():
            self._release("off", "disabled")
            return self._sdk

    def create_voice_clone_prompt(self, *args, **kwargs):
        with self._exclusive():
            return self._sdk.create_voice_clone_prompt(*args, **kwargs)

    def generate_voice_clone(self, *args, cancel_event=None, **kwargs):
        """Keep SDK input and output conventions. Optionally check a threading.Event."""
        return self._call(args, kwargs, Delivery(None, cancel_event))

    def preview_voice_clone(self, *args, on_chunk, cancel_event=None, **kwargs):
        """Send (mono float32 samples, sample_rate) to on_chunk and return full SDK audio."""
        if not callable(on_chunk):
            raise TypeError("on_chunk must be callable")
        if not isinstance(args[0] if args else kwargs.get("text"), str):
            raise ValueError("Preview requires one text string")
        return self._call(args, kwargs, Delivery(on_chunk, cancel_event))

    def _run(self, args, kwargs, delivery):
        check_cancel(delivery.event)
        reason = self._reason
        if self._runtime is not None:
            reason = request_reason(args, kwargs, self._sdk.generate_defaults)
            if not reason:
                try:
                    reason = self._runtime.validate(self._sdk)
                except Unsupported as error:
                    reason = str(error)
                    self._release("unsupported", reason)
                except _PROBE_ERRORS:
                    reason = "model_changed"
                    self._release("unsupported", reason)
            if not reason:
                state = self._runtime.snapshot()
                try:
                    result = self._runtime.run(args, kwargs, delivery)
                    return result, "cuda_graph" if delivery.replayed else "validation", ""
                except GraphError as error:
                    self._runtime.restore(state)
                    reason = str(error)
                    if not isinstance(error, ContextLimit):
                        self._release("fallback", reason)
                    if delivery.callback is not None:
                        delivery.reason = reason
        # Outside the exception scope so failed capture frames can be released.
        # SDK, callback and cancellation exceptions are never treated as graph errors.
        check_cancel(delivery.event)
        return self._sdk.generate_voice_clone(*args, **kwargs), "sdk", reason

    def _call(self, args, kwargs, delivery):
        with self._exclusive():
            try:
                result, path, reason = self._run(args, kwargs, delivery)
                output = delivery.finish(result)
            except Exception as error:
                cancelled = isinstance(error, GenerationCancelled)
                self._last = dict(last_call="cancelled" if cancelled else "error",
                                  last_reason="cancelled" if cancelled else "call_failed",
                                  last_preview="partial" if delivery.chunks else "off",
                                  chunks=delivery.chunks, replayed_frames=0)
                raise
            self._last = dict(last_call=path, last_reason=reason or delivery.reason,
                              last_preview=delivery.mode, chunks=delivery.chunks,
                              replayed_frames=delivery.replayed)
            return output


def accelerate(model):
    """Return an idempotent adapter. Unsupported inputs delegate to the same SDK."""
    return model if isinstance(model, TurboModel) else TurboModel(model)
