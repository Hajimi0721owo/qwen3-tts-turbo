"""Public control signals and internal graph failures."""


class BusyError(RuntimeError):
    """The adapter is in use. Retry after the current call returns."""


class GenerationCancelled(InterruptedError):
    """The caller's cancellation event was set."""


class Unsupported(Exception):
    """Eligibility check failed before starting generation."""


class GraphError(Exception):
    """Discard the fast path and retry with the original SDK."""


class ContextLimit(GraphError):
    """Retry only this request with the SDK's dynamic cache."""
