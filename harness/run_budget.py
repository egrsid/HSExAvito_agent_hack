"""An absolute deadline shared by the subprocesses and API calls of a search round."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic


_deadline: ContextVar[float | None] = ContextVar("harness_round_deadline", default=None)


@contextmanager
def within(deadline: float | None):
    parent = _deadline.get()
    if parent is not None:
        deadline = parent if deadline is None else min(parent, deadline)
    token = _deadline.set(deadline)
    try:
        yield
    finally:
        _deadline.reset(token)


def remaining(limit: float) -> float:
    deadline = _deadline.get()
    return limit if deadline is None else max(0.0, min(limit, deadline - monotonic()))
