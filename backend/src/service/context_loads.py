"""Shared context loads for async request handlers.

A context load reads knowledge_base.json from storage, builds the catalog and
restores the call graph, which takes seconds for a large repository. An async handler must
not do that on the event loop. It also should not hold a worker thread only to wait
for a load that another request already started.

``ensure_context_loaded`` runs the load in one of ``MAX_CONCURRENT_LOADS`` load
threads. Concurrent callers for one space await the same load on the loop, so they
hold no thread while they wait. The loads do not use the default executor, so they
do not take its threads from the other blocking calls of the process.

``CodeKBService._load_context`` also takes one lock per space. That lock serves the
callers that already run in a thread: a pipeline job, ``get_space``, and a read that
runs after ``ensure_context_loaded`` returned. Such a read makes the version check of
its space, and it loads the space again when the version changed or the space was
evicted. A caller of this kind holds its thread while it waits, and its load does not
count against the limit.
"""

import asyncio
import contextvars
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Protocol

from .errors import SpaceNotFoundError

logger = logging.getLogger(__name__)


class ContextService(Protocol):
    """What this module needs from ``CodeKBService``."""

    def context_is_loaded(self, space_id: str) -> bool: ...

    def load_context(self, space_id: str) -> None: ...


# A load holds the GIL for much of its time: it parses JSON, builds the catalog and
# restores the call graph. More loads at one time delay the other requests of the process,
# and the loads finish only a little sooner (issue #59 has the measurement). The cost
# of the limit: a load for one more space waits for a free load thread.
MAX_CONCURRENT_LOADS = 2

_load_threads = ThreadPoolExecutor(
    max_workers=MAX_CONCURRENT_LOADS, thread_name_prefix="codekb-context-load"
)
# The loads that wait or run, by space. Read and written under the lock, from any thread.
_in_flight: dict[str, Future] = {}
_in_flight_lock = threading.Lock()


def _load(service: ContextService, space_id: str, asked: float) -> None:
    started = time.perf_counter()
    level, outcome = logging.INFO, "is not in memory"
    try:
        service.load_context(space_id)
        outcome = "is in memory"
    except Exception as error:
        outcome = f"is not in memory ({error!r})"
        if not isinstance(error, SpaceNotFoundError):
            level = logging.WARNING  # with no caller left, this is the only record
        raise
    finally:
        # ``load_context`` also returns when a different thread loaded the space.
        logger.log(
            level,
            f"Context of space {space_id!r} {outcome}: waited {started - asked:.2f}s for a "
            f"load thread, then {time.perf_counter() - started:.2f}s for load_context",
        )


def _forget_load(space_id: str) -> None:
    """Drop a finished load, so the next request for the space starts a new one."""
    with _in_flight_lock:
        _in_flight.pop(space_id, None)


def _shared_load(service: ContextService, space_id: str) -> Future:
    """The load of the space that waits or runs, or a new one."""
    with _in_flight_lock:
        load = _in_flight.get(space_id)
        if load is not None:
            return load
        load = _load_threads.submit(
            contextvars.copy_context().run, _load, service, space_id, time.perf_counter()
        )
        _in_flight[space_id] = load
    # Outside the lock: the callback takes the lock, and it runs immediately when the
    # load is already done.
    load.add_done_callback(lambda _: _forget_load(space_id))
    return load


async def ensure_context_loaded(service: ContextService, space_id: str) -> None:
    """Make sure the context of a space is in memory, without a load on the event loop.

    Returns immediately when the context is in memory. Otherwise it awaits the one load
    of that space, which runs with the context variables of its first caller. A caller
    that is cancelled stops waiting. The load goes on, also while it waits for a load
    thread, so the other callers and later requests get the context. A load that fails
    raises in each waiting caller and caches nothing, so the next request tries again.

    Call this after the authorization gate, so a request without READ on the space
    cannot start a load.
    """
    if service.context_is_loaded(space_id):
        return
    load = asyncio.wrap_future(_shared_load(service, space_id))
    # A caller that is cancelled does not retrieve the error of a failed load. Retrieve
    # it here, so asyncio does not log it as never retrieved.
    load.add_done_callback(lambda done: done.cancelled() or done.exception())
    # asyncio.wait does not cancel the load when its caller is cancelled. A plain
    # ``await load`` cancels it, also for the other callers.
    await asyncio.wait([load])
    load.result()  # raises the error of a failed load
