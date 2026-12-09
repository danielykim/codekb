"""``ensure_context_loaded`` shares one load per space and limits concurrent loads.

The service is a stand-in that records each load and its thread, so the tests need
no S3. A test that needs a load in a known state makes the service hold its loads.
The test waits for that state, and then lets the loads finish. Each test uses its
own space names, because the process has one table of loads.
"""

import asyncio
import contextvars
import gc
import logging
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from src.service import context_loads
from src.service.context_loads import MAX_CONCURRENT_LOADS, ensure_context_loaded
from src.service.errors import SpaceNotFoundError


class LoadingService:
    """Stand-in for CodeKBService: after a load, the space is in memory."""

    def __init__(self, hold_loads=False, first_load_fails_with=None):
        self.in_memory = set()
        self.loads = []
        self.threads = set()  # the names of the threads that ran a load
        self.running = 0
        self.max_loads_at_one_time = 0
        self._first_load_fails_with = first_load_fails_with
        self._lock = threading.Lock()
        self._loads_can_finish = threading.Event()
        if not hold_loads:
            self._loads_can_finish.set()

    def let_loads_finish(self):
        self._loads_can_finish.set()

    def context_is_loaded(self, space_id):
        return space_id in self.in_memory

    def load_context(self, space_id):
        with self._lock:
            self.loads.append(space_id)
            self.threads.add(threading.current_thread().name.rsplit("_", 1)[0])
            self.running += 1
            self.max_loads_at_one_time = max(self.max_loads_at_one_time, self.running)
            error, self._first_load_fails_with = self._first_load_fails_with, None
        assert self._loads_can_finish.wait(timeout=10), "the test did not let the load finish"
        with self._lock:
            self.running -= 1
            if error is None:
                self.in_memory.add(space_id)
        if error is not None:
            raise error


async def _until(condition):
    """Wait until ``condition()`` is true."""
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.005)


def _start(service, spaces):
    """Start one caller for each space. The callers run at the next ``await``."""
    return [asyncio.create_task(ensure_context_loaded(service, space)) for space in spaces]


def test_space_in_memory_starts_no_load():
    service = LoadingService()
    service.in_memory.add("in-memory")

    asyncio.run(ensure_context_loaded(service, "in-memory"))

    assert service.loads == []


def test_callers_of_one_space_share_one_load_in_a_load_thread(caplog):
    space = "shared\nspace"  # the line break must not start a new line in the log
    service = LoadingService(hold_loads=True)

    async def go():
        callers = _start(service, [space] * 8)
        await _until(lambda: service.running)  # all callers wait, and the load runs
        service.let_loads_finish()
        await asyncio.gather(*callers)

    with caplog.at_level(logging.INFO, logger="src.service.context_loads"):
        asyncio.run(go())

    assert service.loads == [space]
    assert service.threads == {"codekb-context-load"}  # not the loop, not the default executor
    (record,) = caplog.records
    assert re.fullmatch(
        r"Context of space 'shared\\nspace' is in memory: waited \d+\.\d\ds for a load "
        r"thread, then \d+\.\d\ds for load_context",
        record.getMessage(),
    )


def test_callers_on_two_event_loops_share_one_load():
    service = LoadingService(hold_loads=True)
    waiting = [threading.Event(), threading.Event()]

    async def caller(is_waiting):
        (call,) = _start(service, ["two-loops"])
        await asyncio.sleep(0)  # the call now waits for the load
        is_waiting.set()
        await call

    with ThreadPoolExecutor(2) as threads:  # one event loop in each thread
        callers = [threads.submit(asyncio.run, caller(event)) for event in waiting]
        assert all(event.wait(timeout=10) for event in waiting)
        service.let_loads_finish()
        results = [caller.result(timeout=10) for caller in callers]

    assert results == [None, None]  # the two callers returned
    assert service.loads == ["two-loops"]


def test_loads_of_different_spaces_stay_within_the_limit():
    spaces = [f"limit-{i}" for i in range(MAX_CONCURRENT_LOADS + 3)]
    service = LoadingService(hold_loads=True)

    async def go():
        callers = _start(service, spaces)
        await _until(lambda: service.running == MAX_CONCURRENT_LOADS)
        service.let_loads_finish()
        await asyncio.gather(*callers)

    asyncio.run(go())

    assert sorted(service.loads) == spaces
    assert service.max_loads_at_one_time == MAX_CONCURRENT_LOADS


def test_cancelled_caller_does_not_stop_a_load_that_waits_for_a_thread():
    busy_spaces = [f"busy-{i}" for i in range(MAX_CONCURRENT_LOADS)]
    service = LoadingService(hold_loads=True)

    async def go():
        busy = _start(service, busy_spaces)
        await _until(lambda: service.running == MAX_CONCURRENT_LOADS)  # every thread is in use
        first, second = _start(service, ["queued", "queued"])
        await asyncio.sleep(0)  # the two callers now wait for a load that has no thread
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        service.let_loads_finish()
        await second
        await asyncio.gather(*busy)

    asyncio.run(go())

    assert service.loads.count("queued") == 1
    assert service.context_is_loaded("queued")


def test_running_load_goes_on_when_all_its_callers_are_cancelled():
    service = LoadingService(hold_loads=True)

    async def go():
        (caller,) = _start(service, ["abandoned"])
        await _until(lambda: service.running)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        service.let_loads_finish()
        await ensure_context_loaded(service, "abandoned")  # a later request

    asyncio.run(go())

    assert service.loads == ["abandoned"]  # the later request got the load that went on
    assert service.context_is_loaded("abandoned")


def test_failed_load_raises_in_each_caller_and_the_next_call_loads_again(caplog):
    service = LoadingService(hold_loads=True, first_load_fails_with=SpaceNotFoundError("failing"))

    async def go():
        callers = _start(service, ["failing"] * 3)
        await _until(lambda: service.running)
        service.let_loads_finish()
        errors = await asyncio.gather(*callers, return_exceptions=True)
        await ensure_context_loaded(service, "failing")
        return errors

    with caplog.at_level(logging.INFO):
        errors = asyncio.run(go())

    assert [type(error) for error in errors] == [SpaceNotFoundError] * 3
    # One line for each load. A space that does not exist is not an error of the load.
    assert [(r.levelname, r.getMessage().split(": waited")[0]) for r in caplog.records] == [
        (
            "INFO",
            "Context of space 'failing' is not in memory "
            "(SpaceNotFoundError('Space not found: failing'))",
        ),
        ("INFO", "Context of space 'failing' is in memory"),
    ]
    assert service.loads == ["failing", "failing"]
    assert service.context_is_loaded("failing")


def test_failed_load_with_a_cancelled_caller_logs_one_warning(caplog):
    service = LoadingService(hold_loads=True, first_load_fails_with=RuntimeError("storage is down"))

    async def go():
        cancelled, waiting = _start(service, ["failing-unseen"] * 2)
        await _until(lambda: service.running)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        service.let_loads_finish()
        with pytest.raises(RuntimeError):
            await waiting  # the caller that waits gets the error of the load

    with caplog.at_level(logging.WARNING):
        asyncio.run(go())
        gc.collect()  # asyncio logs an exception that no code retrieved at this point

    # The load reports its error one time. asyncio has nothing to report.
    assert [(r.name, r.levelname, r.getMessage().split(": waited")[0]) for r in caplog.records] == [
        (
            "src.service.context_loads",
            "WARNING",
            "Context of space 'failing-unseen' is not in memory (RuntimeError('storage is down'))",
        )
    ]


def test_load_that_ends_before_its_callback_is_added_does_not_block_the_caller(monkeypatch):
    class LoadsAtOnce:
        """Stand-in for the load threads: the load is done when ``submit`` returns."""

        def submit(self, load, *args):
            done = Future()
            done.set_result(load(*args))
            return done

    monkeypatch.setattr(context_loads, "_load_threads", LoadsAtOnce())
    # A table of its own: a caller that blocks must not keep the lock of the other tests.
    monkeypatch.setattr(context_loads, "_in_flight", {})
    monkeypatch.setattr(context_loads, "_in_flight_lock", threading.Lock())
    service = LoadingService()
    call = ensure_context_loaded(service, "done-at-once")

    # In a thread of its own: a callback that takes the lock of the table under that
    # lock blocks this caller forever.
    caller = threading.Thread(target=asyncio.run, args=(call,), daemon=True)
    caller.start()
    caller.join(timeout=10)

    assert not caller.is_alive()
    assert service.loads == ["done-at-once"]


def test_load_runs_with_the_context_variables_of_its_first_caller():
    request_id = contextvars.ContextVar("request_id", default=None)
    service = LoadingService(hold_loads=True)
    seen = []
    load = service.load_context

    def load_context(space_id):
        seen.append(request_id.get())
        load(space_id)

    service.load_context = load_context

    async def caller(name):
        request_id.set(name)
        await ensure_context_loaded(service, "context-variables")

    async def go():
        callers = [asyncio.create_task(caller(name)) for name in ("first", "second")]
        await _until(lambda: service.running)
        service.let_loads_finish()
        await asyncio.gather(*callers)

    asyncio.run(go())

    assert seen == ["first"]


def test_space_that_is_not_in_memory_any_more_loads_again():
    service = LoadingService()

    async def go():
        await ensure_context_loaded(service, "evicted")
        service.in_memory.discard("evicted")
        await ensure_context_loaded(service, "evicted")

    asyncio.run(go())

    assert service.loads == ["evicted", "evicted"]
