"""The query routes and the query, space and flow MCP tools must not block the event loop.

A stand-in service records each call with its arguments and the thread that made
it. Each handler runs on a single loop: a route through ASGI, a tool by a direct
call. A handler that calls the service directly makes the call on the thread of
the loop; one that goes through ``asyncio.to_thread`` makes it on a worker thread.
Further tests check that the output is unchanged, that a handler loads its space
before it reads it, and that a denied caller starts no load and no read. The last
tests run a route against the real service methods.
"""

import asyncio
import copy
import json
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI

import src.api.auth as auth_mod
from src.api.routes import query
from src.authz.errors import ReadDenied
from src.catalog.component_catalog import ComponentCatalog
from src.core.config import require_config
from src.core.models import BusinessBehavior, Component, ComponentType
from src.flow.flow_analyzer import FlowAnalyzer
from src.mcp.tools import flow_tools, query_tools
from src.service.codekb_service import CodeKBService, SpaceNotFoundError

# The id differs from the name in the request, so a test can tell the two apart.
COMPONENT = {
    "id": "mod.func",
    "name": "func",
    "type": "function",
    "language": "python",
    "file_path": "mod.py",
    "line_number": 1,
    "end_line_number": 2,
    "business_behavior": {"description": "from the catalog"},
}
FLOW = {
    "start_component": "mod.func",
    "flow_steps": [{"component": "mod.helper", "caller": "mod.func", "depth": 1}],
    "total_depth": 1,
}
DEPENDENCIES = {
    "component": "mod.func",
    "direct_dependencies": ["mod.helper"],
    "transitive_dependencies": [],
    "circular_dependencies": [],
    "dependents": [],
    "dependency_depth": 1,
    "coupling_strength": "low",
}
CALL_GRAPH = {
    "id": "mod.func",
    "type": "function",
    "file": "mod.py",
    "lines": "1-2",
    "source": "def func():\n    return helper()",
    "calls": [],
}
CALL_GRAPH_DEPTH = int(require_config("analysis.call_graph_depth"))


class RecordingService:
    """Stand-in for CodeKBService: records each call, then returns a fixed value."""

    def __init__(self, in_memory=True):
        self.calls = []
        self.threads = []
        self.in_memory = in_memory

    def _record(self, name, result, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        self.threads.append(threading.get_ident())
        return copy.deepcopy(result)

    def names(self):
        return [call[0] for call in self.calls]

    def context_is_loaded(self, space_id):
        return self.in_memory

    def load_context(self, space_id):
        self._record("load_context", None, space_id)
        self.in_memory = True

    def find_component(self, *a, **kw):
        return self._record("find_component", COMPONENT, *a, **kw)

    def search_components(self, *a, **kw):
        return self._record("search_components", [COMPONENT], *a, **kw)

    def list_components(self, *a, **kw):
        return self._record("list_components", [COMPONENT], *a, **kw)

    def get_vector_description(self, *a, **kw):
        return self._record("get_vector_description", "from the vector store", *a, **kw)

    def get_vector_descriptions(self, *a, **kw):
        return self._record(
            "get_vector_descriptions", {"mod.func": "from the vector store"}, *a, **kw
        )

    def trace_flow(self, *a, **kw):
        return self._record("trace_flow", FLOW, *a, **kw)

    def show_dependencies(self, *a, **kw):
        return self._record("show_dependencies", DEPENDENCIES, *a, **kw)

    def semantic_search(self, *a, **kw):
        return self._record("semantic_search", [{"key": "mod.func", "metadata": {}}], *a, **kw)

    def get_stats(self, *a, **kw):
        return self._record("get_stats", {"total_components": 1, "files_analyzed": 1}, *a, **kw)

    def get_call_graph_with_source(self, *a, **kw):
        return self._record("get_call_graph_with_source", CALL_GRAPH, *a, **kw)

    def list_hyperspaces(self, *a, **kw):
        return self._record("list_hyperspaces", [{"hyperspace_id": "h-1", "name": "hs"}], *a, **kw)

    def get_hyperspace(self, *a, **kw):
        return self._record("get_hyperspace", {"hyperspace_id": a[0], "name": "hs"}, *a, **kw)

    def get_space(self, *a, **kw):
        return self._record("get_space", {"space_id": a[0], "component_count": 3}, *a, **kw)


def _allow(*args, **kwargs):
    return None


def _deny(*args, **kwargs):
    raise ReadDenied()


def _run(make_call, svc=None, gate=_allow, rest_gate_is_on=False):
    """Run ``make_call()`` on a new loop, with sign-in off.

    ``svc`` replaces the service, and ``gate`` replaces the READ gate of the MCP
    tools. The READ gate of the routes is off unless ``rest_gate_is_on``. Returns the
    result and the thread of the loop.
    """

    async def go():
        return await make_call(), threading.get_ident()

    with ExitStack() as stack:
        stack.enter_context(patch.object(auth_mod, "_REQUIRE_AUTH", False))
        stack.enter_context(
            patch("src.api.gates.require_authorization", return_value=rest_gate_is_on)
        )
        stack.enter_context(patch("src.api.gates.current_auth_context"))
        stack.enter_context(patch.object(query_tools, "gate_space_read", gate))
        stack.enter_context(patch.object(flow_tools, "gate_space_read", gate))
        if svc is not None:
            stack.enter_context(
                patch("src.service.codekb_service.CodeKBService.instance", return_value=svc)
            )
        return asyncio.run(go())


def _request(url, svc=None, count=1, real_service=False, rest_gate_is_on=False):
    """Send ``count`` GET requests at the same time; return (responses, service)."""
    svc = None if real_service else (svc or RecordingService())
    app = FastAPI()
    app.include_router(query.router, prefix="/api/spaces")

    async def get_all():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await asyncio.gather(*(client.get(url) for _ in range(count)))

    responses, loop_thread = _run(get_all, svc, rest_gate_is_on=rest_gate_is_on)
    if svc is not None:
        assert loop_thread not in svc.threads, "a service call ran on the thread of the loop"
    return responses, svc


def _call_tool(tool, *args, svc=None, gate=_allow, real_service=False):
    svc = None if real_service else (svc or RecordingService())
    out, loop_thread = _run(lambda: tool(*args), svc, gate)
    if svc is not None:
        assert loop_thread not in svc.threads, "a service call ran on the thread of the loop"
    return out, svc


LIST_ALL = ("list_components", ("sp1",), {})
# key: (url, the service calls the route makes, in order)
ROUTES = {
    "list_components": (
        "/api/spaces/sp1/components?type=method",
        [("list_components", ("sp1",), {"component_type": "method"})],
    ),
    "search_components": (
        "/api/spaces/sp1/components?pattern=f*&type=function",
        [("search_components", ("sp1", "f*"), {"component_type": "function"})],
    ),
    "find_component": (
        "/api/spaces/sp1/components/func",
        [
            ("find_component", ("sp1", "func"), {}),
            ("get_vector_description", ("sp1", "mod.func"), {}),
        ],
    ),
    "trace_flow": (
        "/api/spaces/sp1/components/func/flow?depth=3",
        [("trace_flow", ("sp1", "func", 3), {}), LIST_ALL],
    ),
    "trace_flow_default_depth": (
        "/api/spaces/sp1/components/func/flow",
        [("trace_flow", ("sp1", "func", 10), {}), LIST_ALL],
    ),
    "show_dependencies": (
        "/api/spaces/sp1/components/func/deps",
        [("show_dependencies", ("sp1", "func"), {}), LIST_ALL],
    ),
    "semantic_search": (
        "/api/spaces/sp1/search?q=orders&limit=5",
        [("semantic_search", ("orders",), {"n_results": 5, "space_id": "sp1"}), LIST_ALL],
    ),
}

# key: (tool, arguments, the service calls the tool makes in order, start of the output)
TOOLS = {
    "find_component": (
        query_tools.find_component,
        ("sp1::func",),
        [
            ("find_component", ("sp1", "sp1::func"), {}),
            ("get_vector_description", ("sp1", "mod.func"), {}),
        ],
        "Component: func",
    ),
    "search_components": (
        query_tools.search_components,
        ("sp1::f*",),
        [
            ("search_components", ("sp1", "f*"), {}),
            ("get_vector_descriptions", ("sp1", ["mod.func"]), {}),
        ],
        "Components (1):",
    ),
    "list_components": (
        query_tools.list_components,
        ("sp1", "method"),
        [("list_components", ("sp1",), {"component_type": "method"})],
        "Components (1):",
    ),
    "show_component": (
        query_tools.show_component,
        ("sp1::func",),
        [
            ("find_component", ("sp1", "sp1::func"), {}),
            ("get_vector_description", ("sp1", "mod.func"), {}),
        ],
        "Component: func",
    ),
    "get_stats": (
        query_tools.get_stats,
        ("sp1",),
        [("get_stats", ("sp1",), {})],
        "Analysis Summary:",
    ),
    "list_hyperspaces": (
        query_tools.list_hyperspaces,
        (),
        [("list_hyperspaces", (), {})],
        '{"total": 1',
    ),
    "get_space_details": (
        query_tools.get_space_details,
        ("sp1",),
        [("get_space", ("sp1",), {})],
        '{"space_id": "sp1"',
    ),
    "get_hyperspace_details": (
        query_tools.get_hyperspace_details,
        ("h-1",),
        [("get_hyperspace", ("h-1",), {})],
        '{"hyperspace_id": "h-1"',
    ),
    "trace_flow": (
        flow_tools.trace_flow,
        ("sp1::func", 3),
        [("trace_flow", ("sp1", "sp1::func", 3), {})],
        "Execution Flow:",
    ),
    "show_dependencies": (
        flow_tools.show_dependencies,
        ("sp1::func",),
        [("show_dependencies", ("sp1", "sp1::func"), {})],
        "Dependencies for mod.func:",
    ),
    "get_call_graph_with_source": (
        flow_tools.get_call_graph_with_source,
        ("sp1::func", 4),
        [("get_call_graph_with_source", ("sp1", "sp1::func", 4), {})],
        "Call Graph for: sp1::func",
    ),
    "get_call_graph_with_source_default_depth": (
        flow_tools.get_call_graph_with_source,
        ("sp1::func",),
        [("get_call_graph_with_source", ("sp1", "sp1::func", CALL_GRAPH_DEPTH), {})],
        "Call Graph for: sp1::func",
    ),
}
# Tools that take a space, and so pass the READ gate before they touch the service.
GATED_TOOLS = [key for key in TOOLS if key not in ("list_hyperspaces", "get_hyperspace_details")]
# Tools that read the context of a space. get_space_details reads the status first.
CONTEXT_TOOLS = [key for key in GATED_TOOLS if key != "get_space_details"]


@pytest.mark.parametrize("key", list(ROUTES))
def test_route_calls_the_service_off_the_loop_with_its_arguments(key):
    url, service_calls = ROUTES[key]
    (resp,), svc = _request(url)
    assert resp.status_code == 200, resp.text
    assert svc.calls == service_calls


@pytest.mark.parametrize("key", list(TOOLS))
def test_tool_calls_the_service_off_the_loop_with_its_arguments(key):
    tool, args, service_calls, output_start = TOOLS[key]
    out, svc = _call_tool(tool, *args)
    assert out.startswith(output_start), out
    assert svc.calls == service_calls


def test_route_responses_are_unchanged():
    (resp,), _ = _request("/api/spaces/sp1/components/func")
    assert resp.json()["business_behavior"]["description"] == "from the vector store"
    assert resp.json()["display_name"]

    (resp,), _ = _request("/api/spaces/sp1/components")
    assert [component["id"] for component in resp.json()] == ["mod.func"]

    (resp,), _ = _request("/api/spaces/sp1/components/func/flow")
    assert resp.json()["flow_steps"] == FLOW["flow_steps"]
    assert "mod.func" in resp.json()["display_names"]

    (resp,), _ = _request("/api/spaces/sp1/components/func/deps")
    assert resp.json()["direct_dependencies"] == ["mod.helper"]

    (resp,), _ = _request("/api/spaces/sp1/search?q=orders&limit=5")
    assert resp.json()[0]["key"] == "mod.func" and "display_name" in resp.json()[0]


def test_tool_output_keeps_the_vector_store_description():
    out, _ = _call_tool(query_tools.find_component, "sp1::func")
    assert "from the vector store" in out and "from the catalog" not in out

    out, _ = _call_tool(query_tools.search_components, "sp1::f*", True)
    description = json.loads(out)[0]["business_behavior"]["description"]
    assert "from the vector store" in description and "from the catalog" not in description


def test_route_errors_keep_their_status_codes():
    def raising(exc):
        def _raise(self, *a, **kw):
            raise exc

        return _raise

    def returning_none(self, *a, **kw):
        return None

    cases = [
        ("/api/spaces/sp1/components", "list_components", raising(SpaceNotFoundError("sp1")), 404),
        (
            "/api/spaces/sp1/components/func",
            "find_component",
            raising(SpaceNotFoundError("sp1")),
            404,
        ),
        ("/api/spaces/sp1/components/func", "find_component", returning_none, 404),
        ("/api/spaces/sp1/components/func/flow", "trace_flow", returning_none, 404),
        ("/api/spaces/sp1/components/func/deps", "show_dependencies", returning_none, 404),
        (
            "/api/spaces/sp1/search?q=orders",
            "semantic_search",
            raising(SpaceNotFoundError("sp1")),
            404,
        ),
        ("/api/spaces/sp1/search?q=orders", "semantic_search", raising(RuntimeError("x")), 500),
    ]
    for url, name, replacement, expected in cases:
        with patch.object(RecordingService, name, replacement):
            (resp,), _ = _request(url)
        assert resp.status_code == expected, (name, resp.text)


def test_space_that_is_not_found_gives_404():
    def missing(self, space_id):
        raise SpaceNotFoundError(space_id)

    for url, _ in ROUTES.values():
        with patch.object(RecordingService, "load_context", missing):
            (resp,), svc = _request(url, svc=RecordingService(in_memory=False))
        assert resp.status_code == 404, (url, resp.text)
        assert svc.calls == [], url  # no read after a load that failed


@pytest.mark.parametrize("key", list(ROUTES))
def test_route_loads_the_space_before_it_reads(key):
    url, service_calls = ROUTES[key]
    _, svc = _request(url, svc=RecordingService(in_memory=False))
    assert svc.calls == [("load_context", ("sp1",), {}), *service_calls]


@pytest.mark.parametrize("key", CONTEXT_TOOLS)
def test_tool_loads_the_space_before_it_reads(key):
    tool, args, service_calls, _ = TOOLS[key]
    _, svc = _call_tool(tool, *args, svc=RecordingService(in_memory=False))
    assert svc.calls == [("load_context", ("sp1",), {}), *service_calls]


def test_get_space_details_starts_no_load():
    _, svc = _call_tool(query_tools.get_space_details, "sp1", svc=RecordingService(in_memory=False))
    assert svc.names() == ["get_space"]


@pytest.mark.parametrize("key", GATED_TOOLS)
def test_denied_tool_starts_no_load_and_no_read(key):
    tool, args, _, output_start = TOOLS[key]
    out, svc = _call_tool(tool, *args, svc=RecordingService(in_memory=False), gate=_deny)
    assert not out.startswith(output_start), out
    assert svc.calls == []


def test_denied_route_starts_no_load_and_no_read():
    svc = RecordingService(in_memory=False)
    svc.read_status = lambda space_id: None  # the gate denies a space with no status record

    for url, _ in ROUTES.values():
        with pytest.raises(ReadDenied):
            _request(url, svc=svc, rest_gate_is_on=True)
        assert svc.calls == [], url


# ── the real service methods ──────────────────────────────────────────


class _Storage:
    """Stand-in for storage under a real CodeKBService: the load and the version read."""

    def __init__(self, service, monkeypatch):
        self.loads = []
        self.heads = []
        self.load_context_calls = []
        self.threads = set()  # the names of the threads that read storage
        load_context = service.load_context

        def counted_load_context(space_id):
            self.load_context_calls.append(space_id)
            load_context(space_id)

        monkeypatch.setattr(service, "load_context", counted_load_context)
        monkeypatch.setattr(service, "_read_kb_etag", self.read_kb_etag)
        monkeypatch.setattr(service.orchestrator, "load_space", self.load_space)
        monkeypatch.setattr(service, "get_vector_description", lambda space_id, cid: None)

    def _record_thread(self):
        self.threads.add(threading.current_thread().name.rsplit("_", 1)[0])

    def read_kb_etag(self, space_id):
        self.heads.append(space_id)
        self._record_thread()
        return "v1"

    def load_space(self, space_id):
        self.loads.append(space_id)
        self._record_thread()
        time.sleep(0.1)  # long enough for the other requests to arrive
        catalog = ComponentCatalog(None)
        catalog.add_component(
            Component(
                id=f"{space_id}::mod.func",
                type=ComponentType.FUNCTION,
                file_path=Path("mod.py"),
                line_number=1,
                end_line_number=2,
                language="python",
                business_behavior=BusinessBehavior(description="from the catalog"),
            )
        )
        return SimpleNamespace(
            catalog=catalog,
            knowledge_base=SimpleNamespace(source_directory="/nonexistent"),
            flow_analyzer=FlowAnalyzer(catalog),
            statistics={"total_components": 1, "files_analyzed": 1},
        )


FIND_IN_SP1 = "/api/spaces/sp1/components/sp1::mod.func"


def test_route_shares_one_load_of_the_real_service(monkeypatch):
    storage = _Storage(CodeKBService.instance(), monkeypatch)

    responses, _ = _request(FIND_IN_SP1, count=8, real_service=True)

    assert [resp.status_code for resp in responses] == [200] * 8
    assert {resp.json()["id"] for resp in responses} == {"sp1::mod.func"}
    assert storage.loads == ["sp1"]
    assert storage.load_context_calls == ["sp1"]  # the eight requests shared one call
    assert storage.threads == {"codekb-context-load"}  # not the loop, not the default executor


def test_version_check_of_a_space_in_memory_uses_no_load_thread(monkeypatch):
    service = CodeKBService.instance()
    storage = _Storage(service, monkeypatch)
    _request(FIND_IN_SP1, real_service=True)
    service._context_cache["sp1"].checked_at -= service._refresh_check_ttl_s  # the check is due
    storage.threads.clear()
    heads_before = len(storage.heads)

    (resp,), _ = _request(FIND_IN_SP1, real_service=True)

    assert resp.status_code == 200
    assert len(storage.heads) - heads_before == 1
    assert storage.threads == {"asyncio"}  # the thread of the read, as before
    assert storage.load_context_calls == ["sp1"]  # the first request only


def test_new_version_of_a_space_in_memory_loads_in_the_thread_of_the_read(monkeypatch):
    # This is a limit of the shared load, not a requirement. A change that sends this
    # load through the shared load must change this test.
    service = CodeKBService.instance()
    storage = _Storage(service, monkeypatch)
    _request(FIND_IN_SP1, real_service=True)
    service._context_cache["sp1"].checked_at -= service._refresh_check_ttl_s  # the check is due
    monkeypatch.setattr(service, "_read_kb_etag", lambda space_id: "v2")
    storage.threads.clear()

    (resp,), _ = _request(FIND_IN_SP1, real_service=True)

    assert resp.status_code == 200
    assert storage.loads == ["sp1", "sp1"]
    # The second load is not a shared load: it does not count against the limit.
    assert storage.threads == {"asyncio"}
    assert storage.load_context_calls == ["sp1"]
