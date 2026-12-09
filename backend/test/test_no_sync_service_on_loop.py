"""Static guard: an ``async def`` handler must not call a ``CodeKBService`` method directly.

``CodeKBService`` methods are synchronous and read or write S3 and the vector
store. Called straight from an ``async def`` route or MCP tool they stop the
event loop, so every other request of the process waits (issue #59). The call
has to go through ``asyncio.to_thread`` (or ``loop.run_in_executor``).

The test parses ``api/routes/*.py`` and ``mcp/tools/*.py`` with ``ast`` and
reports each direct call as ``file:line  function  method``. A receiver is the
bare name ``codekb_service``, ``service`` or ``svc``, any name assigned from
``CodeKBService.instance()`` in the same module, or ``CodeKBService.instance()``
itself. What is not flagged:

* ``asyncio.to_thread(svc.method, ...)``: the method is passed, not called.
* a call inside a lambda or a nested synchronous ``def`` (those run where they
  are called from, for example in a worker thread). A nested ``async def`` is
  checked on its own.
* an awaited call (``await svc.method(...)``): a coroutine method suspends
  instead of blocking by itself. This does not check what the coroutine does
  inside; see ``CodeKBService.delete_space``.

No method name is exempt. A handler that awaits a cache warm-up and then calls
the service is still flagged, because the call after the warm-up can still read
from S3 or the vector store.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
GUARDED_DIRS = ("api/routes", "mcp/tools")

RECEIVER_NAMES = frozenset({"codekb_service", "service", "svc"})

# Files that are exempt from this test. Each entry is a path relative to backend/src.
# The list is empty: the last three files were converted for issue #59. The test
# fails when an entry no longer has any violation, so the list can only shrink.
ALLOWLIST: frozenset[str] = frozenset()


def _is_instance_call(node: ast.AST) -> bool:
    """True for ``CodeKBService.instance()``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "instance"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "CodeKBService"
    )


def _receiver_names(tree: ast.AST) -> set[str]:
    names = set(RECEIVER_NAMES)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _is_instance_call(node.value):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if _is_instance_call(node.value) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
    return names


def _is_service_call(node: ast.Call, names: set[str]) -> str | None:
    """Return the method name if ``node`` calls a method on a service receiver."""
    func = node.func
    if not isinstance(func, ast.Attribute):
        return None
    recv = func.value
    if (isinstance(recv, ast.Name) and recv.id in names) or _is_instance_call(recv):
        return func.attr
    return None


def scan_source(source: str) -> list[tuple[int, str, str]]:
    """Return ``(line, async function name, method)`` for each direct service call."""
    tree = ast.parse(source)
    names = _receiver_names(tree)
    found: list[tuple[int, str, str]] = []

    def visit(node: ast.AST, owner: str, awaited: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.AsyncFunctionDef, ast.FunctionDef, ast.Lambda)):
                # A nested async def is reached by ast.walk below and scanned on its own;
                # a sync def or lambda runs where it is called from, not necessarily on the loop.
                continue
            elif isinstance(child, ast.Await):
                visit(child, owner, True)
            else:
                if isinstance(child, ast.Call):
                    method = _is_service_call(child, names)
                    if method is not None and not awaited:
                        found.append((child.lineno, owner, method))
                # only the call directly under ``await`` counts as awaited
                visit(child, owner, False)

    for top in ast.walk(tree):
        if isinstance(top, ast.AsyncFunctionDef):
            # Every async def (nested ones included) is scanned once, own statements only.
            visit(top, top.name, False)
    return sorted(set(found))


def _guarded_files() -> list[Path]:
    files: list[Path] = []
    for d in GUARDED_DIRS:
        files.extend(sorted((SRC / d).glob("*.py")))
    return files


def _violations() -> dict[str, list[tuple[int, str, str]]]:
    out: dict[str, list[tuple[int, str, str]]] = {}
    for path in _guarded_files():
        hits = scan_source(path.read_text(encoding="utf-8"))
        if hits:
            out[path.relative_to(SRC).as_posix()] = hits
    return out


def _format(rel: str, hits: list[tuple[int, str, str]]) -> str:
    return "\n".join(
        f"  {rel}:{line}  {func}()  calls service.{method}()" for line, func, method in hits
    )


def test_guarded_directories_exist():
    assert _guarded_files(), "no files found under api/routes or mcp/tools; update GUARDED_DIRS"


def test_no_async_handler_calls_the_service_directly():
    new = {rel: hits for rel, hits in _violations().items() if rel not in ALLOWLIST}
    assert not new, (
        "async def calls a CodeKBService method on the event loop. Run it with "
        "`await asyncio.to_thread(service.method, ...)`:\n"
        + "\n".join(_format(rel, hits) for rel, hits in new.items())
    )


def test_allowlist_has_no_stale_entries():
    violations = _violations()
    stale = sorted(rel for rel in ALLOWLIST if rel not in violations)
    assert not stale, (
        "ALLOWLIST entries with no violation left (delete them from ALLOWLIST): " + ", ".join(stale)
    )


# ── the scanner itself ────────────────────────────────────────────────


def test_scanner_flags_direct_calls_with_line_and_method():
    src = (
        "async def handler(sid):\n"
        "    svc = CodeKBService.instance()\n"
        "    a = svc.get_space(sid)\n"
        "    b = CodeKBService.instance().list_spaces()\n"
        "    c = codekb_service.find_component(sid, 'x')\n"
    )
    assert scan_source(src) == [
        (3, "handler", "get_space"),
        (4, "handler", "list_spaces"),
        (5, "handler", "find_component"),
    ]


def test_scanner_flags_renamed_instance_variable_and_nested_expressions():
    src = (
        "async def handler(sid):\n"
        "    kb = CodeKBService.instance()\n"
        "    return {c['id']: c for c in kb.list_components(sid)}\n"
    )
    assert scan_source(src) == [(3, "handler", "list_components")]


def test_scanner_has_no_method_name_exemption():
    src = (
        "async def handler(sid):\n"
        "    await ensure_context_loaded(svc, sid)\n"
        "    return svc.ensure_context_loaded(sid)\n"
    )
    assert scan_source(src) == [(3, "handler", "ensure_context_loaded")]


def test_scanner_accepts_offloaded_calls():
    src = (
        "async def handler(sid):\n"
        "    a = await asyncio.to_thread(svc.get_space, sid)\n"
        "    b = await loop.run_in_executor(None, svc.get_space, sid)\n"
        "    c = await asyncio.to_thread(lambda: svc.get_space(sid))\n"
        "    def work():\n"
        "        return svc.get_space(sid)\n"
        "    d = await asyncio.to_thread(work)\n"
    )
    assert scan_source(src) == []


def test_scanner_ignores_sync_functions_and_other_objects():
    src = (
        "def sync_helper(sid):\n"
        "    return svc.get_space(sid)\n"
        "async def handler(sid):\n"
        "    return other.get_space(sid)\n"
    )
    assert scan_source(src) == []


def test_scanner_checks_nested_async_functions_once_under_their_own_name():
    src = (
        "async def outer(sid):\n"
        "    async def inner():\n"
        "        return svc.get_space(sid)\n"
        "    return await inner()\n"
    )
    assert scan_source(src) == [(3, "inner", "get_space")]


def test_scanner_does_not_flag_an_awaited_coroutine_method():
    src = "async def handler(sid):\n    await svc.delete_space(sid)\n"
    assert scan_source(src) == []


def test_scanner_still_flags_a_call_inside_an_awaited_expression():
    src = "async def handler(sid):\n    await other(svc.get_space(sid))\n"
    assert scan_source(src) == [(2, "handler", "get_space")]


def test_violation_report_names_file_line_and_method():
    text = _format("api/routes/x.py", [(12, "get_x", "get_space")])
    assert "api/routes/x.py:12" in text and "get_x()" in text and "service.get_space()" in text


@pytest.mark.parametrize("rel", sorted(ALLOWLIST))
def test_allowlist_entries_point_at_real_files(rel):
    assert (SRC / rel).is_file()
