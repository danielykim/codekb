"""Query and component discovery tools — delegates to CodeKBService."""

import asyncio
import json
from typing import Optional
from mcp.server.fastmcp import Context

from ...service.codekb_service import CodeKBService
from ...service.context_loads import ensure_context_loaded
from ...core.config import get_positive_int
from ...core.models import SPACE_SEP
from ...core.prompt_spotlighting import wrap_external, wrap_external_fields
from .common import (
    filter_readable_spaces,
    gate_space_read,
    parse_component_input,
    with_error_handling,
)


@with_error_handling
async def find_component(name: str, raw_output: bool = False, ctx: Context = None) -> str:
    """Find a specific component by its exact name (case-sensitive).

    Use this when you know the exact name of a function, class, method, or variable.
    Returns detailed information including file path, line numbers, type, and source code.

    Args:
        name: Fully qualified component name with space prefix (e.g., 'my-space::UserService.authenticate').
              Use the IDs returned by get_component_from_description directly.
        raw_output: If True, returns machine-readable format; if False, human-readable
    """
    codekb_service = CodeKBService.instance()
    sid, component_name = parse_component_input(name)
    await asyncio.to_thread(gate_space_read, ctx, sid)
    await ensure_context_loaded(codekb_service, sid)
    result = await asyncio.to_thread(codekb_service.find_component, sid, component_name)
    if result is None:
        return f"Component '{component_name}' not found."
    await asyncio.to_thread(_overlay_vector_description, codekb_service, sid, result)
    return (
        json.dumps(wrap_external_fields(result), default=str)
        if raw_output
        else _format_component(result)
    )


@with_error_handling
async def search_components(pattern: str, raw_output: bool = False, ctx: Context = None) -> str:
    """Search for components using wildcard patterns when you don't know the exact name.

    Use this for fuzzy searching when you only know part of the name. Supports '*' wildcard.
    Examples: 'User*' finds UserService, UserController; '*authenticate*' finds all auth functions.

    Args:
        pattern: Search pattern with space prefix (e.g., 'my-space::User*', 'my-space::*Service').
                 Use the space_id from get_component_from_description results as the prefix.
        raw_output: If True, returns machine-readable format; if False, human-readable
    """
    codekb_service = CodeKBService.instance()
    sid, qualified = parse_component_input(pattern)
    # The "space_id::" prefix only selects the space. Match the rest against
    # component ids, the same way the UI route does.
    search_pattern = qualified.split(SPACE_SEP, 1)[1]
    await asyncio.to_thread(gate_space_read, ctx, sid)
    await ensure_context_loaded(codekb_service, sid)
    results = await asyncio.to_thread(codekb_service.search_components, sid, search_pattern)
    if not results:
        return f"No components matching '{pattern}'"
    await asyncio.to_thread(_overlay_vector_descriptions, codekb_service, sid, results)
    if raw_output:
        return json.dumps(wrap_external_fields(results), default=str)
    return _format_component_list(results)


@with_error_handling
async def list_components(
    space_id: str,
    component_type: Optional[str] = None,
    raw_output: bool = False,
    ctx: Context = None,
) -> str:
    """List all components in the codebase, optionally filtered by type.

    Use this to get an overview of what's in the codebase or to see all functions, classes, etc.
    Without a type filter, returns all components. With a type, returns only that type.

    Args:
        space_id: Space identifier to list components from (required).
        component_type: Optional filter - 'function', 'class', 'method', 'variable', or None for all
        raw_output: If True, returns machine-readable format; if False, human-readable
    """
    codekb_service = CodeKBService.instance()
    await asyncio.to_thread(gate_space_read, ctx, space_id)
    await ensure_context_loaded(codekb_service, space_id)
    results = await asyncio.to_thread(
        codekb_service.list_components, space_id, component_type=component_type
    )
    if raw_output:
        return json.dumps(wrap_external_fields(results), default=str)
    return _format_component_list(results)


@with_error_handling
async def show_component(name: str, raw_output: bool = False, ctx: Context = None) -> str:
    """Display comprehensive details about a specific component including source code and metadata.

    Use this to get full information about a component: its type, location, parameters, return type,
    complete source code, and any stored business descriptions. More detailed than find_component.

    Args:
        name: Fully qualified component name with space prefix (e.g., 'my-space::MyClass.method').
              Use the IDs returned by get_component_from_description directly.
        raw_output: If True, returns machine-readable format; if False, human-readable
    """
    codekb_service = CodeKBService.instance()
    sid, component_name = parse_component_input(name)
    await asyncio.to_thread(gate_space_read, ctx, sid)
    await ensure_context_loaded(codekb_service, sid)
    result = await asyncio.to_thread(codekb_service.find_component, sid, component_name)
    if result is None:
        return f"Component '{component_name}' not found."
    await asyncio.to_thread(_overlay_vector_description, codekb_service, sid, result)
    if raw_output:
        return json.dumps(wrap_external_fields(result), default=str)
    return _format_component_detail(result)


@with_error_handling
async def get_stats(space_id: str, raw_output: bool = False, ctx: Context = None) -> str:
    """Get overall statistics about the analyzed codebase.

    Use this to understand the scope and composition of the codebase: total number of components,
    breakdown by type (functions, classes, methods, variables), files analyzed, and call graph size.

    Args:
        space_id: Space identifier to get statistics for (required).
        raw_output: If True, returns machine-readable format; if False, human-readable
    """
    codekb_service = CodeKBService.instance()
    await asyncio.to_thread(gate_space_read, ctx, space_id)
    await ensure_context_loaded(codekb_service, space_id)
    stats = await asyncio.to_thread(codekb_service.get_stats, space_id)
    if raw_output:
        return json.dumps(wrap_external_fields(stats), default=str)
    return _format_stats(stats)


# ── formatting helpers ──────────────────────────────────────────────────


def _overlay_vector_description(codekb_service, space_id: str, result: dict) -> None:
    """Replace the catalog's heuristic description with the vector-store generated
    one when available, in place.

    The catalog holds the SimpleBusinessBehaviorAnalyzer heuristic text; the
    LLM-generated business description lives only in the vector store. This mirrors
    the REST find_component route so the MCP tools surface the same description.
    A single component id maps to one vector, so this is one get_vector() call.
    """
    vector_desc = codekb_service.get_vector_description(space_id, result["id"])
    if vector_desc:
        result.setdefault("business_behavior", {})["description"] = vector_desc


def _overlay_vector_descriptions(codekb_service, space_id: str, results: list[dict]) -> None:
    """Batched counterpart of _overlay_vector_description for a list of results.

    Replaces each result's heuristic description with the vector-store generated one
    in place, using a single batched lookup rather than one call per component.
    Results without a stored vector description keep their catalog value.
    """
    if not results:
        return
    ids = [r["id"] for r in results if r.get("id")]
    descriptions = codekb_service.get_vector_descriptions(space_id, ids)
    if not descriptions:
        return
    for r in results:
        desc = descriptions.get(r.get("id"))
        if desc:
            r.setdefault("business_behavior", {})["description"] = desc


def _format_component(comp: dict) -> str:
    """Format a single component dict for human-readable output."""
    lines = [
        f"Component: {comp.get('name', 'unknown')}",
        f"   Type: {comp.get('type', 'unknown')}",
        f"   File: {comp.get('file_path', 'unknown')}",
        f"   Lines: {comp.get('line_number', '?')}-{comp.get('end_line_number', '?')}",
    ]
    desc = comp.get("business_behavior", {}).get("description")
    if desc:
        lines.append(f"   Purpose: {wrap_external(desc)}")
    return "\n".join(lines)


def _format_component_list(components: list[dict]) -> str:
    """Format a list of component dicts for human-readable output."""
    lines = [f"Components ({len(components)}):"]
    for i, comp in enumerate(components[:20]):
        lines.append(
            f"   {i + 1:2d}. {comp.get('name', '?')} ({comp.get('type', '?')}) - {comp.get('file_path', '?')}"
        )
    if len(components) > 20:
        lines.append(f"   ... and {len(components) - 20} more")
    return "\n".join(lines)


def _format_component_detail(comp: dict) -> str:
    """Format detailed component info for human-readable output."""
    lines = [
        f"Component: {comp.get('name', 'unknown')}",
        f"   Type: {comp.get('type', 'unknown')}",
        f"   File: {comp.get('file_path', 'unknown')}",
        f"   Lines: {comp.get('line_number', '?')}-{comp.get('end_line_number', '?')}",
    ]
    desc = comp.get("business_behavior", {}).get("description")
    if desc:
        lines.append(f"   Purpose: {wrap_external(desc)}")
    source = comp.get("source_code")
    if source:
        lines.append(f"\n   Source:\n{wrap_external(source)}")
    return "\n".join(lines)


def _format_stats(stats: dict) -> str:
    """Format stats dict for human-readable output."""
    lines = [
        "Analysis Summary:",
        f"   Total components: {stats.get('total_components', 0)}",
        f"   Files analyzed: {stats.get('files_analyzed', 0)}",
    ]
    by_type = stats.get("components_by_type", {})
    if by_type:
        lines.append("   Components by type:")
        for comp_type, count in by_type.items():
            lines.append(f"     {comp_type}: {count}")
    return "\n".join(lines)


# ── space & hyperspace tools ────────────────────────────────────────────

# Page size for the list tools. The full summaries the service
# returns (21 fields/space) blow past client context budgets at scale — a few
# thousand spaces serialise to hundreds of thousands of tokens — so the MCP
# tools return a compact projection one bounded page at a time. The REST route
# keeps the full shape (the frontend needs it); only this agent-facing layer is
# trimmed. Full per-item detail is a follow-up get_space_details / get_hyperspace_details call.
#
# The page size is set by the server (mcp.list_page_size in default.yaml), not
# by the caller, so every page is bounded without a separate ceiling.

# Fields kept in the compact list projections. Enough to pick the right item;
# everything else is one detail call away.
_SPACE_SUMMARY_FIELDS = ("space_id", "space_name", "status")
_HYPERSPACE_SUMMARY_FIELDS = (
    "hyperspace_id",
    "name",
    "space_ids",
    "invalid",
    "missing_space_ids",
)


def _clamp_offset(offset: int) -> int:
    """Coerce a client-supplied offset (possibly a string or negative) to >= 0."""
    try:
        offset = int(offset)
    except (TypeError, ValueError):
        offset = 0
    return max(0, offset)


def _paginate(
    items: list, offset: int, fields: tuple, sort_key: str, detail_tool: str
) -> dict:
    """Sort, slice, and project a list into a stateless pagination envelope.

    Sorting by a stable key makes offset paging reproducible across calls and
    across containers (there is no server-side cursor): any container recomputes
    the same ordered list from S3 and returns the same page for a given offset.

    ``has_more`` and ``next_offset`` spell out the continuation so the model does
    not have to infer "this is partial" or compute the next offset itself. When
    the page is truncated, ``note`` restates that in prose inside the payload —
    a model follows an in-result instruction more reliably than a one-shot
    docstring — naming ``detail_tool`` as the way to get full detail on one item.
    """
    limit = get_positive_int("mcp.list_page_size")
    offset = _clamp_offset(offset)
    ordered = sorted(items, key=lambda item: item.get(sort_key) or "")
    window = ordered[offset : offset + limit]
    projected = [{field: item.get(field) for field in fields} for item in window]
    total = len(ordered)
    end = offset + len(projected)
    has_more = end < total
    page = {
        "total": total,
        "offset": offset,
        "limit": limit,
        "returned": len(projected),
        "has_more": has_more,
        "next_offset": end if has_more else None,
        "items": projected,
    }
    if has_more:
        page["note"] = (
            f"Showing {len(projected)} of {total}. More remain: call this tool "
            f"again with offset={end} for the next page, or call {detail_tool} for "
            f"full detail on a specific item."
        )
    return page


@with_error_handling
async def list_spaces(offset: int = 0, ctx: Context = None) -> str:
    """List available spaces (compact), one bounded page at a time.

    Use this to discover which spaces exist and pick the one you need. Returns a
    compact summary per space — space_id, space_name, status — ordered by
    space_id. For full metadata (languages, component counts, git info, vector
    store status), call get_space_details(space_id) for that specific space.

    The response is a JSON object with the page plus continuation fields:
    {total, offset, limit, returned, has_more, next_offset,
     items: [{space_id, space_name, status}, ...]}.
    When has_more is true, call again with offset=next_offset to get the rest.

    Args:
        offset: Number of spaces to skip from the start of the ordered list (default 0).
    """
    codekb_service = CodeKBService.instance()
    # Off the loop: list_spaces() is an S3 read and filtering runs can_read per space.
    results = await asyncio.to_thread(
        lambda: filter_readable_spaces(ctx, codekb_service.list_spaces())
    )
    page = _paginate(
        results, offset, _SPACE_SUMMARY_FIELDS, "space_id", "get_space_details"
    )
    return json.dumps(wrap_external_fields(page), default=str)


@with_error_handling
async def list_hyperspaces(offset: int = 0) -> str:
    """List available hyperspaces (compact), one bounded page at a time.

    A hyperspace is a named group of 1 or more spaces. Returns a compact summary
    per hyperspace — hyperspace_id, name, member space_ids, and validity flags —
    ordered by hyperspace_id. For member status and the synthesized overview,
    call get_hyperspace_details(hyperspace_id) for that specific hyperspace.

    The response is a JSON object with the page plus continuation fields:
    {total, offset, limit, returned, has_more, next_offset, items: [...]}.
    When has_more is true, call again with offset=next_offset to get the rest.

    Args:
        offset: Number of hyperspaces to skip from the start of the ordered list (default 0).
    """
    codekb_service = CodeKBService.instance()
    results = await asyncio.to_thread(codekb_service.list_hyperspaces)
    page = _paginate(
        results, offset, _HYPERSPACE_SUMMARY_FIELDS, "hyperspace_id", "get_hyperspace_details"
    )
    return json.dumps(wrap_external_fields(page), default=str)


@with_error_handling
async def get_space_details(space_id: str, ctx: Context = None) -> str:
    """Get detailed information about a specific space.

    Returns full space metadata including statistics, git info, languages,
    component counts, and vector store status.

    Args:
        space_id: Unique identifier for the space (e.g., 'my-project').
    """
    codekb_service = CodeKBService.instance()
    await asyncio.to_thread(gate_space_read, ctx, space_id)
    result = await asyncio.to_thread(codekb_service.get_space, space_id)
    return json.dumps(wrap_external_fields(result), default=str)


@with_error_handling
async def get_hyperspace_details(hyperspace_id: str) -> str:
    """Get detailed information about a specific hyperspace, enriched with space summaries.

    Returns hyperspace config along with current status and component counts
    for each member space.

    Args:
        hyperspace_id: Unique identifier for the hyperspace.
    """
    # Details are signed-in — parity with REST GET /hyperspaces/{id}. Only the
    # member CONTENT paths (overview, semantic search) are gated; membership
    # metadata (ids, status, counts) is not content.
    codekb_service = CodeKBService.instance()
    result = await asyncio.to_thread(codekb_service.get_hyperspace, hyperspace_id)
    return json.dumps(wrap_external_fields(result), default=str)
