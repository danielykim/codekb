"""A call graph that readers build on first use is built once, also from several threads."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.analysis.code_analyzer import CodeAnalyzer
from src.catalog.component_catalog import ComponentCatalog
from src.flow.flow_analyzer import FlowAnalyzer

SOURCE = (
    "def price(weight):\n    return 2 * weight\n\n\n"
    "def quote(weight):\n    return price(weight) + 1\n"
)

# reader name: (call on the analyzer, expected result for SOURCE)
READERS = {
    "analyze_dependencies": (
        lambda analyzer, price, quote: analyzer.analyze_dependencies(price).dependents,
        lambda price, quote: [quote],
    ),
    "trace_execution_flow": (
        lambda analyzer, price, quote: [
            step.component for step in analyzer.trace_execution_flow(quote).flow_steps
        ],
        lambda price, quote: [price],
    ),
    "find_dependency_path": (
        lambda analyzer, price, quote: analyzer.find_dependency_path(quote, price),
        lambda price, quote: [quote, price],
    ),
    "detect_circular_dependencies": (
        lambda analyzer, price, quote: analyzer.detect_circular_dependencies(),
        lambda price, quote: [],
    ),
}


def _unbuilt_analyzer(tmp_path):
    """An analyzer whose call graph is not built, and the ids of its two functions."""
    (tmp_path / "rates.py").write_text(SOURCE)
    kb = CodeAnalyzer(ComponentCatalog(None)).analyze_directory(tmp_path, "space")
    catalog = ComponentCatalog(None)  # filled with add_component, as for a loaded space
    for component in kb.components:
        catalog.add_component(component)
    price = next(c.id for c in kb.components if c.id.endswith(".price"))
    quote = next(c.id for c in kb.components if c.id.endswith(".quote"))
    return FlowAnalyzer(catalog), price, quote


@pytest.mark.parametrize("reader", list(READERS))
def test_threads_that_read_an_unbuilt_call_graph_build_it_once(reader, tmp_path, monkeypatch):
    read, expected = READERS[reader]
    analyzer, price, quote = _unbuilt_analyzer(tmp_path)
    builds = []
    build = analyzer.build_call_graph

    def slow_build(components, tree_cache=None):
        builds.append(len(components))
        time.sleep(0.1)  # long enough for the other threads to arrive
        return build(components, tree_cache)

    monkeypatch.setattr(analyzer, "build_call_graph", slow_build)

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: read(analyzer, price, quote), range(8)))

    assert len(builds) == 1
    assert results == [expected(price, quote)] * 8


def test_call_graph_with_source_does_not_read_during_a_build(tmp_path, monkeypatch):
    analyzer, price, quote = _unbuilt_analyzer(tmp_path)
    build_started, build_can_end = threading.Event(), threading.Event()
    reader_called, reader_reads = threading.Event(), threading.Event()
    built_when_the_reader_reads = []
    build = analyzer.build_call_graph
    read = analyzer._build_call_graph_with_source_recursive

    def held_build(components, tree_cache=None):
        build_started.set()
        assert build_can_end.wait(timeout=10)
        return build(components, tree_cache)

    def recorded_read(*args):
        built_when_the_reader_reads.append(analyzer._call_graph_built)
        reader_reads.set()
        return read(*args)

    def reader():
        reader_called.set()
        return analyzer.build_call_graph_with_source(quote, 2)

    monkeypatch.setattr(analyzer, "build_call_graph", held_build)
    monkeypatch.setattr(analyzer, "_build_call_graph_with_source_recursive", recorded_read)

    with ThreadPoolExecutor(2) as pool:
        flow = pool.submit(analyzer.trace_execution_flow, quote)  # starts the lazy build
        assert build_started.wait(timeout=10)
        graph = pool.submit(reader)
        assert reader_called.wait(timeout=10)
        reader_reads.wait(timeout=0.2)  # a reader that does not wait for the build reads now
        build_can_end.set()
        flow.result(timeout=10)
        calls = graph.result(timeout=10)["calls"]

    assert built_when_the_reader_reads[0] is True
    assert [call["id"] for call in calls] == [price]
