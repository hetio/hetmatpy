"""
Compare DWPC matrices to path traversal for every arrangement of repeated
metanodes, since each category of repeats has its own matrix method.
"""

import functools
import itertools
import random

import hetnetpy.hetnet
import hetnetpy.pathtools
import numpy
import pytest
import scipy.sparse

from hetmatpy.degree_weight import _dwpc_approx, categorize, dwpc, dwwc

# Differing node counts ensure that misaligned matrices raise errors.
# Five A nodes allow paths through five distinct A nodes.
node_counts = {"A": 5, "B": 4, "C": 4, "D": 3, "E": 3, "F": 2}


@functools.lru_cache
def get_pattern_graph():
    """
    Create a graph with two edge types, x and y, between every pair of
    metanodes, including a metanode and itself. Densities vary by edge type,
    such that intermediate dense_thresholds combine sparse and dense matrices.
    """
    rng = random.Random(6)
    metanode_pairs = list(itertools.combinations_with_replacement(node_counts, 2))
    metagraph = hetnetpy.hetnet.MetaGraph.from_edge_tuples(
        [(*pair, kind, "both") for pair in metanode_pairs for kind in "xy"],
        {name: name for name in [*node_counts, "x", "y"]},
    )
    graph = hetnetpy.hetnet.Graph(metagraph)
    for metanode, count in node_counts.items():
        for i in range(count):
            graph.add_node(metanode, i)
    for (source, target), kind in itertools.product(metanode_pairs, "xy"):
        density = rng.choice([0.6, 0.9] if source == target else [0.3, 0.6, 0.9])
        for i in range(node_counts[source]):
            for j in range(node_counts[target]):
                if source == target and i >= j:
                    continue
                if rng.random() < density:
                    graph.add_edge((source, i), (target, j), kind, "both")
    return graph


def get_patterns(max_length):
    """
    Return a metapath abbreviation for each way that metanodes can repeat.
    For example, AxAyB represents all metapaths of length 2 whose first two
    metanodes are the same and whose last differs. Edge types alternate.
    """
    patterns = ["A"]
    abbreviations = []
    for length in range(max_length):
        patterns = [
            pattern + "xy"[length % 2] + metanode
            for pattern in patterns
            for metanode in "ABCDEF"[: len(set(pattern) - {"x", "y"}) + 1]
        ]
        abbreviations.extend(patterns)
    return abbreviations


def traverse(graph, metapath, damping):
    """Compute a DWPC matrix from the paths found by hetnetpy."""
    source = metapath.source().identifier
    target = metapath.target().identifier
    matrix = numpy.zeros((node_counts[source], node_counts[target]))
    for i in range(node_counts[source]):
        paths = hetnetpy.pathtools.paths_from(
            graph, (source, i), metapath, duplicates=False
        )
        for path in paths:
            j = path.target().identifier
            matrix[i, j] += hetnetpy.pathtools.DWPC([path], damping_exponent=damping)
    return matrix


@pytest.mark.parametrize("abbreviation", get_patterns(max_length=5))
def test_dwpc_matches_traversal(abbreviation):
    graph = get_pattern_graph()
    metapath = graph.metagraph.metapath_from_abbrev(abbreviation)
    expected = traverse(graph, metapath, damping=0.4)
    # The general method is slow and applies dense_threshold only at the end
    general = categorize(metapath) in {"long_repeat", "other"}
    for dense_threshold in (0.5,) if general else (0, 0.5, 0.7, 1):
        _, _, matrix = dwpc(
            graph, metapath, damping=0.4, dense_threshold=dense_threshold
        )
        if scipy.sparse.issparse(matrix):
            matrix = matrix.toarray()
        assert type(matrix) is numpy.ndarray
        assert matrix == pytest.approx(expected)


@pytest.mark.parametrize(
    "abbreviation", [*get_patterns(4), "AxAyBxByAxA", "AxByAxAyBxA"]
)
def test_dwpc_approx_bounds(abbreviation):
    """
    The approximation ignores some repeated nodes, but not any edges, so it is
    between the exact value and the DWWC for every pair of nodes.
    """
    graph = get_pattern_graph()
    metapath = graph.metagraph.metapath_from_abbrev(abbreviation)
    if categorize(metapath) == "no_repeats":
        pytest.skip("no repeated metanodes to approximate")
    _, _, approx = _dwpc_approx(graph, metapath, damping=0.4)
    _, _, upper = dwwc(graph, metapath, damping=0.4)
    assert (traverse(graph, metapath, damping=0.4) <= approx + 1e-9).all()
    assert (approx <= upper + 1e-9).all()
