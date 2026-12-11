import random

import pytest

from graph_helpers import (
    FakeGraph, assert_is_path, bfs_distance, random_cubic, undirected,
)
from mitm import (
    MitMStrategy, SearchLimitReached, Side, StoppingCondition, weighted_Mitm,
)
from strategies import PartsIterator

MEET = MitMStrategy()
CYCLE_LEFT = MitMStrategy(
    stopping_condition = StoppingCondition.CYCLE, sides = Side.left
)


# ---- meeting in the middle ------------------------------------------------- #

def test_meet_on_a_path_graph():
    edges = undirected([("a", "b"), ("b", "c"), ("c", "d")])
    path, counts = weighted_Mitm(FakeGraph(edges), "a", "d", MEET, path = True)
    assert_is_path(edges, path, "a", "d")
    assert len(path) == 3
    assert counts == {2 : 3}


def test_equal_endpoints_cost_nothing():
    G = FakeGraph(undirected([("a", "b")]))
    assert weighted_Mitm(G, "a", "a", MEET) == (None, {})
    assert weighted_Mitm(G, "a", "a", MEET, path = True) == ([], {})


def _random_cubic_cases(seed, parts):
    edges = undirected(random_cubic(200, seed))
    G = FakeGraph(edges)
    rng = random.Random(seed)
    strategy = MitMStrategy(parts_iterator = parts)
    for _ in range(10):
        s, t = (str(v) for v in rng.sample(range(200), 2))
        yield edges, G, s, t, strategy, bfs_distance(edges, s, t)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("parts", list(PartsIterator))
def test_meet_returns_a_valid_path_on_random_cubic_graphs(seed, parts):
    for edges, G, s, t, strategy, distance in _random_cubic_cases(seed, parts):
        if distance is None:
            assert weighted_Mitm(G, s, t, strategy, path = True) == (None, {})
            continue
        path, counts = weighted_Mitm(G, s, t, strategy, path = True)
        assert_is_path(edges, path, s, t)
        assert len(path) >= distance
        assert sum(counts.values()) >= distance


@pytest.mark.xfail(
    strict = False,
    reason = "Known issue, present before this suite: when a vertex is reached "
             "twice, the later edge is put first in its predecessor list, so the "
             "walk-back can return a path longer than the shortest one. The "
             "edge counts are not affected.",
)
@pytest.mark.parametrize("seed", range(5))
def test_meet_path_is_shortest_on_random_cubic_graphs(seed):
    for edges, G, s, t, strategy, distance in _random_cubic_cases(seed, PartsIterator.non_inc):
        if distance is None:
            continue
        path, _ = weighted_Mitm(G, s, t, strategy, path = True)
        assert len(path) == distance


def test_path_through_mixed_degrees():
    edges = undirected([("a", "b")], 2) + undirected([("b", "c")], 3)
    path, counts = weighted_Mitm(FakeGraph(edges), "a", "c", MEET, path = True)
    assert_is_path(edges, path, "a", "c")
    assert counts == {2 : 1, 3 : 1}


# ---- cost ordering --------------------------------------------------------- #

def test_order_cost_decides_which_edges_are_tried_first():
    # s and t are joined by a 5-edge; s also starts a chain of 2-edges.
    edges = undirected([("s", "t")], 5) + undirected([("s", "a"), ("a", "b")], 2)
    G = FakeGraph(edges)

    # Cost ell: [2] and [2, 2] are cheaper than [5], so the chain is walked first.
    _, by_ell = weighted_Mitm(G, "s", "t", MEET)
    assert by_ell == {2 : 2, 5 : 1}

    # A cost that makes the 5-isogeny cheapest goes straight to t.
    cheap_five = MitMStrategy(order_cost = lambda ell : 1.0 if ell == 5 else 10.0)
    _, by_custom = weighted_Mitm(G, "s", "t", cheap_five)
    assert by_custom == {5 : 1}

    # sqrt: sqrt(5) < 2 * sqrt(2), so [5] is tried after [2] but before [2, 2].
    _, by_sqrt = weighted_Mitm(G, "s", "t", MitMStrategy(order_cost = "sqrt"))
    assert by_sqrt == {2 : 1, 5 : 1}


def test_primes_argument_restricts_the_search():
    edges = undirected([("s", "t")], 5) + undirected([("s", "a"), ("a", "t")], 2)
    G = FakeGraph(edges)
    _, counts = weighted_Mitm(G, "s", "t", MEET, primes = [2])
    assert set(counts) == {2}


# ---- cycles and self-loops ------------------------------------------------- #

def test_cycle_on_a_triangle():
    edges = undirected([("a", "b"), ("b", "c"), ("c", "a")])
    path, counts = weighted_Mitm(FakeGraph(edges), "a", None, CYCLE_LEFT, path = True)
    assert_is_path(edges, path, "a", "a")
    assert len(path) == 3
    assert counts == {2 : 3}


def test_cycle_on_a_double_edge():
    edges = undirected([("a", "b"), ("a", "b"), ("b", "c")])
    path, counts = weighted_Mitm(FakeGraph(edges), "a", None, CYCLE_LEFT, path = True)
    assert_is_path(edges, path, "a", "a")
    assert counts == {2 : 2}


@pytest.mark.parametrize("pairs", [
    [("a", "a"), ("a", "b")],                # loop at the start
    [("a", "b"), ("b", "b"), ("b", "c")],    # loop further in
])
def test_self_loops_terminate(pairs):
    edges = undirected(pairs)
    path, counts = weighted_Mitm(FakeGraph(edges), "a", None, CYCLE_LEFT, path = True)
    assert path is not None
    assert sum(counts.values()) >= 1


# ---- conjugation ----------------------------------------------------------- #

def test_isog_conj_fires_on_a_fixed_vertex():
    edges = undirected([("a", "b"), ("b", "fp")])
    conj = {"a" : "a'", "b" : "b'", "fp" : "fp"}.get
    strategy = MitMStrategy(
        stopping_condition = StoppingCondition.ISOG_CONJ, sides = Side.left
    )
    _, counts = weighted_Mitm(FakeGraph(edges), "a", None, strategy, conjugate = conj)
    assert counts == {2 : 2}


def test_meet_conj_joins_conjugate_vertices():
    edges = undirected([("s", "a"), ("t", "b")])
    conj = {"s" : "s", "t" : "t", "a" : "b", "b" : "a"}.get
    strategy = MitMStrategy(stopping_condition = StoppingCondition.MEET_CONJ)
    path, counts = weighted_Mitm(
        FakeGraph(edges), "s", "t", strategy, conjugate = conj, path = True
    )
    assert counts == {2 : 2}
    assert path[0][0] == "s" and path[-1][1] == "t"


# ---- sides ----------------------------------------------------------------- #

def test_right_side_needs_no_start():
    edges = undirected([("a", "b"), ("b", "c"), ("c", "a")])
    strategy = MitMStrategy(
        stopping_condition = StoppingCondition.CYCLE, sides = Side.right
    )
    _, counts = weighted_Mitm(FakeGraph(edges), None, "a", strategy)
    assert counts == {2 : 3}


def test_left_side_only_expands_from_the_start():
    edges = undirected([("a", "b"), ("b", "c"), ("c", "d")])
    strategy = MitMStrategy(sides = Side.left)
    _, counts = weighted_Mitm(FakeGraph(edges), "a", "d", strategy)
    assert counts == {2 : 3}


# ---- guards ---------------------------------------------------------------- #

def test_unreachable_target_returns_at_once():
    G = FakeGraph(undirected([("a", "b"), ("c", "d")]))
    assert weighted_Mitm(G, "a", "c", MEET) == (None, {})


def test_missing_endpoints_are_rejected():
    G = FakeGraph(undirected([("a", "b")]))
    with pytest.raises(ValueError):
        weighted_Mitm(G, "a", None, MEET)
    with pytest.raises(ValueError):
        weighted_Mitm(G, None, "a", CYCLE_LEFT)
    with pytest.raises(ValueError):
        weighted_Mitm(G, "a", None, MitMStrategy(
            stopping_condition = StoppingCondition.CYCLE, sides = Side.right
        ))


# ---- iteration bound ------------------------------------------------------- #

def test_default_bound_is_none_and_changes_nothing():
    edges = undirected(random_cubic(200, 7))
    G = FakeGraph(edges)
    unbounded = weighted_Mitm(G, "0", "100", MEET, path = True)
    roomy = weighted_Mitm(G, "0", "100", MEET, path = True, max_iterations = 10 ** 6)
    assert unbounded == roomy


def test_bound_stops_a_search_that_cannot_finish():
    # A path graph has no cycle, so CYCLE never fires.
    G = FakeGraph(undirected([("a", "b"), ("b", "c")]))
    with pytest.raises(SearchLimitReached) as info:
        weighted_Mitm(G, "a", None, CYCLE_LEFT, max_iterations = 50)
    assert info.value.max_iterations == 50
    assert info.value.counts == {2 : 2}


def test_bound_stops_a_search_with_no_stopping_condition():
    G = FakeGraph(undirected([("a", "b"), ("b", "c"), ("c", "a")]))
    strategy = MitMStrategy(stopping_condition = StoppingCondition.none)
    with pytest.raises(SearchLimitReached):
        weighted_Mitm(G, "a", "b", strategy, max_iterations = 20)


def test_bound_counts_degree_sequences():
    edges = undirected([("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")])
    G = FakeGraph(edges)
    strategy = MitMStrategy(sides = Side.left)
    # Reaching e from a needs the sequences [2], [2,2], [2,2,2], [2,2,2,2].
    with pytest.raises(SearchLimitReached):
        weighted_Mitm(G, "a", "e", strategy, max_iterations = 3)
    _, counts = weighted_Mitm(G, "a", "e", strategy, max_iterations = 4)
    assert counts == {2 : 4}


def test_zero_bound_and_negative_bound():
    G = FakeGraph(undirected([("a", "b")]))
    with pytest.raises(SearchLimitReached):
        weighted_Mitm(G, "a", "b", MEET, max_iterations = 0)
    with pytest.raises(ValueError):
        weighted_Mitm(G, "a", "b", MEET, max_iterations = -1)
