import pytest

from graph_helpers import FakeGraph, random_cubic, undirected
from maths_utils import label_edges
from mitm import (
    MitMStrategy, Side, StoppingCondition,
    cost_pair, get_isogeny_cost, run_searches, sample_pairs, sample_vertices,
)

VS = [str(i) for i in range(30)]


# ---- sampling -------------------------------------------------------------- #

def test_sample_vertices_is_seeded_and_distinct():
    a = sample_vertices(VS, 10, seed = 3)
    assert a == sample_vertices(VS, 10, seed = 3)
    assert a != sample_vertices(VS, 10, seed = 4)
    assert len(set(a)) == 10 and set(a) <= set(VS)
    with pytest.raises(ValueError):
        sample_vertices(VS, 31)


@pytest.mark.parametrize("k", [0, 1, 20, 300, 435])
def test_sample_pairs_is_seeded_and_distinct(k):
    pairs = sample_pairs(VS, k, seed = 5)
    assert pairs == sample_pairs(VS, k, seed = 5)
    assert len(pairs) == k
    assert all(s != t for s, t in pairs)
    assert len({frozenset(pair) for pair in pairs}) == k


def test_sample_pairs_rejects_too_many():
    with pytest.raises(ValueError):
        sample_pairs(VS, 436)    # 30 choose 2 = 435


# ---- batch runs ------------------------------------------------------------ #

@pytest.fixture
def cubic():
    return FakeGraph(undirected(random_cubic(40, 11)))


def test_both_sides_honours_samples(cubic):
    pairs = sample_pairs(cubic.vertices(), 15, seed = 2)
    out = run_searches(cubic, MitMStrategy(), pairs)
    assert list(out) == pairs


def test_both_sides_defaults_to_every_pair():
    G = FakeGraph(undirected([("a", "b"), ("b", "c"), ("c", "d")]))
    out = run_searches(G, MitMStrategy())
    assert len(out) == 6


def test_repeated_samples_run_once(cubic):
    v = cubic.vertices()
    out = run_searches(cubic, MitMStrategy(), [(v[0], v[1]), (v[2], v[3]), (v[0], v[1])])
    assert list(out) == [(v[0], v[1]), (v[2], v[3])]


def test_equal_endpoints_are_rejected(cubic):
    v = cubic.vertices()
    with pytest.raises(ValueError):
        run_searches(cubic, MitMStrategy(), [(v[0], v[0])])


def test_one_sided_run_without_partner_has_no_zero_entries(cubic):
    strategy = MitMStrategy(
        stopping_condition = StoppingCondition.CYCLE, sides = Side.left
    )
    out = run_searches(cubic, strategy)
    assert len(out) == len(cubic.vertices())
    assert all(t is None for _, t in out)
    assert all(sum(counts.values()) > 0 for counts in out.values())


def test_one_sided_meet_uses_a_partner_and_skips_it(cubic):
    strategy = MitMStrategy(sides = Side.left)
    vs = cubic.vertices()
    out = run_searches(cubic, strategy)
    assert len(out) == len(vs) - 1
    assert all(t == vs[0] and s != vs[0] for s, t in out)
    chosen = run_searches(cubic, strategy, partner = vs[5])
    assert all(t == vs[5] for _, t in chosen)


def test_right_side_keys(cubic):
    strategy = MitMStrategy(
        stopping_condition = StoppingCondition.CYCLE, sides = Side.right
    )
    samples = sample_vertices(cubic.vertices(), 5, seed = 1)
    out = run_searches(cubic, strategy, samples)
    assert list(out) == [(None, v) for v in samples]


# ---- strategies, costs, labels --------------------------------------------- #

def test_strategy_cache_names():
    assert repr(MitMStrategy()) == "1,1,1"
    assert repr(MitMStrategy(order_cost = "sqrt")) == "1,1,1,sqrt"
    custom = MitMStrategy(order_cost = lambda ell : 1.0)
    assert repr(custom) == "1,1,1,custom"
    assert MitMStrategy().is_cacheable() and not custom.is_cacheable()


def test_cost_pair():
    counts = {2 : 3, 3 : 1}
    assert cost_pair(counts, None) == 9.0
    assert cost_pair(counts, lambda ell : get_isogeny_cost(ell, "sqrt")) == pytest.approx(
        3 * 2 ** 0.5 + 3 ** 0.5
    )


def test_label_edges_matches_the_quadratic_version():
    raw = [("a", "b", "2"), ("a", "b", "2"), ("b", "a", "2"), ("a", "a", "2"), ("a", "b", "2")]
    seen, expected = [], []
    for edge in raw:
        expected.append((edge[0], edge[1], f"2,{seen.count(edge)}"))
        seen.append(edge)
    assert label_edges(raw, 2) == expected
    assert [e[2] for e in label_edges(raw, 2)] == ["2,0", "2,1", "2,0", "2,0", "2,2"]
