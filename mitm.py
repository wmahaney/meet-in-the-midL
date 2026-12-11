from dataclasses import dataclass
from enum import Enum, IntFlag, auto
from itertools import combinations
import random
import statistics
from typing import Callable, Iterable, Optional

from custom_types import CostFunction, Edge, Graph, Path, Prime, Vertex, vPair
from maths_utils import (
    conj_path, edge_degree, end, reverse_edge, reverse_path, start,
)
from strategies import PartsIterator, PrimePartition, PrimePartitionIterator

# Sage is only needed to build graphs and to read or write cached results. Those
# imports happen inside the functions that use them, so the search itself can be
# imported and tested without Sage.

class Side(Enum):
    both = auto()
    left = auto()
    right = auto()

class SearchLimitReached(RuntimeError):
    """
    Raised when a search uses up `max_iterations` before its stopping condition
    fires. `counts` holds the edge evaluations made up to that point.
    """

    def __init__(self, max_iterations : int, counts : dict[Prime, int]):
        super().__init__(
            f"no stopping condition met within {max_iterations} iterations"
        )
        self.max_iterations = max_iterations
        self.counts = counts

def _pred(prev : dict[Vertex, list[Edge]], v : Vertex) -> Optional[Edge]:
    """
    First recorded predecessor edge of v that is not a self-loop, or None.
    A self-loop at v is recorded as a predecessor of v on cycle detection, so
    following it while walking back would never terminate.
    """
    return next((e for e in prev.get(v, []) if start(e) != end(e)), None)

def _reachable(G : Graph, s : Vertex, t : Vertex) -> bool:
    """Whether t can be reached from s in G (depth-first search)."""
    seen : set[Vertex] = {s}
    stack : list[Vertex] = [s]
    while stack:
        u = stack.pop()
        if u == t:
            return True
        for e in G.outgoing_edge_iterator(u):
            v = end(e)
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False

def graph_primes(G : Graph) -> list[Prime]:
    """The sorted edge degrees that occur in G. Scans every edge once."""
    degrees : set[Prime] = set()
    for v in G.vertices():
        for e in G.outgoing_edge_iterator(v):
            degrees.add(edge_degree(e))
    return sorted(degrees)

class StoppingCondition(IntFlag):
    none = 0
    MEET = auto()
    CYCLE = auto()
    MEET_CONJ = auto()
    ISOG_CONJ = auto()

def get_isogeny_cost(
        ell : Prime,
        formula : str = "modular",
    ) -> float:
    match formula:
        case "modular":
            return float(ell)
        case "sqrt":
            return float(ell) ** (1 / 2)
        case _:
            return float(ell) ** (3 / 2)

@dataclass
class MitMStrategy:
    r"""
    4 arguments may be passed that determine how a MitM style search is performed.

    - `parts_iterator` : B-smooth degree isogenies decompose into isogenies with prime degrees, forming a tree of prime partitions. This argument determines the order in which that tree is explored.
        **Options** (`PartsIterator`):
        - `non_inc` (default): partitions with non-increasing prime parts
        - `non_dec`: partitions with non-decreasing prime parts
    - `stopping_condition` : Standard MitM expands trees from the starting vertex and/or target until a collision is found. Other collisions of interest in the isogeny setting can also stop the search. Options can be combined with `|`.
        **Options** (`StoppingCondition`):
        - `none`: never stops on its own
        - `MEET` (default): halts when the two trees meet at a vertex
        - `CYCLE`: halts when a vertex is reached by two different paths
        - `MEET_CONJ`: halts when a vertex of one tree is Galois conjugate to a vertex of the other
        - `ISOG_CONJ`: halts when a vertex and its Galois conjugate are both reached by the same tree
        Searching for `MEET` requires both a starting vertex and a target; without them, `weighted_Mitm` raises `ValueError`.
    - `sides` : Search is typically conducted by expanding from both sides, but optionally just one can be chosen
        **Options** (`Side`):
        - `both` (default)
        - `left`: expand only from the starting vertex
        - `right`: expand only from the target vertex
    - `order_cost` : The cost of one ell-isogeny used to order the search. Partitions are explored in ascending total cost, so this should be the cost model the experiment is priced with.
        **Options:**
        - a formula name accepted by `get_isogeny_cost`: `"modular"` (default), `"sqrt"`, ...
        - any function from primes to positive floats. Results for such a strategy are never cached, since a function has no stable name to cache under.
    """
    parts_iterator : PartsIterator = PartsIterator.non_inc
    stopping_condition : StoppingCondition = StoppingCondition.MEET
    sides : Side = Side.both
    order_cost : str | CostFunction = "modular"

    def cost_function(self) -> CostFunction:
        """The function of ell that orders the search."""
        if isinstance(self.order_cost, str):
            formula = self.order_cost
            return lambda ell : get_isogeny_cost(ell, formula)
        return self.order_cost

    def is_cacheable(self) -> bool:
        return isinstance(self.order_cost, str)

    def __repr__(self) -> str:
        parts = [
            str(self.parts_iterator.value),
            str(self.stopping_condition.value),
            str(self.sides.value)
        ]
        # The default ordering keeps the directory names used before
        # `order_cost` existed, so earlier caches stay valid.
        if isinstance(self.order_cost, str):
            if self.order_cost != "modular":
                parts.append(self.order_cost)
        else:
            parts.append("custom")
        return ",".join(parts)

def weighted_Mitm(
        G : Graph,
        s : Optional[Vertex],
        t : Optional[Vertex],
        strategy : MitMStrategy,
        conjugate : Optional[Callable[[Vertex], Vertex]] = None,
        path : bool = False,
        primes : Optional[Iterable[Prime]] = None,
        max_iterations : Optional[int] = None,
    ) -> tuple[Optional[Path], dict[Prime, int]]:
    r"""
    Runs one search on G and returns `(path, counts)`.

    - `counts` maps each prime ell to the number of ell-edges evaluated before the search stopped.
    - `path` is the list of edges found when `path = True`, and None otherwise.
    - `primes` : the edge degrees to search over. Defaults to the degrees that occur in G, which costs one scan of every edge; pass `L` when it is known.
    - `max_iterations` : None (default) leaves the search unbounded. Otherwise at most this many degree sequences are drawn from the partition iterator, after which `SearchLimitReached` is raised.
    """

    stopping = strategy.stopping_condition
    sides = strategy.sides

    if sides != Side.right and s is None:
        raise ValueError("a starting vertex s is required unless sides is Side.right")
    if sides == Side.right and t is None:
        raise ValueError("Side.right requires a target vertex t")
    if max_iterations is not None and max_iterations < 0:
        raise ValueError("max_iterations must be None or non-negative")

    if s is not None and s == t:
        if path:
            return [], {}
        else:
            return None, {}

    # Without both endpoints the MEET condition can never fire, so the search would never halt.
    if (s is None or t is None) and stopping & StoppingCondition.MEET:
        raise ValueError("MEET stopping condition requires both s and t")

    # With only MEET as stopping condition, the search halts only if t is reachable from s.
    # If it is not, return now instead of expanding forever. Conjugation can connect
    # components, so the check is skipped when a conjugate map is given.
    if (
        s is not None
        and t is not None
        and conjugate is None
        and stopping == StoppingCondition.MEET
        and not _reachable(G, s, t)
    ):
        return None, {}

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def outgoing_edges_iterator_l(
            v : Vertex,
            l : Prime,
        ) -> Iterable[Edge]:

        edge_gen: Iterable[Edge] = G.outgoing_edge_iterator(v)
        for e in edge_gen:
            if edge_degree(e) == l:
                yield e

    # A frontier maps a degree sequence to the vertices reached by walks with
    # that sequence, in the order they were reached.
    root = PrimePartition.root().key()

    prev_f : dict[Vertex, list[Edge]] = {}
    reached_f : set[Vertex] = set()
    frontier_f : dict[tuple[int, ...], list[Vertex]] = {}
    dbl_reached : set[Vertex] = set()

    if s is not None:
        prev_f[s] = []
        reached_f.add(s)
        frontier_f[root] = [s]

    prev_b : dict[Vertex, list[Edge]] = {}
    reached_b : set[Vertex] = set()
    frontier_b : dict[tuple[int, ...], list[Vertex]] = {}

    if t is not None:
        prev_b[t] = []
        reached_b.add(t)
        frontier_b[root] = [t]

    edge_comp : dict[Prime, int] = {}

    # -------------------------------------------------------------------- #
    # Main iteration
    # -------------------------------------------------------------------- #

    def expand_one(
            g : PrimePartition,
            u : Vertex,
            frontier : dict[tuple[int, ...], list[Vertex]],
            prev : dict[Vertex, list[Edge]],
            reached : set[Vertex],
            other_reached : set[Vertex],
            dbl_reached : set[Vertex],
            stopping : StoppingCondition,
        ) -> StoppingCondition:

        ell = g[-1]
        prevs = prev[u]
        cond = StoppingCondition.none

        for edge in outgoing_edges_iterator_l(u, ell):
            rev = reverse_edge(edge)
            if rev in prevs:
                continue

            inc = edge_comp.get(ell, 0) + 1
            edge_comp[ell] = inc
            v = end(edge)

            if v in reached:
                # indicates a small cycle
                cond |= StoppingCondition.CYCLE
                prev[v].insert(0, edge)
                dbl_reached.add(v)

            reached.add(v)
            prev[v] = prev.get(v, []) + [edge]

            if v in other_reached:
                cond |= StoppingCondition.MEET

            if not conjugate is None:
                vc = conjugate(v)
                if vc in reached:
                    # either because its an Fp curve we've just added, or otherwise
                    # we have found a separable path from v to vc via s or t
                    cond |= StoppingCondition.ISOG_CONJ
                if vc in other_reached:
                    cond |= StoppingCondition.MEET_CONJ

            if cond & stopping:
                break

            frontier.setdefault(g.key(), []).append(v)
        return cond & stopping

    # -------------------------------------------------------------------- #
    # Main loop
    # -------------------------------------------------------------------- #

    start_b = 0 if sides != Side.right else 1
    b_bound = 2 if sides != Side.left else 1
    if primes is None:
        primes = graph_primes(G)
    gen = PrimePartitionIterator(
        strategy.parts_iterator, primes, strategy.cost_function()
    )

    """
    The loop invariant(s) depend on the strategy chosen. The loop exits when the stopping condition of interest is met, or when `max_iterations` degree sequences have been drawn.
    """

    b = start_b
    collision = 0
    iterations = 0
    while not collision:
        if max_iterations is not None:
            if iterations >= max_iterations:
                raise SearchLimitReached(max_iterations, edge_comp)
            iterations += 1
        g = next(gen)
        parent = g[:-1]
        parent_key = tuple(parent)
        for b in range(start_b, b_bound):
            if b == 0:
                for u in frontier_f.get(parent_key, ()):
                    collision = expand_one(
                        g, u, frontier_f, prev_f, reached_f, reached_b, dbl_reached, stopping
                    )
                    if collision:
                        break
            else:
                for u in frontier_b.get(parent_key, ()):
                    collision = expand_one(
                        g, u, frontier_b, prev_b, reached_b, reached_f, dbl_reached, stopping
                    )
                    if collision:
                        break
            if collision:
                break

    # -------------------------------------------------------------------- #
    # Reconstruct path
    # -------------------------------------------------------------------- #

    if not path:
        return None, edge_comp

    prev1 : Callable[[Vertex], Optional[Edge]]
    prev2 : Callable[[Vertex], Optional[Edge]]
    edge1 : Optional[Edge]
    edge2 : Optional[Edge]
    loop : Optional[Edge]
    path_f : Path = []
    path_b : Path = []

    if collision & StoppingCondition.MEET:
        meeting = reached_f.intersection(reached_b).pop()
        v1 = v2 = meeting
        prev1 = lambda v : _pred(prev_f, v)
        prev2 = lambda v : _pred(prev_b, v)

        edge1 = prev1(v1)
        edge2 = prev2(v2)
        path_f = []
        path_b = []
    elif collision & StoppingCondition.CYCLE:
        meeting = dbl_reached.pop()
        if b == 0:
            prev1 = lambda v : _pred(prev_f, v)
            prev2 = lambda v : _pred(prev_f, v)
            es = iter(prev_f.get(meeting, []))
        else:
            prev1 = lambda v : _pred(prev_b, v)
            prev2 = lambda v : _pred(prev_b, v)
            es = iter(prev_b.get(meeting, []))

        if collision == 2:
            edge1 = next(es, None)
            edge2 = next(es, None)
        else:
            loop = next(es, None)
            edge1 = edge2 = next(es, None)
            path_f = [loop] if not loop is None else []
    elif collision & StoppingCondition.ISOG_CONJ:
        assert not conjugate is None
        if b == 0:
            conj_set = map(conjugate, reached_f)
            meeting = reached_f.intersection(conj_set).pop()
            prev1 = lambda v : _pred(prev_f, v)
            prev2 = lambda v : _pred(prev_f, v)
        else:
            conj_set = map(conjugate, reached_b)
            meeting = reached_b.intersection(conj_set).pop()
            prev1 = lambda v : _pred(prev_b, v)
            prev2 = lambda v : _pred(prev_b, v)
        meeting_c = conjugate(meeting)
        assert not meeting_c is None
        edge1 = prev1(meeting)
        edge2 = prev2(meeting_c)
        path_f = []
        path_b = []
    elif collision & StoppingCondition.MEET_CONJ:
        assert not conjugate is None
        conj_set = map(conjugate, reached_b)
        meeting = reached_f.intersection(conj_set).pop()
        meeting_c = conjugate(meeting)
        assert not meeting_c is None
        prev1 = lambda v : _pred(prev_f, v)
        prev2 = lambda v : _pred(prev_b, v)
        edge1 = prev1(meeting)
        edge2 = prev2(meeting_c)
        frob : Edge = (meeting, meeting_c, "p,1")
        path_f = [frob]
        path_b = []
    else:
        raise ValueError
        
    # Walking back along recorded predecessors must reach the root without revisiting a vertex.
    seen_f : set[Vertex] = set()
    while edge1 is not None:
        meeting_s = start(edge1)
        if meeting_s in seen_f:
            raise RuntimeError("predecessor chain on the forward side revisits a vertex")
        seen_f.add(meeting_s)
        path_f = [edge1] + path_f
        edge1 = prev1(meeting_s)

    seen_b : set[Vertex] = set()
    while edge2 is not None:
        meeting_t = start(edge2)
        if meeting_t in seen_b:
            raise RuntimeError("predecessor chain on the backward side revisits a vertex")
        seen_b.add(meeting_t)
        path_b = [edge2] + path_b
        edge2 = prev2(meeting_t)

    if collision & StoppingCondition.ISOG_CONJ:
        assert not conjugate is None
        out = path_f + reverse_path(conj_path(path_b, conjugate))
    else:
        out = path_f + reverse_path(path_b)
    return out, edge_comp

# ---------------------------------------------------------------------------- #
# Sampling
# ---------------------------------------------------------------------------- #

def sample_vertices(
        vs : list[Vertex],
        k : int,
        seed : Optional[int] = None,
    ) -> list[Vertex]:
    """
    k distinct vertices, drawn without replacement. The same seed gives the same
    sample; seed = None draws a fresh one.
    """
    if k > len(vs):
        raise ValueError(f"cannot draw {k} distinct vertices from {len(vs)}")
    return random.Random(seed).sample(list(vs), k)

def sample_pairs(
        vs : list[Vertex],
        k : int,
        seed : Optional[int] = None,
    ) -> list[vPair]:
    """
    k distinct unordered pairs (s, t) with s != t, drawn without replacement.
    The same seed gives the same sample; seed = None draws a fresh one.
    """
    vs = list(vs)
    n = len(vs)
    total = n * (n - 1) // 2
    if k > total:
        raise ValueError(f"cannot draw {k} distinct pairs from {total}")
    rng = random.Random(seed)
    if 2 * k > total:
        return rng.sample(list(combinations(vs, 2)), k)
    chosen : dict[tuple[int, int], None] = {}
    while len(chosen) < k:
        i, j = rng.sample(range(n), 2)
        chosen[(min(i, j), max(i, j))] = None
    return [(vs[i], vs[j]) for i, j in chosen]

# ---------------------------------------------------------------------------- #
# Batch runs
# ---------------------------------------------------------------------------- #

def run_searches(
        G : Graph,
        strategy : MitMStrategy,
        samples : Optional[Iterable] = None,
        conjugate : Optional[Callable[[Vertex], Vertex]] = None,
        primes : Optional[Iterable[Prime]] = None,
        partner : Optional[Vertex] = None,
        max_iterations : Optional[int] = None,
        progress : bool = False,
    ) -> dict[vPair, dict[Prime, int]]:
    r"""
    Runs one search per sample and returns `{(s, t) : counts}`.

    - `Side.both` : `samples` is a list of pairs `(s, t)` with s != t. None means every unordered pair of vertices.
    - `Side.left` / `Side.right` : `samples` is a list of vertices to expand from. None means every vertex. The other endpoint is `partner` when the stopping condition involves the other tree (MEET, MEET_CONJ), with the first vertex of G as default; a sample equal to the partner is skipped. Otherwise there is no other endpoint and the key holds None in its place.

    Repeated samples are run once. Use `sample_vertices` or `sample_pairs` to draw seeded samples without repeats.
    """
    vs : list[Vertex] = list(G.vertices())
    if primes is None:
        primes = graph_primes(G)
    primes = list(primes)
    sides = strategy.sides

    pairs : list[vPair]
    if sides == Side.both:
        if samples is None:
            pairs = list(combinations(vs, 2))
        else:
            pairs = [(pair[0], pair[1]) for pair in samples]
            for pair in pairs:
                if pair[0] == pair[1]:
                    raise ValueError(f"sample pair {pair} has equal endpoints")
    elif sides in (Side.left, Side.right):
        needs_partner = bool(
            strategy.stopping_condition
            & (StoppingCondition.MEET | StoppingCondition.MEET_CONJ)
        )
        other : Optional[Vertex] = None
        if needs_partner:
            other = vs[0] if partner is None else partner
        roots = vs if samples is None else list(samples)
        roots = [v for v in roots if v != other]
        if sides == Side.left:
            pairs = [(v, other) for v in roots]
        else:
            pairs = [(other, v) for v in roots]
    else:
        raise ValueError(f"unknown side {sides!r}")

    pairs = list(dict.fromkeys(pairs))
    out : dict[vPair, dict[Prime, int]] = {}
    for i, pair in enumerate(pairs):
        if progress:
            print(f"progress : {round(100 * i / len(pairs), 2)}%", end="\r")
        out[pair] = weighted_Mitm(
            G, pair[0], pair[1], strategy,
            conjugate = conjugate, path = False,
            primes = primes, max_iterations = max_iterations,
        )[1]
    return out

def gen_MitM_cost_dict(
        p : Prime,
        L : list[Prime],
        strategy : MitMStrategy,
        samples : Optional[Iterable] = None,
        max_iterations : Optional[int] = None,
    ) -> dict[vPair, dict[Prime, int]]:
    from graphs import get_L_graph
    from maths_utils import get_conj_map
    G = get_L_graph(p, L)
    return run_searches(
        G, strategy, samples,
        conjugate = get_conj_map(p), primes = L,
        max_iterations = max_iterations, progress = True,
    )

def get_MitM_cost_dict(
        p : Prime,
        L : list[Prime],
        strategy : MitMStrategy,
        samples : Optional[Iterable] = None,
        max_iterations : Optional[int] = None,
    ) -> dict[vPair, dict[Prime, int]]:
    """
    Full runs (`samples = None`, no iteration bound, a named `order_cost`) are
    read from and written to the cache. Anything else is computed afresh.
    """
    cacheable = (
        samples is None
        and max_iterations is None
        and strategy.is_cacheable()
    )
    if not cacheable:
        return gen_MitM_cost_dict(p, L, strategy, samples, max_iterations)
    from data import DataSets, fetch_data, store_data
    try:
        data = fetch_data(p, L, DataSets.MITM, strategy)
    except FileNotFoundError:
        data = gen_MitM_cost_dict(p, L, strategy)
        store_data(p, L, DataSets.MITM, data, strategy)
    return data

def cost_pair(
        steps_dict : dict[Prime, int],
        cost : Optional[CostFunction],
    ) -> float:
    if cost is None:
        cost = lambda ell : get_isogeny_cost(ell)
    total_cost = sum(
        [n * cost(ell) for ell, n in steps_dict.items()]
    )
    return total_cost

def MitM_cost(
        p : Prime, L : list[Prime],
        strategy : MitMStrategy,
        samples : Optional[Iterable] = None,
        cost : Optional[CostFunction] = None,
    ) -> dict[vPair, float]:
    """
    Returns the total computation involved in a MitM attack for each pair, priced
    with `cost`. With `cost = None` the strategy's own `order_cost` is used, so the
    search order and the price agree.
    """
    cost_dict = get_MitM_cost_dict(p, L, strategy, samples)
    if cost is None:
        cost = strategy.cost_function()
    price : CostFunction = cost

    total_cost : Callable[[vPair], float] = (
        lambda pair : cost_pair(cost_dict[pair], price)
    )
    out = {pair : total_cost(pair) for pair in cost_dict}
    return out

def MitM_cost_summary(
        p : Prime,
        L : list[Prime],
        strategy : MitMStrategy,
        samples : Optional[Iterable] = None,
        cost_f : Optional[CostFunction] = None,
    ) -> tuple[float, float]:
    cost = MitM_cost(p, L, strategy, samples, cost_f).values()
    avg_comp = float(statistics.mean(cost))
    stdv = float(statistics.stdev(cost))
    data = avg_comp, stdv
    return data
