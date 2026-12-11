"""
Small stand-ins for a Sage DiGraph, so the search can be tested without Sage.
"""
import random

from custom_types import Edge, Vertex


class FakeGraph:
    """Implements the two methods of `custom_types.Graph`."""

    def __init__(self, edges : list[Edge]):
        self.edges = list(edges)
        self._out : dict[Vertex, list[Edge]] = {}
        self._vertices : dict[Vertex, None] = {}
        for e in self.edges:
            self._out.setdefault(e[0], []).append(e)
            self._vertices[e[0]] = None
            self._vertices[e[1]] = None

    def outgoing_edge_iterator(self, v):
        return iter(self._out.get(v, []))

    def vertices(self):
        return list(self._vertices)


def undirected(pairs, ell = 2) -> list[Edge]:
    """
    Both directions of each pair, labelled "ell,i" with i separating parallel
    edges. A self-loop is added once.
    """
    edges : list[Edge] = []
    seen : dict[tuple, int] = {}
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            i = seen.get((x, y), 0)
            seen[(x, y)] = i + 1
            edges.append((x, y, f"{ell},{i}"))
            if x == y:
                break
    return edges


def random_cubic(n : int, seed : int) -> list[tuple[str, str]]:
    """Pairs of a simple 3-regular graph on n vertices (configuration model)."""
    rng = random.Random(seed)
    while True:
        points = [i for i in range(n) for _ in range(3)]
        rng.shuffle(points)
        pairs = [(points[i], points[i + 1]) for i in range(0, 3 * n, 2)]
        simple = all(a != b for a, b in pairs)
        if simple and len({frozenset(p) for p in pairs}) == len(pairs):
            return [(str(a), str(b)) for a, b in pairs]


def bfs_distance(edges : list[Edge], s : Vertex, t : Vertex):
    """Length of a shortest path from s to t, or None."""
    adj : dict[Vertex, list[Vertex]] = {}
    for a, b, _ in edges:
        adj.setdefault(a, []).append(b)
    dist = {s : 0}
    queue = [s]
    for u in queue:
        if u == t:
            return dist[u]
        for v in adj.get(u, []):
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return None


def assert_is_path(edges : list[Edge], path, s : Vertex, t : Vertex) -> None:
    """Every step is an edge of the graph and the steps chain from s to t."""
    edge_set = set(edges)
    assert path, "expected a non-empty path"
    assert path[0][0] == s
    assert path[-1][1] == t
    for e in path:
        assert e in edge_set
    for e, f in zip(path, path[1:]):
        assert e[1] == f[0]
