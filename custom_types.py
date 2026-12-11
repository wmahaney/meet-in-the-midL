from typing import Callable, Iterable, Optional, Protocol

type Prime = int
type Vertex = str
type Edge = tuple[Vertex, Vertex, str]
type Path = list[Edge]
type vPair = tuple[Optional[Vertex], Optional[Vertex]]
type CostFunction = Callable[[Prime], float]


class Graph(Protocol):
    """
    The part of a Sage DiGraph that the search uses. Any object with these two
    methods works, which is what lets the tests run without Sage.
    """

    def outgoing_edge_iterator(self, v: Vertex, /) -> Iterable[Edge]: ...

    def vertices(self) -> list[Vertex]: ...
