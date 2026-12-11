from enum import Enum, auto
import heapq
from itertools import count
from typing import Any, Iterable, Optional

from custom_types import CostFunction, Prime

class PartsIterator(Enum):
    non_inc = auto()
    non_dec = auto()

def modular_cost(ell : Prime) -> float:
    """The default ordering cost: an ell-isogeny costs ell."""
    return float(ell)

class PrimePartition(list[int]):
    """
    A sequence of prime degrees, read in the order the isogenies are walked.
    """

    @classmethod
    def root(cls) -> "PrimePartition":
        """The root of the tree: the empty partition."""
        return cls()

    def is_root(self) -> bool:
        return len(self) == 0

    def parent(self) -> Optional["PrimePartition"]:
        """The partition this one extends, or None if this is the root."""
        if self.is_root():
            return None
        return PrimePartition(self[:-1])

    def key(self) -> tuple[int, ...]:
        """Hashable form, used to index the search frontier."""
        return tuple(self)

    def __repr__(self) -> str:
        return f"{list(self)}"

class PrimePartitionIterator:
    """
    Iterates over the PrimePartitions (except the root) whose parts lie in
    `primes`, in the order: total cost ascending; ties broken by most parts
    first; remaining ties broken by ascending lexicographic order.

    The total cost of a partition is the sum of `cost(ell)` over its parts. With
    the default cost (ell itself) and primes [2, 3, 5], non_inc gives

        [2] -> [3] -> [2,2] -> [3,2] -> [5] -> [2,2,2] -> [3,3] -> [3,2,2] -> ...

    `strategy` restricts the parts to be non-increasing (non_inc) or
    non-decreasing (non_dec) along the sequence, so each multiset of primes
    appears exactly once.

    Every partition is yielded after its parent. This needs `cost(ell) > 0` for
    every prime, which is checked on construction.
    """

    def __init__(
            self,
            strategy : PartsIterator,
            primes : Iterable[Prime],
            cost : Optional[CostFunction] = None,
        ):
        if strategy not in (PartsIterator.non_inc, PartsIterator.non_dec):
            raise ValueError(f"unknown parts iterator {strategy!r}")
        self._strategy = strategy
        self._primes : list[Prime] = sorted(set(int(ell) for ell in primes))
        if not self._primes:
            raise ValueError("at least one prime is required")
        cost = modular_cost if cost is None else cost
        self._cost : dict[Prime, float] = {
            ell : float(cost(ell)) for ell in self._primes
        }
        for ell, c in self._cost.items():
            if not c > 0:
                raise ValueError(f"cost of {ell} must be positive, got {c}")
        self._heap : list[tuple[Any, ...]] = []
        self._counter = count()
        for ell in self._primes:
            self._push(self._cost[ell], PrimePartition([ell]))

    def __iter__(self) -> "PrimePartitionIterator":
        return self

    def _extensions(self, last : Prime) -> list[Prime]:
        if self._strategy == PartsIterator.non_inc:
            return [ell for ell in self._primes if ell <= last]
        return [ell for ell in self._primes if ell >= last]

    def __next__(self) -> PrimePartition:
        total, *_, node = heapq.heappop(self._heap)
        for ell in self._extensions(node[-1]):
            self._push(total + self._cost[ell], PrimePartition([*node, ell]))
        return node

    def _push(self, total : float, node : PrimePartition) -> None:
        heapq.heappush(
            self._heap,
            (total, - len(node), list(node), next(self._counter), node)
        )
