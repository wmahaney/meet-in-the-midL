from itertools import islice

import pytest

from strategies import PartsIterator, PrimePartitionIterator


def first(n, *args):
    return [list(g) for g in islice(PrimePartitionIterator(*args), n)]


def test_default_order_non_inc():
    assert first(8, PartsIterator.non_inc, [2, 3, 5]) == [
        [2], [3], [2, 2], [3, 2], [5], [2, 2, 2], [3, 3], [3, 2, 2],
    ]


def test_default_order_non_dec():
    assert first(8, PartsIterator.non_dec, [2, 3, 5]) == [
        [2], [3], [2, 2], [2, 3], [5], [2, 2, 2], [3, 3], [2, 2, 3],
    ]


def test_cost_changes_the_order():
    # sqrt(5) < 2 * sqrt(2), so [5] now comes before [2, 2].
    order = first(4, PartsIterator.non_inc, [2, 3, 5], lambda ell : ell ** 0.5)
    assert order == [[2], [3], [5], [2, 2]]


@pytest.mark.parametrize("strategy", list(PartsIterator))
@pytest.mark.parametrize("cost", [None, lambda ell : ell ** 0.5, lambda ell : ell ** 1.5])
def test_iterator_invariants(strategy, cost):
    primes = [2, 3, 7]
    price = (lambda ell : float(ell)) if cost is None else cost
    seen = set()
    last_total = 0.0
    for g in islice(PrimePartitionIterator(strategy, primes, cost), 300):
        key = tuple(g)
        # only the requested primes appear
        assert set(g) <= set(primes)
        # parts are monotone in the requested direction
        expected = sorted(g, reverse = strategy == PartsIterator.non_inc)
        assert list(g) == expected
        # each multiset once
        assert key not in seen
        # a partition never precedes its parent
        assert len(g) == 1 or key[:-1] in seen
        # total cost never decreases
        total = sum(price(ell) for ell in g)
        assert total >= last_total - 1e-9
        last_total = total
        seen.add(key)


def test_single_prime():
    assert first(3, PartsIterator.non_inc, [2]) == [[2], [2, 2], [2, 2, 2]]


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        PrimePartitionIterator(PartsIterator.non_inc, [])
    with pytest.raises(ValueError):
        PrimePartitionIterator(PartsIterator.non_inc, [2, 3], lambda ell : 0.0)
    with pytest.raises(ValueError):
        PrimePartitionIterator(PartsIterator.non_inc, [2, 3], lambda ell : -1.0)
