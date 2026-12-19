"""Rebuild ruling 85 (25b99bd3), `eval/fit_routers.py`: `fit_split` equals `makeable_split` when the suppliers together
can make the order, sizes sub-orders at what each can make when they cannot (the remainder whole to one supplier that
can make nothing, else to the smallest), splits evenly when none can make anything, and always routes the whole
quantity and every token through the env's decode."""

from __future__ import annotations

import random

import numpy as np

from tokenomics.env.allocator import _allocate_int, allocate_suborders
from tokenomics.eval.fit_routers import fit_units
from tokenomics.eval.rotation_routers import split_logits


def _msplit(m: list[int], q: int) -> list[int]:
    """`ordering_makeable_split`'s units for one order (its body, per slot)."""
    made = np.asarray(m, dtype=np.float64)
    props = made / made.sum() if made.sum() > 0 else np.full(len(m), 1.0 / len(m))
    return list(_allocate_int(props, q))


def test_equal_to_makeable_split_when_the_sum_suffices() -> None:
    rng = random.Random(7)
    for _ in range(2000):
        n = rng.randint(1, 14)
        m = [rng.randint(0, 60) for _ in range(n)]
        if sum(m) == 0:
            continue
        q = rng.randint(1, sum(m))
        assert fit_units(m, q) == _msplit(m, q), (m, q)


def test_sub_orders_at_makeable_when_the_sum_falls_short() -> None:
    assert fit_units([3, 0, 5, 0], 20) == [3, 12, 5, 0]  # remainder whole to the lowest-index zero supplier
    assert fit_units([3, 7, 5], 20) == [8, 7, 5]  # none at zero: added to the smallest
    assert fit_units([4, 2, 2], 20) == [4, 14, 2]  # ties for the smallest: the lowest index
    assert fit_units([0, 0, 0], 7) == _msplit([0, 0, 0], 7) == [3, 2, 2]  # all zero: the even split
    rng = random.Random(11)
    for _ in range(2000):
        n = rng.randint(1, 14)
        m = [rng.randint(0, 20) for _ in range(n)]
        q = rng.randint(sum(m) + 1, sum(m) + 300) if sum(m) else rng.randint(1, 300)
        u = fit_units(m, q)
        assert sum(u) == q
        if sum(m):
            over = [i for i in range(n) if u[i] != m[i]]
            assert len(over) == 1 and u[over[0]] == m[over[0]] + q - sum(m)  # one supplier takes the remainder


def test_the_whole_quantity_and_every_token_routed_by_the_decode() -> None:
    rng = random.Random(3)
    for _ in range(1500):
        n = rng.randint(1, 14)
        m = [rng.randint(0, 40) for _ in range(n)]
        q = rng.randint(1, 1500)
        tokens = rng.randint(0, 50_000)
        units = fit_units(m, q)
        pids = [f"p{i}" for i in range(n)]
        subs = allocate_suborders(pids, split_logits(units), np.ones(n, dtype=bool), q, tokens)
        got = {s.producer_id: s.quantity for s in subs}
        assert got == {pids[i]: u for i, u in enumerate(units) if u > 0}, (m, q)
        assert sum(s.quantity for s in subs) == q and sum(s.tokens for s in subs) == tokens
