"""The stock-net accept rule (`eval/stock_net_accept.py`, rebuild ruling 75's diagnostic arm): on a played world, at
every accept turn it declines only composite bids the default accepted, exactly those whose input need exceeds the stock
net of the inputs promised to the producer's held claims and to the bids it accepted before them; priorities stay."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from tokenomics.env import TokenomicsAECEnv
from tokenomics.env.producer_turns import default_fund_policy
from tokenomics.eval import baselines as bl
from tokenomics.eval import stock_net_accept as S
from tokenomics.eval.events import record
from tokenomics.eval.rotation_routers import ordering_round_robin
from tokenomics.eval.runner import run_episode


def test_the_rule_on_a_played_world() -> None:
    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=20, producer_turns=True)
    base = bl.producing_policy("entity_planner_buyahead_k5_rf5")
    acc = S.StockNetAccept()
    checked = {"declined": 0, "accepted_composite": 0}

    def accept(e: Any, agent: str) -> Any:
        pa = e.system.producing_agents[e._role[agent][1]]
        d0 = pa.default_turn_decision()
        dec, declined = S.stock_net_decision(pa)
        lists = pa.turn_lists()
        assert dec.bid_priority == d0.bid_priority and dec.reservation_priority == d0.reservation_priority
        net = dict(pa.inventory)
        for r in (*lists.reservations, *lists.pending):
            for p, q in r.bid.inputs.items():
                net[p] = net.get(p, 0) - q
        for j, b in enumerate(lists.bids):
            if not d0.accept[j]:
                assert not dec.accept[j]
                continue
            short = b.is_composite() and any(net.get(p, 0) < q for p, q in b.inputs.items())
            assert dec.accept[j] == (not short) and (j in declined) == short
            if dec.accept[j] and b.is_composite():
                checked["accepted_composite"] += 1
                for p, q in b.inputs.items():
                    net[p] -= q
            checked["declined"] += int(short)
        return acc(e, agent)

    run_episode(env, base, ordering_round_robin, seed=1, fund_policy=default_fund_policy, accept_policy=accept)
    assert acc.rows and checked["accepted_composite"] > 0 and checked["declined"] > 0  # both cases exercised
    assert sum(r["declined"] for r in acc.rows) == checked["declined"]


def test_the_declines_are_read_by_a_query(tmp_path: Any) -> None:
    """A recorded play with the rule: `accept_rule_by_tier.sql` over the dataset sums to the rule's own rows."""
    from pathlib import Path

    from tokenomics.eval.events import driver_tables, store
    from tokenomics.eval.events import rb_record as rr

    cfg = replace(record.world_config(3, regime="calm"), fund_mechanism="spend_receipts")
    env = TokenomicsAECEnv(config=cfg, horizon=20, producer_turns=True)
    env.record_events = True
    acc = S.StockNetAccept()
    run_episode(env, bl.producing_policy("entity_planner_buyahead_k5_rf5"), ordering_round_robin, seed=1,
                fund_policy=default_fund_policy, accept_policy=acc)
    eid = record.episode_id("acc-test", "stocknet")
    segs = rr.Segments(tmp_path, "acc-test")
    rr.write_job(tmp_path / "work" / str(eid), eid,
                 rr.job_tables(env, dataset="acc-test", job_key="stocknet", arm="stocknet", world="w-a", world_seed=3,
                               seed=1, horizon=20, seconds=0.0),
                 {"accept_rule": [dict(x, seq=i) for i, x in enumerate(acc.rows)]})
    segs.close([(eid, tmp_path / "work" / str(eid))])
    segs.finish("0" * 40)
    con = store.connect()
    store.attach_views(con, str(tmp_path / "dataset"))
    driver_tables.attach_views(con, str(tmp_path / "dataset"))
    sql = (Path(store.__file__).parent / "analyses" / "accept_rule_by_tier.sql").read_text()
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    for k in ("bids", "default_accepted", "declined", "declined_units"):
        assert sum(r[k] for r in rows) == sum(x[k] for x in acc.rows)
    assert sum(r["declined"] for r in rows) > 0 and {r["tier"] for r in rows} <= {"raw", "intermediate", "final"}


class _Bid:
    def __init__(self, price: float, inputs: dict, qty: int = 1) -> None:
        self.p, self.inputs, self.quantity, self.capacities = price, inputs, qty, {"c": 1}

    def capacity_unit_price(self) -> float:
        return self.p

    def is_composite(self) -> bool:
        return bool(self.inputs)


class _Res:
    def __init__(self, inputs: dict) -> None:
        self.bid = _Bid(0.0, inputs)


class _PA:
    def __init__(self, bids: list, held: list, stock: dict) -> None:
        from tokenomics.domain.producing_agent import TurnDecision, TurnLists

        self.inventory = stock
        self._lists = TurnLists(tuple(bids), tuple(held), ())
        n = len(bids)
        self._d = TurnDecision(tuple([True] * n), tuple(float(n - i) for i in range(n)), tuple(0.0 for _ in held), ())

    def turn_lists(self) -> Any:
        return self._lists

    def default_turn_decision(self) -> Any:
        return self._d


def test_two_composites_competing_for_one_unit() -> None:
    """The higher-priced composite keeps the one unit of stock, the lower-priced is declined; a held reservation's full
    need is netted first (the rule's conservatism); a primal bid is never declined."""
    hi, lo, raw = _Bid(5.0, {7: 1}), _Bid(2.0, {7: 1}), _Bid(1.0, {})
    dec, declined = S.stock_net_decision(_PA([hi, lo, raw], [], {7: 1}))
    assert dec.accept == (True, False, True) and declined == [1]
    dec, declined = S.stock_net_decision(_PA([hi, lo, raw], [_Res({7: 1})], {7: 1}))
    assert dec.accept == (False, False, True) and declined == [0, 1]
    dec, _ = S.stock_net_decision(_PA([hi, lo], [], {7: 2}))
    assert dec.accept == (True, True)
    with pytest.raises(ValueError):
        S.stock_net_decision(_PA([lo, hi], [], {7: 1}))  # not price-descending
