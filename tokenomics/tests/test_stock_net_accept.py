"""The stock-net accept rule (`eval/stock_net_accept.py`, rebuild ruling 75's diagnostic arm): on a played world, at
every accept turn it declines only composite bids the default accepted, exactly those whose input need exceeds the stock
net of the inputs promised to the producer's held claims and to the bids it accepted before them; priorities stay."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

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
