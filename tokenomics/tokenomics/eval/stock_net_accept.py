"""The stock-net accept rule (rebuild ruling 75's diagnostic arm, step 2): the accept turn as the default decision
(ADR-0062: today's auction bits and claim order), except that a composite bid the default accepts is **declined** when
its input need exceeds the producer's stock net of the inputs already promised: to its carried reservations and pending
claims (all of them), and to the bids accepted before it this turn (price-descending, the default's order). Priorities
stay the default's. A diagnostic rule played by a driver (it enters no student); the default acceptance checks capacity
only, never input stock (`domain/producing_agent.py` step 3), so an accepted composite without inputs holds its
capacity as a reservation until it expires (EXP-0172's `failed_ttl_inputs.sql`).

**Conservative by rule (the director's: net of promised inputs):** a carried reservation or pending claim still waiting
for inputs nets its **full** input need, although it consumes nothing until all its inputs are present; so a bid is
declined whenever the stock does not cover every claim already promised, even claims that may wait further.

Two more, by construction: a carried reservation that fails at its lifetime this cycle is still netted (the default's
`_new_work_budget` releases its capacity); and capacity a decline frees is not offered to bids the default rejected
(the rule only turns accepts into declines). Netting the pending claims and the bids accepted earlier this turn extends
the ruling's "held reservations".

**Order:** the bids are walked in the accept turn's slot order, `turn_lists().bids`, which is price-descending (stable,
as the auction sorts; asserted), the order the default decision accepts them in: of two composites competing for the
same stock the higher-priced keeps it.

A declined bid's quantity stays unresolved and is routed again the next cycle while its order lives
(`Order.sub_rejected`); nothing in the domain changes. The declines are recorded per accept turn in the driver table
`accept_rule` (`StockNetAccept.rows`, written by the driver) and read by `eval/events/analyses/accept_rule_by_tier.sql`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..domain.producing_agent import ProducingAgent, TurnDecision


def stock_net_decision(pa: ProducingAgent) -> tuple[TurnDecision, list[int]]:
    """The default decision with the stock-net declines; and the slots it declined (bids the default accepted)."""
    d = pa.default_turn_decision()
    lists = pa.turn_lists()
    prices = [b.capacity_unit_price() for b in lists.bids]
    if any(a < b for a, b in zip(prices, prices[1:])):
        raise ValueError("turn_lists().bids must be price-descending (the default decision's order)")
    net = dict(pa.inventory)
    for r in (*lists.reservations, *lists.pending):
        for p, q in r.bid.inputs.items():
            net[p] = net.get(p, 0) - q
    accept = list(d.accept)
    declined: list[int] = []
    for j, b in enumerate(lists.bids):
        if not accept[j] or not b.is_composite():
            continue
        if any(net.get(p, 0) < q for p, q in b.inputs.items()):
            accept[j] = False
            declined.append(j)
            continue
        for p, q in b.inputs.items():
            net[p] = net.get(p, 0) - q
    return TurnDecision(tuple(accept), d.bid_priority, d.reservation_priority, d.pending_priority), declined


class StockNetAccept:
    """The accept policy `(env, agent) -> action`; per producer-cycle it keeps what the rule changed (`rows`: cycle,
    producer, bids, default accepted, declined by the rule, declined units), for a driver table."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def __call__(self, env: Any, agent: str) -> np.ndarray:
        from ..env.producer_turns import accept_slots, encode_accept_action

        pid = env._role[agent][1]
        pa = env.system.producing_agents[pid]
        dec, declined = stock_net_decision(pa)
        bids = pa.turn_lists().bids
        self.rows.append({"cycle": int(env.system.cycle_counter), "producer": pid, "bids": len(bids),
                          "default_accepted": sum(pa.default_turn_decision().accept), "declined": len(declined),
                          "declined_units": sum(int(bids[j].quantity) for j in declined)})
        return encode_accept_action(dec, accept_slots(env.spec_))
