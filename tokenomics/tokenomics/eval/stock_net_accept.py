"""The stock-net accept rule (rebuild ruling 75's diagnostic arm, step 2): the accept turn as the default decision
(ADR-0062: today's auction bits and claim order), except that a composite bid the default accepts is **declined** when
its input need exceeds the producer's stock net of the inputs already promised: to its carried reservations and pending
claims (all of them), and to the bids accepted before it this turn (price-descending, the default's order). Priorities
stay the default's. A diagnostic rule played by a driver (it enters no student); the default acceptance checks capacity
only, never input stock (`domain/producing_agent.py` step 3), so an accepted composite without inputs holds its
capacity as a reservation until it expires (EXP-0172's `failed_ttl_inputs.sql`).

A declined bid's quantity stays unresolved and is routed again the next cycle while its order lives
(`Order.sub_rejected`); nothing in the domain changes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..domain.producing_agent import ProducingAgent, TurnDecision


def stock_net_decision(pa: ProducingAgent) -> tuple[TurnDecision, list[int]]:
    """The default decision with the stock-net declines; and the slots it declined (bids the default accepted)."""
    d = pa.default_turn_decision()
    lists = pa.turn_lists()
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
