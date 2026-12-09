"""The learned accept head's stock input, as the superviser settled ruling 77's composition question (2026-12-09): the
stock-net rule (`eval/stock_net_accept.py`) nets each bid against the inputs promised to the bids **it** accepted
earlier this turn, a sequential decision; a head that scores every bid of a turn at once cannot see its own earlier
decisions. Its own-state input instead nets the inputs promised to the held claims and to the higher-priced composite
bids **the default decision** accepts, all known before the head acts.

`parallel_declines` is the decision that input implies (decline a default-accepted composite whose input need exceeds
it); it declines every bid the rule declines and possibly more (the rule does not net bids it declined). The share of
default-accepted composite bids on which the two differ, per supplier tier, is measured on the rule's own plays; above
5% in any tier it goes back to the superviser before round C is frozen. Measured, never played: the rule's decision is
the one the accept turn takes.
"""

from __future__ import annotations

from ..domain.producing_agent import ProducingAgent


def parallel_declines(pa: ProducingAgent) -> list[int]:
    """The slots a per-bid decision on the default-ordered net stock declines (default-accepted composites only)."""
    d = pa.default_turn_decision()
    lists = pa.turn_lists()
    net = dict(pa.inventory)
    for r in (*lists.reservations, *lists.pending):
        for p, q in r.bid.inputs.items():
            net[p] = net.get(p, 0) - q
    out: list[int] = []
    for j, b in enumerate(lists.bids):
        if not d.accept[j] or not b.is_composite():
            continue
        if any(net.get(p, 0) < q for p, q in b.inputs.items()):
            out.append(j)
        for p, q in b.inputs.items():  # the default accepted it: its need is promised whatever the head decides
            net[p] = net.get(p, 0) - q
    return out


def default_composites(pa: ProducingAgent) -> int:
    """The default-accepted composite bids of the turn (the measure's denominator)."""
    d = pa.default_turn_decision()
    return sum(1 for j, b in enumerate(pa.turn_lists().bids) if d.accept[j] and b.is_composite())
