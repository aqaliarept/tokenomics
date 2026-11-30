"""Row builders of the event record (add-event-store D1, prototype task 0.2). Pure functions over live domain
objects, called by `System` only when `record_events` is on; nothing here changes simulation state.

The snapshot (`snapshot_rows`) is the system's state at the end of a played cycle, taken before the next
`start_cycle`. `SNAPSHOT_COVERAGE` lists, per class, every instance attribute as recorded (the table that holds it)
or excluded (why); a test fails for an attribute in neither, so a new domain attribute must be decided here
(design D3.1)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from . import events as ev
from .events import Pairs

# --- keys and small encoders ---


def bid_key(producer: str, bid: Any) -> str:
    """A bid's stable key: producer, order, routed cycle and the placement ordinal the system stamps on the bid when it
    routes it (`Bid.ordinal`: earlier bids of that producer for that order in that cycle). Unique by construction."""
    return f"{producer}|{bid.order_id}|{bid.routed_cycle}|{bid.ordinal}"


def pairs(d: dict[Any, Any]) -> Pairs:
    return tuple(d.items())


# --- decisions and flows ---


def order_placed_row(cycle: int, order: Any) -> ev.OrderPlacedRow:
    kind = order.kind()
    if kind == "consumer":
        owner, detail, target, stamp = order.consumer_request.consumer_id, None, None, None
    elif kind == "replenishment":
        r = order.replenishment_request
        owner, detail, target, stamp = r.producer_id, None, order.funding_target(), order.cut_off_price()
    else:
        r = order.investment_request
        owner, detail, target, stamp = r.producer_id, r.type.name.lower(), order.funding_target(), order.cut_off_price()
    return ev.OrderPlacedRow(cycle, order.id, kind, owner, order.product, order.quantity, order.tokens, order.ttl,
                             detail, target, stamp)


def bid_routed_row(cycle: int, producer: str, agent: str, bid: Any) -> ev.BidRoutedRow:
    return ev.BidRoutedRow(cycle, bid_key(producer, bid), producer, agent, bid.order_id, bid.product, bid.quantity,
                           bid.tokens, pairs(bid.capacities), pairs(bid.inputs), bid.capacity_unit_price(),
                           bid.order_kind, bid.remaining_ttl)


def bid_outcome_row(cycle: int, producer: str, bid: Any, order_kind: str, outcome: str,
                    reason: str | None) -> ev.BidOutcomeRow:
    consumed = pairs(bid.inputs) if outcome == "completed" else ()
    burnt = bid.tokens if outcome == "accepted" else None
    return ev.BidOutcomeRow(cycle, bid_key(producer, bid), producer, bid.order_id, order_kind, outcome, reason,
                            bid.routed_cycle, pairs(bid.capacities), consumed, burnt)


def investment_measure(agent: Any, request: Any) -> tuple[str, str | None, int]:
    """What an investment of this type changes: (measure, capacity type, value now)."""
    t = request.type.name.lower()
    if t == "restoration":
        return "current_capacity", agent.restoration.type, agent.capacities[agent.restoration.type]
    if t == "upgrade":
        return "max_capacity", agent.upgrade.type, agent.max_capacities[agent.upgrade.type]
    return "inventory_limit", None, agent.inventory_limit


# --- the snapshot ---

_TELEMETRY_SERIES = ("routed", "accepted", "completed", "rejected", "failed", "completion_latency",
                     "failure_latency", "demand", "rejected_demand")


def snapshot_rows(system: Any) -> list[Any]:
    """Every row of the end-of-cycle state, in a fixed order."""
    c = system.cycle_counter
    rows: list[Any] = []
    rows.append(ev.SystemStateRow(c, getattr(system.id_gen, "_n", None), system.investment_fund))
    for pid, p in system.producing_agents.items():
        rows.append(ev.ProducerStateRow(
            c, pid, pairs(p.capacities), pairs(p.max_capacities), p.inventory_limit, p.requested_capacity,
            pairs(p.requested_capacity_by_type), p.funds, p.cut_off_price, pairs(p.outstanding_inbound),
            p.upgrade_running, p.restoration_running, p.inventory_expansion_running))
        for product, q in p.inventory.items():
            rows.append(ev.ProducerStockRow(c, pid, product, q))
        for kind, held in (("reserved", p.reservations), ("pending", p.pending)):
            for r in held:
                b = r.bid
                rows.append(ev.ReservationStateRow(
                    c, pid, kind, bid_key(pid, b), b.order_id, b.product, b.quantity, b.tokens, b.routed_cycle,
                    r.cycles_waited, r.priority, pairs(b.capacities), pairs(b.inputs)))
    for oid, o in system.orders.items():
        rows.append(ev.OrderStateRow(c, oid, o.kind(), o.product, o.quantity, o.tokens, o.funded, o.cycle_counter,
                                     o.accepted_qty, o.completed_qty, o.failed_qty, o.burnt_tokens))
    for cid, cons in system.consumers.items():
        rows.append(ev.ConsumerStateRow(c, cid, getattr(cons, "_balance", None), getattr(cons, "_cycle", None)))
    rows.extend(_telemetry_rows(c, system.telemetry))
    for aid, outs in system.last_sub_order_outcomes.items():
        for o in outs:
            rows.append(ev.SubOrderOutcomeStateRow(c, aid, o.order_id, o.producer_id, o.product, o.quantity,
                                                   o.outcome, o.reason))
    return rows


def _telemetry_rows(cycle: int, t: Any) -> Iterable[ev.TelemetryStateRow]:
    """The EMA series, each in key order: the series dicts are built from sets (`_EmaSeries.fold`), so their iteration
    order depends on the process's hash seed; sorted, two processes record the same rows in the same order."""
    for name in _TELEMETRY_SERIES:
        ema = getattr(t, "_" + name)._ema
        for key in sorted(ema, key=lambda k: (k[0], k[1]) if isinstance(k, tuple) else ("", k)):
            if isinstance(key, tuple):
                yield ev.TelemetryStateRow(cycle, name, key[0], key[1], ema[key])
            else:
                yield ev.TelemetryStateRow(cycle, name, None, key, ema[key])


# Every instance attribute, per class: ("recorded", table.column) or ("excluded", reason).
STATIC = ("excluded", "static: set at construction from the world tables")
SNAPSHOT_COVERAGE: dict[str, dict[str, tuple[str, str]]] = {
    "System": {
        "state": ("excluded", "phase flag; ORDERING at the snapshot by construction"),
        "id_gen": ("recorded", "system_state.id_counter"),
        "cycle_emission": STATIC,
        "order_ttl": STATIC,
        "fund_rule": STATIC,
        "last_fund_grants": ("excluded", "diagnostic copy of the fund pass under a rule; no agent reads it; "
                                         "the grants are fund_grant"),
        "investment_fund": ("recorded", "system_state.investment_fund"),
        "process_sheets": STATIC,
        "producing_agents": ("recorded", "producer_state / producer_stock / reservation_state"),
        "ordering_agents": ("excluded", "incoming and cmd_handled are cleared in complete_cycle before the snapshot"),
        "orders": ("recorded", "order_state"),
        "consumers": ("recorded", "consumer_state"),
        "cycle_counter": ("recorded", "the cycle column of every row"),
        "telemetry": ("recorded", "telemetry_state"),
        "_stream_view_cache": ("excluded", "cache of derived producer rows; None during complete_cycle"),
        "producer_infos": ("excluded", "derived from producer_state; refreshed at start_ordering"),
        "funding_priority": ("excluded", "cleared at start_ordering; the scores are funding_priority"),
        "last_sub_order_outcomes": ("recorded", "sub_order_outcome_state"),
        "_shock_schedule": STATIC,
        "_hits_by_cycle": STATIC,
        "_outages_by_cycle": STATIC,
        "product_stream_ordering": STATIC,
        "stream_products": STATIC,
        "record_events": ("excluded", "the recording flag"),
        "_events": ("excluded", "the record itself"),
        "start_ordering": ("excluded", "a per-instance method (the fund rule's copy or the recording wrapper), not state"),
    },
    "ProducingAgent": {
        "id": STATIC,
        "reservation_ttl": STATIC,
        "capacities": ("recorded", "producer_state.capacities"),
        "max_capacities": ("recorded", "producer_state.max_capacities"),
        "produces": STATIC,
        "sheets": STATIC,
        "degradation": STATIC,
        "restoration": STATIC,
        "upgrade": STATIC,
        "inventory_expansion": STATIC,
        "replenish_cost_per_unit": STATIC,
        "bids": ("excluded", "emptied by produce(); routed bids are bid_routed"),
        "requested_capacity": ("recorded", "producer_state.requested_capacity"),
        "requested_capacity_by_type": ("recorded", "producer_state.requested_by_type"),
        "funds": ("recorded", "producer_state.funds"),
        "cut_off_price": ("recorded", "producer_state.cut_off_price"),
        "inventory": ("recorded", "producer_stock"),
        "inventory_limit": ("recorded", "producer_state.inventory_limit"),
        "reservations": ("recorded", "reservation_state kind=reserved"),
        "pending": ("recorded", "reservation_state kind=pending"),
        "acceptance": ("excluded", "the run's acceptance rule (a policy, not state); None on the recorded paths"),
        "turn": ("excluded", "consumed by produce(); the decision is turn_decision"),
        "acceptance_stats": ("excluded", "diagnostic counters of the acceptance path; never observed"),
        "outstanding_inbound": ("recorded", "producer_state.outstanding_inbound"),
        "upgrade_running": ("recorded", "producer_state.upgrade_running"),
        "restoration_running": ("recorded", "producer_state.restoration_running"),
        "inventory_expansion_running": ("recorded", "producer_state.inventory_expansion_running"),
        "cmd_handled": ("excluded", "reset by produce(); False at the snapshot"),
    },
    "Order": {
        "id": ("recorded", "order_state.order_id"),
        "tokens": ("recorded", "order_state.tokens"),
        "product": ("recorded", "order_state.product"),
        "quantity": ("recorded", "order_state.quantity"),
        "consumer_request": ("recorded", "order_placed (the request at placement; immutable)"),
        "investment_request": ("recorded", "order_placed (immutable)"),
        "replenishment_request": ("recorded", "order_placed (immutable)"),
        "funded": ("recorded", "order_state.funded"),
        "placement_cycle": ("recorded", "order_placed.cycle"),
        "ttl": ("recorded", "order_placed.ttl"),
        "cycle_counter": ("recorded", "order_state.age"),
        "accepted_qty": ("recorded", "order_state.accepted_qty"),
        "completed_qty": ("recorded", "order_state.completed_qty"),
        "failed_qty": ("recorded", "order_state.failed_qty"),
        "burnt_tokens": ("recorded", "order_state.burnt_tokens"),
    },
    "_Reservation": {
        "bid": ("recorded", "reservation_state (key, order, product, quantity, tokens, bundle)"),
        "cycles_waited": ("recorded", "reservation_state.cycles_waited"),
        "priority": ("recorded", "reservation_state.priority"),
    },
    "Bid": {
        "capacities": ("recorded", "reservation_state.capacities"),
        "tokens": ("recorded", "reservation_state.tokens"),
        "order_id": ("recorded", "reservation_state.order_id"),
        "product": ("recorded", "reservation_state.product"),
        "inputs": ("recorded", "reservation_state.inputs"),
        "quantity": ("recorded", "reservation_state.quantity"),
        "routed_cycle": ("recorded", "reservation_state.routed_cycle"),
        "remaining_ttl": ("excluded", "read by no path after routing; bid_routed.remaining_ttl"),
        "order_kind": ("excluded", "bid_routed.order_kind; immutable after routing"),
        "ordinal": ("recorded", "reservation_state.bid_key (its last field)"),
    },
    "ScheduledConsumer": {
        "_id": STATIC,
        "_schedule": ("excluded", "static: the demand_schedule table"),
        "_cycle": ("recorded", "consumer_state.schedule_index"),
        "_balance": ("recorded", "consumer_state.balance"),
    },
    "ScriptedConsumer": {
        "_id": STATIC,
        "_product": STATIC,
        "_balance": ("recorded", "consumer_state.balance"),
    },
    "EconomyTelemetry": {
        "_alpha": STATIC,
        "_eps": STATIC,
        **{"_" + n: ("recorded", "telemetry_state series " + n) for n in _TELEMETRY_SERIES},
        "_pairs": ("excluded", "cache rebuilt from the series"),
    },
}
