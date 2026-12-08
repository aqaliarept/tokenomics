"""Replay an episode from its recorded decisions (add-event-store D3.2, prototype task 0.2): the domain is built from
the world configuration, the recorded demand and shock schedules, then driven cycle by cycle with the recorded
decoded commands (producer commands, fund-turn scores, ordering commands, accept-turn decisions). No policy, no
network, no torch. The replayed record is compared with the recorded one, table by table.

The world is rebuilt from the `world_config` row (the canonical JSON `load_config` reads) its episode names by digest;
a digest that does not match is refused. An episode on the acceptance-rule path (`replayable = false`) is refused: its
decisions are not recorded. The episode-row comparison covers the fields derivable from the domain's `CycleResult`s."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from ...domain import events as ev, partial_delivery
from ...domain.fund_use import build_system  # `domain.build_system` unless the stored world sets `fund_use`
from ...domain.consumer import ScheduledConsumer, ScriptedConsumer
from ...domain.ordering_agent import OrderingAgentCommand, SubOrder
from ...domain.producing_agent import ProducingAgentCommand, TurnDecision
from ...domain.shocks import shock_model_from_dict
from ...env.aec_env import cycle_reward
from . import store
from .world import config_digest, config_from_json

DECISION_AND_STATIC = ("episodes", "demand_schedule", "shock_schedule", "consumer_state", "producer_command",
                       "funding_priority", "turn_decision", "ordering_command")


class NotReplayable(ValueError):
    """The episode's decisions are not all recorded (the acceptance-rule path)."""


def load_tables(con: Any, episode_id: int) -> dict[str, list[dict[str, Any]]]:
    """What a replay reads: the decision and schedule tables of one episode and its world's configuration JSON."""
    tables = {t: store.read_table(con, t, episode_id) for t in DECISION_AND_STATIC}
    tables["world_config"] = [{"config_digest": tables["episodes"][0]["config_digest"],
                               "config": store.read_config(con, tables["episodes"][0]["config_digest"])}]
    return tables
ROW_FIELDS = ("cycles", "dead", "consumer_completed", "consumer_completed_units", "investment_completed",
              "replenishment_completed", "consumer_rejected", "consumer_rejected_units", "investment_rejected",
              "replenishment_rejected", "in_progress", "holding_units", "return")


def _by_cycle(rows: Sequence[Mapping[str, Any]]) -> dict[int, list[Mapping[str, Any]]]:
    out: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        out[int(r["cycle"])].append(r)
    return out


def _acting_order(rows: Sequence[Mapping[str, Any]], key: str, everyone: Sequence[str]) -> list[str]:
    """The agents in the order the recorded rows show them acting (rows come in (cycle, seq) order), then any agent
    with no row in the system's order. The env acts in its own agent order (sorted ids), which can differ from the
    configuration's order the system iterates; replaying in the recorded order reproduces both the decisions' order
    and every row's `seq` (DIAGNOSTICS 44)."""
    seen = list(dict.fromkeys(str(r[key]) for r in rows))
    return seen + [a for a in everyone if a not in set(seen)]


def _consumers(tables: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Consumers from the demand schedule; a consumer whose recorded state has no schedule index is a
    `ScriptedConsumer` (its schedule is the one entry it repeats)."""
    sched: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in tables["demand_schedule"]:
        sched[r["consumer"]].append((int(r["product"]), int(r["quantity"])))
    scripted = {r["consumer"] for r in tables["consumer_state"] if r["schedule_index"] is None}
    return {cid: ScriptedConsumer(cid, entries[0][0]) if cid in scripted else ScheduledConsumer(cid, list(entries))
            for cid, entries in sched.items()}


def replay_episode(tables: Mapping[str, Sequence[Mapping[str, Any]]]
                   ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Returns (replayed rows per table, replayed episode-row fields). `tables` is `load_tables`' result."""
    episode = tables["episodes"][0]
    if not episode["replayable"]:
        raise NotReplayable("the episode ran under an acceptance rule; its decisions are not recorded")
    cfg = config_from_json(tables["world_config"][0]["config"])
    if config_digest(cfg) != episode["config_digest"]:
        raise ValueError("the stored world configuration does not rebuild to the episode's digest")
    product_stream_ordering = bool(episode["product_stream_ordering"])
    n_cycles, turns = int(episode["cycles"]), bool(episode["producer_turns"])
    shocks = shock_model_from_dict({"events": [json.loads(r["event"]) for r in tables["shock_schedule"]]}).events
    system = build_system(cfg, _consumers(tables), product_stream_ordering=product_stream_ordering,
                          shock_schedule=tuple(shocks), record_events=True)
    partial_delivery.apply(system, cfg)  # ADR-0069: the recorded world's rule (no-op when unset)
    cmds = _by_cycle(tables["producer_command"])
    prios = _by_cycle(tables["funding_priority"])
    orders = _by_cycle(tables["ordering_command"])
    turn_rows = _by_cycle(tables["turn_decision"])
    log: list[tuple[object, ...]] = []
    totals: dict[str, Any] = {k: 0 for k in ROW_FIELDS if k not in ("dead", "return")}
    totals["return"] = 0.0
    for c in range(1, n_cycles + 1):
        by_producer = {r["producer"]: r for r in cmds[c]}
        for pid in _acting_order(cmds[c], "producer", list(system.producing_agents)):
            r = by_producer[pid]
            system.producing_agent_action(pid, ProducingAgentCommand(
                r["do_restoration"], r["do_upgrade"], r["do_inventory_expansion"],
                {int(k): int(v) for k, v in json.loads(r["replenishments"])}))
        if turns:
            scores: dict[str, dict[int, float]] = defaultdict(dict)
            for r in prios[c]:
                scores[r["producer"]][int(r["slot"])] = float(r["score"])
            for pid in _acting_order(prios[c], "producer", list(system.producing_agents)):
                system.set_funding_priorities(pid, [scores[pid][i] for i in range(len(scores[pid]))])
        system.start_ordering()
        per_agent: dict[str, dict[str, list[SubOrder]]] = defaultdict(dict)
        for r in orders[c]:
            per_agent[r["agent"]].setdefault(r["order_id"], []).append(
                SubOrder(r["producer"], int(r["quantity"]), int(r["tokens"])))
        for aid in _acting_order(orders[c], "agent", list(system.ordering_agents)):
            system.ordering_agent_action(aid, OrderingAgentCommand(per_agent.get(aid, {})))
        if turns:
            decided = {r["producer"]: r for r in turn_rows[c]}
            for pid in _acting_order(turn_rows[c], "producer", list(system.producing_agents)):
                d = decided[pid]
                system.set_producer_turn(pid, TurnDecision(
                    tuple(d["accept"]), tuple(d["bid_priority"]), tuple(d["reservation_priority"]),
                    tuple(d["pending_priority"])))
        result = system.complete_cycle()
        log.append(result.events)
        held = sum(p.inventory_units() for p in system.producing_agents.values())
        reward = cycle_reward(result, held, len(system.producing_agents))
        totals["cycles"] += 1
        totals["return"] += reward
        totals["holding_units"] += held
        for k in ("consumer_completed", "consumer_completed_units", "investment_completed",
                  "replenishment_completed", "consumer_rejected", "consumer_rejected_units",
                  "investment_rejected", "replenishment_rejected", "in_progress"):
            totals[k] += getattr(result, k)
    totals["dead"] = system.is_dead()
    return store.events_by_table(log), totals


def compare_rows(recorded: Mapping[str, Sequence[Mapping[str, Any]]],
                 replayed: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, str]:
    """Table -> '' when equal, else the first difference. Every event table of the schema is compared."""
    problems: dict[str, str] = {}
    for table in ev.TABLES:
        a, b = list(recorded.get(table, ())), list(replayed.get(table, ()))
        if len(a) != len(b):
            problems[table] = f"{len(a)} recorded rows, {len(b)} replayed"
            continue
        for i, (x, y) in enumerate(zip(a, b)):
            if dict(x) != dict(y):
                diff = {k: (x[k], y.get(k)) for k in x if x[k] != y.get(k)}
                problems[table] = f"row {i}: {diff}"
                break
    return problems


def compare_episode_row(recorded_row_json: str, replayed: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Fields of the recorded episode row that differ from the replayed ones (empty = equal)."""
    rec = json.loads(recorded_row_json)
    return {k: (rec[k], replayed[k]) for k in ROW_FIELDS if rec[k] != replayed[k]}
