"""Replay an episode from its recorded decisions (add-event-store D3.2, prototype task 0.2): the domain is built from
the world configuration, the recorded demand and shock schedules, then driven cycle by cycle with the recorded
decoded commands (producer commands, fund-turn scores, ordering commands, accept-turn decisions). No policy, no
network, no torch. The replayed record is compared with the recorded one, table by table.

Prototype scope: the configuration is passed in (rebuilt from the generator reference), not rebuilt from the
`world_*` tables; the episode-row comparison covers the fields derivable from the domain's `CycleResult`s."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from ...domain import build_system, events as ev
from ...domain.config import Configuration
from ...domain.consumer import ScheduledConsumer, ScriptedConsumer
from ...domain.ordering_agent import OrderingAgentCommand, SubOrder
from ...domain.producing_agent import ProducingAgentCommand, TurnDecision
from ...domain.shocks import shock_model_from_dict
from ...env.aec_env import cycle_reward
from . import store

DECISION_AND_STATIC = ("episodes", "demand_schedule", "shock_schedule", "consumer_state", "producer_command",
                       "funding_priority", "turn_decision", "ordering_command")
ROW_FIELDS = ("cycles", "dead", "consumer_completed", "consumer_completed_units", "investment_completed",
              "replenishment_completed", "consumer_rejected", "consumer_rejected_units", "investment_rejected",
              "replenishment_rejected", "in_progress", "holding_units", "return")


def _by_cycle(rows: Sequence[Mapping[str, Any]]) -> dict[int, list[Mapping[str, Any]]]:
    out: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        out[int(r["cycle"])].append(r)
    return out


def _consumers(tables: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Consumers from the demand schedule; a consumer whose recorded state has no schedule index is a
    `ScriptedConsumer` (its schedule is the one entry it repeats)."""
    sched: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in tables["demand_schedule"]:
        sched[r["consumer"]].append((int(r["product"]), int(r["quantity"])))
    scripted = {r["consumer"] for r in tables["consumer_state"] if r["schedule_index"] is None}
    return {cid: ScriptedConsumer(cid, entries[0][0]) if cid in scripted else ScheduledConsumer(cid, list(entries))
            for cid, entries in sched.items()}


def replay_episode(cfg: Configuration, tables: Mapping[str, Sequence[Mapping[str, Any]]], *,
                   product_stream_ordering: bool = False) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Returns (replayed rows per table, replayed episode-row fields). `tables` holds `DECISION_AND_STATIC`."""
    episode = tables["episodes"][0]
    n_cycles, turns = int(episode["cycles"]), bool(episode["producer_turns"])
    shocks = shock_model_from_dict({"events": [json.loads(r["event"]) for r in tables["shock_schedule"]]}).events
    system = build_system(cfg, _consumers(tables), product_stream_ordering=product_stream_ordering,
                          shock_schedule=tuple(shocks), record_events=True)
    cmds = _by_cycle(tables["producer_command"])
    prios = _by_cycle(tables["funding_priority"])
    orders = _by_cycle(tables["ordering_command"])
    turn_rows = _by_cycle(tables["turn_decision"])
    log: list[tuple[object, ...]] = []
    totals: dict[str, Any] = {k: 0 for k in ROW_FIELDS if k not in ("dead", "return")}
    totals["return"] = 0.0
    for c in range(1, n_cycles + 1):
        by_producer = {r["producer"]: r for r in cmds[c]}
        for pid in system.producing_agents:
            r = by_producer[pid]
            system.producing_agent_action(pid, ProducingAgentCommand(
                r["do_restoration"], r["do_upgrade"], r["do_inventory_expansion"],
                {int(k): int(v) for k, v in json.loads(r["replenishments"])}))
        if turns:
            scores: dict[str, dict[int, float]] = defaultdict(dict)
            for r in prios[c]:
                scores[r["producer"]][int(r["slot"])] = float(r["score"])
            for pid in system.producing_agents:
                system.set_funding_priorities(pid, [scores[pid][i] for i in range(len(scores[pid]))])
        system.start_ordering()
        per_agent: dict[str, dict[str, list[SubOrder]]] = defaultdict(dict)
        for r in orders[c]:
            per_agent[r["agent"]].setdefault(r["order_id"], []).append(
                SubOrder(r["producer"], int(r["quantity"]), int(r["tokens"])))
        for aid in system.ordering_agents:
            system.ordering_agent_action(aid, OrderingAgentCommand(per_agent.get(aid, {})))
        if turns:
            decided = {r["producer"]: r for r in turn_rows[c]}
            for pid in system.producing_agents:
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
