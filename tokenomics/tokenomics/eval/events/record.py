"""Play and record episodes of a hand-written stack (add-event-store prototype, task 0.2): `entity_planner` producers
and `round_robin` routers on a sparse-wide world, plain auction or producer turns with the default turn policies.
No torch. The static tables (episode, world, schedules) are written here, in the eval layer; the domain's
decisions, flows and snapshot come from `env.event_log`."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, replace
from typing import Any

from ...domain.config import Configuration
from ...env import TokenomicsAECEnv
from ...env.shock_schedule import canonical_events, shock_digest
from ..baselines import PRODUCING_BASELINES
from ..families import build_sparse_wide_config
from ..rotation_routers import ordering_round_robin
from ..runner import run_episode
from . import store

ARM_AUCTION, ARM_TURNS = "entity_planner+round_robin", "entity_planner+round_robin+turns"


@dataclass
class Played:
    stats: dict[str, Any]
    env: TokenomicsAECEnv
    seconds: float


def world_config(world_seed: int, producers: int = 12, regime: str = "calm", ttl: int | None = None) -> Configuration:
    cfg = build_sparse_wide_config(world_seed, producers=producers, regime=regime,
                                   shock_profile="shocks-i" if regime == "shocked" else None)
    if ttl is not None:
        cfg = replace(cfg, order_ttl=int(ttl))
    cfg.validate()
    return cfg


def play(cfg: Configuration, seed: int, *, horizon: int, record: bool, producer_turns: bool = False) -> Played:
    """One episode; `record` turns the domain's event record on (env.event_log)."""
    env = TokenomicsAECEnv(config=cfg, horizon=horizon, producer_turns=producer_turns)
    env.record_events = record
    t0 = time.perf_counter()
    stats = run_episode(env, PRODUCING_BASELINES["entity_planner"], ordering_round_robin, seed=seed)
    return Played(stats, env, time.perf_counter() - t0)


def stats_json(stats: dict[str, Any]) -> str:
    """The episode row as canonical JSON text (what 'byte-identical' compares)."""
    return json.dumps(stats, sort_keys=True, separators=(",", ":"))


def static_tables(cfg: Configuration, env: TokenomicsAECEnv, *, arm: str, world: str, world_seed: int,
                  seed: int, horizon: int, producer_turns: bool, seconds: float | None = None) -> dict[str, list[dict]]:
    """The episode row, world, demand and shock tables of one played episode (cycle 0 for world rows)."""
    s = env.episode_stats
    episode = {"cycle": 0, "arm": arm, "world": world, "world_seed": world_seed, "episode_seed": seed,
               "horizon": horizon, "order_ttl": cfg.ttl, "fund_rule": cfg.fund_rule,
               "producer_turns": producer_turns, "record_events": env.record_events, "cycles": s["cycles"],
               "dead": bool(s["dead"]), "demand_digest": s["demand_digest"], "shock_digest": s["shock_digest"],
               "row": stats_json(s)}
    producers = [{"cycle": 0, "producer": p.id, "produces": json.dumps(sorted(p.produces)),
                  "capacities": json.dumps([[k, v] for k, v in p.capacities.items()]),
                  "inventory_limit": p.inventory_limit, "degradation": p.degradation,
                  "replenish_cost_per_unit": p.replenish_cost_per_unit} for p in cfg.producer_configs]
    sheets = []
    for ps in cfg.process_sheets:
        for t, q in ps.require.items():
            sheets.append({"cycle": 0, "product": ps.product, "kind": "capacity", "input_product": None,
                           "capacity_type": t, "qty": q})
        for g, q in ps.inputs.items():
            sheets.append({"cycle": 0, "product": ps.product, "kind": "input", "input_product": g,
                           "capacity_type": None, "qty": q})
    demand = [{"cycle": i + 1, "consumer": cid, "product": product, "quantity": qty}
              for cid, entries in env._demand_schedules.items() for i, (product, qty) in enumerate(entries)]
    shocks = [{"cycle": int(e["startCycle"]), "event": json.dumps(e, sort_keys=True, separators=(",", ":"))}
              for e in canonical_events(env._shock_schedule)]
    assert shock_digest(env._shock_schedule) == s["shock_digest"]
    return {"episodes": [episode], "world_producers": producers, "world_sheets": sheets,
            "demand_schedule": demand, "shock_schedule": shocks}


def episode_tables(cfg: Configuration, played: Played, **meta: Any) -> dict[str, list[dict]]:
    """Every table's rows (without keys) of a recorded episode: static, then the domain's event rows."""
    tables = static_tables(cfg, played.env, **meta)
    tables.update(store.events_by_table(played.env.event_log))
    return tables


def host_arch() -> str:
    return platform.machine()
