"""Play and record episodes of a hand-written stack (add-event-store prototype, task 0.2): `entity_planner` producers
and `round_robin` routers on a sparse-wide world, plain auction or producer turns with the default turn policies.
No torch. The static tables (episode, world, schedules) are written here, in the eval layer; the domain's
decisions, flows and snapshot come from `env.event_log`."""

from __future__ import annotations

import hashlib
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
from .world import config_digest as world_digest, config_json

ARM_AUCTION, ARM_TURNS = "entity_planner+round_robin", "entity_planner+round_robin+turns"


@dataclass
class Played:
    stats: dict[str, Any]
    env: TokenomicsAECEnv
    seconds: float


def episode_id(dataset: str, job_key: str) -> int:
    """The episode's key in the store: the first 64 bits of sha256(dataset name, job key). Unique across the bucket's
    datasets (a query may union them) and equal on a re-run of the same dataset (add-event-store ruling 10)."""
    return int.from_bytes(hashlib.sha256(f"{dataset}\x00{job_key}".encode()).digest()[:8], "big")


def world_config(world_seed: int, producers: int = 12, regime: str = "calm", ttl: int | None = None,
                 fund_rule: str | None = None) -> Configuration:
    cfg = build_sparse_wide_config(world_seed, producers=producers, regime=regime,
                                   shock_profile="shocks-i" if regime == "shocked" else None)
    if ttl is not None:
        cfg = replace(cfg, order_ttl=int(ttl))
    if fund_rule is not None:
        cfg = replace(cfg, fund_rule=fund_rule)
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
                  seed: int, horizon: int, producer_turns: bool, job_key: str = "",
                  dataset: str = "") -> dict[str, list[dict]]:
    """The episode row, world configuration, demand and shock tables of one played episode. `replayable` is false on the
    acceptance-rule path (its decisions are not recorded)."""
    s = env.episode_stats
    digest = world_digest(cfg)
    episode = {"cycle": 0, "dataset": dataset, "job_key": job_key, "arm": arm, "world": world, "world_seed": world_seed, "episode_seed": seed,
               "horizon": horizon, "order_ttl": cfg.ttl, "fund_rule": cfg.fund_rule,
               "producer_turns": producer_turns, "product_stream_ordering": env.product_stream_ordering,
               "record_events": env.record_events, "replayable": env.acceptance_rule is None,
               "config_digest": digest, "cycles": s["cycles"], "dead": bool(s["dead"]),
               "demand_digest": s["demand_digest"], "shock_digest": s["shock_digest"], "row": stats_json(s)}
    demand = [{"cycle": i + 1, "consumer": cid, "product": product, "quantity": qty}
              for cid, entries in env._demand_schedules.items() for i, (product, qty) in enumerate(entries)]
    shocks = [{"cycle": int(e["startCycle"]), "event": json.dumps(e, sort_keys=True, separators=(",", ":"))}
              for e in canonical_events(env._shock_schedule)]
    assert shock_digest(env._shock_schedule) == s["shock_digest"]
    return {"episodes": [episode], "world_config": [{"config_digest": digest, "config": config_json(cfg)}],
            "demand_schedule": demand, "shock_schedule": shocks}


def episode_tables(cfg: Configuration, played: Played, **meta: Any) -> dict[str, list[dict]]:
    """Every table's rows (without keys) of a recorded episode: static, then the domain's event rows."""
    tables = static_tables(cfg, played.env, **meta)
    tables.update(store.events_by_table(played.env.event_log))
    return tables


def write_episode(writer: store.SegmentWriter, episode_id: int, tables: dict[str, list[dict]]) -> None:
    for table, rows in tables.items():
        if table in store.DIGEST_KEYED:
            writer.write_digest_keyed(table, rows)
        else:
            writer.write(table, episode_id, rows)


def host_arch() -> str:
    return platform.machine()
