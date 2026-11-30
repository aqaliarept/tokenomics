"""Measures and records under partial delivery (ADR-0069; add-partial-delivery design D3, D4.5, D4.6, task 1.2).

On the market-parity test's small world (`_tiny`: a raw input from two suppliers, one with capacity 4, an intermediate,
a final product, an outage) played by the hand-written stack's producer with the splitting orderer `proportional`, so
orders split and some resolve `partial`: the episode statistics of D3 (orders in full beside units; only under the
rule), the order-count observer `eval/partial_trace.py` against the pinned routing tracer, and an event replay of the
recorded episode."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tokenomics.env import TokenomicsAECEnv
from tokenomics.env.aec_env import PARTIAL_STATS
from tokenomics.eval.baselines import ORDERING_BASELINES, producing_policy
from tokenomics.eval.partial_trace import PartialObserver, cell_names
from tokenomics.eval.routing_trace import RoutingTracer
from tokenomics.eval.runner import run_episode

K5 = "entity_planner_buyahead_k5_rf5"
BY_PART = "by_part"


def _tiny(rule: str | None) -> Any:
    from test_event_market_parity import _tiny as tiny  # the parity test's world, one definition

    return replace(tiny(), partial_delivery=rule)


def _play(rule: str | None, record: bool = False, seed: int = 1, horizon: int = 12) -> tuple[Any, dict, Any, Any]:
    env = TokenomicsAECEnv(config=_tiny(rule), horizon=horizon)
    env.record_events = record
    obs, tracer = PartialObserver(), RoutingTracer()
    obs.attach(env)
    tracer.attach(env)
    stats = run_episode(env, producing_policy(K5), ORDERING_BASELINES["proportional"], seed=seed)
    return env, stats, obs, tracer


@pytest.fixture(scope="module", autouse=True)
def _parity_module_on_path() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_the_rules_statistics_exist_only_under_the_rule() -> None:
    _, off, _, _ = _play(None)
    _, on, _, _ = _play(BY_PART)
    assert not set(PARTIAL_STATS) & set(off)
    assert set(PARTIAL_STATS) <= set(on)


def test_orders_in_full_beside_units() -> None:
    """D3: delivered units include the parts; orders delivered in full and partly delivered are counted beside them;
    a partly delivered order's units are among the delivered units."""
    _, s, obs, _ = _play(BY_PART)
    assert s["consumer_orders_partial"] > 0 and s["consumer_partial_units"] > 0
    assert sum(s["consumer_fulfilled_units"].values()) == s["consumer_completed_units"]
    assert s["consumer_orders_full"] == s["consumer_completed"]
    assert s["consumer_orders_full"] + s["consumer_orders_partial"] <= s["consumer_orders_placed"]
    assert s["consumer_partial_units"] <= s["consumer_completed_units"]
    cells = obs.summary()
    assert set(cells) == set(cell_names())
    assert cells["pd_orders_partial_consumer"] == s["consumer_orders_partial"]
    assert cells["pd_partial_units_consumer"] == s["consumer_partial_units"]
    assert cells["pd_orders_full_consumer"] == s["consumer_orders_full"]
    assert cells["pd_orders_placed_consumer"] == s["consumer_orders_placed"]


def test_nothing_is_wasted_under_the_rule_and_the_pinned_tracer_reads_the_parts() -> None:
    """D3: under all-or-nothing the completed parts of orders that resolve undelivered are wasted (the tracer's and the
    observer's counts agree); under the rule they are delivered, so the observer's waste is zero, and the pinned
    tracer's `wasted_units` (v32 / v33 hash it whole) counts exactly the delivered parts of partly delivered orders."""
    _, _, obs0, tr0 = _play(None)
    off = obs0.summary()
    assert off["pd_wasted_units_consumer"] == tr0.summary()["wasted_units_consumer"] > 0
    assert off["pd_orders_partial_consumer"] == 0
    _, _, obs1, tr1 = _play(BY_PART)
    on = obs1.summary()
    assert on["pd_wasted_units_consumer"] == 0 and on["pd_wasted_units_input"] == 0
    assert tr1.summary()["wasted_units_consumer"] == on["pd_partial_units_consumer"]


def test_lost_units_are_the_undelivered_units() -> None:
    """D3: the tracer's lost units under the rule are the undelivered units of resolved orders."""
    env, s, obs, tr = _play(BY_PART)
    lost = sum(v for k, v in tr.summary().items() if k.startswith("lost_units_consumer_"))
    assert lost == s["consumer_rejected_units"]


def test_the_recorded_episode_replays_exactly_under_the_rule(tmp_path: Path) -> None:
    """D4.5: an event replay of an episode recorded under the rule, with split orders and `partial` resolutions, rebuilds
    the world (its `partialDelivery`), applies the rule and reproduces every recorded table."""
    pytest.importorskip("duckdb")
    from tokenomics.domain import events as ev
    from tokenomics.eval.events import record, replay, store

    t0 = time.perf_counter()
    env, stats, _, _ = _play(BY_PART, record=True)
    cfg = _tiny(BY_PART)
    w = store.SegmentWriter(tmp_path / "seg")
    eid = record.episode_id("partial-replay", "x")
    record.write_episode(w, eid, record.episode_tables(
        cfg, record.Played(stats, env, time.perf_counter() - t0), arm="a", world="tiny", world_seed=0, seed=1,
        horizon=12, producer_turns=False, job_key="x", dataset="partial-replay"))
    w.close()
    con = store.connect()
    store.convert(tmp_path / "seg", tmp_path / "pq", con)
    store.attach_views(con, tmp_path / "pq")
    recorded = {k: store.read_table(con, k, eid) for k in ev.TABLES}
    assert any(r["outcome"] == "partial" for r in recorded["order_resolved"])
    replayed, _row = replay.replay_episode(replay.load_tables(con, eid))
    assert replay.compare_rows(recorded, replayed) == {}
