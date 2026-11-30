"""The event-store prototype (add-event-store task 0.2): the record changes no episode, the snapshot covers every
mutable attribute, replay from the stored decisions is exact on the plain auction and the producer-turn paths, the
fund SQL equals the fund observer, and the schema matches the record rows. Hand-written stack, 12 producers, no
torch; DuckDB tests guard with importorskip."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import fields
from pathlib import Path

import pytest

from tokenomics.domain import build_system, events as ev
from tokenomics.domain.consumer import ScheduledConsumer, ScriptedConsumer
from tokenomics.domain.order import Order
from tokenomics.domain.ordering_agent import OrderingAgentCommand, SubOrder
from tokenomics.domain.producing_agent import Bid, ProducingAgentCommand, _Reservation
from tokenomics.domain.recording import SNAPSHOT_COVERAGE
from tokenomics.domain.telemetry import EconomyTelemetry
from tokenomics.env import TokenomicsAECEnv
from tokenomics.eval.events import record, store
from tokenomics.eval.events.slice import Case

# sha256 of the episode row (canonical JSON) played by the code BEFORE this change (commit 41edb532), horizon 100,
# 12 producers, entity_planner + round_robin, episode seed 1. The two producer-turn rows equal the auction rows:
# the default turn policies reproduce today's behaviour byte for byte (ADR-0062).
GOLDEN = {
    "w3-calm-s1-auction": "285fa6e5f8f826c39c51a58079d07e6c7b6bdca6c4601937ea3b049f8115cd4d",
    "w4-shocked-s1-auction": "1d8b765f5d8682bc9e7ade19dba8179c040e55f67e141d5e510c54cdc95c35f0",
    "w3-calm-s1-turns": "285fa6e5f8f826c39c51a58079d07e6c7b6bdca6c4601937ea3b049f8115cd4d",
    "w4-shocked-s1-turns": "1d8b765f5d8682bc9e7ade19dba8179c040e55f67e141d5e510c54cdc95c35f0",
}
CASES = {c.name: c for c in (Case(3, "calm", 1, False), Case(4, "shocked", 1, False),
                             Case(3, "calm", 1, True), Case(4, "shocked", 1, True))}


def _row_sha(stats: dict) -> str:
    return hashlib.sha256(record.stats_json(stats).encode()).hexdigest()


# --- 1. recording flag ---


@pytest.mark.parametrize("name", sorted(CASES))
def test_flag_off_rows_equal_the_code_before_the_change(name: str) -> None:
    c = CASES[name]
    cfg = record.world_config(c.world_seed, regime=c.regime)
    off = record.play(cfg, c.seed, horizon=100, record=False, producer_turns=c.turns)
    assert _row_sha(off.stats) == GOLDEN[name]
    assert off.env.event_log == [] and off.env.system._events is None


@pytest.mark.parametrize("name", sorted(CASES))
def test_flag_on_rows_equal_flag_off(name: str) -> None:
    c = CASES[name]
    cfg = record.world_config(c.world_seed, regime=c.regime)
    on = record.play(cfg, c.seed, horizon=40, record=True, producer_turns=c.turns)
    off = record.play(cfg, c.seed, horizon=40, record=False, producer_turns=c.turns)
    assert record.stats_json(on.stats) == record.stats_json(off.stats)
    assert len(on.env.event_log) == on.stats["cycles"]


def test_flag_off_builds_no_row_and_installs_nothing() -> None:
    cfg = record.world_config(3)
    system = build_system(cfg)
    assert system._events is None and "start_ordering" not in vars(system)
    on = build_system(cfg, record_events=True)
    assert on._events is not None and "start_ordering" in vars(on)


def test_deep_copy_steps_apart_without_touching_the_live_record() -> None:
    """DIAGNOSTICS 22: a fork's rows land in the fork's list, never in the live episode's."""
    cfg = record.world_config(3)
    live = build_system(cfg, record_events=True)
    fork = copy.deepcopy(live)
    live_before = repr(live._events)
    _play_cycle(fork)
    assert repr(live._events) == live_before and len(live._events) > 0
    assert fork._events is not live._events
    assert fork.cycle_counter == live.cycle_counter + 1


def _play_cycle(system) -> None:
    """One cycle with trivial commands: producers idle, every order whole to its first eligible producer."""
    for pid in system.producing_agents:
        system.producing_agent_action(pid, ProducingAgentCommand(False, False))
    system.start_ordering()
    for aid in system.ordering_agents:
        view = system.ordering_agent_view(aid)
        cmd = {oid: [SubOrder(next(iter(view.eligible[oid])), oi.quantity, oi.tokens)]
               for oid, oi in view.incoming.items()}
        system.ordering_agent_action(aid, OrderingAgentCommand(cmd))
    system.complete_cycle()


# --- 2. the snapshot covers every mutable attribute ---


def _instances() -> dict[str, object]:
    cfg = record.world_config(3)
    system = build_system(cfg, record_events=True)
    p = next(iter(system.producing_agents.values()))
    order = next(iter(system.orders.values()))
    bid = Bid({"c": 1}, 1, order.id)
    cons = {"ScheduledConsumer": ScheduledConsumer("a", [(1, 1)]), "ScriptedConsumer": ScriptedConsumer("b", 1)}
    return {"System": system, "ProducingAgent": p, "Order": order, "_Reservation": _Reservation(bid),
            "Bid": bid, "EconomyTelemetry": EconomyTelemetry(), **cons}


def test_snapshot_coverage_lists_every_attribute() -> None:
    """A new attribute in domain/ breaks this until `SNAPSHOT_COVERAGE` records it or excludes it with a reason."""
    for cls, obj in _instances().items():
        attrs = set(vars(obj))
        listed = set(SNAPSHOT_COVERAGE[cls])
        assert attrs <= listed, f"{cls}: unlisted attributes {sorted(attrs - listed)}"
        stale = listed - attrs
        # an entry no instance has is stale, except the flag-off System's conditional wrapper
        assert not stale, f"{cls}: stale entries {sorted(stale)}"
        for name, (kind, why) in SNAPSHOT_COVERAGE[cls].items():
            assert kind in ("recorded", "excluded") and why, (cls, name)


def test_recorded_tables_exist_for_every_recorded_attribute() -> None:
    tables = set(ev.TABLES) | set(store.STATIC_TABLES)
    for cls, entries in SNAPSHOT_COVERAGE.items():
        for name, (kind, where) in entries.items():
            if kind == "recorded" and not where.startswith("the cycle column"):
                assert where.split(".")[0].split(" ")[0] in tables, (cls, name, where)


# --- 3. schema, storage, replay, fund parity (DuckDB) ---


def test_schema_has_every_record_field_and_the_reverse() -> None:
    schema = store.parse_schema()
    for table, cls in ev.TABLES.items():
        cols = [n for n, _ in schema[table]]
        assert cols[:3] == list(store.KEY_COLUMNS), table
        assert cols[3:] == [f.name for f in fields(cls) if f.name != "cycle"], table
    assert set(schema) == set(ev.TABLES) | set(store.STATIC_TABLES)


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> dict:
    pytest.importorskip("duckdb")
    from tokenomics.eval.events.slice import DEFAULT_CASES, run_slice

    out = tmp_path_factory.mktemp("slice")
    rep = run_slice(out, DEFAULT_CASES, horizon=30, repeats=1, log=lambda *_: None)
    rep["out"] = out
    return rep


def test_replay_from_parquet_is_exact_on_both_paths(report: dict) -> None:
    assert len(report["replay"]) == 4
    for r in report["replay"]:
        assert r["exact"], r
    paths = {r["case"].rsplit("-", 1)[1] for r in report["replay"]}
    assert paths == {"auction", "turns"}


def test_replay_would_notice_a_change(report: dict) -> None:
    """The comparison is not vacuous: a changed recorded decision either breaks the replay or shows as a difference."""
    from tokenomics.eval.events import replay

    con = store.connect()
    store.attach_views(con, report["out"] / "parquet")
    tables = {t: store.read_table(con, t, 0) for t in replay.DECISION_AND_STATIC}
    cfg = record.world_config(3, regime="calm")
    good, _ = replay.replay_episode(cfg, tables)
    assert replay.compare_rows(store_rows(con, 0), good) == {}
    # move the whole of one ordering command to another eligible producer
    first = tables["ordering_command"][0]
    other = next(r["producer"] for r in tables["producer_command"] if r["producer"] != first["producer"])
    bad_tables = dict(tables, ordering_command=[dict(first, producer=other)] + tables["ordering_command"][1:])
    try:
        bad, _ = replay.replay_episode(cfg, bad_tables)
    except Exception:  # the domain refuses an ineligible producer: also a detection
        return
    assert replay.compare_rows(good, bad) != {}


def store_rows(con, eid: int) -> dict:
    return {t: store.read_table(con, t, eid) for t in ev.TABLES}


def test_fund_sql_equals_the_observer(report: dict) -> None:
    parity = report["fund_parity"]
    assert parity["equal"], parity["mismatches"][:3]
    assert parity["cells"] >= 4 * 5 * 4  # 4 episodes x (ALL + roles) x 5 fields
    con = store.connect()
    store.attach_views(con, report["out"] / "parquet")
    total = con.execute(
        "SELECT sum(budget), sum(asked), sum(granted) FROM ("
        + (Path(record.__file__).parent / "analyses" / "fund_accounting.sql").read_text().rstrip().rstrip(";")
        + ") WHERE role = 'ALL'").fetchone()
    assert all(x and x > 0 for x in total), total  # not an all-zero equality


def test_episode_rows_in_the_store_are_the_played_rows(report: dict) -> None:
    con = store.connect()
    store.attach_views(con, report["out"] / "parquet")
    rows = con.execute("SELECT episode_id, row FROM episodes ORDER BY episode_id").fetchall()
    assert len(rows) == 4
    for eid, text in rows:
        assert json.loads(text)["cycles"] == report["episodes"][eid]["cycles"]
    assert all(e["row_identical_on_vs_off"] and e["row_identical_observed_vs_off"] for e in report["episodes"])
    assert all(e["fund_observer_problems"] == 0 for e in report["episodes"])


def test_bid_keys_are_unique_and_every_reference_resolves(report: dict) -> None:
    con = store.connect()
    store.attach_views(con, report["out"] / "parquet")
    dup = con.execute("SELECT count(*) FROM (SELECT episode_id, bid_key FROM bid_routed GROUP BY ALL "
                      "HAVING count(*) > 1)").fetchone()[0]
    assert dup == 0
    for table in ("bid_outcome", "reservation_state"):
        orphans = con.execute(
            f"SELECT count(*) FROM {table} t WHERE NOT EXISTS (SELECT 1 FROM bid_routed b "
            "WHERE b.episode_id = t.episode_id AND b.bid_key = t.bid_key)").fetchone()[0]
        assert orphans == 0, table
    n = con.execute("SELECT count(*) FROM bid_routed").fetchone()[0]
    assert n > 0


def test_acceptance_rule_path_records_without_changing_the_episode() -> None:
    """The acceptance rule's own decisions are not a table yet (design.md should add `acceptance_decision`); the
    rest of the record still holds and the episode is unchanged."""
    from tokenomics.eval.acceptance import ACCEPTANCE_POLICIES
    from tokenomics.eval.baselines import PRODUCING_BASELINES
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode

    cfg = record.world_config(3)
    rows = []
    for rec_on in (False, True):
        env = TokenomicsAECEnv(config=cfg, horizon=30)
        env.acceptance_rule = next(iter(ACCEPTANCE_POLICIES.values()))
        env.record_events = rec_on
        rows.append(record.stats_json(run_episode(env, PRODUCING_BASELINES["entity_planner"], ordering_round_robin,
                                                  seed=1)))
        assert bool(env.event_log) == rec_on
    assert rows[0] == rows[1]


def test_replay_is_exact_at_ttl_4(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    from tokenomics.eval.events.slice import run_slice

    cases = (Case(3, "calm", 2, False, 4), Case(4, "shocked", 2, True, 4))
    rep = run_slice(tmp_path, cases, horizon=25, repeats=1, log=lambda *_: None)
    assert all(r["exact"] for r in rep["replay"]), rep["replay"]
    assert rep["fund_parity"]["equal"]
