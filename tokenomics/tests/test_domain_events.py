"""The domain's event record (add-event-store task 1.1, design.md D1-D4): flag off builds no row and every episode is
byte-identical to the code before the change (plain auction, producer turns, fund rules); flag on changes no episode
(plain auction, acceptance rule, producer turns, shocks on); a deep-copied recording system stepped apart leaves the live
record alone; the snapshot coverage lists every instance attribute; bid keys; stage 2 / extra of a fund rule. Hand-written
stack, 12 producers, no torch."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import typing
from dataclasses import replace

import pytest

from tokenomics.domain import build_system, events as ev, system as ds
from tokenomics.domain.consumer import ScheduledConsumer, ScriptedConsumer
from tokenomics.domain.ordering_agent import OrderingAgentCommand, SubOrder
from tokenomics.domain.producing_agent import Bid, ProducingAgentCommand, _Reservation
from tokenomics.domain.recording import SNAPSHOT_COVERAGE, bid_key
from tokenomics.domain.telemetry import EconomyTelemetry
from tokenomics.env import TokenomicsAECEnv
from tokenomics.eval.events import record, store
from tokenomics.eval.events.slice import Case

# sha256 of the episode row (canonical JSON) played by the code BEFORE this change (41edb532 for the first four,
# new-model da4ed46e for the fund-rule rows), horizon 100, 12 producers, entity_planner + round_robin, episode seed 1.
# The producer-turn rows equal the auction rows: the default turn policies reproduce today's behaviour (ADR-0062).
GOLDEN = {
    "w3-calm-s1-auction": "285fa6e5f8f826c39c51a58079d07e6c7b6bdca6c4601937ea3b049f8115cd4d",
    "w4-shocked-s1-auction": "1d8b765f5d8682bc9e7ade19dba8179c040e55f67e141d5e510c54cdc95c35f0",
    "w3-calm-s1-turns": "285fa6e5f8f826c39c51a58079d07e6c7b6bdca6c4601937ea3b049f8115cd4d",
    "w4-shocked-s1-turns": "1d8b765f5d8682bc9e7ade19dba8179c040e55f67e141d5e510c54cdc95c35f0",
    "w3-calm-s1-cutoff_spill-auction": "f8e640d64fe761a35bc72b23fceba7fca521dc5c71da165970ef1aa4ce1ab34b",
    "w4-shocked-s1-cutoff_spill-turns": "9fd01373dd85b4d0df9a9f48256d042132e31b1891e323cd27fac6a7f7243396",
    "w3-calm-s1-all_asks-turns": "f8e640d64fe761a35bc72b23fceba7fca521dc5c71da165970ef1aa4ce1ab34b",
    "w4-shocked-s1-ttl4-all_asks-auction": "70bb31250e1e0759ff55e70256b3e35f692d8bf2899e8d2b9d3c3ac1d8dedfe5",
}
CASES = {c.name: c for c in (
    Case(3, "calm", 1, False), Case(4, "shocked", 1, False), Case(3, "calm", 1, True), Case(4, "shocked", 1, True),
    Case(3, "calm", 1, False, None, "cutoff_spill"), Case(4, "shocked", 1, True, None, "cutoff_spill"),
    Case(3, "calm", 1, True, None, "all_asks"), Case(4, "shocked", 1, False, 4, "all_asks"))}


def _cfg(c: Case):
    return record.world_config(c.world_seed, regime=c.regime, ttl=c.ttl, fund_rule=c.fund_rule)


def _row_sha(stats: dict) -> str:
    return hashlib.sha256(record.stats_json(stats).encode()).hexdigest()


# --- flag off: nothing built, nothing changed ---


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_flag_off_rows_equal_the_code_before_the_change(name: str) -> None:
    c = CASES[name]
    off = record.play(_cfg(c), c.seed, horizon=100, record=False, producer_turns=c.turns)
    assert _row_sha(off.stats) == GOLDEN[name]
    assert off.env.event_log == [] and off.env.system._events is None


def test_flag_off_builds_no_row_and_installs_nothing() -> None:
    cfg = record.world_config(3)
    system = build_system(cfg)
    assert system._events is None and "start_ordering" not in vars(system)
    on = build_system(cfg, record_events=True)
    assert on._events is not None and "start_ordering" in vars(on)
    ruled = build_system(replace(cfg, fund_rule="cutoff_spill"))
    assert vars(ruled)["start_ordering"].__func__ is ds.System._start_ordering_by_rule  # the rule's copy, no recording
    assert ruled._events is None


def test_bid_ordinal_does_not_take_part_in_comparison() -> None:
    a, b = Bid({"c": 1}, 5, "o1"), Bid({"c": 1}, 5, "o1")
    b.ordinal = 3
    assert a == b


# --- flag on: the episode is unchanged ---


@pytest.mark.parametrize("name", sorted(CASES))
def test_flag_on_rows_equal_flag_off(name: str) -> None:
    c = CASES[name]
    cfg = _cfg(c)
    on = record.play(cfg, c.seed, horizon=40, record=True, producer_turns=c.turns)
    off = record.play(cfg, c.seed, horizon=40, record=False, producer_turns=c.turns)
    assert record.stats_json(on.stats) == record.stats_json(off.stats)
    assert len(on.env.event_log) == on.stats["cycles"]


def test_acceptance_rule_path_records_without_changing_the_episode() -> None:
    """The acceptance rule's own decisions are not a table (ruling 4: such an episode is `replayable = false`); the rest
    of the record still holds and the episode is unchanged."""
    from tokenomics.eval.acceptance import ACCEPTANCE_POLICIES
    from tokenomics.eval.baselines import PRODUCING_BASELINES
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode

    cfg = record.world_config(4, regime="shocked")
    rows = []
    for rec_on in (False, True):
        env = TokenomicsAECEnv(config=cfg, horizon=30)
        env.acceptance_rule = next(iter(ACCEPTANCE_POLICIES.values()))
        env.record_events = rec_on
        rows.append(record.stats_json(run_episode(env, PRODUCING_BASELINES["entity_planner"], ordering_round_robin,
                                                  seed=1)))
        assert bool(env.event_log) == rec_on
        if rec_on:
            tables = store.events_by_table(env.event_log)
            assert tables["bid_outcome"] and "turn_decision" not in tables
            assert record.static_tables(cfg, env, arm="a", world="w", world_seed=4, seed=1, horizon=30,
                                        producer_turns=False)["episodes"][0]["replayable"] is False
    assert rows[0] == rows[1]


def test_events_are_typed_as_the_row_classes() -> None:
    hints = typing.get_type_hints(ds.CycleResult)
    assert hints["events"] == tuple[ev.EventRow, ...]
    assert set(typing.get_args(ev.EventRow)) == set(ev.TABLES.values())


# --- a fork writes into its own list ---


def _asking_cycle(system) -> tuple[ev.EventRow, ...]:
    """One cycle that places funding requests (restoration, upgrade and input purchases wherever allowed), every order
    whole to its first eligible producer; returns the cycle's record."""
    for pid, p in system.producing_agents.items():
        v = system.producing_agent_view(pid)
        buy = {g: 1 for x in p.produces for g in p.sheets[x].inputs if v.headroom > 0}
        system.producing_agent_action(pid, ProducingAgentCommand(not v.restoration_running, not v.upgrade_running,
                                                                 False, buy))
    system.start_ordering()
    for aid in system.ordering_agents:
        view = system.ordering_agent_view(aid)
        cmd = {oid: [SubOrder(next(iter(view.eligible[oid])), oi.quantity, oi.tokens)]
               for oid, oi in view.incoming.items()}
        system.ordering_agent_action(aid, OrderingAgentCommand(cmd))
    return system.complete_cycle().events


@pytest.mark.parametrize("rule", [None, "cutoff_spill", "all_asks"])
def test_deep_copy_steps_apart_without_touching_the_live_record(rule: str | None) -> None:
    """DIAGNOSTICS 22: a fork's rows land in the fork's list, never in the live episode's. Fork after 3 cycles, step the
    fork 3 cycles that place funding requests; the live record equals an un-forked twin's, and the fork's
    `start_ordering` is bound to the fork."""
    cfg = replace(record.world_config(4, regime="shocked"), fund_rule=rule)
    live, twin = build_system(cfg, record_events=True), build_system(cfg, record_events=True)
    live_log, twin_log = [], []
    for _ in range(3):
        live_log.append(_asking_cycle(live))
        twin_log.append(_asking_cycle(twin))
    fork = copy.deepcopy(live)
    assert fork.start_ordering.__self__ is fork and live.start_ordering.__self__ is live
    assert fork._events is not live._events and type(fork) is type(live)
    fork_log = [_asking_cycle(fork) for _ in range(3)]
    grants = [r for cyc in fork_log for r in cyc if isinstance(r, ev.FundGrantRow)]
    assert grants and fork.cycle_counter == live.cycle_counter + 3  # the fork asked for funds
    if rule is not None:
        assert any(g.extra > 0 for g in grants) or rule == "cutoff_spill"
    # the live system's record (what it returned and what it holds) equals the twin's
    assert repr(live_log) == repr(twin_log) and repr(live._events) == repr(twin._events)
    assert live.cycle_counter == twin.cycle_counter == 4 and fork_log != live_log
    # and the live system still plays on, equal to the twin
    assert repr(_asking_cycle(live)) == repr(_asking_cycle(twin))


# --- the snapshot covers every mutable attribute ---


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
        assert not listed - attrs, f"{cls}: stale entries {sorted(listed - attrs)}"
        for name, (kind, why) in SNAPSHOT_COVERAGE[cls].items():
            assert kind in ("recorded", "excluded") and why, (cls, name)


def test_recorded_attributes_name_an_existing_table_and_column() -> None:
    tables = {**{t: {f.name for f in dataclasses.fields(c)} for t, c in ev.TABLES.items()},
              **{t: {n for n, _ in cols} for t, cols in store.parse_schema().items()}}
    for cls, entries in SNAPSHOT_COVERAGE.items():
        for name, (kind, where) in entries.items():
            if kind != "recorded" or where.startswith("the cycle column"):
                continue
            table = where.split(".")[0].split(" ")[0].split("/")[0]
            assert table in tables, (cls, name, where)
            if "." in where:
                col = where.split(".")[1].split(" ")[0]
                assert col in tables[table], (cls, name, where)


# --- bid keys ---


def test_bid_keys_unique_and_referenced_keys_resolve() -> None:
    cfg = record.world_config(4, regime="shocked")
    on = record.play(cfg, 1, horizon=40, record=True, producer_turns=True)
    rows = store.events_by_table(on.env.event_log)
    keys = [r["bid_key"] for r in rows["bid_routed"]]
    assert keys and len(keys) == len(set(keys))
    for table in ("bid_outcome", "reservation_state"):
        assert {r["bid_key"] for r in rows[table]} <= set(keys), table
    for r in rows["turn_decision"]:
        assert set(r["bid_keys"] + r["reservation_keys"] + r["pending_keys"]) <= set(keys)
    assert bid_key("p", Bid({}, 0, "o7", routed_cycle=3)) == "p|o7|3|0"


# --- fund grants: stage 2 and extra ---


@pytest.mark.parametrize("rule", [None, "cutoff_spill", "all_asks"])
def test_fund_grants_split_into_stage2_and_extra(rule: str | None) -> None:
    cfg = record.world_config(4, regime="shocked", fund_rule=rule)
    on = record.play(cfg, 1, horizon=40, record=True)
    grants = store.events_by_table(on.env.event_log)["fund_grant"]
    assert grants
    assert all(g["granted"] == g["stage2"] + g["extra"] for g in grants)
    if rule is None:
        assert all(g["extra"] == 0 for g in grants)
    if rule == "all_asks":
        assert sum(g["extra"] for g in grants) > 0  # the ceiling adds tokens beyond stage 2


def test_the_recording_wrapper_calls_the_rule_copy_and_copies_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    orig = ds.System._start_ordering_by_rule

    def spy(self):  # type: ignore[no-untyped-def]
        calls.append(self.cycle_counter)
        return orig(self)

    monkeypatch.setattr(ds.System, "_start_ordering_by_rule", spy)
    cfg = record.world_config(3, fund_rule="cutoff_spill")
    record.play(cfg, 1, horizon=5, record=True)
    assert calls == [1, 2, 3, 4, 5]
    calls.clear()
    record.play(record.world_config(3), 1, horizon=5, record=True)
    assert calls == []  # today's path: the pinned method runs


# --- the pre-registrations that hash domain code still hold (v21-v33) ---


def test_every_preregistration_v21_to_v33_holds() -> None:
    """Recording must not edit what a pre-registration fingerprints: v32 and v33 hash `System.__init__`,
    `start_ordering` and the fund rule's copy (hence `RecordingSystem`, not a flag of `__init__`)."""
    from tokenomics.eval import rollout_target_reread as v21
    from tokenomics.train import (m6_credit_horizon as ch, m6_e5, m6_fork_audit, m6_fund_rule, m6_indep_read,
                                  m6_input_timing, m6_signal_terms, m6_slack_read, m6_supply_ttl, m6_ttl_read)

    problems = {
        "v21": v21.prereg_problems(), "v22": m6_e5.prereg_problems(), "v23": m6_fork_audit.prereg_problems(),
        "v24": ch.prereg_problems(), "v25": ch.prereg_v25_problems(), "v26": ch.prereg_v26_problems(),
        "v27": m6_indep_read.prereg_problems(), "v28": m6_signal_terms.prereg_problems(),
        "v29": m6_ttl_read.prereg_problems(), "v30": m6_slack_read.prereg_problems(),
        "v31": m6_input_timing.prereg_problems(), "v32": m6_supply_ttl.prereg_problems(),
        "v33": m6_fund_rule.prereg_problems()}
    assert {k: v for k, v in problems.items() if v} == {}


def test_the_pinned_system_methods_are_unedited() -> None:
    """`System.__init__`, `start_ordering`, `_emit` and the rule's copy hash to the sources new-model carries."""
    import inspect
    import subprocess

    try:
        base = subprocess.run(["git", "show", "da4ed46e:tokenomics/tokenomics/domain/system.py"], capture_output=True,
                              text=True, check=True, cwd=__file__.rsplit("/tests/", 1)[0]).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("commit da4ed46e is not available")
    for fn in (ds.System.__init__, ds.System.start_ordering, ds.System._start_ordering_by_rule, ds.System._emit,
               ds.distribute_investment_fund, ds.distribute_by_fund_rule, ds.funding_budgets):
        assert inspect.getsource(fn) in base, fn.__qualname__


# --- recording is only ever built through build_system; observers coexist with it ---


def test_nothing_builds_a_recording_system_except_build_system() -> None:
    """`RecordingSystem` is constructed in `domain/__init__.build_system` and nowhere else in the package."""
    import re
    from pathlib import Path

    pkg = Path(ds.__file__).resolve().parents[1]
    hits = []
    for path in sorted(pkg.rglob("*.py")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#")[0]
            if re.search(r"RecordingSystem(\s*\(| if )", code) and not re.match(r"\s*(class RecordingSystem\b|\"\"\"|#)", code):
                hits.append((str(path.relative_to(pkg)), n, code.strip()))
    assert [h[0] for h in hits] == ["domain/__init__.py"], hits
    assert "RecordingSystem if record_events else System" in hits[0][2]
    # and the flag cannot be passed to `System` itself
    with pytest.raises(TypeError):
        ds.System(ds.SequentialOrderIdGenerator(), record.world_config(3), {}, record_events=True)  # type: ignore[call-arg]


@pytest.mark.parametrize("rule", [None, "cutoff_spill"])
def test_a_fund_observer_does_not_change_the_record(rule: str | None) -> None:
    """EXP-0142's `FundObserver` wraps `start_ordering` (the recording wrapper); rows and episode are the same with it."""
    from tokenomics.eval.baselines import PRODUCING_BASELINES
    from tokenomics.eval.fund_trace import FundObserver
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode

    cfg = record.world_config(4, regime="shocked", fund_rule=rule)
    runs = []
    for observed in (False, True):
        env = TokenomicsAECEnv(config=cfg, horizon=40, producer_turns=True)
        env.record_events = True
        if observed:
            FundObserver().attach(env)
        stats = run_episode(env, PRODUCING_BASELINES["entity_planner"], ordering_round_robin, seed=1)
        runs.append((record.stats_json(stats), store.events_by_table(env.event_log)))
    assert runs[0][0] == runs[1][0]
    assert runs[0][1] == runs[1][1] and runs[0][1]["fund_grant"]
