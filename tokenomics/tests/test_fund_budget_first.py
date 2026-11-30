"""Budget-first fund mechanisms (ADR-0066, add-budget-first-fund-diagnostic task 1.1): unset, every path is today's code
(the classes `build_system` builds, the planner's budget, the digests; the byte-identity of episode rows is
`test_domain_events.py`'s GOLDEN, run beside this file); budgets at the start of the cycle summing to the fund; the
first cycle's equal split; `spend_cutoff`'s 1 / N without price history and a budget for a producer without asks;
`spend_receipts`' floor and average; the spread (whole, above a target when the budget allows, 0 = unfunded); the
planner handed the whole fund (ADR-0068: no cap) and the golden rows of the edited path; the record; a deep-copied
system stepped apart; validation. Hand-written stacks, 12 producers, no torch."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from tokenomics.domain import RecordingSystem, System, build_system, events as ev
from tokenomics.domain.budget_first import (
    BUDGET_FIRST_COVERAGE,
    RECEIPTS_FLOOR,
    BudgetFirstSystem,
    RecordingBudgetFirstSystem,
    cutoff_weights,
    largest_remainder,
    receipts_weights,
    spread_budget,
)
from tokenomics.domain.config import FUND_MECHANISMS, validate_fund_mechanism
from tokenomics.env import TokenomicsAECEnv
from tokenomics.env.spaces import _canonical_economy
from tokenomics.eval import baselines as bl
from tokenomics.eval.events import record
from tokenomics.eval.events.world import config_from_json, config_json
from tokenomics.eval.rotation_routers import ordering_round_robin
from tokenomics.eval.routing_audit import config_digest
from tokenomics.eval.runner import run_episode

CUT, REC = FUND_MECHANISMS
BAR = "entity_planner_buyahead_k5_rf5"


def _cfg(mechanism: str | None, seed: int = 3, regime: str = "calm") -> Any:
    cfg = replace(record.world_config(seed, regime=regime), fund_mechanism=mechanism)
    validate_fund_mechanism(cfg)
    return cfg


def _play(cfg: Any, *, horizon: int = 12, rec: bool = False, turns: bool = False, producer: str = BAR
          ) -> TokenomicsAECEnv:
    env = TokenomicsAECEnv(config=cfg, horizon=horizon, producer_turns=turns)
    env.record_events = rec
    run_episode(env, bl.producing_policy(producer), ordering_round_robin, seed=1)
    return env


def _rows(env: TokenomicsAECEnv, cls: type) -> list[Any]:
    return [r for cyc in env.event_log for r in cyc if isinstance(r, cls)]


# --- unset: today's classes, budget and digests ---


def test_unset_builds_todays_classes_and_digests() -> None:
    cfg = _cfg(None)
    assert type(build_system(cfg)) is System and type(build_system(cfg, record_events=True)) is RecordingSystem
    assert "fund_mechanism" not in _canonical_economy(cfg)
    assert config_digest(cfg) == config_digest(record.world_config(3))
    assert "fundMechanism" not in config_json(cfg)
    s = build_system(cfg)
    pid = next(iter(s.producing_agents))
    assert bl.planner_funding_budget(s, pid) is s.investment_fund  # the whole fund, the same object
    assert not hasattr(s, "producer_budget")


@pytest.mark.parametrize("turns", [False, True])
def test_unset_rows_equal_the_whole_fund_planner(turns: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The helper is neutral when unset: the bar's rows equal its rows with the helper replaced by today's expression
    (plain auction and producer turns). This only shows the helper adds nothing; the proof that the unset path is
    byte-identical to the code before the change is `test_domain_events.py`'s GOLDEN rows."""
    cfg = _cfg(None)
    a = record.stats_json(_play(cfg, turns=turns).episode_stats)
    monkeypatch.setattr(bl, "planner_funding_budget", lambda system, pid: system.investment_fund)
    assert record.stats_json(_play(cfg, turns=turns).episode_stats) == a


# --- validation and the world file ---


def test_validation_refuses_unknown_and_a_fund_rule_beside_it() -> None:
    with pytest.raises(ValueError, match="fund mechanism must be one of"):
        validate_fund_mechanism(replace(record.world_config(3), fund_mechanism="spend_all"))
    with pytest.raises(ValueError, match="exclusive"):
        validate_fund_mechanism(replace(record.world_config(3), fund_mechanism=CUT, fund_rule="cutoff_spill"))
    with pytest.raises(ValueError):
        build_system(replace(record.world_config(3), fund_mechanism="spend_all"))


@pytest.mark.parametrize("mechanism", FUND_MECHANISMS)
def test_world_file_round_trip_keeps_the_mechanism(mechanism: str) -> None:
    cfg = _cfg(mechanism)
    back = config_from_json(config_json(cfg))
    assert back.fund_mechanism == mechanism and config_digest(back) == config_digest(cfg)
    assert config_digest(cfg) != config_digest(_cfg(None))


@pytest.mark.parametrize("mechanism", FUND_MECHANISMS)
def test_build_system_builds_the_subclasses(mechanism: str) -> None:
    cfg = _cfg(mechanism)
    assert type(build_system(cfg)) is BudgetFirstSystem
    s = build_system(cfg, record_events=True)
    assert type(s) is RecordingBudgetFirstSystem and isinstance(s, RecordingSystem)
    rec_fn, plain_fn = s.start_ordering.__func__, build_system(cfg).start_ordering.__func__  # type: ignore[attr-defined]
    assert rec_fn is RecordingBudgetFirstSystem._start_ordering_recorded
    assert plain_fn is BudgetFirstSystem._start_ordering_budget_first


def test_coverage_lists_the_subclass_attributes() -> None:
    plain, bf = vars(build_system(_cfg(None))), vars(build_system(_cfg(CUT)))
    own = set(bf) - set(plain) - {"start_ordering"}  # the bound fund step, as RecordingSystem's
    assert own == set(BUDGET_FIRST_COVERAGE)
    assert all(k in ("recorded", "excluded") and why for k, why in BUDGET_FIRST_COVERAGE.values())


# --- the arithmetic ---


def test_largest_remainder_sums_and_breaks_ties_by_order() -> None:
    assert largest_remainder(10, [Fraction(1)] * 3) == [4, 3, 3]
    assert largest_remainder(7, [Fraction(1), Fraction(2), Fraction(4)]) == [1, 2, 4]
    assert largest_remainder(0, [Fraction(1)] * 2) == [0, 0] and largest_remainder(5, [Fraction(0)] * 2) == [0, 0]
    assert sum(largest_remainder(1001, [Fraction(k) for k in (3, 5, 7, 11)])) == 1001


def test_cutoff_weights_keep_1_over_n_without_history() -> None:
    w = cutoff_weights([math.nan, 2.0, 6.0, math.nan])
    assert w == [Fraction(1, 4), Fraction(1, 8), Fraction(3, 8), Fraction(1, 4)] and sum(w) == 1
    assert cutoff_weights([math.nan] * 3) == [Fraction(1, 3)] * 3  # the first round
    assert cutoff_weights([0.0, 0.0, math.nan]) == [Fraction(1, 3)] * 3  # every price 0: equal


def test_receipts_weights_floor_and_equal_start() -> None:
    assert receipts_weights([Fraction(0)] * 4) == [Fraction(1, 4)] * 4
    w = receipts_weights([Fraction(0), Fraction(30), Fraction(10), Fraction(0)])
    assert w[0] == w[3] == RECEIPTS_FLOOR / 4 and sum(w) == 1
    assert w[1] == RECEIPTS_FLOOR / 4 + (1 - RECEIPTS_FLOOR) * Fraction(3, 4)


@dataclass
class _Ask:
    target: int | None

    def funding_target(self) -> int | None:
        return self.target


def test_spread_is_whole_uncapped_and_leaves_zero_shares_unfunded() -> None:
    asks: list[Any] = [_Ask(10), _Ask(30)]
    assert spread_budget(100, asks) == [25, 75]  # above both targets: no cap
    assert sum(spread_budget(7, asks)) == 7
    assert spread_budget(1, [_Ask(10), _Ask(30), _Ask(5)]) == [0, 1, 0]  # 0 tokens = left unfunded
    assert spread_budget(9, [_Ask(None), _Ask(4), _Ask(8)]) == [3, 2, 4]  # untargeted = the mean target (6)
    assert spread_budget(4, [_Ask(None), _Ask(None)]) == [2, 2]
    assert spread_budget(5, [_Ask(0), _Ask(0)]) == [3, 2]  # every target 0: equal shares (ruling 3, review 5)
    assert spread_budget(5, [_Ask(None), _Ask(0)]) == [3, 2]
    assert spread_budget(5, [_Ask(0), _Ask(4)]) == [0, 5]  # a 0 target beside a positive one claims nothing


# --- budgets at the start of the cycle, in a played system ---


@pytest.mark.parametrize("mechanism", FUND_MECHANISMS)
def test_budgets_sum_to_the_fund_and_are_spent_whole(mechanism: str) -> None:
    env = _play(_cfg(mechanism, regime="shocked", seed=4), horizon=20, rec=True)
    n = len(env.system.producing_agents)
    budgets, grants = _rows(env, ev.FundBudgetRow), _rows(env, ev.FundGrantRow)
    by_cycle: dict[int, list[Any]] = {}
    for b in budgets:
        by_cycle.setdefault(b.cycle, []).append(b)
    assert by_cycle and all(len(v) == n for v in by_cycle.values())  # every producer, asks or not
    for c, v in by_cycle.items():
        assert sum(b.budget for b in v) == v[0].fund == env.config.cycle_emission // 2, c
    granted: dict[tuple[int, str], int] = {}
    for g in grants:
        granted[(g.cycle, g.producer)] = granted.get((g.cycle, g.producer), 0) + g.granted
        assert g.stage2 == g.granted and g.extra == 0
    for b in budgets:
        if b.n_asks:
            assert granted[(b.cycle, b.producer)] == b.budget  # spent whole
        else:
            assert (b.cycle, b.producer) not in granted and b.budget >= 0
    assert any(b.n_asks == 0 and b.budget > 0 for b in budgets)  # a producer without asks still has its budget
    assert any(g.asked is not None and g.granted > g.asked for g in grants)  # no cap at the target


@pytest.mark.parametrize("mechanism", FUND_MECHANISMS)
def test_first_cycle_is_the_equal_split(mechanism: str) -> None:
    s = build_system(_cfg(mechanism))
    n, fund = len(s.producing_agents), s.investment_fund
    assert list(s.producer_budgets().values()) == largest_remainder(fund, [Fraction(1)] * n)
    assert sum(s.producer_budgets().values()) == fund


def test_spend_cutoff_without_history_keeps_1_over_n() -> None:
    s = build_system(_cfg(CUT))
    pids = list(s.producing_agents)
    s.producing_agents[pids[1]].cut_off_price = 2.0
    s.producing_agents[pids[2]].cut_off_price = 6.0
    s.start_cycle()  # the next cycle's budgets, from the prices held now
    n, fund = len(pids), s.investment_fund
    b = s.producer_budgets()
    assert sum(b.values()) == fund
    assert all(b[p] in (fund // n, fund // n + 1) for p in pids if p not in pids[1:3])
    rest = fund - (n - 2) * Fraction(fund, n)
    assert abs(b[pids[1]] - rest / 4) <= 1 and abs(b[pids[2]] - rest * 3 / 4) <= 1


def test_spend_receipts_floor_and_average_after_two_cycles() -> None:
    s = build_system(_cfg(REC))
    pids = list(s.producing_agents)
    s.producing_agents[pids[0]].funds = 40
    s.start_cycle()  # folds cycle 1's receipts
    s.producing_agents[pids[0]].funds = 8
    s.producing_agents[pids[1]].funds = 16
    for p in pids[2:]:
        s.producing_agents[p].funds = 0
    s.start_cycle()  # folds cycle 2's
    assert s._receipts[pids[0]] == Fraction(40, 4) + Fraction(8, 2) == 14
    assert s._receipts[pids[1]] == 8 and all(s._receipts[p] == 0 for p in pids[2:])
    n, fund = len(pids), s.investment_fund
    floor = RECEIPTS_FLOOR * fund / n
    b = s.producer_budgets()
    assert all(abs(b[p] - floor) <= 1 for p in pids[2:])  # no receipts: the floor
    assert abs(b[pids[0]] - (floor + (1 - RECEIPTS_FLOOR) * fund * Fraction(14, 22))) <= 1
    assert sum(b.values()) == fund


@pytest.mark.parametrize("mechanism", FUND_MECHANISMS)
def test_an_ask_granted_zero_expires_unfunded(mechanism: str) -> None:
    """Budgets of 1 token against asks placed regardless of budget: the asks whose share rounds to 0 stay unfunded
    and are rejected in the cycle, as today."""
    from test_domain_events import _asking_cycle

    cfg = replace(_cfg(mechanism), cycle_emission=2 * len(record.world_config(3).producer_configs))
    s = build_system(cfg, record_events=True)
    rows = _asking_cycle(s)
    grants = [r for r in rows if isinstance(r, ev.FundGrantRow)]
    zero = {g.order_id for g in grants if g.granted == 0}
    assert zero and any(g.granted > 0 for g in grants)
    assert all(g.granted <= 1 for g in grants)
    assert not zero & set(s.orders)  # expired unfunded in the cycle
    resolved = {r.order_id: r.outcome for r in rows if isinstance(r, ev.OrderResolvedRow)}
    assert all(resolved.get(o) == "expired" for o in zero)


# --- the planner orders as today: no cap (ADR-0068, adopt-budget-first-fund D1.1) ---


@pytest.mark.parametrize("mechanism", FUND_MECHANISMS)
def test_the_planner_gets_the_whole_fund_under_every_mechanism(mechanism: str) -> None:
    """The planner cap (add-budget-first-fund-diagnostic ruling 6) is removed: the planner is handed the whole fund, as
    under today's rule, and `fit_investments` is gone."""
    s = build_system(_cfg(mechanism))
    pid = next(iter(s.producing_agents))
    assert bl.planner_funding_budget(s, pid) == s.investment_fund
    assert not hasattr(bl, "fit_investments")


def test_the_hand_written_stack_asks_past_its_budget_without_the_cap() -> None:
    """End to end on the hand-written stack (k5_rf5 + round robin): with the planner cap gone some producer-cycle's asks
    at cost exceed its budget under each mechanism (EXP-0145: 17% / 8% of producer-cycles at 12 producers); the spread
    still grants each producer its budget whole."""
    for mechanism in FUND_MECHANISMS:
        env = _play(_cfg(mechanism, seed=4, regime="shocked"), horizon=30, rec=True)
        budget = {(b.cycle, b.producer): b.budget for b in _rows(env, ev.FundBudgetRow)}
        asked: dict[tuple[int, str], int] = {}
        granted: dict[tuple[int, str], int] = {}
        for g in _rows(env, ev.FundGrantRow):
            asked[(g.cycle, g.producer)] = asked.get((g.cycle, g.producer), 0) + (g.asked or 0)
            granted[(g.cycle, g.producer)] = granted.get((g.cycle, g.producer), 0) + (g.granted or 0)
        assert [k for k, v in asked.items() if v > budget[k]], mechanism
        assert asked and all(granted[k] == budget[k] for k in asked), mechanism  # the budget spent whole


# --- golden rows: the edited path equals EXP-0145's swapped path (adopt-budget-first-fund 1.1) ---

GOLDEN = Path(__file__).resolve().parent / "data" / "budget_first_golden.json"  # fixtures/ holds world configs only
_TIMING = ("seconds", "finished_at", "stage")


def _golden_cases() -> list[tuple[int, str]]:
    return [(int(r["size"]), str(r["mechanism"])) for r in json.loads(GOLDEN.read_text())["rows"]]


def test_the_golden_spend_cutoff_rows_were_played_uncapped_and_differ_from_the_capped_play() -> None:
    """Review fix 4: the cap proof of each `spend_cutoff` golden row, replayed at a6f4bd1b: both replacements called,
    neither original; the capped play (EXP-0144's planner) of the same job delivers other units."""
    rows = [r for r in json.loads(GOLDEN.read_text())["rows"] if r["mechanism"] == "spend_cutoff"]
    assert {r["size"] for r in rows} == {12, 42}
    for r in rows:
        p = r["cap_proof"]
        assert p["bf_cap"] == "off" and p["budget_off"] > 0 and p["fit_off"] > 0
        assert p["budget_on"] == 0 and p["fit_on"] == 0
        assert r["capped"]["bf_cap"] == "on" and r["capped"]["units"] != r["row"]["units"]
        assert "units" in r["capped"]["differs_from_golden_in"]


@pytest.mark.parametrize("size, mechanism", _golden_cases())
def test_golden_rows(size: int, mechanism: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The hand-written stack (k5_rf5 + MWWk), horizon 12, the first kept world of EXP-0139's selection, at 12 and 42
    producers. `spend_cutoff`: the rows recorded before the cap was removed through EXP-0145's swapped path
    (`m6_fund_budget_first_cap.play_cap_job`, cap off) equal the edited code's. `unset`: today's rows, unchanged."""
    from tokenomics.eval import routing_audit as ra
    from tokenomics.train import m6_ttl_read as tr

    doc = json.loads(GOLDEN.read_text())
    rec = next(r for r in doc["rows"] if int(r["size"]) == size and r["mechanism"] == mechanism)
    if mechanism != "unset":
        original = ra.job_config
        monkeypatch.setattr(ra, "job_config", lambda job: replace(original(job), fund_mechanism=mechanism))
    row = tr._stamped(tr.play_ttl_job, rec["job"])
    got = {k: v for k, v in row.items() if k not in _TIMING}
    want = {k: v for k, v in rec["row"].items() if k not in _TIMING}
    assert sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k)) == []

# --- the record and the copy ---


@pytest.mark.parametrize("mechanism", FUND_MECHANISMS)
@pytest.mark.parametrize("turns", [False, True])
def test_recording_changes_no_episode_under_the_mechanism(mechanism: str, turns: bool) -> None:
    cfg = _cfg(mechanism, seed=4, regime="shocked")
    plain = record.stats_json(_play(cfg, horizon=20, turns=turns).episode_stats)
    assert record.stats_json(_play(cfg, horizon=20, rec=True, turns=turns).episode_stats) == plain
    today = _play(_cfg(None, seed=4, regime="shocked"), horizon=20, turns=turns).episode_stats
    assert plain != record.stats_json(today)


@pytest.mark.parametrize("mechanism", FUND_MECHANISMS)
def test_the_two_mechanisms_differ_and_each_is_deterministic(mechanism: str) -> None:
    a = record.stats_json(_play(_cfg(mechanism), horizon=15).episode_stats)
    assert a == record.stats_json(_play(_cfg(mechanism), horizon=15).episode_stats)


@pytest.mark.parametrize("mechanism", FUND_MECHANISMS)
def test_deep_copy_steps_apart(mechanism: str) -> None:
    """DIAGNOSTICS 22: a fork stepped apart leaves the live system (budgets, receipts, record) equal to an un-forked
    twin's; the fork's fund step is bound to the fork."""
    from test_domain_events import _asking_cycle

    cfg = _cfg(mechanism, seed=4, regime="shocked")
    live, twin = build_system(cfg, record_events=True), build_system(cfg, record_events=True)
    for _ in range(3):
        assert repr(_asking_cycle(live)) == repr(_asking_cycle(twin))
    fork = copy.deepcopy(live)
    assert fork.start_ordering.__self__ is fork  # type: ignore[attr-defined]
    for _ in range(3):
        _asking_cycle(fork)
    assert fork.cycle_counter == live.cycle_counter + 3
    assert live._budgets == twin._budgets and live._receipts == twin._receipts
    assert repr(live._events) == repr(twin._events)
    assert repr(_asking_cycle(live)) == repr(_asking_cycle(twin))
    plain_live, plain_twin = build_system(cfg), build_system(cfg)
    for _ in range(2):
        _asking_cycle(plain_live), _asking_cycle(plain_twin)
    f2 = copy.deepcopy(plain_live)
    assert f2.start_ordering.__self__ is f2  # type: ignore[attr-defined]
    _asking_cycle(f2)
    assert plain_live._budgets == plain_twin._budgets


@pytest.mark.parametrize("mechanism", FUND_MECHANISMS)
@pytest.mark.parametrize("turns", [False, True])
def test_a_recorded_episode_replays_exactly_under_the_mechanism(mechanism: str, turns: bool) -> None:
    """The replay (ADR-0065) rebuilds the world, mechanism included, from its configuration JSON and plays the recorded
    decisions with no policy: every event row and the episode row come back equal."""
    from tokenomics.eval.events import replay

    cfg = _cfg(mechanism, seed=4, regime="shocked")
    env = _play(cfg, horizon=15, rec=True, turns=turns)
    tables = record.episode_tables(cfg, record.Played(env.episode_stats, env, 0.0), arm="bar", world="w",
                                   world_seed=4, seed=1, horizon=15, producer_turns=turns)
    assert "fundMechanism" in tables["world_config"][0]["config"]
    for t in replay.DECISION_AND_STATIC:  # a table without rows is absent in memory, empty in the store
        tables.setdefault(t, [])
    replayed, totals = replay.replay_episode(tables)
    assert replay.compare_rows(tables, replayed) == {}
    assert replay.compare_episode_row(tables["episodes"][0]["row"], totals) == {}
