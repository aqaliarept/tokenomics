"""add-fund-rule-diagnostic task 1.2: the fund-rule read `train/m6_fund_rule.py` and the rule recorder
`eval/fund_rule_trace.py`. Synthetic rows (no torch) for D4's labels (each label of D4.3 and D4.4, a guard demoting
`lever`), each invalidity of D3, a dropped mechanism table, reported tables never changing a reading, the plan and
size rule, the refusals and the exit marker; the recorder's identities and outbid accounting by hand and on played
phase1 episodes; the drift guard on `System.start_ordering`; a deep-copied ruled system stepped apart."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from tokenomics.domain import build_system
from tokenomics.domain import system as ds
from tokenomics.domain.config import load_config
from tokenomics.domain.order import Order
from tokenomics.domain.requests import ReplenishmentRequest
from tokenomics.eval import chain_timing as ct
from tokenomics.eval import fund_rule_trace as frt
from tokenomics.eval import fund_trace as ft
from tokenomics.eval import supply_trace as sut
from tokenomics.train import m6_fund_rule as m
from tokenomics.train import m6_supply_ttl as stt
from tokenomics.train import m6_ttl_read as tr

REPO = Path(__file__).resolve().parents[2]
EXP0139 = REPO / "experiments/EXP-0139-m6-ttl-read/artifacts/run"
PHASE1 = Path(__file__).resolve().parents[1] / "tokenomics" / "config" / "phase1.json"


def _lfs_present(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


needs_exp0139 = pytest.mark.skipif(
    not all(_lfs_present(EXP0139 / f) for f in (m.SELECTION_FILE, m.LOCK_FILE, m.REFERENCE_FILE)),
    reason="EXP-0139 run files absent (git lfs pull)")


@pytest.fixture(autouse=True)
def _few_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stt, "BOOTSTRAP_DRAWS", 200)


# --- the drift guard and the deep copy (director's ruling 2026-11-30, design.md D1) ---

START_ORDERING_SHA256 = "310ca168917abee61795a388eb50e20d88ed205609dcecd6baf70988f0cf3951"


def test_start_ordering_source_is_pinned() -> None:
    """`System._start_ordering_by_rule` is a copy of `System.start_ordering`. An edit of the pinned method fails here
    until the copy is ported (then update this hash, and v32 is void anyway)."""
    got = hashlib.sha256(inspect.getsource(ds.System.start_ordering).encode()).hexdigest()
    assert got == START_ORDERING_SHA256, "System.start_ordering changed: port the edit to _start_ordering_by_rule"


def _play_cycle(system: ds.System) -> list[tuple]:
    """One cycle on a bare system: every producer restores and buys one unit of each input (so funding asks exist);
    every order goes whole to its first eligible producer. Returns the cycle's fund records and outcome counts."""
    from tokenomics.domain.ordering_agent import OrderingAgentCommand, SubOrder
    from tokenomics.domain.producing_agent import ProducingAgentCommand

    for pid, p in system.producing_agents.items():
        reps = {g: 1 for x in p.produces for g in p.sheets[x].inputs}
        system.producing_agent_action(pid, ProducingAgentCommand(not p.restoration_running, False,
                                                                 replenishments=reps))
    system.start_ordering()
    for aid, agent in system.ordering_agents.items():
        view = agent.view(system.producer_infos)
        orders = {oid: [SubOrder(next(iter(view.eligible[oid])), oi.quantity, oi.tokens)]
                  for oid, oi in view.incoming.items() if view.eligible[oid]}
        system.ordering_agent_action(aid, OrderingAgentCommand(orders))
    res = system.complete_cycle()
    return [(g.order_id, g.stage2, g.extra) for g in system.last_fund_grants] + [
        (res.completed, res.rejected, system.cycle_counter)]


@pytest.mark.parametrize("rule", ["cutoff_spill", "all_asks"])
def test_deep_copied_ruled_system_runs_its_own_copy(rule: str) -> None:
    """DIAGNOSTICS 22: a bound method in a deep copy must act on the copy. Step the copy apart from the original; the
    original is untouched, and then plays the same cycles itself."""
    s = build_system(replace(load_config(PHASE1), fund_rule=rule))
    for _ in range(2):
        _play_cycle(s)
    snap = (s.cycle_counter, s.last_fund_grants, {k: o.tokens for k, o in s.orders.items()})
    c = copy.deepcopy(s)
    assert c.start_ordering.__self__ is c and s.start_ordering.__self__ is s
    copy_trace = [_play_cycle(c) for _ in range(3)]
    assert (s.cycle_counter, s.last_fund_grants, {k: o.tokens for k, o in s.orders.items()}) == snap
    assert c.cycle_counter == s.cycle_counter + 3
    assert any(x[2] > 0 for cyc in copy_trace for x in cyc[:-1]), "the rule granted nothing beyond stage 2"
    assert [_play_cycle(s) for _ in range(3)] == copy_trace


# --- the rule recorder by hand ---

def _buy(oid: int, pid: str, cut: float, cost: int) -> Order:
    from tokenomics.domain.config import ProcessSheet

    req = ReplenishmentRequest(pid, 9, 1, cut, cost)
    return Order.new_replenishment_order(oid, ProcessSheet(product=9, require={"c": 1}), req)


def _observer(rule: str) -> frt.RuleFundObserver:
    o = frt.RuleFundObserver(rule)
    o.roles = {"A": "intermediate", "B": "raw"}
    return o


def _pass(rule: str, fund: int = 100) -> tuple[frt.RuleFundObserver, dict, tuple]:
    orders = {1: _buy(1, "A", 2.0, 70), 2: _buy(2, "B", 1.0, 40)}
    budgets = ds.funding_budgets(orders, fund)
    asks = {pid: [(o, o.funding_target()) for o in os] for pid, os in ds.funding_groups(orders).items()}
    grants = ds.distribute_by_fund_rule(orders, fund, None, rule)
    obs = _observer(rule)
    obs.account(1, fund, budgets, asks, () if rule == "cutoff" else grants)
    return obs, orders, grants


@pytest.mark.parametrize("rule", ["cutoff", "cutoff_spill", "all_asks"])
def test_identities_hold_on_the_rule_path(rule: str) -> None:
    obs, orders, _ = _pass(rule)
    assert obs.identity == 0 and obs.own == 0, (obs.identity_text, obs.own_text)
    g = obs.fr
    assert g["granted"] == sum(o.tokens for o in orders.values() if o.funded)
    if rule == "cutoff":
        assert g["extra"] == 0 and g["unmet_after"] > 0
    if rule == "cutoff_spill":
        assert g["granted"] <= 100 and g["extra"] > 0
    if rule == "all_asks":
        assert g["unmet_after"] == 0 and g["beyond_fund"] == 10.0  # 70 + 40 > 100


def _o(oid: int, tokens: float, funded: bool = True) -> Any:
    return SimpleNamespace(id=oid, tokens=tokens, funded=funded, replenishment_request=object())


def _rec(oid: int, pid: str, target: float, s2: float, extra: float) -> ds.FundGrant:
    return ds.FundGrant(oid, pid, 1, target, s2, extra)  # type: ignore[arg-type]


@pytest.mark.parametrize("rule, budgets, orders, records, want", [
    ("cutoff", {"A": 50}, {"A": [(_o(1, 60), 70)]}, (), "> stage-1 budget 50.0 under cutoff"),
    ("cutoff_spill", {"A": 50}, {"A": [(_o(1, 60), 70)]}, (_rec(1, "A", 70, 60, 0),), "stage-2 grants 60.0"),
    ("cutoff_spill", {"A": 60, "B": 40}, {"A": [(_o(1, 70), 70)], "B": [(_o(2, 40), 40)]},
     (_rec(1, "A", 70, 60, 10), _rec(2, "B", 40, 40, 0)), "> the fund 100"),
    ("cutoff_spill", {"A": 60}, {"A": [(_o(1, 75), 70)]}, (_rec(1, "A", 70, 60, 15),), "> target 70.0"),
    ("cutoff_spill", {"A": 70}, {"A": [(_o(1, 75), 80)]}, (_rec(1, "A", 80, 70, 0),), None),
    ("cutoff_spill", {"A": 80}, {"A": [(_o(1, 80), 70)]}, (_rec(1, "A", 70, 70, 10),), "though stage 2 left it"),
    ("all_asks", {"A": 50}, {"A": [(_o(1, 60), 70)]}, (_rec(1, "A", 70, 50, 10),), "all_asks left order 1"),
])
def test_identity_misses_are_counted(rule: str, budgets: dict, orders: dict, records: tuple, want: str | None
                                     ) -> None:
    obs = _observer(rule)
    obs.account(1, 100, budgets, orders, records)
    if want is None:  # records disagreeing with the order's tokens: the recorder's own problem
        assert obs.own >= 1
        return
    assert obs.identity >= 1 and any(want in t for t in obs.identity_text), obs.identity_text


def test_records_not_matching_the_orders_are_a_recorder_problem() -> None:
    obs, orders, grants = _pass("cutoff_spill")
    obs2 = _observer("cutoff_spill")
    budgets = {"A": 66, "B": 33}
    asks = {"A": [(orders[1], 70)], "B": [(orders[2], 40)]}
    obs2.account(1, 100, budgets, asks, (replace(grants[0], extra=grants[0].extra + 3), grants[1]))
    assert obs2.own >= 1 and obs2.identity == 0


@pytest.mark.parametrize("rule", ["cutoff_spill", "all_asks"])
def test_asks_without_fund_records_under_a_new_rule_are_an_identity_miss(rule: str) -> None:
    """Review round 1: the rule path records every ask; a pass with asks but no `last_fund_grants` under a new rule is
    a D3.4 miss (the run is invalid), not today's path read as stage 2."""
    _, orders, _ = _pass(rule)
    asks = {"A": [(orders[1], 70)], "B": [(orders[2], 40)]}
    obs = _observer(rule)
    obs.account(1, 1000, {"A": 1000, "B": 1000}, asks, ())  # budgets that bind nothing: only the missing records miss
    assert obs.identity == 1 and "no fund records" in obs.identity_text[0], obs.identity_text
    row = {frt.FR_IDENTITY: repr(float(obs.identity)), frt.FR_IDENTITY_TEXT: json.dumps(obs.identity_text)}
    assert frt.identity_problems(row) and "no fund records" in frt.identity_problems(row)[0]
    empty = _observer(rule)  # no asks, no records: nothing to record
    empty.account(1, 100, {}, {}, ())
    assert empty.identity == 0


def test_asks_without_fund_records_under_cutoff_are_todays_path() -> None:
    _, orders, _ = _pass("cutoff")
    obs = _observer("cutoff")
    obs.account(1, 100, ds.funding_budgets(orders, 100),
                {pid: [(o, o.funding_target()) for o in os] for pid, os in ds.funding_groups(orders).items()}, ())
    assert obs.identity == 0 and obs.own == 0, (obs.identity_text, obs.own_text)


def test_the_base_budget_flag_is_superseded_only_under_a_new_rule() -> None:
    o = frt.RuleFundObserver("cutoff_spill")
    o._problem("cycle 3 p1: granted 50.0 > stage-1 budget 40.0")
    assert (o.problems, o.budget_flags, o.own) == (0, 1, 0)
    o._problem("cycle 3 p1: cut-off 1.0 not the price of the last setting bid None")
    assert (o.problems, o.own) == (1, 1)
    c = frt.RuleFundObserver("cutoff")
    c._problem("cycle 3 p1: granted 50.0 > stage-1 budget 40.0")
    assert (c.problems, c.budget_flags, c.own) == (1, 0, 1)


def test_outbid_accounting() -> None:
    o = frt.RuleFundObserver("cutoff_spill")
    o.roles = {"S": "intermediate"}
    kinds = {1: "consumer", 2: "replenishment", 3: "investment", 4: "investment"}
    system = SimpleNamespace(orders={k: SimpleNamespace(kind=lambda v=v: v) for k, v in kinds.items()})

    def bid(oid: int, price: float, cap: int) -> Any:
        return SimpleNamespace(order_id=oid, capacity_unit_price=lambda p=price: p, total_capacity=lambda c=cap: c)

    res = SimpleNamespace(accepted=[bid(2, 5.0, 2), bid(1, 3.0, 1)], rejected=[bid(3, 4.0, 2), bid(4, 6.0, 1)],
                          rejection_reasons=["displaced", "no_fit"])
    o.auction(system, "S", res)
    t = frt.outbid_table({"outbid": {**{r: frt._zero(frt.OUTBID_FIELDS) for r in frt.ROLES},
                                     "intermediate": o.outbid["intermediate"]}}, "cutoff_spill")
    mid = t["intermediate"]
    assert mid["input"]["accepted_bids"] == 1 and mid["input"]["accepted_mean_price"] == 5.0
    assert mid["investment"]["displaced_bids"] == 1 and mid["investment"]["displaced_below_input_bids"] == 1
    assert mid["investment"]["no_fit_bids"] == 1 and mid["consumer"]["displaced_bids"] == 0


@pytest.mark.parametrize("turns", [False, True], ids=["plain_auction", "producer_turns"])
@pytest.mark.parametrize("rule", ["cutoff", "cutoff_spill", "all_asks"])
def test_played_episodes_hold_the_identities(rule: str, turns: bool) -> None:
    """phase1 under each rule, the rule recorder attached: no identity miss, no own problem, the system's rule
    recorded; under a new rule the base recorder's budget check is counted apart."""
    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.eval.baselines import ORDERING_BASELINES, PRODUCING_BASELINES
    from tokenomics.eval.runner import run_episode

    cfg = load_config(PHASE1) if rule == "cutoff" else replace(load_config(PHASE1), fund_rule=rule)
    env = TokenomicsAECEnv(config=cfg, horizon=20, producer_turns=turns)
    obs = frt.RuleFundObserver(rule)
    obs.attach(env)
    run_episode(env, PRODUCING_BASELINES["always_both"], ORDERING_BASELINES["proportional"], seed=3)
    cells = obs.cells()
    assert frt.identity_problems(cells) == [] and frt.recorder_problems(cells) == [], (obs.identity_text,
                                                                                         obs.own_text)
    assert cells[frt.FR_RULE_SEEN] == rule and obs.fr["cycles"] >= 20
    if rule == "cutoff":
        assert obs.budget_flags == 0 and obs.fr["extra"] == 0
    else:
        assert obs.fr["extra"] > 0


# --- the rule switch ---


def test_ruled_swaps_job_config_and_restores_it() -> None:
    from tokenomics.eval import routing_audit as ra

    original = ra.job_config
    with m._ruled("cutoff"):
        assert ra.job_config is original
    with m._ruled("all_asks"):
        assert ra.job_config is not original
    assert ra.job_config is original
    with pytest.raises(ValueError):
        with m._ruled("bogus"):
            pass


@needs_exp0139
def test_ruled_world_carries_the_rule() -> None:
    from tokenomics.eval import routing_audit as ra
    from tokenomics.train import m6_slack_read as sr

    doc = sr.load_selection(EXP0139 / m.SELECTION_FILE)
    j = m.read_jobs(doc, EXP0139 / m.SELECTION_FILE, m.Plan(), dict(m.HORIZONS), "", "", worlds={12: 1},
                    episodes=1, replicates=[0], arms=[m.K5], rules=["cutoff_spill"])[0]
    base = {k: v for k, v in j.items() if k not in m.JOB_EXTRA}
    with m._ruled("cutoff_spill"):
        assert ra.job_config(base).fund_rule == "cutoff_spill" and ra.job_config(base).ttl == 2
    assert ra.job_config(base).fund_rule is None


# --- synthetic rows ---


def _row(world: str, episode: int, replicate: int, arm: str, rule: str, *, units: float = 100.0, ref: str = m.TWIN,
         size: int = 12, horizon: int = 100, dead: bool = False, rundown: bool = False,
         starved: bool = False) -> dict[str, str]:
    r: dict[str, str] = {
        "world": world, "episode": str(episode), "replicate": str(replicate), "arm": arm, "subject": arm,
        "size": str(size), "horizon": str(horizon), tr.TTL_FIELD: "2", m.RULE_FIELD: rule, "units": repr(float(units)),
        "ordered_units": "200.0", "fulfilled_units": repr(float(units)), "dead": str(dead).lower(),
        "flag_dead": str(dead).lower(), "flag_rundown": str(rundown).lower(), "flag_starved": "false",
        "holding_units_per_cycle": "1.5", "demand_digest": f"d-{world}-{episode}", "shock_digest": f"s-{world}-{episode}",
        "r_start": "1.0", "r_end": "0.1" if rundown else "0.9",
        "consumer_fill_rate": '{"c1": 0.0}' if starved else "{}", "investment_rejection_rate": "0.1",
        "stage": "m6-ttl-read", "seconds": "1.0"}
    if arm != m.K5:
        r["beyond_k"] = "0"
    for k in sut.CLASSES:
        r[f"st_{k}"] = "0.0"
    for reason in tr.LOSS_REASONS:
        r[f"trace_lost_units_consumer_{reason}"] = "0.0"
        r[f"st_reason_{reason}"] = "0.0"
    r["trace_ttl_lost_units_consumer_inputs_short"] = "0.0"
    r["trace_ttl_lost_units_consumer_inputs_ok"] = "0.0"
    r["st_lost_consumer_total"] = "0.0"
    for k in (*sut.CHECK_COUNTERS, *sut.INFO_COUNTERS):
        r[f"st_{k}"] = "0.0"
    r.update({ct.CT_CONSUMER_HELD: '{"0":3}', ct.CT_CONSUMER_RESOLVED: '{"completed":{"0":2,"1":1},"lost":{},"open":0}',
              ct.CT_INPUT: "{}", ct.CT_B2: '{"units":0}', ct.CT_PLACEMENT_MISMATCH: "0.0", ct.CT_B2_UNITS: "0.0"})
    r.update(frt.RuleFundObserver(rule).cells())
    r[frt.FR_RULE_SEEN] = rule
    r.update({"fd_reference": ref, "fd_history": "8", "fd_play_seconds": "1.0",
              m.RULE_IN_FORCE: m.expected_in_force(rule)})
    if ref == m.TWIN:
        r.update({"fd_twin_seconds": "1.0", "fd_twin_diff": "[]", "fd_twin_sha256": m.comparable_sha(r),
                  m.TWIN_RULE_IN_FORCE: m.expected_in_force(rule)})
    return r


def _job(r: Mapping[str, str]) -> dict[str, Any]:
    return {"world": r["world"], "episode": int(r["episode"]), "replicate": int(r["replicate"]), "arm": r["arm"],
            "subject": r["arm"], tr.TTL_FIELD: 2, m.RULE_FIELD: r[m.RULE_FIELD], "size": int(r["size"]),
            "horizon": int(r["horizon"]), "fd_reference": r["fd_reference"], "fd_history": 8, "stage": "m6-ttl-read"}


Units = Any  # (world index, episode, replicate, arm, rule) -> units


def _synthetic(units: Units, *, worlds: int = 6, ref_cutoff: str = m.TWIN, dead: Any = None, rundown: Any = None,
               starved: Any = None) -> tuple[list[dict[str, str]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = []
    for w in range(worlds):
        for ep in (0, 1):
            for rep in (0, 1):
                for a in m.ARMS:
                    for rule in m.RULES:
                        ref = ref_cutoff if rule == m.CUTOFF else (m.TWIN if rep == 0 else m.NONE)
                        rows.append(_row(f"w{w}", ep, rep, a, rule, units=units(w, ep, rep, a, rule), ref=ref,
                                         dead=bool(dead and dead(w, ep, rep, a, rule)),
                                         rundown=bool(rundown and rundown(w, ep, rep, a, rule)),
                                         starved=bool(starved and starved(w, ep, rep, a, rule))))
    meta = {f"w{w}": {"size": 12, "index": w, "regime": "calm" if w % 2 else "shocked", "rho": 0.3 + 0.01 * w}
            for w in range(worlds)}
    return rows, [_job(r) for r in rows], meta


def _noise(w: int, ep: int, rep: int) -> float:
    return ((w * 7 + ep * 3 + rep * 5) % 5) - 2.0


def _units(spill: float, ceiling: float, *, jitter: float = 1.0) -> Units:
    def f(w: int, ep: int, rep: int, a: str, rule: str) -> float:
        base = 100.0 + 3 * w
        n = jitter * _noise(w, ep, rep)
        return base + (0.0 if rule == m.CUTOFF else (spill if rule == m.SPILL else ceiling) + n)
    return f


def _readings(rows: list[dict[str, str]], jobs: list[dict[str, Any]], meta: Mapping[str, Any]) -> dict[str, Any]:
    red = m.reduce_rows(rows, jobs, None)
    assert red.problems() == []
    return m.reading_doc({"dry_run": True, "filters": {}}, red.problems(), red.dropped(), red.rows, meta)


# --- D4.3 and D4.4 labels ---


def test_lever_and_size_binds() -> None:
    d = _readings(*_synthetic(_units(10.0, 30.0)))
    x = d["readings"][m.V15]
    assert x["prize"][m.SPILL]["reading"] == m.GAINS and x["cutoff_spill"]["reading"] == m.LEVER
    assert x["binds"]["reading"] == m.SIZE_BINDS and x["prize"][m.ALL_ASKS]["ceiling"] is True
    assert x["diagnostic"] and x["cutoff_spill"]["diagnostic"] and d["diagnostic"]
    assert d["leads_to"]["deciding"]["branch"] == m.LEVER
    assert set(d["reported"]["12"]["edge"]) == {m.rule_label(r) for r in m.RULES}


def test_minor_below_the_line_and_split_binds() -> None:
    d = _readings(*_synthetic(_units(2.0, 2.0, jitter=0.2)))
    x = d["readings"][m.V15]
    assert x["cutoff_spill"]["reading"] == m.MINOR and "relative prize" in x["cutoff_spill"]["failing"][0]
    assert x["binds"]["reading"] == m.SPLIT_BINDS
    assert d["leads_to"]["deciding"]["branch"] == "input_buying"


def test_deaths_demote_lever_by_the_share_clause_alone() -> None:
    """One extra death in 24 paired episodes: the paired difference stays within its 3 SE floor, the death share
    rises by 1/24 > 0.01, so deaths are worse and lever becomes minor (D4.2)."""
    rows, jobs, meta = _synthetic(_units(10.0, 30.0), dead=lambda w, ep, rep, a, rule: rule == m.SPILL and w == 0
                                  and ep == 0 and rep == 1)
    x = _readings(rows, jobs, meta)["readings"][m.V15]
    assert x["prize"][m.SPILL]["reading"] == m.GAINS and x["prize"][m.SPILL]["relative"] >= m.LEVER_LINE
    g = x["guards"][m.SPILL]
    assert g["paired_3se"]["deaths"]["above_3se"] is False and g["deaths_share"]["share_rise_fires"] is True
    assert x["cutoff_spill"]["reading"] == m.MINOR and g["worse"] == ["deaths"]
    assert g["why"] == {"deaths": [f"death share rises by {1 / 24:.4f} > 0.01"]}
    assert any("deaths" in f and "death share" in f for f in x["cutoff_spill"]["failing"])
    assert g["exp0139_rule_reported"]["worse"] == ["deaths"] and g["exp0139_rule_reported"]["deciding"] is False


def _guard_rows(rule_dead: Any, worlds: int, episodes: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    cut = [_row(f"w{w}", e, 0, m.V15, m.CUTOFF) for w in range(worlds) for e in range(episodes)]
    new = [_row(f"w{w}", e, 0, m.V15, m.SPILL, dead=rule_dead(w, e)) for w in range(worlds) for e in range(episodes)]
    return new, cut


def test_deaths_worse_by_the_3se_clause_alone() -> None:
    """One extra death per world in 100 episodes each: every world's paired difference is 0.01 (SE 0, above the
    floor), while the death share rises by exactly 0.01 (not more): the 3 SE clause alone fires."""
    new, cut = _guard_rows(lambda w, e: e == 0, worlds=2, episodes=100)
    g = m.guard_check(new, cut, m.V15)
    assert g["paired_3se"]["deaths"]["above_3se"] is True and g["deaths_share"]["share_rise_fires"] is False
    assert g["deaths_share"]["rise"] == pytest.approx(0.01)
    assert g["worse"] == ["deaths"] and g["why"] == {"deaths": ["paired difference above its 3 SE floor"]}


def test_deaths_not_worse_when_neither_clause_fires() -> None:
    new, cut = _guard_rows(lambda w, e: w == 0 and e == 0, worlds=4, episodes=100)  # 1 death in 400: rise 0.0025
    g = m.guard_check(new, cut, m.V15)
    assert g["worse"] == [] and g["exp0139_rule_reported"]["worse"] == ["deaths"]


@pytest.mark.parametrize("guard", ["rundown_share", "starvation_share"])
def test_rundown_and_starvation_by_the_3se_floor(guard: str) -> None:
    """Worse in every world (one episode in four each): above the 3 SE floor, lever demoted. Worse in one world only:
    within the floor, lever stays, though EXP-0139's strict rule (reported) would have flagged it."""
    kw = "rundown" if guard == "rundown_share" else "starved"
    every = _synthetic(_units(10.0, 30.0), **{kw: lambda w, ep, rep, a, rule: rule == m.SPILL and ep == 0
                                              and rep == 0})
    x = _readings(*every)["readings"][m.V15]
    g = x["guards"][m.SPILL]
    assert g["worse"] == [guard] and g["paired_3se"][guard]["above_3se"] is True
    assert x["cutoff_spill"]["reading"] == m.MINOR
    one = _synthetic(_units(10.0, 30.0), **{kw: lambda w, ep, rep, a, rule: rule == m.SPILL and w == 0 and ep == 0
                                            and rep == 0})
    y = _readings(*one)["readings"][m.V15]
    assert y["guards"][m.SPILL]["worse"] == [] and y["cutoff_spill"]["reading"] == m.LEVER
    assert y["guards"][m.SPILL]["exp0139_rule_reported"]["worse"] == [guard]


def test_none_and_funding_not_the_limit() -> None:
    d = _readings(*_synthetic(_units(0.0, 0.0)))
    x = d["readings"][m.V15]
    assert x["prize"][m.SPILL]["reading"] == m.LEVEL and x["cutoff_spill"]["reading"] == m.NONE_READING
    assert x["binds"]["reading"] == m.FUNDING_NOT_LIMIT
    assert d["leads_to"]["deciding"]["branch"] == "input_buying"


def test_harmful_and_all_asks_losing_is_funding_not_the_limit() -> None:
    d = _readings(*_synthetic(_units(-10.0, -10.0)))
    x = d["readings"][m.V15]
    assert x["cutoff_spill"]["reading"] == m.HARMFUL and x["binds"]["reading"] == m.FUNDING_NOT_LIMIT
    assert d["leads_to"]["deciding"]["branch"] == m.HARMFUL


def test_ceiling_below_spill_is_overfunding_hurts() -> None:
    """all_asks gains over cutoff but loses to cutoff_spill (D4.4's fourth label); D6 by what binds: input buying,
    and overfunding_hurts reported on its own."""
    d = _readings(*_synthetic(_units(30.0, 10.0)))
    x = d["readings"][m.V15]
    assert x["prize"][m.ALL_ASKS]["reading"] == m.GAINS and x["ceiling_gap"]["reading"] == m.LOSES
    assert x["binds"]["reading"] == m.OVERFUNDING_HURTS and x["cutoff_spill"]["reading"] == m.LEVER
    lt = d["leads_to"]
    assert lt["deciding"]["branch"] == m.LEVER and "what binds: overfunding_hurts" in lt["deciding"]["text"]
    assert lt["deciding"]["overfunding_hurts"] is True and set(lt["overfunding_hurts"]) == set(m.ARMS)
    assert "overfunding_hurts for" in m.result_skeleton(d)


def test_minor_with_overfunding_hurts_leads_to_input_buying() -> None:
    d = _readings(*_synthetic(_units(4.0, 1.0, jitter=0.2)))
    x = d["readings"][m.V15]
    assert x["cutoff_spill"]["reading"] == m.MINOR and x["binds"]["reading"] == m.OVERFUNDING_HURTS
    assert d["leads_to"]["deciding"]["branch"] == m.INPUT_BUYING


def test_minor_with_size_binds_leads_to_the_emission_split() -> None:
    d = _readings(*_synthetic(_units(2.0, 20.0, jitter=0.2)))
    x = d["readings"][m.V15]
    assert x["cutoff_spill"]["reading"] == m.MINOR and x["binds"]["reading"] == m.SIZE_BINDS
    assert d["leads_to"]["deciding"]["branch"] == m.SIZE_BINDS
    assert "emission's split" in d["leads_to"]["deciding"]["text"]


_SPILL_LABELS = (m.LEVER, m.MINOR, m.NONE_READING, m.HARMFUL, m.UNDEFINED)
_BINDS_LABELS = (*m.BINDS_LABELS, m.UNDEFINED)


@pytest.mark.parametrize("sp", _SPILL_LABELS)
@pytest.mark.parametrize("bi", _BINDS_LABELS)
def test_d6_is_total_by_precedence(sp: str, bi: str) -> None:
    b = m.d6_branch({"status": "read", "cutoff_spill": {"reading": sp}, "binds": {"reading": bi}})
    want = (m.HARMFUL if sp == m.HARMFUL else m.LEVER if sp == m.LEVER
            else m.NO_BRANCH if m.UNDEFINED in (sp, bi)
            else m.SIZE_BINDS if bi == m.SIZE_BINDS else m.INPUT_BUYING)
    assert b["branch"] == want and "none named" not in b["text"]
    if want == m.LEVER:
        assert f"what binds: {bi}" in b["text"]
    assert b["overfunding_hurts"] == (bi == m.OVERFUNDING_HURTS)


def test_undefined_with_one_world() -> None:
    x = _readings(*_synthetic(_units(10.0, 30.0), worlds=1))["readings"][m.V15]
    assert x["cutoff_spill"]["reading"] == m.UNDEFINED and x["binds"]["reading"] == m.UNDEFINED


def test_arms_disagreeing_are_flagged() -> None:
    def u(w: int, ep: int, rep: int, a: str, rule: str) -> float:
        return _units(10.0, 30.0)(w, ep, rep, a, rule) if a == m.V15 else _units(0.0, 0.0)(w, ep, rep, a, rule)
    d = _readings(*_synthetic(u))
    assert d["leads_to"]["disagree"] and d["leads_to"]["bar"]["branch"] == "input_buying"


# --- D3 invalidities ---


def _problems(rows: list[dict[str, str]], jobs: list[dict[str, Any]], reference: Any = None) -> list[str]:
    return m.reduce_rows(rows, jobs, reference).problems()


def test_a_cutoff_row_differing_from_exp0139_is_invalid() -> None:
    rows, jobs, _ = _synthetic(_units(10.0, 30.0), worlds=2, ref_cutoff=m.EXP0139)
    ref = {tr.key(r): {k: v for k, v in r.items() if not k.startswith(m.OWN_PREFIXES)}
           for r in rows if r[m.RULE_FIELD] == m.CUTOFF}
    assert _problems(rows, jobs, ref) == []
    k = next(iter(ref))
    ref[k] = {**ref[k], "units": "1.0"}
    p = _problems(rows, jobs, ref)
    assert len(p) == 1 and "1 cutoff rows vs EXP-0139" in p[0]


def test_a_twin_difference_is_invalid() -> None:
    rows, jobs, _ = _synthetic(_units(10.0, 30.0), worlds=2)
    twin = next(r for r in rows if r[m.RULE_FIELD] == m.SPILL and r["fd_reference"] == m.TWIN)
    twin["fd_twin_diff"] = '["units"]'
    assert any("new-rule rows vs their twin" in p for p in _problems(rows, jobs))
    twin["fd_twin_diff"] = "[]"
    twin["fd_twin_sha256"] = "0" * 64
    assert any("new-rule rows vs their twin" in p for p in _problems(rows, jobs))


def test_digest_difference_across_rules_is_invalid() -> None:
    rows, jobs, _ = _synthetic(_units(10.0, 30.0), worlds=2)
    r = next(r for r in rows if r[m.RULE_FIELD] == m.ALL_ASKS and r["fd_reference"] == m.NONE)
    r["demand_digest"] = "other"
    assert any("digests differ" in p for p in _problems(rows, jobs))


def test_a_fund_identity_miss_is_invalid() -> None:
    rows, jobs, _ = _synthetic(_units(10.0, 30.0), worlds=2)
    r = next(r for r in rows if r[m.RULE_FIELD] == m.SPILL and r["fd_reference"] == m.NONE)
    r[frt.FR_IDENTITY] = "1.0"
    r[frt.FR_IDENTITY_TEXT] = '["cycle 4 p1: total grants 101 > the fund 100"]'
    assert any("fund identity" in p for p in _problems(rows, jobs))


@pytest.mark.parametrize("case", ["failed", "duplicate", "foreign", "missing", "horizon", "lacking", "reference"])
def test_row_set_invalidities(case: str) -> None:
    rows, jobs, _ = _synthetic(_units(10.0, 30.0), worlds=2)
    r = next(x for x in rows if x["fd_reference"] == m.NONE)
    if case == "failed":
        rows[rows.index(r)] = {"world": r["world"], "episode": r["episode"], "replicate": r["replicate"],
                               "subject": r["arm"], "scope": "job", "check": "exception", "error_type": "RuntimeError",
                               "message": "boom", tr.TTL_FIELD: "2", m.RULE_FIELD: r[m.RULE_FIELD]}
        want = "failed jobs"
    elif case == "duplicate":
        rows.append(dict(r))
        want = "duplicate rows"
    elif case == "foreign":
        rows.append({**r, "world": "elsewhere"})
        want = "not jobs of this read"
    elif case == "missing":
        rows.remove(r)
        want = "have no row"
    elif case == "horizon":
        r["horizon"] = "12"
        want = "another horizon"
    elif case == "lacking":
        r["r_end"] = ""
        want = "lack registered fields"
    else:
        r["fd_reference"] = m.TWIN
        want = "another reference"
    assert any(want in p for p in _problems(rows, jobs)), _problems(rows, jobs)


# --- D3.7: the rule in force ---


@pytest.mark.parametrize("case", ["new_rule_other", "cutoff_explicit", "cutoff_ruled", "missing", "mixed", "twin"])
def test_rule_in_force_differing_from_the_job_is_invalid(case: str) -> None:
    rows, jobs, _ = _synthetic(_units(10.0, 30.0), worlds=2)
    assert _problems(rows, jobs) == []
    if case == "new_rule_other":
        r = next(x for x in rows if x[m.RULE_FIELD] == m.SPILL and x["fd_reference"] == m.NONE)
        r[m.RULE_IN_FORCE] = m.ALL_ASKS
    elif case == "cutoff_explicit":  # a cutoff job's system must carry no rule at all
        r = next(x for x in rows if x[m.RULE_FIELD] == m.CUTOFF)
        r[m.RULE_IN_FORCE] = m.CUTOFF
    elif case == "cutoff_ruled":  # a swap leaked into a cutoff job
        r = next(x for x in rows if x[m.RULE_FIELD] == m.CUTOFF)
        r[m.RULE_IN_FORCE] = m.SPILL
    elif case == "missing":
        r = next(x for x in rows if x[m.RULE_FIELD] == m.ALL_ASKS)
        r[m.RULE_IN_FORCE] = ""
    elif case == "mixed":
        r = next(x for x in rows if x[m.RULE_FIELD] == m.ALL_ASKS)
        r[m.RULE_IN_FORCE] = m.seen_text([m.ALL_ASKS, m.UNSET])
    else:
        r = next(x for x in rows if x[m.RULE_FIELD] == m.SPILL and x["fd_reference"] == m.TWIN)
        r[m.TWIN_RULE_IN_FORCE] = m.UNSET
    p = _problems(rows, jobs)
    assert len(p) == 1 and "another fund rule than their job (D3.7" in p[0], p


def test_seen_text_and_expected() -> None:
    assert m.seen_text([]) == "" and m.seen_text(["unset", "unset"]) == "unset"
    assert m.seen_text(["a", "b"]).startswith("mixed:")
    assert m.expected_in_force(m.CUTOFF) == m.UNSET and m.expected_in_force(m.SPILL) == m.SPILL
    assert m.in_force(SimpleNamespace(fund_rule=None)) == m.UNSET
    assert m.in_force(SimpleNamespace(fund_rule="all_asks")) == "all_asks"


@pytest.mark.parametrize("rule", ["cutoff", "cutoff_spill", "all_asks"])
def test_rule_read_records_the_system_rule_at_reset(rule: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """`_rule_read` wraps the env builders both paths use and reads the fresh system's rule after each reset; under
    `_ruled` a built world carries the job's rule (unset under cutoff)."""
    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.eval import routing_audit as ra
    from tokenomics.train import m6_imitation as im

    monkeypatch.setattr(ra, "job_config", lambda job: load_config(PHASE1))
    monkeypatch.setattr(im, "_episode_env", lambda job: TokenomicsAECEnv(config=ra.job_config(job), horizon=3))
    seen: list[str] = []
    with m._ruled(rule), m._rule_read(seen):
        env = im._episode_env({})
        env.reset(seed=0)
        env.reset(seed=1)
    assert m.seen_text(seen) == m.expected_in_force(rule) and len(seen) == 2


def test_a_ruled_job_that_raises_restores_job_config() -> None:
    """The swap is process-wide: an exception inside a ruled job must leave `routing_audit.job_config` the original
    object (identity), so the next job on the worker plays its own rule (D2, D3.7)."""
    from tokenomics.eval import routing_audit as ra

    original = ra.job_config
    with pytest.raises(RuntimeError, match="boom"):
        with m._ruled(m.ALL_ASKS):
            assert ra.job_config is not original
            raise RuntimeError("boom")
    assert ra.job_config is original


def test_play_rule_job_that_raises_restores_job_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenomics.eval import routing_audit as ra
    from tokenomics.train import m6_imitation as im
    from tokenomics.train import m6_onpolicy as op

    original, builders = ra.job_config, (op.turn_env, im._episode_env)

    def boom(job: Mapping[str, Any]) -> dict[str, str]:
        assert ra.job_config is not original  # the swap is in force inside the job
        raise RuntimeError("boom")

    monkeypatch.setattr(tr, "play_ttl_job", boom)
    job = {"world": "w0", "episode": 0, "replicate": 0, "arm": m.K5, tr.TTL_FIELD: 2, m.RULE_FIELD: m.SPILL,
           "fd_reference": m.TWIN, "fd_history": 8}
    with pytest.raises(RuntimeError, match="boom"):
        m.play_rule_job(job)
    assert ra.job_config is original and (op.turn_env, im._episode_env) == builders


def test_copy_row_with_a_rule_in_force_is_a_timing_problem() -> None:
    r = _row("w0", 0, 0, m.K5, m.CUTOFF, ref=m.EXP0139)
    r["fd_copy"] = "true"
    ref = {tr.key(r): {k: v for k, v in r.items() if not k.startswith(m.OWN_PREFIXES)}}
    assert m.copy_problems([r], ref)[0] == []
    r[m.RULE_IN_FORCE] = m.SPILL
    p, rec = m.copy_problems([r], ref)
    assert p and "D3.7" in p[0] and rec[0][m.RULE_IN_FORCE] == m.SPILL


def test_copy_check_difference_is_a_timing_problem() -> None:
    r = _row("w0", 0, 0, m.K5, m.CUTOFF, ref=m.EXP0139)
    r["fd_copy"] = "true"
    ref = {tr.key(r): {k: v for k, v in r.items() if not k.startswith(m.OWN_PREFIXES)}}
    assert m.copy_problems([r], ref)[0] == []
    ref[tr.key(r)]["units"] = "3.0"
    p, rec = m.copy_problems([r], ref)
    assert p and "D3.6" in p[0] and rec[0]["diff"] == ["units"]
    r2 = {**r, "fd_copy_diff": '["dead"]'}
    assert m.copy_problems([r2], None)[0]


# --- dropped tables; reported tables never change a reading ---


def test_a_failing_observer_drops_its_tables_and_leaves_the_reading() -> None:
    rows, jobs, meta = _synthetic(_units(10.0, 30.0))
    good = _readings(rows, jobs, meta)
    r = next(x for x in rows if x["arm"] == m.V15 and x[m.RULE_FIELD] == m.SPILL)
    r["st_history_missing"] = "2.0"  # supply observer counter -> cause tables
    r[ct.CT_PLACEMENT_MISMATCH] = "1.0"  # chain timing recorder -> chain timing tables
    r[frt.FR_PROBLEMS] = "1.0"  # rule recorder -> fund + outbid tables
    red = m.reduce_rows(rows, jobs, None)
    assert red.problems() == []
    d = m.reading_doc({"dry_run": True, "filters": {}}, [], red.dropped(), red.rows, meta)
    assert d["reading"] == "valid" and d["readings"] == good["readings"]
    cell = m.cell_name(12, m.V15, m.SPILL)
    assert set(d["dropped_tables"][cell]) == {"cause", "chain_timing", "fund_rule"}
    t = d["reported"]["12"]
    assert "dropped" in t["cause"][m.V15][m.SPILL] and "dropped" in t["chain_timing"][m.V15][m.SPILL]
    assert "dropped" in t["fund"][m.V15][m.SPILL] and "dropped" in t["outbid"][m.V15][m.SPILL]
    assert "dropped" not in t["fund"][m.K5][m.SPILL]
    assert "superseded" in t["fund_base"][m.V15][m.SPILL] and "fund" in t["fund_base"][m.V15][m.CUTOFF]
    assert "all_asks (ceiling)" in t["fund"][m.V15] and t["fund"][m.V15]["all_asks (ceiling)"]["ceiling"] is True


def test_no_reported_table_changes_a_reading() -> None:
    rows, jobs, meta = _synthetic(_units(10.0, 30.0))
    base = _readings(rows, jobs, meta)
    for r in rows:  # every mechanism cell perturbed, delivered units untouched
        r["st_c_outbid"] = "5.0"
        r["trace_lost_units_consumer_displaced"] = "5.0"
        r["st_reason_displaced"] = "5.0"
        r["st_lost_consumer_total"] = "5.0"
        r[ct.CT_CONSUMER_RESOLVED] = '{"completed":{"3":1},"lost":{"1":4},"open":2}'
        r["holding_units_per_cycle"] = "9.0"
        r["investment_rejection_rate"] = "0.9"
        f = json.loads(r[frt.FR_FUND])
        f["global"]["extra"] = 999.0
        r[frt.FR_FUND] = json.dumps(f)
        if r["fd_reference"] == m.TWIN:
            r["fd_twin_sha256"] = m.comparable_sha(r)
    d = _readings(rows, jobs, meta)
    assert d["readings"] == base["readings"] and d["leads_to"] == base["leads_to"]
    assert d["reported"] != base["reported"]


def test_every_reading_table_names_the_ceiling() -> None:
    """Review round 1 (spec: the ceiling is named as such in every table): prize, guards and the ceiling gap carry the
    rule's label and the ceiling flag; every reported table is keyed by label, never by the bare `all_asks`."""
    d = _readings(*_synthetic(_units(10.0, 30.0)))
    assert d["ceiling"] == m.CEILING and "all_asks (ceiling)" in d["rules"]
    for a in m.ARMS:
        x = d["readings"][a]
        for r in m.NEW_RULES:
            for part in ("prize", "guards"):
                assert x[part][r]["rule"] == m.rule_label(r) and x[part][r]["ceiling"] is (r == m.CEILING), (part, r)
        assert x["ceiling_gap"]["ceiling"] is True and x["ceiling_gap"]["rules"] == "all_asks (ceiling) - cutoff_spill"

    def keys(o: Any) -> list[str]:
        if isinstance(o, dict):
            return [str(k) for k in o] + [k for v in o.values() for k in keys(v)]
        if isinstance(o, list):
            return [k for v in o for k in keys(v)]
        return []

    rep = d["reported"]
    assert rep and m.ALL_ASKS not in keys(rep) and "all_asks (ceiling)" in keys(rep)
    for t in rep.values():
        for a in m.ARMS:
            for tab in ("fund", "outbid"):
                cell = t[tab][a]["all_asks (ceiling)"]
                assert cell["ceiling"] is True and cell["rule"] == m.ALL_ASKS
    text = m.result_skeleton(d)
    assert "binds (from all_asks, a ceiling)" in text and "prize all_asks (ceiling)" in text
    for line in text.splitlines():
        if line.startswith("| ") and " all_asks" in line and "ceiling" not in line:
            raise AssertionError(f"a table line names all_asks without the ceiling: {line}")


@pytest.mark.parametrize("spill, ceiling", [(10.0, 30.0), (30.0, 10.0), (0.0, 0.0), (-10.0, -10.0), (2.0, 20.0)])
def test_result_skeleton_names_the_branch_and_the_cautions(spill: float, ceiling: float) -> None:
    d = _readings(*_synthetic(_units(spill, ceiling, jitter=0.2)))
    text = m.result_skeleton(d)
    assert m.DIAGNOSTIC in text and m.CEILING_NOTE in text and m.OUTBID_NOTE in text and m.NOT_REBUILT in text
    assert m.GUARD_RULE_NOTE in text and "all_asks (ceiling)" in text
    assert "none named" not in text and "undetermined" not in text
    assert f"f40_v15 (deciding): {d['leads_to']['deciding']['branch']}" in text
    assert "where investment bids actually land (raw if all go to raw)" in text
    assert "displaced at intermediate" not in text


# --- plan, sizes, refusals, exit marker ---


def test_planned_twins_and_references() -> None:
    p = m.Plan()
    assert m.planned(p, 12, 30, m.CUTOFF, 1) == m.EXP0139
    assert m.planned(p, 12, 30, m.SPILL, 0) == m.TWIN and m.planned(p, 12, 30, m.ALL_ASKS, 1) == m.NONE
    assert m.planned(p, 42, 7, m.SPILL, 0) == m.TWIN and m.planned(p, 42, 8, m.SPILL, 0) == m.NONE
    assert m.planned(p, 42, 0, m.CUTOFF, 1) is None
    cut = m.apply_cut(p, "42:twins")
    assert m.planned(cut, 42, 0, m.SPILL, 0) == m.NONE
    assert m.planned(m.apply_cut(cut, "42:whole"), 42, 0, m.CUTOFF, 0) is None
    assert m.floor_plan().to_dict() == {"sizes": [12], "twins_42": False}


def _timing(sec12: float, sec42: float) -> dict[str, Any]:
    s = {str(s): {a: {r: {"observed": v, "plain": v} for r in m.RULES} for a in m.ARMS}
         for s, v in ((12, sec12), (42, sec42))}
    return {"format": m.TIMING_FORMAT, "dry_run": False, "seconds": s, "invalid": []}


def test_size_rule_cuts_in_order_and_refuses_below_the_floor() -> None:
    assert m.size_rule(_timing(5.0, 50.0), 0.0)["cuts"] == []
    a = m.size_rule(_timing(5.0, 400.0), 0.0)
    assert a["run"] and a["cuts"] in (["42:twins"], ["42:twins", "42:whole"])
    b = m.size_rule(_timing(5.0, 4000.0), 0.0)
    assert b["run"] and b["cuts"] == ["42:twins", "42:whole"] and b["plan"] == m.floor_plan().to_dict()
    c = m.size_rule(_timing(200.0, 50.0), 0.0)
    assert not c["run"] and "floor" in c["reason"]
    d = m.size_rule({**_timing(5.0, 50.0), "invalid": ["x"]}, 0.0)
    assert not d["run"] and d["reason"] == "timing.json is invalid"


@needs_exp0139
def test_real_run_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "PREREG_V33_SHA256", "")  # the unpinned case (v33 is pinned since task 1.3)
    p = m.real_problems(EXP0139, "", "", "abc", {"worlds": [[12, 2]]})
    assert any("v33" in x for x in p) and any("40-hex" in x for x in p) and any("filter" in x for x in p)
    monkeypatch.setattr(m.sr, "host_arch", lambda: "aarch64")
    assert any("not x86" in x for x in m.real_problems(EXP0139, "", "", "a" * 40, {}))


@needs_exp0139
def test_a_real_run_without_the_pin_refuses_and_writes_the_marker(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "PREREG_V33_SHA256", "")  # the unpinned case (v33 is pinned since task 1.3)
    code = m.main(["--mode", "run", "--exp0139", str(EXP0139), "--out-dir", str(tmp_path), "--source-commit",
                   "a" * 40])
    assert code == m.INVALID_EXIT
    mark = json.loads((tmp_path / "run.exit").read_text())
    assert mark["exit_code"] == 2 and "v33" in mark["error"] and mark["format"] == m.EXIT_FORMAT


@needs_exp0139
def test_job_counts_of_the_full_plan() -> None:
    from tokenomics.train import m6_slack_read as sr

    doc = sr.load_selection(EXP0139 / m.SELECTION_FILE)
    jobs = m.read_jobs(doc, EXP0139 / m.SELECTION_FILE, m.Plan(), dict(m.HORIZONS), "t", "s")
    by = {s: [j for j in jobs if j["size"] == s] for s in m.SIZES}
    assert len(by[12]) == 48 * 2 * 2 * 2 * 3 and len(by[42]) == 24 * 2 * 1 * 2 * 3
    assert sum(j["fd_reference"] == m.TWIN for j in by[12]) == 384
    assert sum(j["fd_reference"] == m.TWIN for j in by[42]) == 64
    assert all(j["fd_reference"] == m.EXP0139 for j in jobs if j[m.RULE_FIELD] == m.CUTOFF)
    assert len({m.key(j) for j in jobs}) == len(jobs)


@needs_exp0139
def test_run_then_recompute_end_to_end(tmp_path: Path) -> None:
    """Dry run off the registered horizon with an injected job function (synthetic rows), then recompute: MATCH."""
    def fake(job: Mapping[str, Any]) -> dict[str, str]:
        w = int(str(job["world"])[-4:]) if str(job["world"])[-4:].isdigit() else 0
        u = 100.0 + w + (5.0 if job[m.RULE_FIELD] != m.CUTOFF else 0.0) + int(job["episode"]) % 3
        return _row(str(job["world"]), int(job["episode"]), int(job["replicate"]), str(job["arm"]),
                    str(job[m.RULE_FIELD]), units=u, ref=str(job["fd_reference"]), horizon=int(job["horizon"]))

    args = dict(exp0139=EXP0139, turn_models="t", start_models="s", dry_run=True, worlds={12: 3}, horizon=12,
                episodes=1, job_fn=fake, log=lambda s: None)
    assert m.run(tmp_path, **args) == 0
    doc = json.loads((tmp_path / m.READING_FILE).read_text())
    assert doc["reading"] == "valid" and doc["note"] == "dry run: not a reading"
    assert doc["readings"][m.V15]["status"] == "read" and (tmp_path / "RESULT.md").exists()
    assert m.recompute(tmp_path, exp0139=EXP0139, job_fn=fake, log=lambda s: None) == 0
    # resume: nothing left to play, same reading
    assert m.run(tmp_path, **args) == 0
    assert json.loads((tmp_path / m.READING_FILE).read_text()) == doc


# --- the frozen pre-registration v33 (task 1.3) ---


def test_v33_equals_its_pin_and_the_code() -> None:
    from tokenomics.train import m6_slack_read as sr

    assert len(m.PREREG_V33_SHA256) == 64 and m.PREREG_V33_PATH.is_file()
    assert sr._sha(m.PREREG_V33_PATH) == m.PREREG_V33_SHA256
    assert m.prereg_problems() == []
    doc = json.loads(m.PREREG_V33_PATH.read_text())
    assert doc["format"] == m.PREREG_FORMAT and doc["diagnostic"] == m.DIAGNOSTIC
    assert doc["inputs_sha256"] == {"EXP-0139 artifacts/run/selection.json": sr.SELECTION_SHA256,
                                    "EXP-0139 artifacts/run/selection_lock.json": sr.LOCK_SHA256,
                                    "EXP-0139 artifacts/run/episode_rows.jsonl": sr.REFERENCE_ROWS_SHA256}
    assert doc["checkpoints_sha256"] == {"turn_models (EXP-0126 artifacts/models.pt)": tr.TURN_MODELS_SHA256,
                                         "start_models (EXP-0110 artifacts/start_models.pt)": tr.START_MODELS_SHA256}
    assert tr.TURN_MODELS_SHA256.startswith("c62a3ce8") and tr.START_MODELS_SHA256.startswith("697d94c0")
    assert doc["sample"]["arms"] == [m.K5, m.V15] and doc["sample"]["deciding_arm"] == m.V15
    assert doc["sample"]["kept"] == {"12": 48, "42": 24} and doc["sample"]["ttl"] == 2
    assert doc["rules"]["values"] == list(m.RULES) and doc["rules"]["ceiling"] == m.ALL_ASKS
    assert "priority class first" in doc["rules"]["stage3_order"] and "creation order" in doc["rules"]["stage3_order"]
    r = doc["reading"]
    assert (r["floor_se"], r["lever_line"], r["guards"]["death_share_rise"]) == (3.0, 0.05, 0.01)
    assert "OR when the death share rises" in r["guards"]["deaths"] and r["guards"]["note"] == m.GUARD_RULE_NOTE
    assert r["labels"]["binds"] == [m.FUNDING_NOT_LIMIT, m.SPLIT_BINDS, m.SIZE_BINDS, m.OVERFUNDING_HURTS, m.UNDEFINED]
    assert len(r["d6"]["precedence"]) == 5 and set(r["d6"]["branches"]) == {m.HARMFUL, m.LEVER, m.SIZE_BINDS,
                                                                              m.INPUT_BUYING, m.NO_BRANCH}
    assert any(x.startswith("D3.6") for x in doc["checks"]) and any(x.startswith("D3.7") for x in doc["checks"])
    assert doc["twins"] == {"rules": list(m.NEW_RULES), "12": "replicate 0, every kept world",
                            "42": "the first 8 kept worlds, replicate 0"}
    assert doc["size_rule"]["cuts"] == ["42:twins", "42:whole"] and doc["size_rule"]["floor"] == m.floor_plan().to_dict()
    assert doc["recompute"]["sample"] == {"12:cutoff": 1, "12:cutoff_spill": 1, "12:all_asks": 1, "42:cutoff_spill": 1}
    assert set(doc["code_fingerprints"]) == {"jobs", "observer", "chain_timing", "fund_trace", "fund_rule", "validity",
                                             "size_rule", "readings", "reported"}
    text = json.dumps(doc)
    assert "undetermined" not in text and "none named" not in text


def test_v33_names_an_edit_of_the_rule_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """The imported fund-rule code is fingerprinted: a changed stage 3, Order.top_up or the recorder shows."""
    assert m.prereg_problems() == []
    real = m.ir._sources

    for fn in (ds.distribute_by_fund_rule, ds.System._start_ordering_by_rule, Order.top_up):
        def changed(fns: Any, fn: Any = fn) -> str:
            return real([f for f in fns if f is not fn]) if fn in fns else real(fns)

        monkeypatch.setattr(m.ir, "_sources", changed)
        assert m.prereg_problems() == ["the v33 pre-registration differs from the code in "
                                       "['code_fingerprints.fund_rule']"], fn
    monkeypatch.setattr(m.ir, "_sources", real)
    monkeypatch.setattr(m, "DEATH_SHARE_RISE", 0.02)
    assert "reading" in m.prereg_problems()[0]


def test_freeze_reproduces_the_pinned_v33(tmp_path: Path) -> None:
    from tokenomics.train import m6_slack_read as sr

    turn = REPO / "experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt"
    start = REPO / "experiments/EXP-0110-m6-stage0/artifacts/start_models.pt"
    if not (_lfs_present(turn) and _lfs_present(start)) or not all(
            _lfs_present(EXP0139 / f) for f in (m.SELECTION_FILE, m.LOCK_FILE, m.REFERENCE_FILE)):
        pytest.skip("inputs absent (git lfs pull)")
    out = tmp_path / "v33.json"
    assert m.freeze(EXP0139, str(turn), str(start), path=out) == m.PREREG_V33_SHA256
    assert sr._sha(m.PREREG_V33_PATH) == m.PREREG_V33_SHA256  # the registry file untouched


def test_earlier_preregistrations_stay_on_their_pins() -> None:
    """v21-v32 stay on their pins: this change edits no file they pin."""
    import importlib

    from tokenomics.train import m6_slack_read as sr

    pins = {21: "tokenomics.eval.rollout_target_reread", 22: "tokenomics.train.m6_e5",
            23: "tokenomics.train.m6_fork_audit", 24: "tokenomics.train.m6_credit_horizon",
            25: "tokenomics.train.m6_credit_horizon", 26: "tokenomics.train.m6_credit_horizon",
            27: "tokenomics.train.m6_indep_read", 28: "tokenomics.train.m6_signal_terms",
            29: "tokenomics.train.m6_ttl_read", 30: "tokenomics.train.m6_slack_read",
            31: "tokenomics.train.m6_input_timing", 32: "tokenomics.train.m6_supply_ttl"}
    for v, mod in pins.items():
        x = importlib.import_module(mod)
        sha, path = getattr(x, f"PREREG_V{v}_SHA256"), getattr(x, f"PREREG_V{v}_PATH")
        assert sha and path.name == f"m6_prereg_v{v}.json" and sr._sha(path) == sha, v


def test_v32_pin_is_checked_on_a_real_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stt, "BOOTSTRAP_DRAWS", 10_000)  # v32's registered value (the autouse fixture lowers it)
    assert m.earlier_pin_problems() == []
    monkeypatch.setattr(stt, "PREREG_V32_SHA256", "0" * 64)
    assert m.earlier_pin_problems() == ["v32: m6_prereg_v32.json does not match its pinned SHA-256"]
