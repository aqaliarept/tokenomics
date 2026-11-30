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
         size: int = 12, horizon: int = 100, dead: bool = False, rundown: bool = False) -> dict[str, str]:
    r: dict[str, str] = {
        "world": world, "episode": str(episode), "replicate": str(replicate), "arm": arm, "subject": arm,
        "size": str(size), "horizon": str(horizon), tr.TTL_FIELD: "2", m.RULE_FIELD: rule, "units": repr(float(units)),
        "ordered_units": "200.0", "fulfilled_units": repr(float(units)), "dead": str(dead).lower(),
        "flag_dead": str(dead).lower(), "flag_rundown": str(rundown).lower(), "flag_starved": "false",
        "holding_units_per_cycle": "1.5", "demand_digest": f"d-{world}-{episode}", "shock_digest": f"s-{world}-{episode}",
        "r_start": "1.0", "r_end": "0.9", "consumer_fill_rate": "{}", "investment_rejection_rate": "0.1",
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
    r.update({"fd_reference": ref, "fd_history": "8", "fd_play_seconds": "1.0"})
    if ref == m.TWIN:
        r.update({"fd_twin_seconds": "1.0", "fd_twin_diff": "[]", "fd_twin_sha256": m.comparable_sha(r)})
    return r


def _job(r: Mapping[str, str]) -> dict[str, Any]:
    return {"world": r["world"], "episode": int(r["episode"]), "replicate": int(r["replicate"]), "arm": r["arm"],
            "subject": r["arm"], tr.TTL_FIELD: 2, m.RULE_FIELD: r[m.RULE_FIELD], "size": int(r["size"]),
            "horizon": int(r["horizon"]), "fd_reference": r["fd_reference"], "fd_history": 8, "stage": "m6-ttl-read"}


Units = Any  # (world index, episode, replicate, arm, rule) -> units


def _synthetic(units: Units, *, worlds: int = 6, ref_cutoff: str = m.TWIN, dead: Any = None
               ) -> tuple[list[dict[str, str]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = []
    for w in range(worlds):
        for ep in (0, 1):
            for rep in (0, 1):
                for a in m.ARMS:
                    for rule in m.RULES:
                        ref = ref_cutoff if rule == m.CUTOFF else (m.TWIN if rep == 0 else m.NONE)
                        rows.append(_row(f"w{w}", ep, rep, a, rule, units=units(w, ep, rep, a, rule), ref=ref,
                                         dead=bool(dead and dead(w, ep, rep, a, rule))))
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


def test_a_guard_demotes_lever_to_minor() -> None:
    rows, jobs, meta = _synthetic(_units(10.0, 30.0), dead=lambda w, ep, rep, a, rule: rule == m.SPILL and w == 0
                                  and ep == 0 and rep == 1)
    x = _readings(rows, jobs, meta)["readings"][m.V15]
    assert x["prize"][m.SPILL]["reading"] == m.GAINS and x["prize"][m.SPILL]["relative"] >= m.LEVER_LINE
    assert x["cutoff_spill"]["reading"] == m.MINOR and x["guards"][m.SPILL]["worse"] == ["deaths"]
    assert any("deaths" in f for f in x["cutoff_spill"]["failing"])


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


def test_ceiling_below_spill_is_undetermined() -> None:
    x = _readings(*_synthetic(_units(30.0, 10.0)))["readings"][m.V15]
    assert x["binds"]["reading"] == m.UNDETERMINED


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


def test_result_skeleton_names_the_branch_and_the_cautions() -> None:
    d = _readings(*_synthetic(_units(10.0, 30.0)))
    text = m.result_skeleton(d)
    assert m.DIAGNOSTIC in text and m.CEILING_NOTE in text and m.OUTBID_NOTE in text and m.NOT_REBUILT in text
    assert "f40_v15 (deciding): lever" in text and "all_asks (ceiling)" in text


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
    p = m.real_problems(EXP0139, "", "", "abc", {"worlds": [[12, 2]]})
    assert any("v33" in x for x in p) and any("40-hex" in x for x in p) and any("filter" in x for x in p)
    monkeypatch.setattr(m.sr, "host_arch", lambda: "aarch64")
    assert any("not x86" in x for x in m.real_problems(EXP0139, "", "", "a" * 40, {}))


@needs_exp0139
def test_a_real_run_without_the_pin_refuses_and_writes_the_marker(tmp_path: Path) -> None:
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
