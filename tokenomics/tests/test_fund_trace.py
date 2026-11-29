"""add-supply-cause-by-ttl task 1.4b: the fund accounting recorder (`eval/fund_trace.FundObserver`, design.md D2;
reported only) on hand-built episodes, one per table plus the stale / setting-bid logic, and on the arms' job paths
(rows equal with and without it). A fake system with real producers and the real fund (`distribute_investment_fund`):
P assembles `good` from `mid` (final), M makes `mid` from `raw` (intermediate), U makes `raw` (raw)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

import pytest

from tokenomics.domain.config import ProcessSheet, ProducingAgentConfig, Restoration, Upgrade
from tokenomics.domain.order import Order
from tokenomics.domain.producer_view import _input_row
from tokenomics.domain.producing_agent import AcceptanceDecision, Bid, ProducingAgent, ProducingAgentCommand
from tokenomics.domain.requests import ConsumerRequest, InvestmentRequest, InvestmentType, ReplenishmentRequest
from tokenomics.domain.system import distribute_investment_fund
from tokenomics.eval import fund_trace as ft
from tokenomics.eval.baselines import blocked_shortfall

GOOD = ProcessSheet("good", {"a": 1}, {"mid": 1})
MID = ProcessSheet("mid", {"m": 1}, {"raw": 1})
MID2 = ProcessSheet("mid2", {"m2": 1}, {"raw": 1})
RAW = ProcessSheet("raw", {"u": 1})
SHEETS = {"good": GOOD, "mid": MID, "mid2": MID2, "raw": RAW}


def _producer(pid: str, sheets: list[ProcessSheet], restore_cost: int = 50, unit_cost: int | None = 3) -> ProducingAgent:
    caps = {t: 20 for s in sheets for t in s.require}
    t0 = next(iter(caps))
    cfg = ProducingAgentConfig(id=pid, capacities=caps, degradation=0,
                               restoration=Restoration("raw", 1, t0, cost=restore_cost),
                               upgrade=Upgrade("raw", 1, t0, cost=restore_cost),
                               produces=frozenset(s.product for s in sheets), inventory_limit=40,
                               replenish_cost_per_unit=unit_cost if any(s.inputs for s in sheets) else None)
    return ProducingAgent(cfg, {s.product: s for s in sheets})


class World:
    """A fake system: real producers, the real fund in `start_ordering`, orders resolved by hand."""

    def __init__(self, fund: int = 100, extra: dict[str, ProducingAgent] | None = None) -> None:
        self.p = _producer("P", [GOOD])
        self.m = _producer("M", [MID], unit_cost=2)
        self.u = _producer("U", [RAW])
        agents = {"P": self.p, "M": self.m, "U": self.u, **(extra or {})}
        self.system = SimpleNamespace(cycle_counter=0, investment_fund=fund, orders={}, process_sheets=SHEETS,
                                      producing_agents=agents)
        self.system.start_ordering = lambda: distribute_investment_fund(self.system.orders, self.system.investment_fund)
        self.obs = ft.FundObserver()
        self.obs.attach_system(self.system)
        self.next_id = 1

    def _oid(self) -> int:
        self.next_id += 1
        return self.next_id

    def act(self, pid: str, *, restore: bool = False, **repl: int) -> None:
        """A producer's command, as `System.producing_agent_action` turns it into orders."""
        p = self.system.producing_agents[pid]
        for r in p.handle_cmd(ProducingAgentCommand(do_restoration=restore, do_upgrade=False, replenishments=repl)):
            oid = self._oid()
            sheet = SHEETS[r.product]
            self.system.orders[oid] = (Order.new_replenishment_order(oid, sheet, r)
                                       if isinstance(r, ReplenishmentRequest)
                                       else Order.new_investment_order(oid, sheet, r))

    def demand(self, kind: str, product: str) -> int:
        """A funded order of `kind` (consumer / input / investment) to bid with."""
        oid = self._oid()
        sheet = SHEETS[product]
        if kind == "consumer":
            o = Order.new_consumer_order(oid, sheet, ConsumerRequest("c0", product, 10, 1), placement_cycle=1)
        elif kind == "input":
            o = Order.new_replenishment_order(oid, sheet, ReplenishmentRequest("X", product, 1, 1.0, 1))
            o.fund(1)
        else:
            o = Order.new_investment_order(oid, sheet, InvestmentRequest("X", InvestmentType.RESTORATION, product,
                                                                         1.0, 1))
            o.fund(1)
        self.system.orders[oid] = o
        return oid

    def bid(self, pid: str, oid: int, tokens: int, cap: int, inputs: dict[str, int] | None = None,
            ctype: str | None = None) -> None:
        p = self.system.producing_agents[pid]
        product = self.system.orders[oid].product
        ctype = ctype or next(iter(SHEETS[product].require))
        p.place_bids([Bid({ctype: cap}, tokens, oid, product=product, inputs=dict(inputs or {}),
                          quantity=cap)])

    def cycle(self, produce: bool = True) -> None:
        """Advance: start the cycle, run the fund, produce, then reject unfunded producer orders and drop funded ones
        (clearing inbound as `complete_cycle` would)."""
        self.system.cycle_counter += 1
        self.system.start_ordering()
        if produce:
            for p in self.system.producing_agents.values():
                p.produce()
        for oid, o in list(self.system.orders.items()):
            r = o.replenishment_request
            if r is not None and r.producer_id in self.system.producing_agents:
                self.system.producing_agents[r.producer_id].replenishment_rejected(r)
            i = o.investment_request
            if i is not None and i.producer_id in self.system.producing_agents:
                self.system.producing_agents[i.producer_id].investment_rejected(i)
            if o.producer_id() in self.system.producing_agents or o.kind() == "consumer" or o.funded:
                del self.system.orders[oid]

    def role(self, r: str) -> dict[str, float]:
        return self.obs.sums()["by_role"][r]


def _row(w: World) -> dict[str, str]:
    return w.obs.cells()


def _prime(w: World, pid: str, tokens: int, cap: int, kind: str = "input") -> None:
    """Give `pid` a cut-off price: one accepted bid in a cycle of its own (setting cycle)."""
    product = next(iter(w.system.producing_agents[pid].produces))
    w.bid(pid, w.demand(kind, product), tokens, cap)
    w.cycle()


def test_roles_by_recipe_depth() -> None:
    w = World()
    assert ft.producer_roles(w.system) == {"P": "final", "M": "intermediate", "U": "raw"}
    assert w.obs.sums()["by_role"]["final"]["producers"] == 1


def test_fund_share_spent_asked_not_granted_unspent_elsewhere_and_overlap() -> None:
    w = World(fund=100)
    _prime(w, "P", 4, 2)  # P's cut-off 2.0
    _prime(w, "M", 2, 2)  # M's cut-off 1.0 (P keeps 2.0, now stale)
    w.act("P", mid=10)  # asks 30
    w.act("M", raw=25)  # asks 50
    before = w.obs.sums()["global"]
    w.cycle(produce=False)
    g = {k: v - before[k] for k, v in w.obs.sums()["global"].items()}
    # stage 1: P int(2 * 100 / 3) = 66, M 33, 1 unallocated; P spends 30 (36 unspent), M 33 of 50 (17 unmet)
    assert (g["fund"], g["budget"], g["unallocated"]) == (100, 99, 1)
    assert (g["asked"], g["granted"], g["unmet"], g["unspent"]) == (80, 63, 17, 36)
    assert g["overlap"] == 17 and g["cycles_unmet_and_unspent"] == 1
    assert w.role("intermediate")["unmet"] == 17 and w.role("intermediate")["overlap"] == 17
    assert w.role("final")["unspent"] == 36 and w.role("final")["overlap"] == 0
    t = ft.fund_tables([_row(w)])
    assert t["fund"]["spent_share"] == pytest.approx(63 / 300)  # three cycles of 100, the first two without orders
    assert t["unspent_elsewhere"]["overlap_share_of_unmet"] == 1.0
    assert t["by_role"]["final"]["shares"]["fund"] == pytest.approx(30 / 63)
    assert t["by_role"]["intermediate"]["shares"]["asked"] == pytest.approx(50 / 80)
    assert float(_row(w)[ft.FT_PROBLEMS]) == 0.0


def test_overlap_never_exceeds_the_cycles_unspent_total() -> None:
    w = World(fund=100)
    _prime(w, "P", 2, 2)  # 1.0
    _prime(w, "M", 2, 2)  # 1.0
    _prime(w, "U", 2, 2)  # 1.0: each gets 33
    w.act("P", mid=20)  # 60 > 33: 27 unmet
    w.act("M", raw=30)  # 60 > 33: 27 unmet
    w.act("U", restore=True)  # restoration cost 50 > 33: 17 unmet; no unspent anywhere
    w.cycle(produce=False)
    g = w.obs.sums()["global"]
    assert g["unspent"] == 0 and g["overlap"] == 0 and g["unmet"] == 27 + 27 + 17


def _reserve(w: World, qty: int = 4) -> None:
    """P accepts a composite `good` bid lacking its `mid`: a reservation waiting for 4 mid (blocked shortfall 4)."""
    w.bid("P", w.demand("consumer", "good"), 2 * qty, qty, inputs={"mid": qty})
    w.cycle()
    assert len(w.p.reservations) == 1


def test_pre_order_shortfall_equals_blocked_shortfall_on_the_entity_rows() -> None:
    w = World()
    _reserve(w)
    view = SimpleNamespace(input_rows=[_input_row(w.p, g, {}) for g in ft.input_products(w.p)])
    assert ft.pre_order_shortfall(w.p, {}) == blocked_shortfall(view) == {"mid": 4}
    w.act("P", mid=3)  # handle_cmd adds the 3 to inbound; the pre-order shortfall ignores them
    assert ft.pre_order_shortfall(w.p, {"mid": 3}) == {"mid": 4}


def _split(w: World) -> dict[str, float]:
    r = w.role("final")
    return {k: r[f"sf_{k}"] for k in ft.SHORTFALL_SPLIT} | {"cost": r["shortfall_cost"]}


def test_shortfall_ordered_and_funded() -> None:
    w = World(fund=100)
    _reserve(w)
    w.act("P", mid=4)
    w.cycle(produce=False)
    assert _split(w) == {"over_budget": 0, "within_budget_not_ordered": 0, "ordered_not_funded": 0,
                         "ordered_and_funded": 12, "cost": 12}


def test_shortfall_within_budget_not_ordered_uses_the_share_it_would_have_had() -> None:
    w = World(fund=100)
    _reserve(w)
    w.cycle(produce=False)  # P orders nothing: no stage-1 share; alone it would have had the whole fund
    assert _split(w) == {"over_budget": 0, "within_budget_not_ordered": 12, "ordered_not_funded": 0,
                         "ordered_and_funded": 0, "cost": 12}
    assert w.role("final")["shortfall_cost_outside_stage1"] == 12


def test_shortfall_over_budget() -> None:
    w = World(fund=9)
    _reserve(w)
    w.cycle(produce=False)  # cost 12, the would-be budget 9: 3 over, 9 within and not ordered
    assert _split(w) == {"over_budget": 3, "within_budget_not_ordered": 9, "ordered_not_funded": 0,
                         "ordered_and_funded": 0, "cost": 12}
    t = ft.fund_tables([_row(w)])
    assert t["shortfall"]["shares"]["over_budget"] == pytest.approx(0.25)
    assert t["by_role"]["final"]["shares"]["shortfall_cost"] == 1.0


def test_shortfall_ordered_not_funded() -> None:
    w = World(fund=50)
    _reserve(w)
    w.act("P", restore=True, mid=4)  # restoration first (survival-first) takes the whole budget of 50
    w.cycle(produce=False)
    assert _split(w) == {"over_budget": 0, "within_budget_not_ordered": 0, "ordered_not_funded": 12,
                         "ordered_and_funded": 0, "cost": 12}
    assert ft.shortfall_split(12, 0, 12, 5) == {"over_budget": 7, "within_budget_not_ordered": 0,
                                                "ordered_not_funded": 5, "ordered_and_funded": 0}


def test_cutoff_setting_bid_kind_product_and_staleness() -> None:
    w = World(fund=100)
    w.bid("U", w.demand("input", "raw"), 4, 2)       # price 2.0
    w.bid("U", w.demand("investment", "raw"), 2, 2)  # price 1.0: the cheapest, sets the cut-off
    w.cycle()
    assert w.obs.last_set["U"][:3] == (1, "investment", "raw") and w.u.cut_off_price == 1.0
    w.act("U", restore=True)
    w.cycle()  # cycle 2: share set in cycle 1: fresh; no bid accepted now
    r = w.role("raw")
    assert (r["with_cutoff"], r["stale"], r["set_by_investment"], r["cutoff_sum"]) == (1, 0, 1, 1.0)
    w.act("U", restore=True)
    w.cycle(produce=False)  # cycle 3: the share still uses cycle 1's price: stale
    r = w.role("raw")
    assert (r["with_cutoff"], r["stale"]) == (2, 1)
    assert (r["accept_cycles"], r["accepted_bids"]) == (1, 2)
    assert r["weighted_price_sum"] == pytest.approx((2 * 2.0 + 2 * 1.0) / 4)
    t = ft.fund_tables([_row(w)])["by_role"]["raw"]
    assert t["cutoff"]["stale_share"] == 0.5 and t["cutoff"]["set_by"]["investment"] == 1.0
    assert float(_row(w)[ft.FT_PROBLEMS]) == 0.0


def test_no_cutoff_until_a_bid_is_accepted() -> None:
    w = World(fund=100)
    w.act("U", restore=True)
    w.act("M", raw=5)
    w.cycle(produce=False)
    assert w.role("raw")["no_cutoff"] == 1 and w.role("intermediate")["no_cutoff"] == 1
    assert math.isnan(w.u.cut_off_price)
    assert float(_row(w)[ft.FT_PROBLEMS]) == 0.0


def test_setting_bid_on_a_tie_follows_the_path() -> None:
    w = World()
    w.bid("U", w.demand("input", "raw"), 2, 2)
    w.bid("U", w.demand("investment", "raw"), 2, 2)  # same price 1.0
    w.cycle()  # plain auction: the last accepted at the lowest price
    assert w.obs.last_set["U"][1] == "investment" and w.role("raw")["setting_ties"] == 1
    w.u.acceptance = lambda view: [AcceptanceDecision(True) for _ in view.bids]
    w.bid("U", w.demand("input", "raw"), 2, 2)
    w.bid("U", w.demand("investment", "raw"), 2, 2)
    w.cycle()  # acceptance rule: a strict minimum keeps the first
    assert w.obs.last_set["U"][1] == "input"
    assert ft.setting_index([3.0, 1.0, 1.0], ft.AUCTION) == 2 and ft.setting_index([3.0, 1.0, 1.0], ft.POLICY) == 1
    assert float(_row(w)[ft.FT_PROBLEMS]) == 0.0


def test_multi_product_setting_bid_not_the_most_accepted_product() -> None:
    m2 = _producer("M2", [MID, MID2], unit_cost=2)
    w = World(extra={"M2": m2})
    w.bid("M2", w.demand("input", "mid"), 15, 5, ctype="m")    # 5 capacity at 3.0
    w.bid("M2", w.demand("input", "mid2"), 1, 1, ctype="m2")   # 1 capacity at 1.0: sets the cut-off
    w.cycle()
    r = w.role("intermediate")
    assert (r["multi_setting_cycles"], r["multi_setting_not_top"]) == (1, 1)
    assert r["capacity_price_sum"] / r["accepted_capacity"] == pytest.approx(16 / 6)
    t = ft.fund_tables([_row(w)])["by_role"]["intermediate"]
    assert t["multi_product"]["setting_not_top_share"] == 1.0
    assert t["accepted"]["pooled_weighted_price"] == pytest.approx(16 / 6)


def test_a_check_failure_is_counted_and_named() -> None:
    w = World()
    _prime(w, "U", 2, 2)
    w.u.cut_off_price = 7.0  # not the price of any accepted bid
    w.act("U", restore=True)
    w.cycle(produce=False)
    row = _row(w)
    assert float(row[ft.FT_PROBLEMS]) >= 1 and ft.fund_problems(row)
    assert "setting bid" in json.loads(row[ft.FT_PROBLEM_TEXT])[0]


def test_pool_sums_rows() -> None:
    w = World()
    _prime(w, "P", 4, 2)
    w.act("P", mid=2)
    w.cycle(produce=False)
    row = _row(w)
    t1, t2 = ft.fund_tables([row]), ft.fund_tables([row, row])
    assert t2["asked"]["asked"] == 2 * t1["asked"]["asked"] and t2["fund"]["spent_share"] == t1["fund"]["spent_share"]
    assert t2["by_role"]["final"]["producers_per_episode"] == 1.0


# --- the arms' job paths (torch, checkpoints): rows equal with and without the recorder ---

from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TURN_MODELS = REPO / "experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt"
START_MODELS = REPO / "experiments/EXP-0110-m6-stage0/artifacts/start_models.pt"
SELECTION = REPO / "experiments/EXP-0139-m6-ttl-read/artifacts/run/selection.json"


def _lfs_present(p: Path) -> bool:
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


needs_inputs = pytest.mark.skipif(
    not all(_lfs_present(p) for p in (TURN_MODELS, START_MODELS, SELECTION)),
    reason="EXP-0126 / EXP-0110 checkpoints or EXP-0139 selection absent (git lfs pull)")


def _job(arm: str, ttl: int) -> dict[str, Any]:
    from tokenomics.train import m6_indep_read as ir
    from tokenomics.train import m6_ttl_read as tr

    doc = tr.load_selection(SELECTION)
    entry = ir.kept_entries(doc, 12)[0]
    jobs = ir.learned_jobs(entry, [arm], 12, str(TURN_MODELS), str(START_MODELS), str(doc["inputs"]["stage"]))
    return {**[j for j in jobs if j["replicate"] == 0][0], tr.TTL_FIELD: ttl}


@needs_inputs
@pytest.mark.parametrize("ttl", [2, 3])
@pytest.mark.parametrize("arm", ["k5_rf5", "f40_def"])
def test_rows_equal_with_and_without_the_fund_recorder(arm: str, ttl: int) -> None:
    """The driver's seam (`m6_supply_ttl._observed`: chain timing observer + fund recorder) against the same job
    played without any recorder and with the chain timing observer alone: equal rows, `st_*` / `ct_*` included."""
    pytest.importorskip("torch")
    from tokenomics.eval import supply_trace as st
    from tokenomics.eval.chain_timing import ChainTimingObserver
    from tokenomics.train import m6_indep_read as ir
    from tokenomics.train import m6_supply_ttl as m
    from tokenomics.train import m6_ttl_read as tr

    job = _job(arm, ttl)
    history = st.history_cycles_for(ttl)
    plain = tr._stamped(tr.play_ttl_job, dict(job))
    observers: list[Any] = []
    with m._observed(observers, history):
        row = tr._stamped(tr.play_ttl_job, dict(job))
    assert not ir.is_failure(plain) and not ir.is_failure(row) and len(observers) == 1
    full = {**row, **observers[0].cells()}
    assert m.row_diff(full, plain, ("seconds",)) == []
    # the chain timing observer alone: its cells unchanged by the fund recorder beside it
    chain_obs = ChainTimingObserver(history)
    with _seam(chain_obs):
        alone = tr._stamped(tr.play_ttl_job, dict(job))
    alone = {**alone, **chain_obs.cells()}
    keys = (set(full) | set(alone)) - set(ft.FT_COLUMNS) - {"seconds"}
    assert sorted(k for k in keys if full.get(k) != alone.get(k)) == []
    assert ft.fund_problems(full) == []
    t = ft.fund_tables([full])
    assert t["cycles"] == 12 and 0 <= t["fund"]["spent_share"] <= 1
    shares = t["shortfall"]["shares"]
    if t["shortfall"]["cost"]:
        assert sum(shares.values()) == pytest.approx(1.0)


def _seam(observer: Any) -> Any:
    import contextlib

    from tokenomics.train import m6_imitation as im
    from tokenomics.train import m6_onpolicy as op

    @contextlib.contextmanager
    def cm() -> Any:
        turn_env, episode_env = op.turn_env, im._episode_env

        def wrap(fn: Any) -> Any:
            def build(job: Any) -> Any:
                env = fn(job)
                observer.attach(env)
                return env

            return build

        op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
        try:
            yield
        finally:
            op.turn_env, im._episode_env = turn_env, episode_env

    return cm()
