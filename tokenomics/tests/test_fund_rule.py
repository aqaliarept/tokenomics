"""The diagnostic fund rule (ADR-0064, add-fund-rule-diagnostic task 1.1, design.md D1): unset and `cutoff` are
today's rule byte for byte (plain auction and producer-turn paths); `cutoff_spill` adds stage 3 (pool = fund -
stage-2 grants, priority class then creation order, top-up, untargeted asks excluded, total <= fund, fund-turn
scores order stage 2 only); `all_asks` grants every target (a ceiling)."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tokenomics.domain import system as ds
from tokenomics.domain.config import DEFAULT_FUND_RULE, FUND_RULES, ProcessSheet, load_config
from tokenomics.domain.order import Order
from tokenomics.domain.requests import InvestmentRequest, InvestmentType, ReplenishmentRequest
from tokenomics.env import TokenomicsAECEnv
from tokenomics.env.spaces import build_spec, config_fingerprint
from tokenomics.eval import routing_audit as ra
from tokenomics.eval.baselines import ORDERING_BASELINES, PRODUCING_BASELINES
from tokenomics.eval.runner import run_episode

TESTS = Path(__file__).resolve().parent
PHASE1 = TESTS.parents[0] / "tokenomics" / "config" / "phase1.json"
HORIZON = 30
PRODS = ("restore_when_low", "always_both")


# --- the setting ---


def test_unset_is_default_and_cutoff_normalises_to_unset() -> None:
    assert DEFAULT_FUND_RULE == "cutoff" and FUND_RULES == ("cutoff", "cutoff_spill", "all_asks")
    cfg = load_config(PHASE1)
    explicit = replace(cfg, fund_rule="cutoff")
    assert cfg.fund_rule is None and explicit.fund_rule is None and explicit == cfg
    assert config_fingerprint(explicit) == config_fingerprint(cfg)
    assert ra.config_digest(explicit) == ra.config_digest(cfg)
    assert build_spec(explicit) == build_spec(cfg)


@pytest.mark.parametrize("rule", ["cutoff_spill", "all_asks"])
def test_a_rule_changes_identity_not_shapes(rule: str) -> None:
    cfg = load_config(PHASE1)
    other = replace(cfg, fund_rule=rule)
    other.validate()
    assert ra.config_digest(other) != ra.config_digest(cfg)
    assert config_fingerprint(other) != config_fingerprint(cfg)
    assert build_spec(other) == build_spec(cfg)  # what agents observe is unchanged (D1)


@pytest.mark.parametrize("bad", ["spill", "CUTOFF", "", 1])
def test_unknown_rule_refused(bad: Any) -> None:
    cfg = replace(load_config(PHASE1), fund_rule=bad)
    with pytest.raises(ValueError):
        cfg.validate()
    from tokenomics.domain import build_system
    with pytest.raises(ValueError):
        build_system(cfg)


def test_world_file_key(tmp_path: Path) -> None:
    data = json.loads(PHASE1.read_text())
    for value, want in (("cutoff_spill", "cutoff_spill"), ("cutoff", None)):
        p = tmp_path / f"{value}.json"
        p.write_text(json.dumps({**data, "fundRule": value}))
        assert load_config(p).fund_rule == want
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({**data, "fundRule": "nope"}))
    with pytest.raises(ValueError):
        load_config(p)


def test_no_gate_registry_or_roster_sets_it() -> None:
    reg = TESTS.parents[0] / "tokenomics" / "eval" / "registry"
    for f in sorted(reg.glob("*.json")):
        assert "fundRule" not in f.read_text() and "fund_rule" not in f.read_text(), f.name


# --- default path: byte-identical rows ---


def _rows(cfg: Any, turns: bool) -> list[dict]:
    out = []
    for prod in PRODS:
        env = TokenomicsAECEnv(config=cfg, horizon=HORIZON, producer_turns=turns)
        out.append(run_episode(env, PRODUCING_BASELINES[prod], ORDERING_BASELINES["proportional"], seed=3))
    return out


@pytest.mark.parametrize("turns", [False, True], ids=["plain_auction", "producer_turns"])
def test_unset_and_cutoff_give_identical_rows(turns: bool) -> None:
    cfg = load_config(PHASE1)
    assert _rows(cfg, turns) == _rows(replace(cfg, fund_rule="cutoff"), turns)


@pytest.mark.parametrize("turns", [False, True], ids=["plain_auction", "producer_turns"])
def test_rule_copy_of_start_ordering_under_cutoff_equals_today(turns: bool, monkeypatch: pytest.MonkeyPatch
                                                               ) -> None:
    """`_start_ordering_by_rule` copies the pinned `start_ordering`; forced under `cutoff` it must play the same
    episodes, so the copy cannot drift from today's path unnoticed."""
    cfg = load_config(PHASE1)
    today = _rows(cfg, turns)
    init = ds.System.__init__
    calls = {"n": 0}

    def forced(self: ds.System, *a: Any, **k: Any) -> None:
        init(self, *a, **k)
        self.fund_rule = "cutoff"
        rule_path = self._start_ordering_by_rule

        def counted() -> None:
            calls["n"] += 1
            rule_path()
        self.start_ordering = counted  # type: ignore[method-assign]

    monkeypatch.setattr(ds.System, "__init__", forced)
    assert _rows(cfg, turns) == today
    assert calls["n"] >= HORIZON


# --- stage 3 and the ceiling, by hand ---

_SHEET = ProcessSheet(product=9, require={"c": 1})


def _inv(oid: int, pid: str, kind: InvestmentType, cut: float, cost: int | None) -> Order:
    return Order.new_investment_order(oid, _SHEET, InvestmentRequest(pid, kind, 9, cut, cost))


def _buy(oid: int, pid: str, cut: float, cost: int | None) -> Order:
    return Order.new_replenishment_order(oid, _SHEET, ReplenishmentRequest(pid, 9, 1, cut, cost))


def _scenario(a_buy: int = 110) -> dict[int, Order]:
    """Fund 200; A cut-off 3 -> budget 150, B cut-off 1 -> 50. Created: B.up, B.buy2, A.buy, A.rest, B.buy1, B.exp.
    Stage 2: A.rest 10 + A.buy `a_buy`; B.buy2 30, B.buy1 20 of 30, B.up 0, B.exp (no target) 0."""
    R, U, E = InvestmentType.RESTORATION, InvestmentType.UPGRADE, InvestmentType.INVENTORY_EXPANSION
    orders = [_inv(1, "B", U, 1.0, 40), _buy(2, "B", 1.0, 30), _buy(3, "A", 3.0, a_buy),
              _inv(4, "A", R, 3.0, 10), _buy(5, "B", 1.0, 30), _inv(6, "B", E, 1.0, None)]
    return {o.id: o for o in orders}


def _tokens(orders: dict[int, Order]) -> dict[int, int | None]:
    return {k: (None if o.requires_funding() else o.tokens) for k, o in orders.items()}


def test_cutoff_through_the_rule_function_is_today() -> None:
    a, b = _scenario(), _scenario()
    ds.distribute_investment_fund(a, 200)
    grants = ds.distribute_by_fund_rule(b, 200, None, "cutoff")
    assert _tokens(a) == _tokens(b) == {1: None, 2: 30, 3: 110, 4: 10, 5: 20, 6: None}
    assert all(g.extra == 0 for g in grants)


def test_stage3_pool_order_topup_exclusion_and_total() -> None:
    orders = _scenario()
    grants = {g.order_id: g for g in ds.distribute_by_fund_rule(orders, 200, None, "cutoff_spill")}
    # pool = 200 - (10 + 110 + 30 + 20) = 30; class 1 in creation order: B.buy2 full, A.buy full, B.buy1 + 10
    # (top-up of a partly funded order); class 2: B.up 20 of 40 (pool spent); B.exp has no target: excluded
    assert _tokens(orders) == {1: 20, 2: 30, 3: 110, 4: 10, 5: 30, 6: None}
    assert {k: (g.stage2, g.extra) for k, g in grants.items()} == {
        1: (0, 20), 2: (30, 0), 3: (110, 0), 4: (10, 0), 5: (20, 10), 6: (0, 0)}
    assert sum(g.stage2 + g.extra for g in grants.values()) == 200  # total <= fund, here = fund
    assert all(g.target is None or g.stage2 + g.extra <= g.target for g in grants.values())
    assert [grants[k].priority for k in (4, 1, 6)] == [0, 2, 3]


def test_stage3_pool_left_over_and_untargeted_ask_still_excluded() -> None:
    orders = _scenario(a_buy=20)  # A spends 30 of 150: pool = 200 - 80 = 120
    grants = ds.distribute_by_fund_rule(orders, 200, None, "cutoff_spill")
    assert _tokens(orders) == {1: 40, 2: 30, 3: 20, 4: 10, 5: 30, 6: None}
    assert sum(g.stage2 + g.extra for g in grants) == 130 < 200


def test_stage3_pool_holds_the_stage1_remainder() -> None:
    # cut-offs 2 and 1 on fund 100: budgets 66 + 33, remainder 1, which only stage 3 can grant
    orders = {1: _buy(1, "A", 2.0, 70), 2: _buy(2, "B", 1.0, 33)}
    ds.distribute_investment_fund(copy.deepcopy(orders), 100)
    grants = ds.distribute_by_fund_rule(orders, 100, None, "cutoff_spill")
    assert {g.order_id: (g.stage2, g.extra) for g in grants} == {1: (66, 1), 2: (33, 0)}


def test_fund_turn_scores_order_stage2_not_stage3() -> None:
    orders = _scenario()
    # B's scores: up first, then buy1, then buy2 (all B's asks scored, so stage 2 follows them)
    scores = {1: 3.0, 5: 2.0, 2: 1.0, 6: 0.0}
    grants = {g.order_id: g for g in ds.distribute_by_fund_rule(orders, 200, scores, "cutoff_spill")}
    # stage 2 for B: B.up 40, B.buy1 10, B.buy2 0; pool 30 -> class 1 in creation order: B.buy2 gets 30 first
    # (by score order B.buy1 would have been topped up first)
    assert {k: (g.stage2, g.extra) for k, g in grants.items()} == {
        1: (40, 0), 2: (0, 30), 3: (110, 0), 4: (10, 0), 5: (10, 0), 6: (0, 0)}


def test_all_asks_grants_every_target() -> None:
    orders = _scenario()
    grants = ds.distribute_by_fund_rule(orders, 200, None, "all_asks")
    assert _tokens(orders) == {1: 40, 2: 30, 3: 110, 4: 10, 5: 30, 6: None}
    assert all(g.stage2 + g.extra == g.target for g in grants if g.target is not None)
    assert sum(g.stage2 + g.extra for g in grants) == 220 > 200  # tokens beyond the fund: a ceiling


def test_all_asks_untargeted_ask_keeps_todays_grant() -> None:
    orders = _scenario(a_buy=20)
    orders[7] = _inv(7, "A", InvestmentType.INVENTORY_EXPANSION, 3.0, None)  # takes A's remaining 120 in stage 2
    grants = {g.order_id: g for g in ds.distribute_by_fund_rule(orders, 200, None, "all_asks")}
    assert (grants[7].stage2, grants[7].extra) == (120, 0)
    assert (grants[1].stage2, grants[1].extra) == (0, 40)


def test_top_up_refuses_an_order_in_play() -> None:
    o = _buy(1, "A", 1.0, 10)
    with pytest.raises(RuntimeError):
        o.top_up(5)  # not funded yet
    o.fund(4)
    o.top_up(6)
    assert o.tokens == 10
    o.accepted_qty = 1
    with pytest.raises(RuntimeError):
        o.top_up(1)


# --- the rules in a played episode ---


def _check_identities(monkeypatch: pytest.MonkeyPatch, rule: str) -> dict[str, int]:
    seen = {"cycles": 0, "extra": 0, "beyond": 0}
    original = ds.System._start_ordering_by_rule

    def checked(self: ds.System) -> None:
        fund = self.investment_fund
        original(self)
        g = self.last_fund_grants
        total = sum(x.stage2 + x.extra for x in g)
        for x in g:
            if x.target is not None:
                assert x.stage2 + x.extra <= x.target
                if rule == "all_asks":
                    assert x.stage2 + x.extra == x.target
            if x.extra:
                assert x.target is not None and x.stage2 < x.target
            assert x.stage2 + x.extra == (0 if self.orders[x.order_id].requires_funding()
                                          else self.orders[x.order_id].tokens)
        if rule == "cutoff_spill":
            assert total <= fund
        seen["cycles"] += 1
        seen["extra"] += sum(x.extra for x in g)
        seen["beyond"] += max(0, total - fund)

    monkeypatch.setattr(ds.System, "_start_ordering_by_rule", checked)
    return seen


@pytest.mark.parametrize("turns", [False, True], ids=["plain_auction", "producer_turns"])
@pytest.mark.parametrize("rule", ["cutoff_spill", "all_asks"])
def test_rules_play_with_their_identities(rule: str, turns: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _check_identities(monkeypatch, rule)
    cfg = replace(load_config(PHASE1), fund_rule=rule)
    rows = _rows(cfg, turns)
    assert seen["cycles"] >= HORIZON and seen["extra"] > 0  # the rule granted something on top of today's
    # phase1's asks stay within its fund, so `all_asks` creates no token here (test_all_asks_grants_every_target does)
    assert rows != _rows(load_config(PHASE1), turns)


def test_rule_survives_deepcopy() -> None:
    from tokenomics.domain import build_system

    s = build_system(replace(load_config(PHASE1), fund_rule="cutoff_spill"))
    c = copy.deepcopy(s)
    assert c.start_ordering.__self__ is c and c.start_ordering.__func__ is ds.System._start_ordering_by_rule
    assert build_system(load_config(PHASE1)).start_ordering.__func__ is ds.System.start_ordering
