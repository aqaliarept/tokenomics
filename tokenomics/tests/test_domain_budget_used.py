"""The use factor on receipts (rebuild ruling 58; `domain/budget_used.py`): what a cycle's use is under each signal,
a producer that never asks falls to the floor, asks whose targets exceed the budget keep u = 1, and with u = 1 both
signals play exactly as `spend_receipts`. Hand-written stack, 12 producers, no torch."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

import pytest

from tokenomics.domain import budget_used as bu
from tokenomics.domain.budget_first import RECEIPTS_FLOOR, BudgetFirstSystem, receipts_weights
from tokenomics.domain.config import validate_fund_mechanism
from tokenomics.env import TokenomicsAECEnv, aec_env
from tokenomics.eval import baselines as bl
from tokenomics.eval.events import record
from tokenomics.eval.rotation_routers import ordering_round_robin
from tokenomics.eval.runner import run_episode

BAR = "entity_planner_buyahead_k5_rf5"


@dataclass
class _Ask:
    target: int | None

    def funding_target(self) -> int | None:
        return self.target


def _cfg(seed: int = 3) -> Any:
    cfg = replace(record.world_config(seed, regime="calm"), fund_mechanism="spend_receipts")
    validate_fund_mechanism(cfg)
    return cfg


def _play(cfg: Any, signal: str | None, prod: Any, horizon: int = 20) -> TokenomicsAECEnv:
    """One episode; `signal` None = plain `spend_receipts` (`build_system`), else the use-factor system."""
    env = TokenomicsAECEnv(config=cfg, horizon=horizon)
    saved = aec_env.build_system
    if signal is not None:
        aec_env.build_system = lambda config, consumers=None, **kw: bu.build_used_system(  # type: ignore[assignment]
            config, signal, consumers, **kw)
    try:
        run_episode(env, prod, ordering_round_robin, seed=1)
    finally:
        aec_env.build_system = saved  # type: ignore[assignment]
    return env


def test_used_of_each_signal() -> None:
    assert bu.used_of(bu.USED_ASKED, 100, []) == 0 and bu.used_of(bu.USED_NEED, 100, []) == 0
    assert bu.used_of(bu.USED_ASKED, 100, [_Ask(3)]) == 1
    assert bu.used_of(bu.USED_NEED, 100, [_Ask(30), _Ask(10)]) == Fraction(40, 100)
    assert bu.used_of(bu.USED_NEED, 100, [_Ask(30), _Ask(None)]) == Fraction(60, 100)  # untargeted = the mean target
    assert bu.used_of(bu.USED_NEED, 100, [_Ask(None)]) == Fraction(1, 100)  # spread_budget's fill without targets
    with pytest.raises(ValueError):
        bu.used_of("other", 100, [_Ask(1)])
    with pytest.raises(ValueError, match="after the cycle"):
        bu.used_of(bu.USED_BURNT, 100, [_Ask(1)])
    assert bu.used_burnt(0, 100) == 0 and bu.used_burnt(40, 100) == Fraction(2, 5) and bu.used_burnt(300, 100) == 1


def test_targets_above_the_budget_keep_u_at_one_under_both() -> None:
    for sig in (bu.USED_ASKED, bu.USED_NEED):
        assert bu.used_of(sig, 50, [_Ask(40), _Ask(30)]) == 1
    assert bu.used_burnt(50, 50) == 1 and bu.used_burnt(70, 50) == 1  # C: the whole budget burnt (or more, carried)
    u = Fraction(1)
    for _ in range(10):
        u = Fraction(1, 2) * u + Fraction(1, 2) * bu.used_of(bu.USED_NEED, 50, [_Ask(80)])
    assert u == 1


def test_used_weights_with_u_one_are_the_receipts_shares() -> None:
    r = [Fraction(5), Fraction(0), Fraction(3)]
    assert bu.used_weights(r, [Fraction(1)] * 3) == receipts_weights(r)
    w = bu.used_weights(r, [Fraction(1), Fraction(1), Fraction(0)])
    assert w[2] == RECEIPTS_FLOOR / 3 and sum(w) == 1


def test_a_producer_that_never_asks_falls_to_the_floor() -> None:
    cfg = _cfg()
    idle = cfg.producer_configs[0].id
    bar = bl.producing_policy(BAR)

    def prod(env: TokenomicsAECEnv, agent: str) -> Any:
        return bl.producing_noop(env, agent) if env._role[agent][1] == idle else bar(env, agent)

    for sig in bu.USED_SIGNALS:
        env = _play(cfg, sig, prod, horizon=30)
        sysm = env.system
        assert isinstance(sysm, bu.UsedReceiptsSystem) and sysm.used_signal == sig
        assert sysm.use_factor(idle) < Fraction(1, 2 ** 20)
        share = Fraction(sysm.producer_budget(idle), int(sysm.investment_fund))
        assert share == pytest.approx(float(RECEIPTS_FLOOR) / len(cfg.producer_configs), abs=2e-3)


def test_with_u_one_each_signal_plays_as_spend_receipts(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg(5)
    bar = bl.producing_policy(BAR)
    plain = _play(cfg, None, bar)
    assert type(plain.system) is BudgetFirstSystem
    monkeypatch.setattr(bu, "used_of", lambda signal, budget, asks: Fraction(1))
    monkeypatch.setattr(bu, "used_burnt", lambda burnt, budget: Fraction(1))
    for sig in bu.USED_SIGNALS:
        env = _play(cfg, sig, bar)
        assert env.episode_stats == plain.episode_stats
        assert env.system.producer_budgets() == plain.system.producer_budgets()


def test_the_signal_changes_the_play_where_a_producer_idles() -> None:
    cfg = _cfg(5)
    bar = bl.producing_policy(BAR)
    plain = _play(cfg, None, bar)
    a = _play(cfg, bu.USED_ASKED, bar)
    assert a.system.producer_budgets() != plain.system.producer_budgets()


def test_refusals() -> None:
    cfg = _cfg()
    with pytest.raises(ValueError, match="refines"):
        bu.build_used_system(replace(cfg, fund_mechanism="spend_cutoff"), bu.USED_ASKED)
    with pytest.raises(ValueError, match="use signal"):
        bu.build_used_system(cfg, "other")
    with pytest.raises(ValueError, match="record"):
        bu.build_used_system(cfg, bu.USED_ASKED, record_events=True)


def test_burnt_a_producer_that_never_gets_a_bid_accepted_falls_to_the_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """C: nothing of its own orders burnt (its bids never clear) -> u -> 0 -> the floor share; the real burn of the
    others left as measured."""
    cfg = _cfg()
    idle = cfg.producer_configs[1].id
    real = bu.burnt_by_buyer
    monkeypatch.setattr(bu, "burnt_by_buyer", lambda held: {**real(held), idle: 0})
    env = _play(cfg, bu.USED_BURNT, bl.producing_policy(BAR), horizon=30)
    sysm = env.system
    assert sysm.use_factor(idle) < Fraction(1, 2 ** 20)
    share = Fraction(sysm.producer_budget(idle), int(sysm.investment_fund))
    assert share == pytest.approx(float(RECEIPTS_FLOOR) / len(cfg.producer_configs), abs=2e-3)


def test_burnt_a_producer_that_burns_its_whole_budget_keeps_u_at_one(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg()
    rich = cfg.producer_configs[2].id
    real = bu.burnt_by_buyer
    monkeypatch.setattr(bu, "burnt_by_buyer", lambda held: {**real(held), rich: 10 ** 9})
    env = _play(cfg, bu.USED_BURNT, bl.producing_policy(BAR), horizon=20)
    assert env.system.use_factor(rich) == 1


def test_burnt_measures_the_real_burn() -> None:
    """Unpatched C: the burn it folds is the tokens its producers' own orders burnt (some cycle burns something), and
    a producer that never asks burns nothing and falls to the floor."""
    cfg = _cfg()
    idle = cfg.producer_configs[0].id
    bar = bl.producing_policy(BAR)
    seen: list[dict] = []
    orig = bu.UsedReceiptsSystem.start_cycle

    def spy(self: bu.UsedReceiptsSystem) -> None:
        orig(self)
        if self.cycle_counter > 1:
            seen.append(dict(self.last_burnt))

    bu.UsedReceiptsSystem.start_cycle = spy  # type: ignore[method-assign]
    try:
        env = _play(cfg, bu.USED_BURNT,
                    lambda e, a: bl.producing_noop(e, a) if e._role[a][1] == idle else bar(e, a), horizon=30)
    finally:
        bu.UsedReceiptsSystem.start_cycle = orig  # type: ignore[method-assign]
    assert any(sum(x.values()) > 0 for x in seen) and all(x.get(idle, 0) == 0 for x in seen)
    assert env.system.use_factor(idle) < Fraction(1, 2 ** 20)
