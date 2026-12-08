"""The use factor as a world value (rebuild ruling 58, `domain/fund_use.py`): validation, the stored world and digests
when unset, every builder (plain env, market view, the event record) building the use-factor system the world names, the
same play as the class seam, the record's neutrality, an exact replay from the dataset, the attribute coverage."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tokenomics.domain import budget_used as bu
from tokenomics.domain import fund_use as fu
from tokenomics.domain.budget_first import BudgetFirstSystem
from tokenomics.domain.config import FUND_USES, validate_fund_use
from tokenomics.env import TokenomicsAECEnv, aec_env
from tokenomics.eval import baselines as bl
from tokenomics.eval.events import rb_record as rr
from tokenomics.eval.events import record, replay, store
from tokenomics.eval.events.world import config_from_json, config_json
from tokenomics.eval.market_env import enable_market_view
from tokenomics.eval.rotation_routers import ordering_round_robin
from tokenomics.eval.routing_audit import config_digest
from tokenomics.eval.runner import run_episode

BAR = "entity_planner_buyahead_k5_rf5"


def _cfg(use: str | None, seed: int = 5) -> Any:
    return replace(record.world_config(seed, regime="calm"), fund_mechanism="spend_receipts", fund_use=use)


def _budget_spy(log: dict) -> Any:
    """The planner, with each cycle's budgets read at the cycle's first producing call (set at the start of the cycle)."""
    bar = bl.producing_policy(BAR)

    def prod(env: Any, agent: str) -> Any:
        c = int(env.system.cycle_counter)
        if c not in log:
            log[c] = {str(k): int(v) for k, v in env.system.producer_budgets().items()}
        return bar(env, agent)

    return prod


def _play(cfg: Any, horizon: int = 20, market: bool = False, rec: bool = False,
          budgets: dict | None = None) -> TokenomicsAECEnv:
    env = TokenomicsAECEnv(config=cfg, horizon=horizon)
    env.record_events = rec
    if market:
        enable_market_view(env)
    prod = _budget_spy(budgets) if budgets is not None else bl.producing_policy(BAR)
    run_episode(env, prod, ordering_round_robin, seed=1)
    return env


def test_validation() -> None:
    validate_fund_use(_cfg(None))
    for u in FUND_USES:
        validate_fund_use(_cfg(u))
    with pytest.raises(ValueError, match="must be one of"):
        validate_fund_use(_cfg("other"))
    with pytest.raises(ValueError, match="refines spend_receipts"):
        validate_fund_use(replace(_cfg("asked"), fund_mechanism="spend_cutoff"))


def test_unset_is_left_out_and_set_round_trips() -> None:
    plain = _cfg(None)
    assert "fundUse" not in json.loads(config_json(plain))
    base = replace(plain, fund_use=None)
    assert config_digest(base) == config_digest(replace(record.world_config(5, regime="calm"),
                                                        fund_mechanism="spend_receipts"))
    for u in FUND_USES:
        c = _cfg(u)
        back = config_from_json(config_json(c))
        assert back.fund_use == u and config_digest(back) == config_digest(c) != config_digest(plain)


@pytest.mark.parametrize("use", FUND_USES)
def test_the_world_value_plays_as_the_class_seam(use: str) -> None:
    """Per-cycle budgets, not only the episode row (the review: on this world all three forms give plain receipts'
    episode stats although their budgets differ): the world value's equal the class seam's, and differ from plain."""
    world: dict = {}
    env = _play(_cfg(use), budgets=world)
    assert isinstance(env.system, bu.UsedReceiptsSystem) and env.system.used_signal == use
    seam_b: dict = {}
    seam = TokenomicsAECEnv(config=_cfg(None), horizon=20)
    saved = aec_env.build_system
    aec_env.build_system = lambda config, consumers=None, **kw: bu.build_used_system(  # type: ignore[assignment]
        config, use, consumers, **kw)
    try:
        run_episode(seam, _budget_spy(seam_b), ordering_round_robin, seed=1)
    finally:
        aec_env.build_system = saved  # type: ignore[assignment]
    assert world == seam_b and len(world) >= 15
    assert env.episode_stats == seam.episode_stats
    plain: dict = {}
    unset = _play(_cfg(None), budgets=plain)
    assert type(unset.system) is BudgetFirstSystem  # unset: today's builder, untouched
    differ = sum(world[c] != plain[c] for c in world)
    assert differ >= len(world) // 2, differ  # the form is in play: most cycles' budgets differ from plain receipts


def test_market_view_and_record_compositions() -> None:
    m = _play(_cfg("burnt"), market=True)
    assert isinstance(m.system, bu.UsedReceiptsMarketViewSystem) and m.system.used_signal == "burnt"
    r = _play(_cfg("burnt"), rec=True)
    assert isinstance(r.system, fu.RecordingUsedReceiptsSystem) and r.event_log
    assert r.episode_stats == _play(_cfg("burnt")).episode_stats  # the record changes no play
    seen: dict = {}
    rm = _play(_cfg("asked"), market=True, rec=True, budgets=seen)
    assert isinstance(rm.system, fu.RecordingUsedReceiptsMarketViewSystem)
    rows = [row for cyc in rm.event_log for row in cyc if type(row).__name__ == "FundBudgetRow"]
    recorded: dict = {}
    for row in rows:
        recorded.setdefault(int(row.cycle), {})[str(row.producer)] = int(row.budget)
    assert recorded and all(recorded[c] == seen[c] for c in recorded)  # the use factor's budgets, cycle by cycle


def test_a_recorded_use_factor_episode_replays_exactly(tmp_path: Path) -> None:
    cfg = _cfg("burnt")
    env = _play(cfg, rec=True)
    eid = record.episode_id("fund-use-test", "k")
    t = rr.job_tables(env, dataset="fund-use-test", job_key="k", arm="bar", world="w", world_seed=5, seed=1,
                      horizon=20, seconds=0.0)
    rr.write_job(tmp_path / "work" / str(eid), eid, t)
    segs = rr.Segments(tmp_path, "fund-use-test")
    segs.close([(eid, tmp_path / "work" / str(eid))])
    segs.finish("0" * 40)
    con = store.connect()
    store.attach_views(con, str(tmp_path / "dataset"))
    tables = replay.load_tables(con, eid)
    assert json.loads(tables["world_config"][0]["config"])["fundUse"] == "burnt"
    replayed, row = replay.replay_episode(tables)
    assert not replay.compare_rows({k: store.read_table(con, k, eid) for k in replay.ev.TABLES}, replayed)
    assert not replay.compare_episode_row(tables["episodes"][0]["row"], row)


def test_a_class_seam_system_is_not_recorded() -> None:
    seam = TokenomicsAECEnv(config=_cfg(None), horizon=6)
    seam.record_events = True
    saved = aec_env.build_system
    aec_env.build_system = lambda config, consumers=None, **kw: bu.build_used_system(  # type: ignore[assignment]
        config, "asked", consumers)
    try:
        run_episode(seam, bl.producing_policy(BAR), ordering_round_robin, seed=1)
    finally:
        aec_env.build_system = saved  # type: ignore[assignment]
    with pytest.raises(ValueError):
        rr.job_tables(seam, dataset="d", job_key="k", arm="a", world="w", world_seed=5, seed=1, horizon=6, seconds=0.0)


def test_the_coverage_lists_every_attribute_of_the_use_factor_system() -> None:
    env = _play(_cfg("need"), horizon=4)
    base = _play(_cfg(None), horizon=4)
    extra = set(vars(env.system)) - set(vars(base.system))
    assert extra <= set(fu.FUND_USE_COVERAGE), extra - set(fu.FUND_USE_COVERAGE)


def test_asked_is_ruling_61s_a() -> None:
    """Ruling 61's A: u from 1, its update "the budget was granted to at least one ask", skipped in a cycle whose
    budget is 0. With a positive budget, 'placed any ask' (the code) equals 'granted to at least one ask' (the ruling):
    `spread_budget` grants the whole budget over the asks."""
    from tokenomics.domain.system import funding_groups

    seen: list[tuple[int, int]] = []  # (asked, granted to >= 1 ask) per producer-cycle with a positive budget
    orig = bu.UsedReceiptsSystem._fund_budgets

    def spy(self: bu.UsedReceiptsSystem) -> None:
        asks = {str(k): v for k, v in funding_groups(self.orders).items()}
        orig(self)
        for pid in self.producing_agents:
            if int(self._budgets.get(pid, 0)) > 0:
                own = asks.get(str(pid), [])
                seen.append((int(bool(own)), int(any(self.last_budget_grants.get(o.id, 0) > 0 for o in own))))

    bu.UsedReceiptsSystem._fund_budgets = spy  # type: ignore[method-assign]
    try:
        env = _play(_cfg("asked"), horizon=20)
    finally:
        bu.UsedReceiptsSystem._fund_budgets = orig  # type: ignore[method-assign]
    assert len(seen) > 100 and all(a == g for a, g in seen) and any(a for a, _ in seen) and any(not a for a, _ in seen)
    assert all(0 <= env.system.use_factor(p) <= 1 for p in env.system.producing_agents)


def test_the_use_factor_starts_at_one_and_skips_a_zero_budget() -> None:
    """A fund of one token: eleven of twelve budgets are 0 every cycle; their u stays 1 whatever they asked."""
    cfg = replace(_cfg("asked"), cycle_emission=2)  # half to the fund: one token
    seen: dict = {}
    env = _play(cfg, horizon=12, budgets=seen)
    zero = [p for p in env.system.producing_agents if all(seen[c].get(str(p), 0) == 0 for c in seen)]
    assert len(zero) >= 10
    assert all(env.system.use_factor(p) == 1 for p in zero)
