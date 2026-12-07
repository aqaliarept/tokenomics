"""Stage B of the planner teacher (rebuild rulings 41, 42, 46, 47; notes/stage-b.md): the copy of `build_plan` equals the
original without `invest` (and the original's source is pinned, so an edit there fails until the copy is checked), the
teacher deciding its investments plays T-hard worlds with every cycle solved and its toggles from the plan, the terminal
value's parts, and the read's clauses."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np
import pytest

from tokenomics.eval import rb_teacher as rt
from tokenomics.eval import rb_teacher_grid as gr
from tokenomics.eval import rb_teacher_invest as ti

REPO = Path(__file__).resolve().parents[2]
ATT4 = REPO / "experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher"
BUILD_PLAN_SHA256 = "bf7a665b958fca9ed2a7a2ddd48193e1fc121619bb6991146c109caf278abbe0"


def test_the_original_build_plan_is_the_one_the_copy_was_taken_from() -> None:
    """Drift guard: `rb_teacher.build_plan` is pinned whole by the teacher read's pre-registration; the copy in
    `rb_teacher_invest` was taken from this source. An edit of the original fails here until the copy is checked."""
    assert hashlib.sha256(inspect.getsource(rt.build_plan).encode()).hexdigest() == BUILD_PLAN_SHA256


def _have_att4() -> bool:
    p = ATT4 / "grid" / "choice.json"
    return p.exists() and not p.read_bytes()[:40].startswith(b"version https://git-lfs")


def _job(world: str, arm: str, horizon: int = 12) -> dict:
    j = next(j for j in gr.jobs_for("grid", ATT4, None, 100, 0, "all") if j["world"] == world)
    e = next(e for e in gr.t_worlds(12, None) + gr.extension_worlds(ATT4) if e.id == world)
    return gr._job(e, horizon, arm, arm, gr.HEADROOM) | {"episode": j["episode"]}


@pytest.mark.parametrize("world", ["rb-t-ws_loaded-12-calm-021", "rb-t-ws_loaded-12-shocked-307"])
def test_the_copy_without_invest_is_the_original_program(world: str) -> None:
    """On every cycle of a horizon-12 play of the forecast teacher, `build_plan_invest(..., invest=None)` returns the
    original's plan (work, asks, status)."""
    pytest.importorskip("scipy")
    if not _have_att4():
        pytest.skip("EXP-0159 attempt 4's records are not present (git lfs pull)")
    from tokenomics.env.producer_turns import default_fund_policy
    from tokenomics.eval.runner import run_episode

    checked = []

    class Twin(rt.Teacher):
        def plan(self, env):  # type: ignore[no-untyped-def]
            new = self._key != (id(env.system), env.system.cycle_counter)
            p = super().plan(env)
            if new:
                sysm = env.system
                demand = rt.forecast(self.history, sysm.cycle_counter, self.horizon, self.rule)
                _acts, gates = self._gates_first(env)
                q = ti.build_plan_invest(sysm, self.horizon, gates, demand, self.w_forecast, self.gamma, None, None)
                assert (q.t_work, q.later, q.buy_t, q.buy_later, q.asks, q.status) == \
                    (p.t_work, p.later, p.buy_t, p.buy_later, p.asks, p.status)
                checked.append(sysm.cycle_counter)
            return p

    job = _job(world, "forecast|mean|5|0.5")
    env = gr._env_for(job)
    t = Twin(mode="forecast", rule="mean", horizon=5, w_forecast=0.5, gamma=gr.GAMMA)
    run_episode(env, t.producing, t.ordering, seed=job["episode"], action_seed=None, fund_policy=default_fund_policy,
                accept_policy=t.accept)
    assert len(checked) == 12


@pytest.mark.parametrize("world", ["rb-t-ws_loaded-12-calm-021", "rb-t-ws_loaded-12-calm-044"])
def test_the_teacher_decides_its_investments_with_every_cycle_solved(world: str) -> None:
    pytest.importorskip("scipy")
    if not _have_att4():
        pytest.skip("EXP-0159 attempt 4's records are not present (git lfs pull)")
    for arm in ("invest:util|mean|5|0.5", "invest:path|mean|5|0.5"):
        row = gr.play(_job(world, arm) | {"spend": True})
        assert row["units"] > 0 and not row["dead"]
        assert sum(row["placed"].values()) > 0
        # every investment applied was placed by the plan (the gates' toggles are replaced)
        applied = row["reported"]["applied"]
        assert all(applied.get(k, 0) <= row["placed"][k] for k in ti.INVEST_KINDS)
        assert row["spend"]["cycles"] == 12 and 0.0 <= row["spend"]["investment_share"] <= 1.0
        rep = row["reported"]  # ruling 48: the end statistics on every row; the held arms never pass the max
        assert rep["upgrades_past_sustainable_max"] == 0 and row["check_blocked"] == 0
        assert rep["cap_projected_20"] <= rep["cap_max_end"] and rep["excess_decay_end"] >= 0


def test_unknown_arm_refused() -> None:
    with pytest.raises(ValueError):
        ti.InvestTeacher(invest="weight")


def test_content_and_capacity_value_on_a_three_step_chain() -> None:
    """content: 1 for the consumer product, 2 for an input used twice, 2 x 3 for that input's input; the capacity value
    = (1 / (need x content)) x sum_{j=1..ceil(1/d)} (gamma (1 - d))^j."""
    from types import SimpleNamespace as N

    sheets = {"F": N(inputs={"I": 2}, require={"c": 1}), "I": N(inputs={"R": 3}, require={"c": 2}),
              "R": N(inputs={}, require={"c": 4})}
    prods = {"f": N(sheets={"F": sheets["F"]}, produces={"F"}, degradation=10),
             "i": N(sheets={"I": sheets["I"]}, produces={"I"}, degradation=10),
             "r": N(sheets={"R": sheets["R"]}, produces={"R"}, degradation=50)}
    system = N(producing_agents=prods)
    c = ti.content_factors(system)
    assert c == {"F": 1.0, "I": 2.0, "R": 6.0}
    life10 = sum((0.9 * 0.9) ** j for j in range(1, 11))
    assert ti.capacity_value(system, "f", "c", 0.9, c) == pytest.approx(1.0 * life10)
    assert ti.capacity_value(system, "i", "c", 0.9, c) == pytest.approx(1 / (2 * 2) * life10)
    life50 = sum((0.9 * 0.5) ** j for j in range(1, 3))
    assert ti.capacity_value(system, "r", "c", 0.9, c) == pytest.approx(1 / (4 * 6) * life50)


def test_the_read_needs_all_three_clauses() -> None:
    ch = "forecast|mean|5|0.5"
    doc = {"chosen": ch, "kept_worlds": [f"w{i}" for i in range(4)]}
    grid = []
    for i in range(4):
        grid += [{"world": f"w{i}", "episode": 1, "arm": ch, "units": 1000.0, "dead": False, "r_end": 1.0, "held": 1.0,
                  "reported": {"cap_end": 100}},
                 {"world": f"w{i}", "episode": 1, "arm": "ref:makeable_split", "units": 900.0, "dead": False,
                  "reported": {"cap_end": 100, "applied": {}}}]

    def rows(d: float, cap: int, dead: bool = False) -> list[dict]:
        out = []
        for i in range(4):
            out.append(dict(grid[2 * i]))
            out.append({"world": f"w{i}", "episode": 1, "arm": f"invest:util|{ch[9:]}", "units": 1000.0 + d + i,
                        "dead": dead, "reported": {"cap_end": cap, "applied": {}},
                        "spend": {"investment_share": 0.5}, "placed": {}})
        return out

    assert gr.invest_read(rows(50.0, 100), grid, doc)["reading"] == "ahead"
    assert gr.invest_read(rows(50.0, 90), grid, doc)["failing"] == ["working capacity not lower (plain mean of ratios >= 1)"]
    assert gr.invest_read(rows(50.0, 100, dead=True), grid, doc)["failing"] == ["deaths not worse"]
    assert gr.invest_read(rows(-50.0, 100), grid, doc)["reading"] == "not_ahead"
    bad = rows(50.0, 100)
    bad[0] = dict(bad[0], units=999.0)
    assert not gr.invest_read(bad, grid, doc)["neutral"]
    assert np.isfinite(gr.invest_read(rows(50.0, 100), grid, doc)["d"])



def _hand_world(demand: int, restores: int, cap: int = 10, mx: int = 10, sup: int = 100):  # type: ignore[no-untyped-def]
    """A final producer f (current `cap`, max `mx`, degradation 20%: 2 per cycle; restoration `restores`, upgrade +5,
    one product F of one capacity unit) and a supplier s of the investment product X (`sup` capacity, one unit per X);
    one open consumer order of `demand` units. With `restores` 2 and max 10 f is at its sustainable max (100 x 2 / 20)."""
    from types import SimpleNamespace as N

    f = N(capacities={"c": cap}, max_capacities={"c": mx}, degradation=20, degradation_for=lambda ct: 2,
          restoration=N(require="X", restores=restores, type="c", cost=1),
          upgrade=N(require="X", increases=5, type="c", cost=1), inventory_expansion=None, restoration_running=False,
          upgrade_running=False, inventory_expansion_running=False, inventory={}, inventory_limit=0, headroom=lambda: 0,
          produces={"F"}, sheets={"F": N(require={"c": 1}, inputs={})}, reserved_capacity=lambda: {},
          replenish_cost_per_unit=0)
    s = N(capacities={"c": sup}, max_capacities={"c": sup}, degradation=10, degradation_for=lambda ct: 0,
          restoration=None, upgrade=None, inventory_expansion=None, restoration_running=False, upgrade_running=False,
          inventory_expansion_running=False, inventory={}, inventory_limit=0, headroom=lambda: 0, produces={"X"},
          sheets={"X": N(require={"c": 1}, inputs={})}, reserved_capacity=lambda: {}, replenish_cost_per_unit=0)
    o = N(id="c1", product="F", funded=True, unresolved_quantity=lambda: demand, remaining_ttl=lambda: 1,
          kind=lambda: "consumer", replenishment_request=None, investment_request=None)
    return N(cycle_counter=1, order_ttl=2, producing_agents={"f": f, "s": s}, orders={"c1": o})


def _planned(demand: int, restores: int, util: float, hold: bool = True, **kw: int) -> tuple[set, dict]:
    pytest.importorskip("scipy")
    sysm = _hand_world(demand, restores, **kw)
    pl = ti.build_plan_invest(sysm, 5, [], {("F", c): float(demand) for c in range(2, 7)}, 0.5, 0.9, None, None,
                              ti.InvestSpec(budgets=None, util={"f": util, "s": 1.0}, gamma=0.9, hold=hold))
    assert pl.status == "optimal"
    window = {k[0]: v for k, v in list(pl.t_work.items()) + list(pl.later.items()) if k[0].startswith("inv:f:")}
    return pl.invest_now, window


def test_a_the_added_decay_is_charged_when_capacity_idles() -> None:
    """(a), the director's correction of the review: at its sustainable max with capacity idle in the window (demand 4
    of 10, utilisation 0.4) no upgrade is placed (the terminal value counts no capacity the forecast does not need, and
    the upgrade's added decay is charged)."""
    _now, window = _planned(4, 2, 0.4)
    assert not any(":upgrade:" in k for k in window)


def test_b_only_one_order_can_be_supplied_and_the_restoration_is_placed() -> None:
    """(b): the supplier holds one investment unit per cycle and current capacity is below max (6 of 10, restores 5 =
    the upgrade's +5): the restoration is placed now, not the upgrade."""
    now, _window = _planned(10, 5, 1.0, cap=6, sup=1)
    assert ("f", "restoration") in now and ("f", "upgrade") not in now


def test_c_the_debt_arm_places_both_past_the_sustainable_max_and_the_held_arms_do_not() -> None:
    """(c), ruling 48: at its sustainable max with demand 16 for capacity 10 and the supplier free, `invest:debt` (no
    sustainable-max row, no charge beyond the window) places restorations and an upgrade in the window, past the
    sustainable max; the held arms (`util`, `path`) place no upgrade there, whatever the demand."""
    _now, window = _planned(16, 2, 1.0, hold=False)
    assert any(":restoration:" in k and v > 0.5 for k, v in window.items())
    assert any(":upgrade:" in k and v > 0.5 for k, v in window.items())
    _now, held = _planned(16, 2, 1.0)
    assert not any(":upgrade:" in k and v > 1e-6 for k, v in held.items())


def test_upgrades_held_is_the_domains_arithmetic() -> None:
    """ceil(d x (max + n x increases)) <= `restores`: at max 10, d 20%, +5 per upgrade, restores 2 none, restores 4 two
    (max 20: ceil(4) = 4), restores 5 two (max 25 would give ceil(5) = 5, so three); open upgrades counted."""
    assert ti.upgrades_held(_hand_world(10, 2).producing_agents["f"], "c") == 0
    assert ti.upgrades_held(_hand_world(10, 4).producing_agents["f"], "c") == 2
    assert ti.upgrades_held(_hand_world(10, 5).producing_agents["f"], "c") == 3
    assert ti.upgrades_held(_hand_world(10, 4).producing_agents["f"], "c", n_open=1) == 1


def test_the_capacity_need() -> None:
    sysm = _hand_world(16, 2)
    assert ti.capacity_need(sysm, "f", "c", {("F", 5): 7.0, ("F", 6): 16.0}) == pytest.approx(16.0)
    assert ti.capacity_need(sysm, "s", "c", {("F", 6): 16.0}) == pytest.approx(0.0)  # X is no consumer content



def test_a_held_arm_with_an_upgrade_past_the_sustainable_max_makes_the_read_invalid() -> None:
    ch = "forecast|mean|5|0.5"
    doc = {"chosen": ch, "kept_worlds": ["w0", "w1"]}
    grid = [{"world": f"w{i}", "episode": 1, "arm": ch, "units": 1000.0, "dead": False, "r_end": 1.0, "held": 1.0,
             "reported": {"cap_end": 100}} for i in range(2)] + \
        [{"world": f"w{i}", "episode": 1, "arm": "ref:makeable_split", "units": 900.0, "dead": False,
          "reported": {"cap_end": 100, "cap_projected_20": 100}} for i in range(2)]
    rows = [dict(g) for g in grid[:2]] + [
        {"world": f"w{i}", "episode": 1, "arm": f"invest:util|{ch[9:]}", "units": 1100.0, "dead": False,
         "reported": {"cap_end": 100, "cap_projected_20": 80, "upgrades_past_sustainable_max": i}} for i in range(2)]
    d = gr.invest_read(rows, grid, doc)
    assert d["reading"] == "invalid" and d["invalid"] == ["w1|1 invest:util|mean|5|0.5: an upgrade completed past the "
                                                          "sustainable max"]
    assert d["worlds"]["w0|1"]["end"]["util"]["projected_over_R"] == pytest.approx(0.8)
